"""Offline AI4Bharat IndicConformer CTC inference for Voicebar.

Loads the multilingual 600M ONNX encoder + CTC head from a local directory.
No NeMo, no Torch, no Hugging Face calls at runtime. Audio stays on this Mac.
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import numpy as np

import config as C

# Keep Hugging Face offline even if this module is imported first.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

INDIC_LANGS = (
    "as", "bn", "brx", "doi", "gu", "hi", "kn", "kok", "ks", "mai", "ml",
    "mni", "mr", "ne", "or", "pa", "sa", "sat", "sd", "ta", "te", "ur",
)
INDIC_LANG_NAMES = {
    "as": "Assamese", "bn": "Bengali", "brx": "Bodo", "doi": "Dogri",
    "gu": "Gujarati", "hi": "Hindi", "kn": "Kannada", "kok": "Konkani",
    "ks": "Kashmiri", "mai": "Maithili", "ml": "Malayalam", "mni": "Manipuri",
    "mr": "Marathi", "ne": "Nepali", "or": "Odia", "pa": "Punjabi",
    "sa": "Sanskrit", "sat": "Santali", "sd": "Sindhi", "ta": "Tamil",
    "te": "Telugu", "ur": "Urdu",
}

SAMPLE_RATE = 16000
N_FFT = 512
HOP = 160
WIN = 400
N_MELS = 80
PREEMPH = 0.97
LOG_GUARD = 2 ** -24
BLANK_ID = 256

_lock = threading.Lock()
_session = None  # dict with encoder, decoder, vocab, masks, last_used


def model_dir() -> Path:
    return Path(getattr(C, "INDIC_MODEL", C.HOME / "models" / "indic-conformer-600m-multilingual"))


def assets_dir(root: Path | None = None) -> Path:
    root = Path(root) if root is not None else model_dir()
    nested = root / "assets"
    return nested if nested.is_dir() else root


def encoder_path(root: Path | None = None) -> Path | None:
    """Runtime loads the validated int8 encoder only. fp32 is too large for this Mac."""
    path = assets_dir(root) / "encoder.int8.onnx"
    return path if path.is_file() else None


def model_available(root: Path | None = None) -> bool:
    assets = assets_dir(root)
    return (
        encoder_path(root) is not None
        and (assets / "ctc_decoder.onnx").is_file()
        and (assets / "vocab.json").is_file()
        and (assets / "language_masks.json").is_file()
    )


def normalize_language(code: str | None) -> str:
    lang = str(code or getattr(C, "INDIC_LANGUAGE", "ta") or "ta").strip().lower()
    return lang if lang in INDIC_LANGS else "ta"


def language_label(code: str | None = None) -> str:
    lang = normalize_language(code)
    return INDIC_LANG_NAMES.get(lang, lang)


# NeMo FilterbankFeatures defaults: mel_scale="slaney", mel_norm="slaney".
# Slaney scale is linear below 1 kHz and log above it. HTK uses 2595*log10(1+f/700).
_SLANEY_F_SP = 200.0 / 3.0
_SLANEY_MIN_LOG_HZ = 1000.0
_SLANEY_MIN_LOG_MEL = _SLANEY_MIN_LOG_HZ / _SLANEY_F_SP
_SLANEY_LOGSTEP = np.log(6.4) / 27.0


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    freq = np.asarray(hz, dtype=np.float64)
    mels = freq / _SLANEY_F_SP
    log_region = freq >= _SLANEY_MIN_LOG_HZ
    if freq.ndim == 0:
        if bool(log_region):
            return np.asarray(
                _SLANEY_MIN_LOG_MEL + np.log(freq / _SLANEY_MIN_LOG_HZ) / _SLANEY_LOGSTEP
            )
        return np.asarray(mels)
    mels = np.array(mels, dtype=np.float64, copy=True)
    mels[log_region] = (
        _SLANEY_MIN_LOG_MEL + np.log(freq[log_region] / _SLANEY_MIN_LOG_HZ) / _SLANEY_LOGSTEP
    )
    return mels


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    mels = np.asarray(mel, dtype=np.float64)
    hz = mels * _SLANEY_F_SP
    log_region = mels >= _SLANEY_MIN_LOG_MEL
    if mels.ndim == 0:
        if bool(log_region):
            return np.asarray(
                _SLANEY_MIN_LOG_HZ * np.exp(_SLANEY_LOGSTEP * (mels - _SLANEY_MIN_LOG_MEL))
            )
        return np.asarray(hz)
    hz = np.array(hz, dtype=np.float64, copy=True)
    hz[log_region] = _SLANEY_MIN_LOG_HZ * np.exp(
        _SLANEY_LOGSTEP * (mels[log_region] - _SLANEY_MIN_LOG_MEL)
    )
    return hz


def mel_filterbank(sr: int = SAMPLE_RATE, n_fft: int = N_FFT, n_mels: int = N_MELS) -> np.ndarray:
    """Slaney-scale triangular mel filterbank with Slaney area norm, matching NeMo."""
    n_bins = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_bins)
    mel_pts = np.linspace(_hz_to_mel(0.0), _hz_to_mel(sr / 2.0), n_mels + 2)
    hz_pts = _mel_to_hz(mel_pts)
    weights = np.zeros((n_mels, n_bins), dtype=np.float64)
    for i in range(n_mels):
        lower = (fft_freqs - hz_pts[i]) / max(hz_pts[i + 1] - hz_pts[i], 1e-12)
        upper = (hz_pts[i + 2] - fft_freqs) / max(hz_pts[i + 2] - hz_pts[i + 1], 1e-12)
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
        weights[i] *= 2.0 / max(hz_pts[i + 2] - hz_pts[i], 1e-12)
    return weights.astype(np.float32)


_MEL_FB = None


def _fb() -> np.ndarray:
    global _MEL_FB
    if _MEL_FB is None:
        _MEL_FB = mel_filterbank()
    return _MEL_FB


def log_mel(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> tuple[np.ndarray, int]:
    """NeMo-style log-mel features: float32 [1, 80, T] and valid frame count."""
    wav = np.asarray(audio, dtype=np.float32).reshape(-1)
    if wav.size == 0:
        wav = np.zeros(WIN, dtype=np.float32)
    if sample_rate != SAMPLE_RATE and wav.size > 1:
        n = int(round(wav.size * SAMPLE_RATE / float(sample_rate)))
        wav = np.interp(
            np.linspace(0.0, 1.0, n, endpoint=False),
            np.linspace(0.0, 1.0, wav.size, endpoint=False),
            wav,
        ).astype(np.float32)
    emphasized = np.empty_like(wav)
    emphasized[0] = wav[0]
    emphasized[1:] = wav[1:] - PREEMPH * wav[:-1]
    pad = N_FFT // 2
    padded = np.pad(emphasized, (pad, pad), mode="constant")
    window = np.hanning(WIN + 1)[:-1].astype(np.float32)  # periodic=False
    win_pad = np.zeros(N_FFT, dtype=np.float32)
    offset = (N_FFT - WIN) // 2
    win_pad[offset:offset + WIN] = window
    if padded.size < N_FFT:
        padded = np.pad(padded, (0, N_FFT - padded.size))
    n_frames = 1 + (padded.size - N_FFT) // HOP
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP][:n_frames]
    spec = np.fft.rfft(frames * win_pad[None, :], n=N_FFT, axis=1)
    power = (np.abs(spec) ** 2).T.astype(np.float32)
    mel = _fb() @ power
    logmel = np.log(mel + LOG_GUARD).astype(np.float32)
    mean = logmel.mean(axis=1, keepdims=True)
    std = logmel.std(axis=1, ddof=1, keepdims=True) + 1e-5
    logmel = ((logmel - mean) / std).astype(np.float32)
    feats = logmel[None, :, :]
    return feats, int(feats.shape[-1])


def ctc_greedy(logprobs: np.ndarray, vocab: list[str], blank_id: int = BLANK_ID) -> str:
    """Collapse a CTC path and map SentencePiece pieces to native-script text."""
    if logprobs.ndim == 3:
        logprobs = logprobs[0]
    indices = np.argmax(logprobs, axis=-1).tolist()
    collapsed = []
    prev = None
    for idx in indices:
        if idx != prev:
            collapsed.append(int(idx))
            prev = idx
    pieces = []
    for idx in collapsed:
        if idx == blank_id or idx < 0 or idx >= len(vocab):
            continue
        pieces.append(str(vocab[idx]))
    text = "".join(pieces).replace("▁", " ").strip()
    return " ".join(text.split())


def _ort_session(path: Path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def loaded() -> bool:
    return _session is not None


def last_used() -> float:
    with _lock:
        if not _session:
            return 0.0
        return float(_session.get("last_used") or 0.0)


def load(root: Path | None = None) -> None:
    """Load encoder + CTC decoder from disk. Never contacts the network."""
    global _session
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    root = Path(root) if root is not None else model_dir()
    if not model_available(root):
        raise FileNotFoundError(
            f"IndicConformer files missing under {root}. Run: bash setup.sh --indic"
        )
    assets = assets_dir(root)
    encoder = encoder_path(root)
    with _lock:
        if _session is not None:
            _session["last_used"] = time.monotonic()
            return
        vocab = json.loads((assets / "vocab.json").read_text(encoding="utf-8"))
        masks = json.loads((assets / "language_masks.json").read_text(encoding="utf-8"))
        _session = {
            "encoder": _ort_session(encoder),
            "decoder": _ort_session(assets / "ctc_decoder.onnx"),
            "vocab": vocab,
            "masks": {k: np.asarray(v, dtype=bool) for k, v in masks.items()},
            "root": str(root),
            "encoder_path": str(encoder),
            "last_used": time.monotonic(),
        }


def unload() -> None:
    """Drop ONNX sessions so Whisper and IndicConformer are not resident together."""
    global _session
    with _lock:
        _session = None
    try:
        import gc
        gc.collect()
    except Exception:
        pass


def transcribe(audio: np.ndarray, language: str | None = None) -> str:
    """Transcribe 16 kHz mono audio to native-script text for `language`."""
    import time

    lang = normalize_language(language)
    if not loaded():
        load()
    feats, n_frames = log_mel(audio)
    length = np.asarray([n_frames], dtype=np.int64)
    with _lock:
        sess = _session
        if sess is None:
            raise RuntimeError("IndicConformer is not loaded")
        encoder = sess["encoder"]
        decoder = sess["decoder"]
        vocab = sess["vocab"]
        masks = sess["masks"]
        sess["last_used"] = time.monotonic()
    enc_inputs = {i.name: None for i in encoder.get_inputs()}
    feed = {}
    for name in enc_inputs:
        if "length" in name.lower():
            feed[name] = length
        else:
            feed[name] = feats
    enc_out = encoder.run(None, feed)
    encoder_outputs = enc_out[0]
    dec_in = decoder.get_inputs()[0].name
    logprobs = decoder.run(None, {dec_in: encoder_outputs})[0]
    mask = masks.get(lang)
    if mask is None:
        raise ValueError(f"unsupported Indic language: {lang}")
    masked = logprobs[:, :, mask]
    # log_softmax over the language slice, then greedy CTC
    shifted = masked - np.max(masked, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    probs = exp / np.maximum(exp.sum(axis=-1, keepdims=True), 1e-12)
    lang_vocab = vocab.get(lang) or []
    return ctc_greedy(np.log(np.maximum(probs, 1e-12)), lang_vocab, blank_id=BLANK_ID)
