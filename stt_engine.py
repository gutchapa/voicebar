"""Select, persist, lazy-load, and idle-unload Voicebar speech engines.

English + MLX Whisper stays the default. IndicConformer is opt-in and is never
loaded together with Whisper.
"""
from __future__ import annotations

import gc
import json
import os
import sys
import threading
import time
from pathlib import Path

import config as C
import indic_stt

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

ENGINES = ("whisper", "indic")
_lock = threading.Lock()
_whisper = None
_indic_loaded = False
_last_indic_used = 0.0
_idle_thread = None
_idle_stop = threading.Event()


def settings_path() -> Path:
    return Path(getattr(C, "SETTINGS_PATH", C.HOME / "voicebar_settings.json"))


def _read_settings() -> dict:
    path = settings_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_settings(data: dict) -> None:
    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def default_engine() -> str:
    engine = str(getattr(C, "STT_ENGINE", "whisper") or "whisper").strip().lower()
    return engine if engine in ENGINES else "whisper"


def current_engine() -> str:
    stored = str(_read_settings().get("stt_engine") or "").strip().lower()
    if stored in ENGINES:
        return stored
    return default_engine()


def current_indic_language() -> str:
    stored = str(_read_settings().get("indic_language") or "").strip().lower()
    if stored in indic_stt.INDIC_LANGS:
        return stored
    return indic_stt.normalize_language(getattr(C, "INDIC_LANGUAGE", "ta"))


def set_engine(engine: str, indic_language: str | None = None) -> str:
    engine = str(engine or "").strip().lower()
    if engine not in ENGINES:
        engine = "whisper"
    data = _read_settings()
    data["stt_engine"] = engine
    if indic_language:
        data["indic_language"] = indic_stt.normalize_language(indic_language)
    elif "indic_language" not in data:
        data["indic_language"] = current_indic_language()
    _write_settings(data)
    return engine


def toggle_engine() -> str:
    nxt = "whisper" if current_engine() == "indic" else "indic"
    return set_engine(nxt)


def whisper_loaded() -> bool:
    return _whisper is not None


def indic_loaded() -> bool:
    return bool(_indic_loaded and indic_stt.loaded())


def loaded_engines() -> set[str]:
    out = set()
    if whisper_loaded():
        out.add("whisper")
    if indic_loaded():
        out.add("indic")
    return out


def unload_whisper() -> None:
    """Drop the MLX Whisper singleton and Metal cache when possible.

    Do not import MLX or mlx_whisper just to unload a model that was never loaded.
    """
    global _whisper
    whisper_was_loaded = _whisper is not None
    mlx_already_imported = any(
        name == "mlx_whisper" or name.startswith("mlx_whisper.") or name == "mlx" or name.startswith("mlx.")
        for name in sys.modules
    )
    _whisper = None
    if not whisper_was_loaded and not mlx_already_imported:
        return
    transcribe_mod = sys.modules.get("mlx_whisper.transcribe")
    holder = getattr(transcribe_mod, "ModelHolder", None) if transcribe_mod is not None else None
    if holder is not None:
        holder.model = None
        holder.model_path = None
    mx = sys.modules.get("mlx.core")
    if mx is not None:
        try:
            mx.metal.clear_cache()
        except Exception:
            pass
    gc.collect()


def unload_indic() -> None:
    global _indic_loaded
    indic_stt.unload()
    _indic_loaded = False


def load_whisper():
    """Load MLX Whisper after unloading IndicConformer."""
    global _whisper
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    unload_indic()
    if _whisper is not None:
        return _whisper
    import numpy as np
    import mlx_whisper
    mlx_whisper.transcribe(np.zeros(16000, dtype=np.float32), path_or_hf_repo=C.STT_MODEL)
    _whisper = mlx_whisper
    return _whisper


def load_indic() -> None:
    """Lazy-load IndicConformer after unloading Whisper."""
    global _indic_loaded, _last_indic_used
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    unload_whisper()
    indic_stt.load()
    _indic_loaded = True
    _last_indic_used = time.monotonic()
    _ensure_idle_thread()


def transcribe_whisper(audio, decode_options: dict) -> dict:
    module = _whisper if _whisper is not None else load_whisper()
    result = module.transcribe(audio, **decode_options) or {}
    return result if isinstance(result, dict) else {"text": str(result)}


def transcribe_indic(audio, language: str | None = None) -> str:
    global _last_indic_used
    if not indic_loaded():
        load_indic()
    text = indic_stt.transcribe(audio, language or current_indic_language())
    _last_indic_used = time.monotonic()
    return text


def maybe_idle_unload(now: float | None = None) -> bool:
    """Unload IndicConformer after INDIC_IDLE_UNLOAD_S of inactivity."""
    idle_s = float(getattr(C, "INDIC_IDLE_UNLOAD_S", getattr(C, "LLM_IDLE_UNLOAD_S", 300)))
    if idle_s <= 0 or not indic_loaded():
        return False
    stamp = time.monotonic() if now is None else now
    if stamp - _last_indic_used < idle_s:
        return False
    unload_indic()
    return True


def idle_unloader() -> None:
    interval = 5.0
    while not _idle_stop.wait(interval):
        maybe_idle_unload()


def _ensure_idle_thread() -> None:
    global _idle_thread
    if _idle_thread is not None and _idle_thread.is_alive():
        return
    _idle_stop.clear()
    _idle_thread = threading.Thread(target=idle_unloader, name="indic-idle-unload", daemon=True)
    _idle_thread.start()


def switch_engine(engine: str) -> str:
    """Persist the engine and unload the other STT model."""
    engine = set_engine(engine)
    if engine == "indic":
        unload_whisper()
    else:
        unload_indic()
    return engine


def menu_title() -> str:
    if current_engine() == "indic":
        return f"Speech: {indic_stt.language_label(current_indic_language())} (IndicConformer)"
    return "Speech: English (Whisper)"
