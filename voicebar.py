"""Voicebar: hold Right Option, speak, release — the words are typed into the focused field.

- Anywhere: hold Right Option, speak, let go. The transcript is typed into the app you were using.
- Window in front: press Space to start, Space again to stop.
- Fast local Mac commands run with no model. When those miss, a tiny offline Qwen
  intent router classifies the utterance before dictation. Unmatched assistant
  requests go to Grok Bot or Claude.
Everything runs on this Mac: MLX Whisper for speech, Quartz for typing, llama-server
on 127.0.0.1 only. No cloud.
"""
import os

# Offline Hugging Face: no metadata checks or telemetry to huggingface.co.
# Set before config / mlx_whisper / huggingface_hub are imported.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import atexit
import fcntl
import gzip
import traceback
import plistlib
import re
import subprocess
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np
import objc
import Quartz
import rumps
import sounddevice as sd
from AppKit import (NSApp, NSApplication, NSApplicationActivateIgnoringOtherApps, NSApplicationActivationPolicyAccessory,
                    NSBackingStoreBuffered, NSButton,
                    NSFloatingWindowLevel, NSFont, NSMakeRect, NSObject, NSPanel, NSTextField,
                    NSWindowCollectionBehaviorCanJoinAllSpaces, NSWindowCollectionBehaviorFullScreenAuxiliary,
                    NSWindowStyleMaskClosable, NSWindowStyleMaskTitled, NSWorkspace)
from ApplicationServices import (AXIsProcessTrusted, AXUIElementCopyAttributeValue, AXUIElementCreateApplication,
                                 AXUIElementIsAttributeSettable, AXUIElementSetMessagingTimeout)
from Foundation import NSThread
from pynput import keyboard

import actions
import brain
import config as C
import indic_stt
import stt_engine

RATE = 16000
ON_SPACE = None            # set to the app's toggle once the window exists
ON_HANDS_FREE = None       # set to the app's hands-free toggle once the window exists
TYPE_CHUNK = 20            # max UTF-16 code units per Quartz unicode event
SILENCE_RMS = 1e-5         # below this the microphone is delivering silence
VOICEBAR_APP = str(Path(__file__).resolve().parent / "Voicebar.app")
MAX_RECORD_SECONDS = 120   # hard cap so a missed key-up can't record forever
FOCUS_WAIT_S = 0.5         # how long to wait for the target app to become frontmost
TAIL_GRACE_S = 0.15        # keep recording briefly after key release so the last syllable isn't clipped
MAX_GAIN = 12.0            # max software boost (~21.5 dB) for quiet/whispered speech
NOISE_TAGS = re.compile(
    r"\[(?:BLANK_AUDIO|SILENCE|MUSIC|NOISE|INAUDIBLE|APPLAUSE|LAUGHTER)\]"
    r"|\((?:silence|coughing|laughing|music|noise|inaudible)\)",
    re.I,
)


def clean_transcript(text: str) -> str:
    """Whisper's words only: noise tags dropped, whitespace collapsed, empty if nothing was said."""
    t = NOISE_TAGS.sub(" ", text or "")
    t = " ".join(t.split())
    return t if any(ch.isalnum() for ch in t) else ""


_INDIC_SCRIPT_RANGES = (
    (0x0900, 0x097F),  # Devanagari
    (0x0980, 0x09FF),  # Bengali / Assamese
    (0x0A00, 0x0A7F),  # Gurmukhi
    (0x0A80, 0x0AFF),  # Gujarati
    (0x0B00, 0x0B7F),  # Odia
    (0x0B80, 0x0BFF),  # Tamil
    (0x0C00, 0x0C7F),  # Telugu
    (0x0C80, 0x0CFF),  # Kannada
    (0x0D00, 0x0D7F),  # Malayalam
    (0x0600, 0x06FF),  # Arabic (Urdu / Kashmiri)
    (0xABC0, 0xABFF),  # Meetei Mayek
    (0x1C50, 0x1C7F),  # Ol Chiki
)


def has_indic_script(text: str) -> bool:
    """True when the transcript contains Indian-script letters."""
    for ch in text or "":
        o = ord(ch)
        if any(lo <= o <= hi for lo, hi in _INDIC_SCRIPT_RANGES):
            return True
    return False


def indian_mode() -> bool:
    return stt_engine.current_engine() == "indic"


# Whisper repetition / hallucination guard. Thresholds are high enough to keep
# ordinary dictation ("no no no", "very very good") while catching loops such as
# the same token repeated dozens of times.
HALLUCINATION_MIN_UNIGRAM_REPEATS = 8
HALLUCINATION_MIN_NGRAM_REPEATS = 6
HALLUCINATION_MAX_CHARS_PER_SEC = 40.0
HALLUCINATION_MIN_CPS_DURATION_S = 1.0
HALLUCINATION_COMPRESSION_RATIO = 2.4
# Whisper segment confidence: drop noise hallucinations such as "Kil Kaz contribui".
WHISPER_NO_SPEECH_PROB = 0.6
WHISPER_AVG_LOGPROB = -1.0
HANDS_FREE_LOW_RMS = 0.012
HANDS_FREE_SHORT_CLIP_S = 3.0
HANDS_FREE_POOR_NO_SPEECH = 0.45
HANDS_FREE_POOR_LOGPROB = -0.7


def _transcript_tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", (text or "").lower())


def _max_consecutive_ngram_repeats(tokens: list[str], n: int) -> int:
    if n < 1 or len(tokens) < n:
        return 0
    best = 1
    i = 0
    limit = len(tokens) - n
    while i <= limit:
        gram = tuple(tokens[i:i + n])
        count = 1
        j = i + n
        while j + n <= len(tokens) and tuple(tokens[j:j + n]) == gram:
            count += 1
            j += n
        if count > best:
            best = count
        i += 1
    return best


def whisper_segment_stats(result) -> dict | None:
    """Mean / all-segment no_speech_prob and avg_logprob from mlx_whisper output."""
    segs = (result or {}).get("segments") if isinstance(result, dict) else None
    if not segs:
        return None
    nsp, alp = [], []
    for seg in segs:
        if not isinstance(seg, dict):
            continue
        try:
            nsp.append(float(seg.get("no_speech_prob")))
        except (TypeError, ValueError):
            pass
        try:
            alp.append(float(seg.get("avg_logprob")))
        except (TypeError, ValueError):
            pass
    if not nsp and not alp:
        return None
    stats = {
        "no_speech_prob": nsp,
        "avg_logprob": alp,
        "mean_no_speech_prob": (sum(nsp) / len(nsp)) if nsp else None,
        "mean_avg_logprob": (sum(alp) / len(alp)) if alp else None,
        "all_no_speech": bool(nsp) and all(v > WHISPER_NO_SPEECH_PROB for v in nsp),
        "all_low_logprob": bool(alp) and all(v < WHISPER_AVG_LOGPROB for v in alp),
    }
    return stats


def whisper_segment_reject_reason(result, *, rms: float, duration_s: float,
                                  hands_free_clip: bool) -> str | None:
    """Return a skip reason when Whisper segments look like noise, else None."""
    stats = whisper_segment_stats(result)
    if not stats:
        return None
    mean_nsp = stats.get("mean_no_speech_prob")
    mean_alp = stats.get("mean_avg_logprob")
    if stats.get("all_no_speech") or (mean_nsp is not None and mean_nsp > WHISPER_NO_SPEECH_PROB):
        return (f"no_speech_prob mean={mean_nsp} all={stats.get('all_no_speech')} "
                f"avg_logprob mean={mean_alp} rms={rms:.4f}")
    if stats.get("all_low_logprob") or (mean_alp is not None and mean_alp < WHISPER_AVG_LOGPROB):
        return (f"avg_logprob mean={mean_alp} all={stats.get('all_low_logprob')} "
                f"no_speech_prob mean={mean_nsp} rms={rms:.4f}")
    if (hands_free_clip and rms < HANDS_FREE_LOW_RMS
            and duration_s <= HANDS_FREE_SHORT_CLIP_S):
        poor_nsp = mean_nsp is not None and mean_nsp > HANDS_FREE_POOR_NO_SPEECH
        poor_alp = mean_alp is not None and mean_alp < HANDS_FREE_POOR_LOGPROB
        if poor_nsp or poor_alp:
            return (f"hands-free low rms={rms:.4f} duration={duration_s:.2f}s "
                    f"no_speech_prob mean={mean_nsp} avg_logprob mean={mean_alp}")
    return None


def is_bare_send_word(text: str, word: str | None) -> bool:
    """True when the utterance is only the send code word, ignoring trailing punctuation."""
    if not text or not word:
        return False
    t = re.sub(r"[.!?,…]+$", "", " ".join(str(text).split())).strip()
    return t.lower() == word.strip().lower()


def hallucination_reason(text: str, duration_s: float | None = None) -> str | None:
    """Return a short reason if text looks like a Whisper repetition loop, else None."""
    t = " ".join((text or "").split())
    if not t:
        return None
    tokens = _transcript_tokens(t)
    if tokens:
        uni = _max_consecutive_ngram_repeats(tokens, 1)
        if uni >= HALLUCINATION_MIN_UNIGRAM_REPEATS:
            return f"repeated word x{uni}"
        for n in (2, 3, 4):
            repeats = _max_consecutive_ngram_repeats(tokens, n)
            if repeats >= HALLUCINATION_MIN_NGRAM_REPEATS:
                return f"repeated {n}-gram x{repeats}"
        if len(tokens) >= 12:
            word, count = Counter(tokens).most_common(1)[0]
            if count >= HALLUCINATION_MIN_UNIGRAM_REPEATS and count / len(tokens) >= 0.5:
                return f"dominant repeated token {word!r} x{count}"
    if duration_s is not None and duration_s >= HALLUCINATION_MIN_CPS_DURATION_S:
        cps = len(t) / float(duration_s)
        if cps > HALLUCINATION_MAX_CHARS_PER_SEC:
            return f"implausible {cps:.1f} chars/s over {duration_s:.2f}s"
    raw = t.encode("utf-8")
    if len(raw) >= 40 and len(tokens) >= 12:
        ratio = len(raw) / max(1, len(gzip.compress(raw)))
        if ratio > HALLUCINATION_COMPRESSION_RATIO:
            return f"compression ratio {ratio:.2f}"
    return None


def stt_decode_options() -> dict:
    """mlx_whisper.transcribe kwargs that stay offline and reduce repetition loops."""
    kw = {
        "path_or_hf_repo": C.STT_MODEL,
        "language": C.LANGUAGE,
        "condition_on_previous_text": False,
        "compression_ratio_threshold": 2.2,
        "logprob_threshold": -1.0,
        "no_speech_threshold": 0.6,
    }
    if getattr(C, "INITIAL_PROMPT", None):
        kw["initial_prompt"] = C.INITIAL_PROMPT
    return kw


# ---- testing log ----------------------------------------------------------------
_LOG_LOCK = threading.Lock()
LOG_PATH = C.HOME / "voicebar.log"


def dlog(msg: str) -> None:
    """Append one timestamped line to voicebar.log (owner-only) when config.DEBUG_LOG is on. Never raises."""
    if not getattr(C, "DEBUG_LOG", False):
        return
    try:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{threading.current_thread().name}] {msg}\n"
        with _LOG_LOCK:
            fd = os.open(str(LOG_PATH), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                os.fchmod(fd, 0o600)
                os.write(fd, line.encode("utf-8", "replace"))
            finally:
                os.close(fd)
    except Exception:
        pass


def _q(text) -> str:
    """Quote text for the log on one line."""
    return repr(text if text is None else str(text))


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """Gently boost quiet/whispered speech (up to MAX_GAIN) without blowing up pure silence or room noise."""
    if audio.size == 0:
        return audio
    a = audio - np.mean(audio, dtype=np.float32)
    peak = float(np.max(np.abs(a)))
    rms = float(np.sqrt(np.mean(np.square(a))))
    if peak < 1e-4 or peak >= 0.7 or rms < getattr(C, "NOISE_FLOOR_RMS", 0.003):
        return a.astype(np.float32, copy=False)
    gain = min(MAX_GAIN, 0.7 / peak)
    return np.clip(a * gain, -1.0, 1.0).astype(np.float32, copy=False)


def split_send_command(text: str, word: str | None) -> tuple[str, bool]:
    """If text ends with the spoken send code word, strip it and return (body, True)."""
    if not text or not word:
        return text, False
    pat = re.compile(rf"(?:[\s,;:–—-]+|\A){re.escape(word.strip())}[.!?,…]*\Z", re.I)
    m = pat.search(text)
    if not m:
        return text, False
    body = text[:m.start()].rstrip(" ,;:-–—")
    return body, True


# ---- spoken app routing -----------------------------------------------------------
SWITCH_WAIT_S = 1.0        # how long to wait for a routed-to app to become frontmost
SWITCH_SETTLE_S = 0.15     # short pause after it is frontmost so its text field is ready
LAUNCH_WAIT_S = 6.0        # how long to wait for a newly launched app to show up as running
OPEN_BIN = "/usr/bin/open"
APP_SCAN_DIRS = (
    "/Applications",
    "/Applications/Utilities",
    "/System/Applications",
    "/System/Applications/Utilities",
    os.path.expanduser("~/Applications"),
)
# NSApplicationActivationPolicyRegular == 0. Accessory / prohibited apps are not dictation targets.
ACTIVATION_POLICY_REGULAR = 0

# Polite / filler lead-ins that may come before a routing command (repeatable).
_LEADIN = (r"(?:(?:hello|hey|hi|okay|ok|so|yeah|yes|now|well|um+|uh+|please|voicebar|"
           r"can you|could you|would you|will you|"
           r"you can|i want you to|i'd like you to|i would like you to|what i want to know is|i want to know if)[\s,]+)*")
_SEP = r"[\s,:;–—-]+"
_MSG_VERBS = (
    r"(?:send(?:\s+(?:a|the|this|that))?\s+message\s+to"
    r"|send\s+(?:this|that|it)\s+to"
    r"|send\s+to"
    r"|add(?:\s+(?:something|this|that))?\s+to(?:\s+this)?"
    r"|write\s+(?:to|in|into)"
    r"|say\s+to"
    r"|type\s+(?:in|into|to)"
    r"|paste\s+(?:in|into|to)"
    r"|put\s+(?:this|that|it)\s+in(?:to)?"
    r")")
_TELL_VERBS = r"(?:tell|ask|message)"
_SWITCH_VERBS = r"(?:switch\s+to|switch\s+over\s+to|open|launch|start|go\s+to|focus(?:\s+on)?|bring\s+up)"
# Filler after a message verb: "send a message to Grok Bot and send it" -> no message body.
_NO_BODY = {"", "and", "please", "and please"}
# After a finished switch/open command: punctuation, a polite closer, or a new sentence.
_SWITCH_POLITE_TAIL = re.compile(
    r"^[\s,]*(?:please|thanks|thank you|now)?[\s.!?]*$", re.I)
_SWITCH_SENTENCE_TAIL = re.compile(r"^[.!?]+(?:\s+.*)?$", re.S)


def _norm_name(s: str) -> str:
    return " ".join(str(s).lower().split())


def _iter_app_bundles(root) -> list[str]:
    """`.app` bundles directly under root, plus one nested folder level (e.g. Adobe Photoshop)."""
    out = []
    try:
        entries = list(Path(root).iterdir())
    except OSError:
        return out
    for p in entries:
        try:
            if p.suffix == ".app" and p.is_dir():
                out.append(str(p))
            elif p.is_dir() and not p.name.startswith("."):
                for c in p.iterdir():
                    if c.suffix == ".app" and c.is_dir():
                        out.append(str(c))
        except OSError:
            continue
    return out


def _bundle_names(bundle_path: str) -> tuple[str, list[str]]:
    """(display name used to find/launch the app, spoken names including the bundle stem)."""
    stem = Path(bundle_path).stem
    spoken = [stem]
    display = stem
    info = Path(bundle_path) / "Contents" / "Info.plist"
    try:
        with open(info, "rb") as f:
            pl = plistlib.load(f)
        for key in ("CFBundleDisplayName", "CFBundleName"):
            v = pl.get(key)
            if isinstance(v, str) and v.strip():
                display = v.strip()
                break
        for key in ("CFBundleDisplayName", "CFBundleName"):
            v = pl.get(key)
            if isinstance(v, str) and v.strip() and v.strip() not in spoken:
                spoken.append(v.strip())
    except Exception:
        pass
    return display, spoken


def discover_installed_apps(scan_dirs=None) -> list[dict]:
    """Installed .app bundles from the usual macOS application folders. Never raises.

    Each item is {"name": display name, "spoken": [names], "path": bundle path}.
    Tests pass scan_dirs so this can run on Linux without a real /Applications tree.
    """
    dirs = list(scan_dirs) if scan_dirs is not None else list(APP_SCAN_DIRS)
    found, seen = [], set()
    for d in dirs:
        for bundle in _iter_app_bundles(d):
            try:
                key = os.path.realpath(bundle)
            except OSError:
                key = bundle
            if key in seen:
                continue
            seen.add(key)
            display, spoken = _bundle_names(bundle)
            found.append({"name": display, "spoken": spoken, "path": bundle})
    return found


def installed_app_path(app_name: str, installed=None) -> str | None:
    """Filesystem path of an installed app matching app_name, or None."""
    if not app_name:
        return None
    want = _norm_name(app_name)
    apps = installed if installed is not None else discover_installed_apps()
    for item in apps or ():
        names = [item.get("name")] + list(item.get("spoken") or ())
        if any(n and _norm_name(n) == want for n in names):
            return item.get("path")
    return None


def route_candidates(app_names=(), installed=None) -> list[tuple[str, str]]:
    """(spoken name, macOS app name) pairs: aliases, installed apps, running names; longest spoken first."""
    pairs = {}
    for spoken, real in (getattr(C, "APP_ALIASES", {}) or {}).items():
        if spoken and real:
            pairs.setdefault(_norm_name(spoken), str(real))
    if installed is None:
        try:
            installed = discover_installed_apps()
        except Exception:
            installed = []
    for item in installed or ():
        if isinstance(item, dict):
            real = item.get("name")
            spoken_names = list(item.get("spoken") or ())
            if real:
                spoken_names.append(real)
        else:
            real = item
            spoken_names = [item]
        if not real:
            continue
        for spoken in spoken_names:
            if spoken and str(spoken).strip():
                pairs.setdefault(_norm_name(spoken), str(real))
    for n in app_names or ():
        if n and str(n).strip():
            pairs.setdefault(_norm_name(n), str(n))
    # "Apple Music" should still hit the Music app even when only the bundle name was discovered.
    for spoken, real in list(pairs.items()):
        if spoken and not spoken.startswith("apple "):
            pairs.setdefault("apple " + spoken, real)
    return sorted(pairs.items(), key=lambda kv: (-len(kv[0]), kv[0]))


def _name_pattern(spoken: str) -> str:
    # Words separated by spaces, optional hyphens; tolerate a trailing possessive ("Claude's").
    words = [re.escape(w) for w in spoken.split()]
    return r"[\s-]+".join(words) + r"(?:['’]s)?"


def _clean_body(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"^[\s,:;–—-]+", "", s)
    # Drop a leading connector left over from "and say that ...".
    if re.match(r"^(?:(?:and\s+)?say(?:ing)?\b|that\b)", s, flags=re.I):
        s = re.sub(r"^(?:(?:and\s+)?say(?:ing)?(?:\s+that)?|that)\b[\s,:;–—-]*", "", s, flags=re.I)
    s = s.strip()
    return "" if s.lower().strip(" .!?,") in _NO_BODY else s


def _switch_tail_ok(tail: str, had_wrapper: bool) -> bool:
    """True when leftover words after a switch/open command can be ignored.

    Whole-utterance commands still match with empty / punctuation tails. Trailing chatter is
    ignored only when the command already ended a sentence ("... app? Papa...") or the speaker
    marked the target with "app"/"application". Ordinary dictation such as "open the notes I
    wrote" does not match.
    """
    t = tail or ""
    if _SWITCH_POLITE_TAIL.match(t):
        return True
    if _SWITCH_SENTENCE_TAIL.match(t):
        return True
    if had_wrapper and t.strip(" \t.!?"):
        return True
    return False


def parse_app_route(text: str, app_names=(), installed=None):
    """Detect a spoken app-routing command.

    Returns (app_name, message, kind) where kind is "message" or "switch", or (None, text, None)
    when text is not a routing command for a known alias / installed / running app. A trailing
    "send it" should be removed first (see route_from_transcript).
    """
    if not text or not getattr(C, "APP_ROUTING", True):
        return None, text, None
    t = " ".join(text.split())
    cands = route_candidates(app_names, installed=installed)
    if not cands:
        return None, text, None
    names = "|".join(f"(?P<a{i}>{_name_pattern(s)})" for i, (s, _) in enumerate(cands))
    # Optional "the"/"app" wrappers on either side: "the clock app", "the app clock", "app clock".
    app_re = (rf"(?:(?:the|this|my)\s+)?"
              rf"(?:(?P<wrapper_before>app|application)\s+)?"
              rf"(?P<app>{names})"
              rf"(?:\s+(?P<wrapper_after>app|application))?")

    def which(m):
        for i, (_, real) in enumerate(cands):
            if m.group(f"a{i}") is not None:
                return real
        return None

    # 1) switch / open / launch / start / go to / focus <app>
    #    Trailing chatter is allowed only for a finished command (see _switch_tail_ok).
    m = re.match(rf"^{_LEADIN}{_SWITCH_VERBS}\s+{app_re}(?P<tail>.*)$", t, re.I)
    if m:
        had_wrapper = bool(m.group("wrapper_before") or m.group("wrapper_after"))
        if _switch_tail_ok(m.group("tail") or "", had_wrapper):
            return which(m), "", "switch"

    # 2) tell / ask / message <app> [to|that] <message>
    #    Trailing speech stays in the message; do not strip it.
    m = re.match(rf"^{_LEADIN}{_TELL_VERBS}\s+{app_re}(?:{_SEP}(?:to\s+|that\s+)?(?P<msg>.*)|(?P<end>[\s.!?]*))$",
                 t, re.I)
    if m:
        msg = _clean_body(m.group("msg") or "")
        msg = re.sub(r"^(?:to|that)\s+", "", msg, flags=re.I) if msg else msg
        return which(m), msg, "message"

    # 3) send (a|the|this) message to / send to / add (something) to (this) / write to / say to /
    #    type in|into <app> [and say (that) | saying (that) | that] <message>
    m = re.match(rf"^{_LEADIN}{_MSG_VERBS}\s+{app_re}(?:{_SEP}(?P<msg>.*)|(?P<end>[\s.!?]*))$", t, re.I)
    if m:
        return which(m), _clean_body(m.group("msg") or ""), "message"

    # 4) say|send|write|type|paste <message> to|in|into <app>
    #    App must resolve to a known candidate so "say hi to mom" stays dictation.
    m = re.match(
        rf"^{_LEADIN}(?:say|send|write|type|paste)\s+(?P<msg>.+?)\s+(?:to|in|into)\s+"
        rf"{app_re}[\s.!?]*$",
        t, re.I)
    if m:
        msg = _clean_body(m.group("msg") or "")
        if msg:
            return which(m), msg, "message"

    return None, text, None


def parse_trailing_app_route(text: str, app_names=(), installed=None):
    """Detect a trailing 'send it to <app>' / 'send to <app>' route.

    Returns (app_name, body, kind) with kind "message", or (None, text, None).
    A single trailing misheard token after the app name is ignored
    ("... send it to Claude Brock"). Does not press Enter by itself.
    """
    if not text or not getattr(C, "APP_ROUTING", True):
        return None, text, None
    t = " ".join(text.split())
    cands = route_candidates(app_names, installed=installed)
    if not cands:
        return None, text, None
    names = "|".join(f"(?P<a{i}>{_name_pattern(s)})" for i, (s, _) in enumerate(cands))

    def which(m):
        for i, (_, real) in enumerate(cands):
            if m.group(f"a{i}") is not None:
                return real
        return None

    m = re.match(
        rf"^(?P<body>.+?){_SEP}(?:please\s+)?"
        rf"(?:send(?:\s+it)?|send\s+this|route(?:\s+it)?)\s+to\s+"
        rf"(?:(?:the|this|my)\s+)?"
        rf"(?:(?P<wrapper_before>app|application)\s+)?"
        rf"(?P<app>{names})"
        rf"(?:\s+(?P<wrapper_after>app|application))?"
        rf"(?:\s+(?P<junk>[\w'-]+))?"
        rf"[\s.!?]*$",
        t, re.I,
    )
    if not m:
        return None, text, None
    body = _clean_body(m.group("body") or "")
    app = which(m)
    if not app or not body:
        return None, text, None
    junk = (m.group("junk") or "").strip()
    # Keep a real trailing clause; only drop a short misheard token such as "Brock".
    continuations = {
        "please", "now", "thanks", "thank", "you", "tomorrow", "today", "tonight",
        "later", "then", "after", "before", "because", "and", "or", "but", "if",
        "when", "with", "for", "from", "about", "again", "too", "also",
    }
    if junk and junk.lower() in continuations:
        return None, text, None
    if junk and len(junk) > 12:
        return None, text, None
    return app, body, "message"


def route_from_transcript(text: str, app_names=(), send_word: str | None = None, installed=None):
    """Split a trailing send command first, then look for an app route.

    Returns (app_name, message, should_send, kind). app_name is None when there is no route;
    message is then the unchanged text.
    """
    body, should_send = split_send_command(text, send_word)
    if should_send:
        # "check the logs and send it" -> drop the joining "and" before the send word.
        body = re.sub(r"(?:[\s,;:]+|\A)and[\s,]*\Z", "", body, flags=re.I).rstrip(" ,;:-–—")
    app, msg, kind = parse_app_route(body, app_names, installed=installed)
    if app is None:
        trail_src = body if should_send else text
        trail_app, trail_body, trail_kind = parse_trailing_app_route(
            trail_src, app_names, installed=installed)
        if trail_app is not None:
            return trail_app, trail_body, should_send, trail_kind
        return None, text, should_send, None
    return app, msg, should_send, kind


def running_gui_apps() -> list:
    """Non-terminated regular (Dock) GUI apps, via NSWorkspace on the main thread."""
    def _list():
        out = []
        for a in NSWorkspace.sharedWorkspace().runningApplications():
            try:
                if not a.isTerminated() and a.activationPolicy() == 0:
                    out.append(a)
            except Exception:
                pass
        return out
    return on_main(_list)


def find_running_app(app_name: str):
    """A running, non-terminated app whose localizedName() equals app_name (case-insensitive), or None."""
    if not app_name:
        return None
    want = _norm_name(app_name)
    apps = running_gui_apps()
    for a in apps:
        if a.localizedName() and _norm_name(a.localizedName()) == want:
            return a
    # Fall back to non-regular apps only if nothing regular matched (never Voicebar itself).
    def _others():
        return [a for a in NSWorkspace.sharedWorkspace().runningApplications()
                if not a.isTerminated() and a.activationPolicy() != 0]
    for a in on_main(_others):
        if a.localizedName() and _norm_name(a.localizedName()) == want and a.processIdentifier() != os.getpid():
            return a
    return None


def is_regular_gui_app(app) -> bool:
    """True when app is a live, non-Voicebar, Dock-style GUI app. Accessory apps are rejected."""
    if app is None:
        return False
    try:
        if app.isTerminated():
            return False
    except Exception:
        pass
    try:
        if app.processIdentifier() == os.getpid():
            return False
    except Exception:
        return False
    try:
        policy = app.activationPolicy()
    except Exception:
        return True
    try:
        return int(policy) == ACTIVATION_POLICY_REGULAR
    except Exception:
        return True


def launch_installed_app(app_name: str, installed=None) -> bool:
    """Launch an installed macOS app by bundle path or name. Never uses a shell. Never raises."""
    if not app_name:
        return False
    path = installed_app_path(app_name, installed=installed)
    cmd = [OPEN_BIN, path] if path else [OPEN_BIN, "-a", str(app_name)]
    dlog(f"launching app {_q(app_name)} via {cmd}")
    try:
        r = subprocess.run(cmd, check=False, timeout=15, capture_output=True)
        if r.returncode:
            err = (r.stderr or b"").decode("utf-8", "replace").strip()[:160]
            dlog(f"launch failed for {_q(app_name)}: rc={r.returncode} {err}")
            return False
        return True
    except Exception as e:
        dlog(f"launch failed for {_q(app_name)}: {e!r}")
        return False


def wait_for_running_app(app_name: str, timeout: float = LAUNCH_WAIT_S):
    """Poll until find_running_app(app_name) succeeds or timeout expires."""
    deadline = time.monotonic() + timeout
    app = find_running_app(app_name)
    while app is None and time.monotonic() < deadline:
        time.sleep(0.1)
        app = find_running_app(app_name)
    return app


class _MainRunner(NSObject):
    """Runs a Python callable on the AppKit main thread (used via performSelectorOnMainThread)."""
    def runBlock_(self, box):
        fn, result = box
        try:
            result["value"] = fn()
        except Exception as e:          # re-raised on the calling thread
            result["error"] = e


_MAIN_RUNNER = _MainRunner.alloc().init()


def on_main(fn):
    """Run fn on the main thread and return its result. Safe to call from the main thread."""
    if NSThread.isMainThread():
        return fn()
    result = {}
    _MAIN_RUNNER.performSelectorOnMainThread_withObject_waitUntilDone_("runBlock:", (fn, result), True)
    if "error" in result:
        raise result["error"]
    return result.get("value")


def frontmost_app():
    return on_main(lambda: NSWorkspace.sharedWorkspace().frontmostApplication())


def open_pane(pane: str):
    # subprocess.run waits for `open`, so no zombie child is left behind.
    def _run():
        try:
            subprocess.run(["open", f"x-apple.systempreferences:com.apple.preference.security?{pane}"],
                           check=False, timeout=15)
        except Exception:
            pass
    threading.Thread(target=_run, daemon=True).start()


def permission_note():
    """What still needs a macOS grant for Voicebar to hear and type."""
    if not AXIsProcessTrusted():
        return "Accessibility permission needed for Voicebar (System Settings → Privacy & Security → Accessibility)."
    if not Quartz.CGPreflightListenEventAccess():
        return "Input Monitoring permission needed for Voicebar (System Settings → Privacy & Security → Input Monitoring)."
    return None


def utf16_chunks(text: str, limit: int = TYPE_CHUNK):
    """Split text so each chunk is at most `limit` UTF-16 code units (emoji = 2 units)."""
    chunks, cur, units = [], [], 0
    for ch in text:
        n = 2 if ord(ch) > 0xFFFF else 1
        if cur and units + n > limit:
            chunks.append("".join(cur))
            cur, units = [], 0
        cur.append(ch)
        units += n
    if cur:
        chunks.append("".join(cur))
    return chunks


MODIFIER_MASK = (Quartz.kCGEventFlagMaskCommand | Quartz.kCGEventFlagMaskControl
                 | Quartz.kCGEventFlagMaskAlternate)
MODIFIER_WAIT_S = 0.5


def held_modifiers() -> list[str]:
    """Physical Command / Control / Option keys currently held down."""
    try:
        flags = Quartz.CGEventSourceFlagsState(Quartz.kCGEventSourceStateHIDSystemState)
    except Exception:
        return []
    names = []
    if flags & Quartz.kCGEventFlagMaskCommand:
        names.append("Command")
    if flags & Quartz.kCGEventFlagMaskControl:
        names.append("Control")
    if flags & Quartz.kCGEventFlagMaskAlternate:
        names.append("Option")
    return names


def wait_modifiers_released(timeout: float = MODIFIER_WAIT_S) -> list[str]:
    """Wait up to timeout for Command/Control/Option to be released. Returns the modifiers still held."""
    held = held_modifiers()
    if held:
        dlog(f"modifier guard: {held} held; waiting up to {timeout}s")
    deadline = time.monotonic() + timeout
    while held and time.monotonic() < deadline:
        time.sleep(0.02)
        held = held_modifiers()
    return held


TEXT_ROLES = {"AXTextField", "AXTextArea", "AXComboBox", "AXSearchField"}
TEXT_SUBROLES = {"AXSearchField", "AXSecureTextField"}
NON_TEXT_ROLES = {"AXWindow", "AXScrollArea", "AXButton", "AXLink", "AXToolbar", "AXMenuBar", "AXMenuItem",
                  "AXMenuBarItem", "AXMenu", "AXTabGroup", "AXStaticText", "AXImage", "AXCheckBox",
                  "AXRadioButton", "AXSlider", "AXPopUpButton", "AXList", "AXOutline", "AXTable", "AXRow",
                  "AXCell", "AXApplication", "AXSheet", "AXDrawer", "AXSplitGroup", "AXDisclosureTriangle"}


def _ax_attr(el, name):
    try:
        err, val = AXUIElementCopyAttributeValue(el, name, None)
        return val if err == 0 else None
    except Exception:
        return None


def focused_element_info(pid: int) -> dict:
    """Role / subrole / editable state of the focused UI element of app pid. Never raises."""
    info = {"role": None, "subrole": None, "editable": None, "value_settable": None, "error": None}
    try:
        app = AXUIElementCreateApplication(int(pid))
        try:
            AXUIElementSetMessagingTimeout(app, 1.0)
        except Exception:
            pass
        err, el = AXUIElementCopyAttributeValue(app, "AXFocusedUIElement", None)
        if err != 0 or el is None:
            info["error"] = f"AXFocusedUIElement error {err}"
            return info
        r = _ax_attr(el, "AXRole")
        sr = _ax_attr(el, "AXSubrole")
        info["role"] = str(r) if r is not None else None
        info["subrole"] = str(sr) if sr is not None else None
        ed = _ax_attr(el, "AXEditable")
        if ed is not None:
            info["editable"] = bool(ed)
        try:
            err, settable = AXUIElementIsAttributeSettable(el, "AXValue", None)
            if err == 0:
                info["value_settable"] = bool(settable)
        except Exception:
            pass
    except Exception as e:
        info["error"] = repr(e)
    return info


def focus_allows_typing(info: dict) -> bool:
    """False only when Accessibility clearly reports a non-text element. Unknown -> allow."""
    role, subrole = info.get("role"), info.get("subrole")
    if role is None:
        return True
    if info.get("editable") is True or role in TEXT_ROLES or subrole in TEXT_SUBROLES:
        return True
    if role in NON_TEXT_ROLES:
        return False
    if role in ("AXWebArea", "AXGroup"):
        # Editable web text reports AXEditable/settable AXValue; a plain page body does not.
        # If Accessibility can't tell, allow typing rather than silently dropping dictation.
        return info.get("value_settable") is not False
    return True


def type_text(text: str) -> None:
    """Type unicode text into the focused field of the frontmost app via Quartz."""
    if not text:
        return
    if not AXIsProcessTrusted():
        raise RuntimeError("Accessibility permission is off for the process running Voicebar. Enable it in System Settings → Privacy & Security → Accessibility, then restart Voicebar.")
    # Private event source + cleared flags + 1 char per keyDown only:
    # avoids Electron/Chromium multi-char CGEventKeyboardSetUnicodeString buffer corruption.
    src = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStatePrivate)
    for ch in text:
        units = 2 if ord(ch) > 0xFFFF else 1
        down = Quartz.CGEventCreateKeyboardEvent(src, 0, True)
        Quartz.CGEventSetFlags(down, 0)
        Quartz.CGEventKeyboardSetUnicodeString(down, units, ch)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, down)
        up = Quartz.CGEventCreateKeyboardEvent(src, 0, False)
        Quartz.CGEventSetFlags(up, 0)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, up)
        time.sleep(0.002)


# Spoken feedback: Hands-free must not recapture Voicebar's own `say` audio.
_SPEAKING = False
_SPEAK_LOCK = threading.Lock()


def is_speaking() -> bool:
    return bool(_SPEAKING)


def speak_feedback(text: str) -> None:
    """Speak a short status line. Blocks until `say` finishes so Hands-free cannot hear it."""
    global _SPEAKING
    if not text or not getattr(C, "SPEAK_FEEDBACK", True):
        return
    with _SPEAK_LOCK:
        _SPEAKING = True
        try:
            dlog(f"speak: {_q(text)}")
            actions.say(text)
        except Exception as e:
            dlog(f"speak failed: {e!r}")
        finally:
            _SPEAKING = False


def text_field_focused(info: dict) -> bool:
    """True when dictation should go into the focused element.

    Unknown Accessibility state prefers dictation so ordinary typing is not stolen.
    A clearly non-text role (including Music/Chrome AXGroup with no editable value)
    returns False so the smart router can escalate instead of failing silently.
    """
    if not info:
        return True
    if info.get("role") is None:
        return True
    return focus_allows_typing(info)


def resolve_known_app(spoken: str, app_names=(), installed=None) -> str | None:
    """Map a spoken app name through aliases, installed apps, and running names."""
    if not spoken:
        return None
    want = _norm_name(spoken)
    want = re.sub(r"\s+app(?:lication)?$", "", want).strip()
    for candidate, real in route_candidates(app_names, installed=installed):
        if candidate == want or candidate == "apple " + want:
            return real
    return None


def resolve_escalate_app(app_names=(), installed=None) -> str | None:
    """Pick ESCALATE_APP if installed/running, otherwise the Claude fallback."""
    primary = str(getattr(C, "ESCALATE_APP", "Grok Bot") or "Grok Bot")
    fallback = str(getattr(C, "ESCALATE_FALLBACK_APP", "Claude") or "Claude")
    names = [_norm_name(n) for n in (app_names or ()) if n]
    aliases = {_norm_name(v) for v in (getattr(C, "APP_ALIASES", {}) or {}).values()}

    def available(name: str) -> bool:
        if find_running_app(name) is not None:
            return True
        if installed_app_path(name, installed=installed):
            return True
        return _norm_name(name) in names

    for name in (primary, fallback):
        if name and available(name):
            return name
    # Discovery can be empty in tests / first launch; still try the configured aliases.
    for name in (primary, fallback):
        if name and _norm_name(name) in aliases:
            return name
    return None


def press_enter() -> None:
    """Press Return in the frontmost app via Quartz (with cleared modifier flags)."""
    if not AXIsProcessTrusted():
        raise RuntimeError("Accessibility permission is off for the process running Voicebar. Enable it in System Settings → Privacy & Security → Accessibility, then restart Voicebar.")
    src = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStatePrivate)
    for down in (True, False):
        ev = Quartz.CGEventCreateKeyboardEvent(src, 36, down)
        Quartz.CGEventSetFlags(ev, 0)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)


class VPanel(NSPanel):
    def canBecomeKeyWindow(self):
        return True

    def keyDown_(self, event):
        if event.keyCode() == 49 and ON_SPACE:          # Space
            ON_SPACE()
        else:
            objc.super(VPanel, self).keyDown_(event)


class Target(NSObject):
    def talk_(self, sender):
        if ON_SPACE:
            ON_SPACE()

    def handsFree_(self, sender):
        if ON_HANDS_FREE:
            ON_HANDS_FREE()


class Voicebar(rumps.App):
    def __init__(self):
        super().__init__("🎙", quit_button="Quit Voicebar")
        NSApplication.sharedApplication().setActivationPolicy_(NSApplicationActivationPolicyAccessory)
        self.indic_menu = rumps.MenuItem(stt_engine.menu_title(), callback=lambda _: self.toggle_indic_mode())
        self.menu = [rumps.MenuItem("Toggle Hands-free", callback=lambda _: self.toggle_hands_free()),
                     rumps.MenuItem("Open Voicebar", callback=lambda _: self.show()),
                     rumps.MenuItem("Restart Voicebar", callback=lambda _: self.restart()),
                     self.indic_menu, None,
                     rumps.MenuItem("Hold Right Option to dictate into any app", callback=None),
                     rumps.MenuItem("Open Accessibility settings", callback=lambda _: open_pane("Privacy_Accessibility")),
                     rumps.MenuItem("Open Input Monitoring settings", callback=lambda _: open_pane("Privacy_ListenEvent")),
                     rumps.MenuItem("Open Microphone settings", callback=lambda _: open_pane("Privacy_Microphone"))]
        self.frames, self.stream, self.busy = [], None, False
        self.state_lock = threading.Lock()      # guards start/stop, self.stream, self.busy
        self.frames_lock = threading.Lock()     # guards self.frames
        self.rec_started = 0.0
        self.capped = False                     # auto-stopped at MAX_RECORD_SECONDS; ignore repeats until release
        self.hands_free = False                 # continuous hands-free dictation mode
        self.clip_hands_free = False            # True if the current/last clip started in Hands-free
        self.hotkey_held = False                # True while Right Option is physically held
        self.heard_speech = False               # True once current clip has speech above SPEECH_RMS
        self.last_speech_t = 0.0
        self.cooldown_until = 0.0
        self.b_hf = None
        self.stt, self.lock = None, threading.Lock()
        self._last_whisper = None
        self.status, self.heard, self.did = "Loading speech model…", "", ""
        self.panel, self.prev_app, self.target_app = None, None, None
        self.level = 0.0
        self._speech_accum_s = 0.0               # recent audio above SPEECH_RMS (sustained-speech detector)
        self._speech_window_s = 0.0
        self._speech_recent = []                 # (frame seconds, loud?) within the last ~0.4 s
        self._stop_reason = ""
        try:
            self.mic_name = sd.query_devices(kind="input")["name"]
        except Exception:
            self.mic_name = "no input device"
        dlog(f"=== Voicebar started pid={os.getpid()} debug_log={getattr(C, 'DEBUG_LOG', False)} "
             f"speech_rms={getattr(C, 'SPEECH_RMS', None)} send_word={getattr(C, 'SEND_WORD', None)!r}")
        threading.Thread(target=self._load_stt, daemon=True).start()
        keyboard.Listener(on_press=self._key_down, on_release=self._key_up).start()
        self.ticker = rumps.Timer(self._tick, 0.15)
        self.ticker.start()

    def restart(self):
        """Quit this copy, then open a fresh one from the menu bar."""
        dlog("restart requested from menu")
        try:
            brain.shutdown_llm()
        except Exception as e:
            dlog(f"llm shutdown on restart failed: {e!r}")
        try:
            stt_engine.unload_indic()
            stt_engine.unload_whisper()
        except Exception as e:
            dlog(f"stt shutdown on restart failed: {e!r}")
        pid = os.getpid()
        # Relaunch Voicebar.app itself so macOS keeps attributing Microphone,
        # Accessibility and Input Monitoring to Voicebar (not Python.app).
        cmd = (f'while kill -0 {pid} 2>/dev/null; do sleep 0.1; done; '
               f'open "{VOICEBAR_APP}"')
        subprocess.Popen(["/bin/sh", "-c", cmd])
        rumps.quit_application()

    # ---- window ---------------------------------------------------------------
    def _build(self):
        global ON_SPACE, ON_HANDS_FREE
        p = VPanel.alloc().initWithContentRect_styleMask_backing_defer_(
            NSMakeRect(0, 0, 460, 230), NSWindowStyleMaskTitled | NSWindowStyleMaskClosable,
            NSBackingStoreBuffered, False)
        p.setTitle_("Voicebar")
        p.setLevel_(NSFloatingWindowLevel)
        p.setHidesOnDeactivate_(False)
        p.setCanHide_(False)
        p.setCollectionBehavior_(
            NSWindowCollectionBehaviorCanJoinAllSpaces
            | NSWindowCollectionBehaviorFullScreenAuxiliary
        )
        p.setReleasedWhenClosed_(False)
        v = p.contentView()

        def label(y, h, size, bold=False):
            f = NSTextField.wrappingLabelWithString_("")
            f.setFrame_(NSMakeRect(16, y, 428, h))
            f.setFont_(NSFont.boldSystemFontOfSize_(size) if bold else NSFont.systemFontOfSize_(size))
            v.addSubview_(f)
            return f

        self.l_status = label(198, 22, 13, bold=True)
        self.l_mic = label(174, 20, 11)
        self.l_heard = label(86, 84, 17)
        self.l_did = label(44, 38, 12)
        self.target = Target.alloc().init()
        b = NSButton.buttonWithTitle_target_action_("Dictate / Stop  (Space)", self.target, "talk:")
        b.setFrame_(NSMakeRect(56, 8, 170, 30))
        v.addSubview_(b)
        self.b_hf = NSButton.buttonWithTitle_target_action_("Hands-free: Off", self.target, "handsFree:")
        self.b_hf.setFrame_(NSMakeRect(236, 8, 168, 30))
        v.addSubview_(self.b_hf)
        p.center()
        self.panel = p
        ON_SPACE = self.toggle
        ON_HANDS_FREE = self.toggle_hands_free
        self.show()

    def show(self):
        if self.panel is None:
            return
        front = NSWorkspace.sharedWorkspace().frontmostApplication()
        if is_regular_gui_app(front):
            self.prev_app = front
        self.panel.makeKeyAndOrderFront_(None)
        NSApp.activateIgnoringOtherApps_(True)

    def _mic_line(self):
        if self.stream is None:
            return f"Mic: {self.mic_name} (idle)"
        if self.level < SILENCE_RMS:
            return f"Mic: {self.mic_name} — silent (check mute / input)"
        db = 20 * np.log10(max(self.level, 1e-9))
        n = int(max(0, min(8, (db + 60) / 60 * 8)))
        return f"Mic: {self.mic_name}  {'▮' * n}{'▯' * (8 - n)}"

    def _tick(self, _):
        if self.panel is None:
            self._build()
            return
        now = time.monotonic()
        if (self.stream is not None and not self.hotkey_held and self.heard_speech
                and now - self.last_speech_t >= getattr(C, "AUTO_STOP_SILENCE_S", 1.5)):
            self._stop_reason = f"auto-stop after {now - self.last_speech_t:.2f}s silence"
            self.stop()
        elif (self.stream is not None and self.hands_free and not self.heard_speech
              and now - self.rec_started > MAX_RECORD_SECONDS):
            pass                                # idle Hands-free: keep listening, the pre-roll buffer stays small
        elif self.stream is not None and now - self.rec_started > MAX_RECORD_SECONDS:
            self._stop_reason = f"{MAX_RECORD_SECONDS}s limit"
            with self.state_lock:
                # Hold-to-talk stays capped until key-up so a stuck hotkey cannot restart.
                # Hands-free must be allowed to listen again after this clip is handled.
                self.capped = not self.hands_free
            self.stop()
            if self.busy:
                self.status = f"Stopped after {MAX_RECORD_SECONDS}s limit. Transcribing…"
        if (self.hands_free and self.stream is None and not self.busy
                and not is_speaking()
                and self.speech_ready() and now >= self.cooldown_until):
            if self.capped:
                # Hands-free has no key-up to clear the 120s cap; re-arm the next utterance.
                with self.state_lock:
                    self.capped = False
                dlog("Hands-free: cleared record cap so listening can resume")
            self.start()
        if self.b_hf is not None:
            self.b_hf.setTitle_("Hands-free: On" if self.hands_free else "Hands-free: Off")
        front = NSWorkspace.sharedWorkspace().frontmostApplication()
        if is_regular_gui_app(front):
            self.prev_app = front
        note = permission_note()
        if note and self.stream is None and not self.busy:
            self.status = note
        self.l_status.setStringValue_(self.status)
        self.l_mic.setStringValue_(self._mic_line())
        self.l_heard.setStringValue_(f"“{self.heard}”" if self.heard else "")
        self.l_did.setStringValue_(self.did)
        self.title = "🔴" if self.stream is not None else ("💭" if self.busy else "🎙")

    # ---- speech ------------------------------------------------------------------
    def speech_ready(self) -> bool:
        """True when the active engine can transcribe, including Indic lazy-load."""
        if indian_mode():
            return indic_stt.model_available()
        return self.stt is not None

    def toggle_indic_mode(self):
        """Menu-bar switch between English Whisper and the configured Indian language."""
        if self.stream is not None or self.busy:
            self.status = "Stop dictation before switching speech language."
            return
        if stt_engine.current_engine() == "indic":
            stt_engine.switch_engine("whisper")
            self.status = "Loading English Whisper…"
            threading.Thread(target=self._load_stt, daemon=True).start()
        else:
            if not indic_stt.model_available():
                self.status = "Indian-language model missing. Run: bash setup.sh --indic"
                self.did = "English Whisper stays the default until IndicConformer is installed."
                return
            stt_engine.switch_engine("indic")
            self.stt = None
            self.status = (f"Indian mode: {indic_stt.language_label()}. "
                           "Hold Right Option and speak.")
        self._refresh_indic_menu()
        dlog(f"stt engine -> {stt_engine.current_engine()} lang={stt_engine.current_indic_language()}")

    def _refresh_indic_menu(self):
        item = getattr(self, "indic_menu", None)
        if item is None:
            return
        title = stt_engine.menu_title()
        try:
            item.title = title
        except Exception:
            try:
                item.setTitle_(title)
            except Exception:
                pass

    def _load_stt(self):
        try:
            if indian_mode():
                # Lazy: do not load IndicConformer until the first Indian-mode clip.
                self.stt = None
                if indic_stt.model_available():
                    self.status = (f"Indian mode: {indic_stt.language_label()}. "
                                   "Hold Right Option and speak.")
                else:
                    self.status = "Indian-language model missing. Run: bash setup.sh --indic"
                dlog("indic mode ready for lazy load; whisper not loaded")
                return
            self.stt = stt_engine.load_whisper()
            self.status = "Ready. Hold Right Option (or Space) and speak."
            dlog("speech model loaded; ready")
        except Exception as e:
            self.stt = None
            self.status = "Speech model failed to load. Restart Voicebar."
            self.did = repr(e)[:120]
            dlog("speech model failed to load: " + traceback.format_exc())

    def _transcribe_raw(self, audio):
        samples = normalize_audio(audio)
        if indian_mode():
            self._last_whisper = None
            return str(stt_engine.transcribe_indic(samples) or "").strip()
        result = stt_engine.transcribe_whisper(samples, stt_decode_options())
        self._last_whisper = result if isinstance(result, dict) else {"text": str(result)}
        if self.stt is None:
            self.stt = stt_engine._whisper
        return str(self._last_whisper.get("text") or "").strip()

    def _transcribe(self, audio):
        with self.lock:
            return self._transcribe_raw(audio)

    def _audio(self):
        with self.frames_lock:
            frames = list(self.frames)
        return np.concatenate(frames).flatten() if frames else np.zeros(0, np.float32)

    def _on_audio(self, data, *_):
        chunk = data.copy()
        try:
            self.level = float(np.sqrt(np.mean(np.square(data))))
        except Exception:
            self.level = 0.0
        dur = data.shape[0] / RATE
        now = time.monotonic()
        thr = getattr(C, "SPEECH_RMS", 0.015)
        # Sustained-speech detection: a single loud frame (click, knock) must not count as speech.
        if not self.heard_speech:
            # Sliding window: seconds of loud audio among the last ~0.4 s of frames.
            self._speech_recent.append((dur, self.level >= thr))
            self._speech_window_s += dur
            while self._speech_recent and self._speech_window_s - self._speech_recent[0][0] >= 0.4:
                d, loud = self._speech_recent.pop(0)
                self._speech_window_s -= d
            self._speech_accum_s = sum(d for d, loud in self._speech_recent if loud)
            if self._speech_accum_s >= getattr(C, "SPEECH_START_S", 0.25):
                self.heard_speech = True
                self.last_speech_t = now
                if self.hands_free:
                    # Don't count the idle wait towards MAX_RECORD_SECONDS.
                    self.rec_started = now - self._speech_accum_s
                dlog(f"speech started (level={self.level:.4f}, hands_free={self.hands_free})")
        elif self.level >= thr:
            self.last_speech_t = now
        with self.frames_lock:
            self.frames.append(chunk)
            if self.hands_free and not self.heard_speech:
                # Idle pre-roll ring buffer: keep only the last PREROLL_S seconds.
                keep = int(RATE * getattr(C, "PREROLL_S", 0.5))
                total = sum(f.shape[0] for f in self.frames)
                while len(self.frames) > 1 and total - self.frames[0].shape[0] >= keep:
                    total -= self.frames.pop(0).shape[0]

    def toggle(self):
        if self.hands_free:
            self.toggle_hands_free()
            return
        if self.stream is None:
            with self.state_lock:
                self.capped = False
            self.start()
        else:
            self.stop()

    def stop_quiet(self):
        """Stop recording without transcribing (used when turning off idle Hands-free)."""
        dlog("stop_quiet(): discarding idle Hands-free clip (no speech)")
        with self.state_lock:
            if self.stream is None:
                return
            stream = self.stream
            self.stream = None
        try:
            stream.stop(); stream.close()
        except Exception:
            pass

    def toggle_hands_free(self):
        self.hands_free = not self.hands_free
        dlog(f"Hands-free {'on' if self.hands_free else 'off'}")
        if self.hands_free:
            with self.state_lock:
                self.capped = False
            self.cooldown_until = 0.0
            self.start()
            if self.stream is None:
                dlog("Hands-free on but recording did not start; _tick will retry when idle")
        else:
            if self.stream is not None and not self.heard_speech:
                self.stop_quiet()
                self.status = "Hands-free off. Hold Right Option (or Space) to dictate."
            elif self.stream is not None:
                self.stop()
            else:
                self.status = "Hands-free off. Hold Right Option (or Space) to dictate."

    def start(self):
        # Ask AppKit before taking state_lock: _tick (main thread) takes state_lock,
        # so waiting for the main thread while holding it could deadlock.
        front = frontmost_app()
        with self.state_lock:
            if is_speaking():
                dlog("start() skipped: spoken feedback still playing")
                return
            if self.stream is not None:
                dlog("start() skipped: already recording")
                return
            if self.busy:
                dlog("start() skipped: still handling the previous clip")
                return
            if self.capped and not self.hands_free:
                dlog("start() skipped: record cap until hotkey release")
                return
            if self.capped and self.hands_free:
                self.capped = False
            if not self.speech_ready():
                self.status = "Still loading the speech model…"
                dlog("start() skipped: speech model still loading")
                return
            if is_regular_gui_app(front):
                self.target_app = front
            elif is_regular_gui_app(self.prev_app):
                self.target_app = self.prev_app
            else:
                self.target_app = None
            self.clip_hands_free = bool(self.hands_free)
            try:
                with self.frames_lock:
                    self.frames = []
                self.level = 0.0
                self.heard_speech = False
                self.last_speech_t = 0.0
                self._speech_accum_s = 0.0
                self._speech_window_s = 0.0
                self._speech_recent = []
                self._stop_reason = ""
                stream = sd.InputStream(samplerate=RATE, channels=1, dtype="float32",
                                        callback=self._on_audio)
                stream.start()
                self.stream = stream
                self.rec_started = time.monotonic()
            except Exception as e:
                self.stream = None
                self.status = "No microphone. Pick one in System Settings → Sound → Input."
                dlog(f"start() failed: microphone error {e!r}")
                return
            msg = ("Hands-free: speak anytime…" if self.hands_free
                   else ("Listening… release to type" if self.hotkey_held
                         else "Listening… pause to auto-stop"))
            self.status, self.heard, self.did = msg, "", ""
            t = self.target_app
            dlog(f"start(): recording (hands_free={self.hands_free}, hotkey_held={self.hotkey_held}) "
                 f"target_app={t.localizedName() if t else None} pid={t.processIdentifier() if t else None}")
            threading.Thread(target=self._live, daemon=True).start()

    def _live(self):
        done = 0
        while self.stream is not None:
            time.sleep(0.8)
            if self.stream is None:
                break
            if self.hands_free and not self.heard_speech:
                continue                        # idle Hands-free: don't run Whisper on room noise
            a = self._audio()
            if len(a) - done >= RATE * 0.5 and self.level >= SILENCE_RMS:
                # Never queue behind (or hold up) the final transcription in _handle.
                if not self.lock.acquire(blocking=False):
                    continue
                try:
                    if self.stream is None:
                        break
                    done = len(a)
                    t = clean_transcript(self._transcribe_raw(a))
                    duration_s = len(a) / RATE
                    reason = hallucination_reason(t, duration_s)
                    if reason:
                        dlog(f"live preview skipped: hallucination {reason} text={_q(t)}")
                        t = ""
                    if self.stream is not None:
                        self.heard = t
                except Exception:
                    pass
                finally:
                    self.lock.release()

    def stop(self):
        with self.state_lock:
            if self.stream is None:
                return
            stream = self.stream
            self.busy = True            # closed before self.stream = None: no overlapping start
            self.stream = None
        a = self._audio()
        peak = float(np.max(np.abs(a))) if len(a) else 0.0
        dlog(f"stop(): {self._stop_reason or 'stop requested'}; clip={len(a) / RATE:.2f}s peak={peak:.4f} "
             f"heard_speech={self.heard_speech} hands_free={self.hands_free} "
             f"clip_hands_free={self.clip_hands_free}")
        threading.Thread(target=self._finish_and_handle, args=(stream,), daemon=True).start()

    def _finish_and_handle(self, stream):
        try:
            try:
                time.sleep(TAIL_GRACE_S)
            finally:
                try:
                    stream.stop(); stream.close()
                except Exception:
                    pass
            self._handle(self._audio())
        except Exception:
            dlog("exception in _finish_and_handle: " + traceback.format_exc())
            self.status = "Something went wrong."
            with self.state_lock:
                self.busy = False

    def _key_down(self, key):
        if key == C.HOTKEY:
            self.hotkey_held = True
            self.start()

    def _key_up(self, key):
        if key == C.HOTKEY:
            self.hotkey_held = False
            with self.state_lock:
                self.capped = False
            self._stop_reason = "Right Option released"
            self.stop()

    # ---- dictate into the focused field -----------------------------------------
    @staticmethod
    def _is_front(target) -> bool:
        front = frontmost_app()
        return front is not None and front.processIdentifier() == target.processIdentifier()

    def _handle(self, audio):
        try:
            self._handle_inner(audio)
        except Exception as e:
            self.status = "Something went wrong."
            self.did = repr(e)[:120]
            dlog("exception in _handle: " + traceback.format_exc())
            speak_feedback("Something went wrong.")
        finally:
            dlog(f"result: status={_q(self.status)} did={_q(self.did)}")
            self.cooldown_until = time.monotonic() + 0.4
            with self.state_lock:
                self.busy = False

    def _handle_inner(self, audio):
        rms = float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0
        peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
        dlog(f"handle: audio={len(audio) / RATE:.2f}s rms={rms:.4f} peak={peak:.4f} "
             f"hands_free={self.hands_free} clip_hands_free={self.clip_hands_free}")
        if len(audio) < RATE * 0.25:
            self.status = "Didn't catch anything. Hold Right Option and speak."
            dlog("skipped: clip shorter than 0.25s")
            return
        if rms < SILENCE_RMS:
            self.status = "No microphone audio — check input device/mute."
            self.did = f"Mic: {self.mic_name} is delivering silence."
            dlog("skipped: microphone delivering silence")
            return
        self.status = "Transcribing…"
        self._last_whisper = None
        raw = self._transcribe(audio)
        text = clean_transcript(raw)
        dlog(f"whisper raw={_q(raw)} cleaned={_q(text)}")
        self.heard = text
        if not text:
            self.status = "Didn't catch anything. Hold Right Option and speak."
            dlog("skipped: empty transcript")
            return
        duration_s = len(audio) / RATE
        hands_free_clip = bool(self.clip_hands_free or self.hands_free)
        whisper_reason = None if indian_mode() else whisper_segment_reject_reason(
            getattr(self, "_last_whisper", None),
            rms=rms, duration_s=duration_s, hands_free_clip=hands_free_clip,
        )
        if whisper_reason:
            self.status = "Didn't catch anything. Hold Right Option and speak."
            self.did = "Skipped a low-confidence or no-speech transcript. Nothing was typed."
            dlog(f"skipped: whisper {whisper_reason} duration={duration_s:.2f}s text={_q(text)}")
            return
        reason = hallucination_reason(text, duration_s)
        if reason:
            self.status = "Didn't catch anything. Hold Right Option and speak."
            self.did = "Skipped a repeated or hallucinated transcript. Nothing was typed."
            dlog(f"skipped: hallucination {reason} duration={duration_s:.2f}s text={_q(text)}")
            return
        # Spoken app routing: "tell Claude ...", "send a message to Grok Bot ... and send it", "switch to Claude".
        # Hands-free clip flag is captured at start(): turning Hands-free off before _handle()
        # must not drop the Hands-free target / AX guards.
        hands_free_clip = bool(self.clip_hands_free or self.hands_free)
        bare_send = is_bare_send_word(text, getattr(C, "SEND_WORD", None))
        if bare_send:
            dlog(f"brain decision: bare send word {_q(text)}; skipping app route and local LLM")
        route_app, route_body, route_send, route_kind = None, "", False, None
        try:
            names = [str(a.localizedName()) for a in running_gui_apps() if a.localizedName()]
        except Exception:
            names = []
        try:
            installed = discover_installed_apps()
        except Exception:
            installed = []
        indic_clip = indian_mode() or has_indic_script(text)
        if getattr(C, "APP_ROUTING", True) and not bare_send and not indic_clip:
            route_app, route_body, route_send, route_kind = route_from_transcript(
                text, names, getattr(C, "SEND_WORD", None), installed=installed)
        routed = route_app is not None
        launched = False
        llm_dictate = False
        if routed:
            dlog(f"brain decision: app route app={route_app} kind={route_kind} body={_q(route_body)}")
        elif getattr(C, "SMART_ROUTER", True) and not bare_send:
            local = None if indic_clip else brain.rules(text)
            if local and local.get("action") == "quit_app":
                resolved = resolve_known_app(local.get("app", ""), names, installed=installed)
                if resolved:
                    local = dict(local, app=resolved)
                else:
                    dlog(f"local quit ignored: {_q(local.get('app'))} is not a known app")
                    local = None
            if local:
                self._run_local_action(local, text)
                return
            if indic_clip:
                # Qwen is an English intent router. Native-script dictation stays dictation.
                dlog("indic transcript: skipping English router; defaulting to dictate")
                llm_dictate = True
            else:
                llm_result = self._classify_with_local_llm(text, names, installed)
                if llm_result == "handled":
                    return
                if isinstance(llm_result, tuple):
                    route_app, route_body, route_send, route_kind = llm_result
                    routed = route_app is not None
                    dlog(f"brain decision: llm route app={route_app} kind={route_kind} body={_q(route_body)}")
                elif llm_result == "dictate":
                    llm_dictate = True
        if routed:
            target = find_running_app(route_app)
            dlog(f"routed: app={route_app} pid={target.processIdentifier() if target is not None else None} "
                 f"body={_q(route_body)} should_send={route_send} kind={route_kind}")
            if target is None or target.processIdentifier() == os.getpid():
                path = installed_app_path(route_app, installed=installed)
                alias_known = _norm_name(route_app) in {
                    _norm_name(v) for v in (getattr(C, "APP_ALIASES", {}) or {}).values()
                }
                if path or alias_known:
                    dlog(f"routed app {route_app} is not running; launching"
                         + (f" from {path}" if path else " by name"))
                    if launch_installed_app(route_app, installed=installed):
                        launched = True
                        target = wait_for_running_app(route_app)
                if target is None or target.processIdentifier() == os.getpid():
                    # Never fall back to typing into whatever is in front.
                    if path or alias_known:
                        self.status = f"Couldn't open {route_app}."
                        self.did = f"Didn't route to {route_app}: launch failed. Nothing was typed."
                        dlog(f"skipped: routed app {route_app} failed to launch; nothing typed")
                        speak_feedback(f"I couldn't open {route_app}.")
                    else:
                        self.status = f"Couldn't find {route_app}."
                        self.did = f"Didn't route to {route_app}: it is not installed. Nothing was typed."
                        dlog(f"skipped: routed app {route_app} is not installed; nothing typed")
                        speak_feedback(f"I couldn't find {route_app}.")
                    return
        else:
            target = self.target_app
        if hands_free_clip and not routed:
            # In Hands-free, start() runs when the mode is switched on (often while
            # Voicebar itself is in front) or right after the previous utterance, so
            # target_app can be stale by the time the user clicks into the app they
            # want. Type into whichever regular non-Voicebar app is frontmost now.
            # clip_hands_free stays true even if the UI already set hands_free=False.
            front = frontmost_app()
            if is_regular_gui_app(front):
                target = front
            else:
                # Voicebar itself (or an accessory app) is in front: use the last regular app.
                for cand in (self.prev_app, self.target_app):
                    if is_regular_gui_app(cand):
                        target = cand
                        break
        if not routed and (target is None or target.isTerminated()):
            front = frontmost_app()
            if is_regular_gui_app(front):
                target = front
        if target is None or target.processIdentifier() == os.getpid():
            if getattr(C, "SMART_ROUTER", True) and not routed and not indic_clip:
                dlog("brain decision: no dictation target; escalating")
                self._escalate_request(text, names, installed)
                return
            self.status = "Click a text field in another app first."
            dlog("skipped: no target app other than Voicebar")
            speak_feedback("Click a text field first.")
            return
        if not is_regular_gui_app(target):
            name = target.localizedName() or "the target app"
            try:
                policy = target.activationPolicy()
            except Exception:
                policy = None
            dlog(f"skipped: target {name} pid={target.processIdentifier()} "
                 f"activationPolicy={policy} is not a regular GUI app; nothing typed")
            if getattr(C, "SMART_ROUTER", True) and not routed and not indic_clip:
                dlog("brain decision: accessory target; escalating instead of typing")
                self._escalate_request(text, names, installed)
                return
            self.status = f"Didn't type: {name} isn't a regular app with a text field."
            self.did = f"Skipped typing into {name}: accessory or non-editor app."
            speak_feedback("I didn't type that.")
            return
        if not self._is_front(target):
            dlog(f"activating target {target.localizedName()}")
            on_main(lambda: target.activateWithOptions_(NSApplicationActivateIgnoringOtherApps))
            deadline = time.monotonic() + (LAUNCH_WAIT_S if launched else (SWITCH_WAIT_S if routed else FOCUS_WAIT_S))
            while not self._is_front(target) and time.monotonic() < deadline:
                time.sleep(0.05)
        if routed and self._is_front(target):
            time.sleep(SWITCH_SETTLE_S)         # let the newly frontmost app's text field get ready
        name = target.localizedName() or "the target app"
        pid = target.processIdentifier()
        dlog(f"target app={_q(name)} pid={pid} front={self._is_front(target)} "
             f"hands_free_clip={hands_free_clip} routed={routed} launched={launched}")
        if not self._is_front(target):
            # Don't type blindly: the text could land in a terminal, password field, etc.
            self.status = f"Didn't type: {name} didn't come to the front. Click its text field and dictate again."
            self.did = "Focus check failed, so nothing was typed."
            dlog("skipped: focus check failed")
            speak_feedback(f"{name} didn't come to the front.")
            return
        if routed and not route_body:
            # "switch to Claude" / "open Clock": bring the app forward; never press Enter
            # on an empty routed message.
            verb = "Opened" if launched else "Switched to"
            self.status = f"{verb} {name}."
            self.did = f"{verb} {name}"
            self.heard = ""
            dlog(f"action: {verb.lower()} {name} (pid={pid}); no message body, nothing typed"
                 + (" (send command ignored)" if route_send else "")
                 + (" (launched)" if launched else ""))
            speak_feedback(f"{verb} {name}.")
            return
        info = focused_element_info(pid)
        dlog(f"focused element: role={info['role']} subrole={info['subrole']} editable={info['editable']} "
             f"value_settable={info['value_settable']} error={info['error']}")
        focused_text = text_field_focused(info)
        if llm_dictate and not focused_text:
            if indic_clip:
                dlog("indic transcript: dictate with no text field; not escalating")
                self.status = "Click a text field first."
                self.did = "Didn't type the Indian-language transcript: no text field is focused."
                speak_feedback("Click a text field first.")
                return
            dlog("brain decision: llm chose dictate but no text field is focused; escalating")
            self._escalate_request(text, names, installed)
            return
        if (getattr(C, "SMART_ROUTER", True) and not routed and not llm_dictate
                and not indic_clip
                and (brain.looks_like_assistant_request(text) or not focused_text)):
            reason = ("assistant request" if brain.looks_like_assistant_request(text)
                      else f"no text field ({info.get('role')})")
            dlog(f"brain decision: escalate ({reason})")
            self._escalate_request(text, names, installed)
            return
        if hands_free_clip or routed:
            if not focus_allows_typing(info):
                role = info["role"]
                self.status = f"Click a text field first (focused: {role})"
                self.did = f"Didn't type into {name}: focused element {role} is not a text field."
                dlog(f"skipped: focused element {role} is not a text field; transcript kept in Voicebar window")
                speak_feedback("Click a text field first.")
                return
        elif not hands_free_clip and not routed:
            dlog("AX text-field guard not applied (hold-to-talk clip)")
        dlog("brain decision: dictation")
        if routed:
            body, should_send = route_body, route_send
        else:
            body, should_send = split_send_command(text, getattr(C, "SEND_WORD", None))
        dlog(f"send command detected={should_send} body={_q(body)}")
        held = wait_modifiers_released()
        if held:
            self.status = f"Didn't type: {'/'.join(held)} was held down. Release it and dictate again."
            self.did = "Modifier key held, so nothing was typed (avoids accidental shortcuts)."
            dlog(f"skipped: modifier guard, {held} still held after {MODIFIER_WAIT_S}s")
            speak_feedback("A modifier key was held, so I didn't type.")
            return
        self.status = "Typing…"
        if body:
            type_text(body)
            dlog(f"action: typed {len(body)} chars into {name} (pid={pid}) "
                 f"hands_free_clip={hands_free_clip} routed={routed}")
        if should_send:
            if body:
                time.sleep(0.03)
            held = wait_modifiers_released()
            if held:
                self.did = f"Typed into {name}; didn't press Enter because {'/'.join(held)} was held down"
                self.status = "Typed, but not sent."
                dlog(f"skipped Enter: modifier guard, {held} still held")
                self.heard = ""
                return
            press_enter()
            dlog(f"action: pressed Enter in {name} (pid={pid})")
        self.heard = ""
        if routed:
            self.did = f"Routed & sent to {name}" if should_send else f"Routed to {name}"
        elif should_send:
            self.did = f"Typed and sent into {name}" if body else f"Pressed Enter in {name}"
        else:
            self.did = f"Typed into {name}"
        self.status = "Done. Hold Right Option to dictate again."
        if routed:
            speak_feedback(f"Sent to {name}." if should_send else f"Typed into {name}.")

    def _run_local_action(self, plan: dict, heard: str) -> None:
        dlog(f"brain decision: local rule action={plan.get('action')} plan={plan!r}")
        try:
            result = actions.run(plan, heard)
        except Exception as e:
            self.status = "That command failed."
            self.did = repr(e)[:120]
            dlog("local action failed: " + traceback.format_exc())
            speak_feedback("That command failed.")
            return
        self.status = result or "Done."
        self.did = result or ""
        self.heard = heard
        dlog(f"local action result: {_q(result)}")
        if result == "Cancelled":
            speak_feedback("Okay, I won't.")
        elif result and (result.startswith("Blocked") or "failed" in result.lower()
                         or result.startswith("Unknown") or result.startswith("Unhandled")
                         or result.startswith("Refusing")):
            speak_feedback("I couldn't do that.")
        else:
            speak_feedback(self._spoken_for_action(plan, result))

    @staticmethod
    def _spoken_for_action(plan: dict, result: str) -> str:
        a = plan.get("action")
        if a == "quit_app":
            return f"Closed {plan.get('app')}."
        if a == "open_url":
            return "Opening that page."
        if a == "search":
            return f"Searching {plan.get('site', 'google')}."
        if a == "volume":
            return result + "."
        if a == "scroll":
            return f"Scrolled {plan.get('dir')}."
        if a == "key":
            return f"Pressed {plan.get('key')}."
        return (result or "Done.")[:80]

    def _escalate_request(self, text: str, names, installed) -> None:
        """Type an unmatched request into Grok Bot or Claude. Enter only on 'send it' / AUTO_SEND."""
        body, should_send = split_send_command(text, getattr(C, "SEND_WORD", None))
        if should_send:
            body = re.sub(r"(?:[\s,;:]+|\A)and[\s,]*\Z", "", body, flags=re.I).rstrip(" ,;:-–—")
        if getattr(C, "ESCALATE_AUTO_SEND", False):
            should_send = True
        app_name = resolve_escalate_app(names, installed=installed)
        dlog(f"brain decision: escalation app={app_name} send={should_send} body={_q(body)}")
        if not app_name:
            self.status = "Couldn't find Grok Bot or Claude."
            self.did = "Escalation failed: neither Grok Bot nor Claude is installed."
            dlog("skipped: escalation target missing")
            speak_feedback("I couldn't find Grok Bot or Claude.")
            return
        target = find_running_app(app_name)
        launched = False
        if target is None or target.processIdentifier() == os.getpid():
            path = installed_app_path(app_name, installed=installed)
            alias_known = _norm_name(app_name) in {
                _norm_name(v) for v in (getattr(C, "APP_ALIASES", {}) or {}).values()
            }
            if path or alias_known:
                dlog(f"escalation app {app_name} is not running; launching")
                if launch_installed_app(app_name, installed=installed):
                    launched = True
                    target = wait_for_running_app(app_name)
            if target is None or target.processIdentifier() == os.getpid():
                self.status = f"Couldn't open {app_name}."
                self.did = f"Escalation failed: {app_name} did not launch. Nothing was typed."
                dlog(f"skipped: escalation app {app_name} failed to launch")
                speak_feedback(f"I couldn't open {app_name}.")
                return
        if not is_regular_gui_app(target):
            self.status = f"Didn't escalate: {app_name} isn't a regular app."
            self.did = "Escalation skipped: target is not a regular GUI app."
            speak_feedback("I couldn't reach the assistant app.")
            return
        if not self._is_front(target):
            dlog(f"activating escalation target {target.localizedName()}")
            on_main(lambda: target.activateWithOptions_(NSApplicationActivateIgnoringOtherApps))
            deadline = time.monotonic() + (LAUNCH_WAIT_S if launched else SWITCH_WAIT_S)
            while not self._is_front(target) and time.monotonic() < deadline:
                time.sleep(0.05)
        if self._is_front(target):
            time.sleep(SWITCH_SETTLE_S)
        name = target.localizedName() or app_name
        pid = target.processIdentifier()
        if not self._is_front(target):
            self.status = f"Didn't type: {name} didn't come to the front."
            self.did = "Escalation focus check failed, so nothing was typed."
            dlog("skipped: escalation focus check failed")
            speak_feedback(f"{name} didn't come to the front.")
            return
        info = focused_element_info(pid)
        dlog(f"escalation focused element: role={info['role']} subrole={info['subrole']} "
             f"editable={info['editable']} value_settable={info['value_settable']} error={info['error']}")
        if not focus_allows_typing(info):
            self.status = f"Click a text field in {name} first (focused: {info['role']})"
            self.did = f"Didn't escalate into {name}: focused element {info['role']} is not a text field."
            dlog("skipped: escalation target has no text field")
            speak_feedback(f"Click the text field in {name}.")
            return
        held = wait_modifiers_released()
        if held:
            self.status = f"Didn't type: {'/'.join(held)} was held down."
            self.did = "Modifier key held, so the request was not typed."
            dlog(f"skipped escalation: modifier guard, {held} still held")
            speak_feedback("A modifier key was held, so I didn't type.")
            return
        self.status = f"Asking {name}…"
        if body:
            type_text(body)
            dlog(f"action: escalated {len(body)} chars into {name} (pid={pid}); auto_enter={should_send}")
        if should_send:
            if body:
                time.sleep(0.03)
            held = wait_modifiers_released()
            if held:
                self.did = f"Typed into {name}; didn't press Enter because {'/'.join(held)} was held down"
                self.status = "Typed, but not sent."
                dlog("skipped escalation Enter: modifier guard")
                speak_feedback(f"Typed into {name}, but not sent.")
                return
            press_enter()
            dlog(f"action: pressed Enter in {name} after escalation")
            self.did = f"Escalated and sent to {name}"
            self.status = f"Sent to {name}."
            speak_feedback(f"Sent to {name}.")
        else:
            self.did = f"Escalated to {name}. Say send it to send."
            self.status = f"Asked {name}. Say “send it” to send."
            speak_feedback(f"Asking {name}.")
        self.heard = body or text

    def _llm_context(self):
        """Frontmost app name and whether a text field is focused, for the 0.8B router."""
        front = frontmost_app()
        app = front if is_regular_gui_app(front) else None
        if app is None:
            for cand in (self.prev_app, self.target_app):
                if is_regular_gui_app(cand):
                    app = cand
                    break
        name = ""
        focused = False
        if app is not None:
            try:
                name = str(app.localizedName() or "")
            except Exception:
                name = ""
            try:
                info = focused_element_info(app.processIdentifier())
                focused = text_field_focused(info)
            except Exception:
                focused = False
        return name, focused

    def _classify_with_local_llm(self, text: str, names, installed):
        """Run the local Qwen router after deterministic rules miss.

        Returns "handled" if the utterance was fully executed, "dictate" to type
        into the focused field, a route tuple, or None to keep the previous path.
        """
        if not getattr(C, "LOCAL_LLM_ENABLED", False) or brain.llm_disabled():
            dlog("llm fallback: LOCAL_LLM_ENABLED=False")
            return None
        body, send_from_speech = split_send_command(text, getattr(C, "SEND_WORD", None))
        if send_from_speech:
            body = re.sub(r"(?:[\s,;:]+|\A)and[\s,]*\Z", "", body, flags=re.I).rstrip(" ,;:-–—")
        classify_text = body if send_from_speech and body else text
        app_name, focused = self._llm_context()
        dlog(f"llm context: focused={focused} frontmost={_q(app_name)} text={_q(classify_text)}")
        plan = brain.classify(
            classify_text, text_field_focused=focused, frontmost_app=app_name
        )
        call = brain.last_llm_call()
        dlog(
            f"llm call: action={call.get('action')} latency_ms={call.get('latency_ms')} "
            f"fallback={call.get('fallback')!r}"
        )
        if not plan:
            dlog(f"llm fallback: {call.get('fallback') or 'no plan'}; using rule/escalation path")
            return None
        grounded = brain.ground_llm_plan(
            plan, text, text_field_focused=focused, frontmost_app=app_name
        )
        if grounded is None:
            dlog(f"llm grounding rejected plan={plan!r}; using rule/escalation path")
            return None
        if grounded != plan:
            dlog(f"llm grounding: raw={plan!r} grounded={grounded!r}")
        plan = grounded
        action = plan.get("action")
        dlog(f"brain decision: llm action={action} plan={plan!r}")
        if action == "open_app":
            resolved = resolve_known_app(plan.get("app", ""), names, installed=installed)
            if not resolved:
                spoken = plan.get("app") or "that app"
                self.status = f"Couldn't find {spoken}."
                self.did = f"Didn't open {spoken}: it is not a known app. Nothing was typed."
                speak_feedback(f"I couldn't find {spoken}.")
                return "handled"
            return (resolved, "", False, "switch")
        if action == "route_app":
            resolved = resolve_known_app(plan.get("app", ""), names, installed=installed)
            if not resolved:
                spoken = plan.get("app") or "that app"
                self.status = f"Couldn't find {spoken}."
                self.did = f"Didn't route to {spoken}: it is not a known app. Nothing was typed."
                speak_feedback(f"I couldn't find {spoken}.")
                return "handled"
            msg = plan.get("text") or ""
            if msg and not brain.text_grounded_in_transcript(msg, text):
                dlog(f"llm route text rejected as ungrounded: {_q(msg)}")
                msg = brain.strip_route_affixes(text, resolved)
            send = bool(plan.get("send")) or send_from_speech
            return (resolved, msg, send, "message" if msg else "switch")
        if action in ("quit_app", "open_url", "search", "key", "scroll", "volume"):
            local = dict(plan)
            if action == "quit_app":
                resolved = resolve_known_app(local.get("app", ""), names, installed=installed)
                if resolved:
                    local["app"] = resolved
                else:
                    dlog(f"llm quit ignored: {_q(local.get('app'))} is not a known app")
                    return None
            self._run_local_action(local, text)
            return "handled"
        if action == "escalate":
            self._escalate_request(text, names, installed)
            return "handled"
        if action == "answer":
            reply = (plan.get("text") or "").strip() or "Okay."
            self.status = reply
            self.did = reply
            speak_feedback(reply)
            return "handled"
        if action == "ignore":
            reason = plan.get("reason") or "ignored"
            self.status = "Ignored."
            self.did = f"Ignored: {reason}"
            dlog(f"llm ignore: {reason}")
            return "handled"
        if action == "dictate":
            if not focused:
                dlog("llm chose dictate with no text field focused")
                self._escalate_request(text, names, installed)
                return "handled"
            return "dictate"
        dlog(f"llm fallback: unhandled action {action!r}")
        return None


def shutdown_local_llm() -> None:
    try:
        brain.shutdown_llm()
    except Exception:
        pass
    try:
        stt_engine.unload_indic()
        stt_engine.unload_whisper()
    except Exception:
        pass


def single_instance():
    """One Voicebar only: a second launch exits instead of spawning another copy."""
    fd = os.open(str(C.HOME / "voicebar.lock"), os.O_CREAT | os.O_RDWR, 0o600)
    lock = os.fdopen(fd, "r+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()                    # leave the running instance's PID untouched
        return None
    lock.seek(0)
    lock.truncate()
    lock.write(str(os.getpid()))
    lock.flush()
    return lock


if __name__ == "__main__":
    _lock = single_instance()
    if _lock is None:
        raise SystemExit(0)
    atexit.register(shutdown_local_llm)
    Voicebar().run()
    shutdown_local_llm()
