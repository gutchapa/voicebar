import os
from pathlib import Path

# Keep huggingface_hub from contacting huggingface.co (metadata checks, telemetry).
# Must be set before mlx_whisper / huggingface_hub are imported.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from pynput import keyboard

HOME = Path(__file__).resolve().parent            # repo / checkout directory
HOTKEY = keyboard.Key.alt_r                       # hold Right Option to talk
LANGUAGE = "en"                                   # set None to auto-detect
STT_ENGINE = "whisper"                            # 'whisper' (default English) or 'indic' (opt-in)
INDIC_LANGUAGE = "ta"                             # ta, te, hi, kn, ml, bn, mr, gu, and the other IN-22 codes
INDIC_MODEL = HOME / "models" / "indic-conformer-600m-multilingual"
INDIC_IDLE_UNLOAD_S = 300                         # unload IndicConformer after idle; Whisper stays the default
SETTINGS_PATH = HOME / "voicebar_settings.json"   # menu-bar engine toggle
# Whisper spelling hints. Add your own names and terms after these defaults.
INITIAL_PROMPT = "Grok, Grok Bot, Claude, Voicebar, MLX, Whisper, Cursor"
SEND_WORD = "send it"                                # say at end to press Enter; set None to disable
AUTO_STOP_SILENCE_S = 1.5                         # seconds of silence after speech before auto-stopping
SPEECH_RMS = 0.015                                # mic RMS level treated as active speech (lower = more sensitive)
SPEECH_START_S = 0.25                             # audio above SPEECH_RMS needed (within ~0.4 s) before speech counts as started
PREROLL_S = 0.5                                   # Hands-free idle: keep only this much recent audio before speech starts
NOISE_FLOOR_RMS = 0.003                           # clips quieter than this (RMS) are not boosted before Whisper
DEBUG_LOG = False                                 # True writes a local owner-only voicebar.log for debugging

# Spoken app routing: say e.g. "tell Claude ...", "send a message to Grok Bot ...", "switch to Claude".
# Maps spoken names (lowercase) to macOS app names (localizedName). Installed apps discovered on
# disk and any running regular GUI app can also be addressed by their own names, so this list
# only needs aliases, nicknames, and common Whisper mishearings.
APP_ROUTING = True
APP_ALIASES = {
    "claude": "Claude",
    "claude desktop": "Claude",
    "grok bot": "Grok Bot",
    "grokbot": "Grok Bot",
    "grok": "Grok Bot",
    "croc bot": "Grok Bot",       # common Whisper mishearing of "Grok Bot"
    "cursor": "Cursor",
    "notes": "Notes",
    "slack": "Slack",
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "safari": "Safari",
    "terminal": "Terminal",
    "messages": "Messages",
    "imessage": "Messages",
    "whatsapp": "WhatsApp",
    "whats app": "WhatsApp",
    "mail": "Mail",
    "finder": "Finder",
    "textedit": "TextEdit",
    "text edit": "TextEdit",
    "gemini": "Gemini",
    "word": "Microsoft Word",
    "microsoft word": "Microsoft Word",
    "excel": "Microsoft Excel",
    "microsoft excel": "Microsoft Excel",
    "vs code": "Code",
    "vscode": "Code",
    "visual studio code": "Code",
    "clock": "Clock",
    "calculator": "Calculator",
    "calendar": "Calendar",
    "system settings": "System Settings",
    "system preferences": "System Settings",
    "settings": "System Settings",
    "music": "Music",
    "apple music": "Music",
    "apple notes": "Notes",
    "apple mail": "Mail",
    "maps": "Maps",
    "apple maps": "Maps",
    "tv": "TV",
    "apple tv": "TV",
    "books": "Books",
    "apple books": "Books",
    "podcasts": "Podcasts",
    "apple podcasts": "Podcasts",
    "powerpoint": "Microsoft PowerPoint",
    "microsoft powerpoint": "Microsoft PowerPoint",
}

STT_REPO = "mlx-community/whisper-large-v3-turbo"


def _resolve_stt_model(repo: str = STT_REPO) -> str:
    """Prefer the locally cached snapshot directory so nothing touches the network."""
    local = HOME / "models" / repo.split("/")[-1]
    if (local / "config.json").is_file():
        return str(local)
    hub = Path(os.environ.get("HF_HUB_CACHE")
               or Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub")
    repo_dir = hub / ("models--" + repo.replace("/", "--"))
    snaps = repo_dir / "snapshots"
    candidates = []
    ref = repo_dir / "refs" / "main"
    try:
        if ref.is_file():
            candidates.append(snaps / ref.read_text().strip())
    except OSError:
        pass
    if snaps.is_dir():
        candidates += sorted((p for p in snaps.iterdir() if p.is_dir()),
                             key=lambda p: p.stat().st_mtime, reverse=True)
    for c in candidates:
        if (c / "config.json").is_file() and (any(c.glob("*.safetensors")) or (c / "weights.npz").is_file()):
            return str(c)
    return repo


STT_MODEL = _resolve_stt_model()

# Lightweight smart router: deterministic local Mac actions first. When those miss,
# a tiny offline Qwen3.5-0.8B model classifies intent before dictation. Unmatched
# assistant requests still escalate to Grok Bot / Claude.
SMART_ROUTER = True
LOCAL_LLM_ENABLED = True                          # False disables llama-server spawn and classify()
LLM_GGUF = HOME / "models" / "Qwen3.5-0.8B-Q4_K_M.gguf"
LLM_PORT = 8093                                   # llama-server bound to 127.0.0.1 only
LLM_CTX = 2048                                    # lean context; 1024 also works
LLM_IDLE_UNLOAD_S = 300                           # free the ~600 MB model after idle
LLM_TIMEOUT_S = 12                                # classify() HTTP timeout
LLM_START_TIMEOUT_S = 45                          # first lazy load of the GGUF
LLM_LAZY_START = True                             # start llama-server on first classify()
ESCALATE_APP = "Grok Bot"                         # typed into this app when local rules miss
ESCALATE_FALLBACK_APP = "Claude"                  # used if ESCALATE_APP is not installed/running
ESCALATE_AUTO_SEND = False                        # press Enter after escalation only if True or user said "send it"
SPEAK_FEEDBACK = True                             # brief `say` for actions, escalations, and blocked commands

VOICE = None                                      # e.g. "Samantha"; None = system voice
