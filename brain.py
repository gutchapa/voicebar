"""Local intent router: deterministic rules first, then a tiny offline Qwen model.

The 0.8B GGUF is served only by llama-server on 127.0.0.1. If the binary, model,
or server is missing or times out, callers get None and keep the previous
rule / dictation / escalation path.
"""
from __future__ import annotations

import atexit
import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import config as C

ACTIONS = [
    "open_app", "quit_app", "open_url", "search", "key", "scroll",
    "volume", "dictate", "route_app", "escalate", "answer", "ignore", "unknown",
]

SITES = {
    "youtube": "https://www.youtube.com/results?search_query={}",
    "google": "https://www.google.com/search?q={}",
    "maps": "https://www.google.com/maps/search/{}",
    "amazon": "https://www.amazon.in/s?k={}",
    "wikipedia": "https://en.wikipedia.org/w/index.php?search={}",
}

# Conservative patterns so ordinary dictation is not stolen. App open/switch stays in
# parse_app_route(); these cover the extra zero-RAM Mac actions.
RULES = [
    (r"^(?:go to|open|visit)\s+(?P<url>(?:https?://)?[\w.-]+\.(?:com|in|org|net|io|dev|co\.in|app)\S*)$", "open_url"),
    (r"^(?:quit|close)\s+(?:the\s+)?(?P<app>[\w .&'-]+?)(?:\s+app(?:lication)?)?$", "quit_app"),
    (r"^(?:search|find|look up)\s+(?P<site>youtube|google|maps|amazon|wikipedia)\s+for\s+(?P<q>.+)$", "search"),
    (r"^(?:search|find|look up)\s+(?P<q>.+?)\s+on\s+(?P<site>youtube|google|maps|amazon|wikipedia)$", "search"),
    (r"^(?:google|search google for|search on google for)\s+(?P<q>.+)$", "search"),
    (r"^(?:press|hit)\s+(?P<key>enter|return|escape|tab|space|delete|up|down|left|right|"
     r"up arrow|down arrow|left arrow|right arrow)$", "key"),
    (r"^scroll\s+(?P<dir>up|down)$", "scroll"),
    (r"^(?:volume|turn (?:the )?volume)\s+(?P<dir>up|down|mute|off)$", "volume"),
    (r"^(?:mute|unmute)(?:\s+(?:the\s+)?(?:volume|sound|audio))?$", "volume"),
]

FILLER = re.compile(
    r"^(?:(?:hey|hi|hello|okay|ok|so|um+|uh+|voicebar)[ ,]+)*"
    r"(?:(?:can|could|would|will) you (?:please )?|please |i want (?:you )?to |i'd like (?:you )?to )?",
    re.I,
)

# Strong assistant-request signals. Used only after fast rules miss. Bare "open …"
# is omitted so dictation like "open the notes I wrote today" stays dictation when a
# text field is focused.
_ASSISTANT_REQUEST = re.compile(
    r"^(?:"
    r"install|download|uninstall|upgrade|"
    r"check (?:my |the )?(?:calendar|email|e-mail|mail|schedule|inbox|messages)|"
    r"fix (?:the |this |a |my )?(?:bug|error|issue|crash|problem)|"
    r"draft |compose |"
    r"write (?:an |a )?(?:email|e-mail|message to)|"
    r"remind me |"
    r"schedule |"
    r"look up |google |"
    r"search (?:youtube|google|maps|amazon|wikipedia|the web) |"
    r"what(?:'s| is| are| was| were)\b|"
    r"who(?:'s| is| are)\b|"
    r"where(?:'s| is| are)\b|"
    r"when(?:'s| is| are| will| does| do)\b|"
    r"why(?:'s| is| are| do| does| did| would)\b|"
    r"how (?:do|does|did|can|could|to|would|is|are|should)\b|"
    r"tell me |show me |help me |"
    r"explain |"
    r"summarize |translate |"
    r"create (?:a |an |the )|"
    r"make (?:a |an |the )"
    r")",
    re.I,
)

LLM_HOST = "127.0.0.1"
_JSON_OBJECT = re.compile(r"\{.*\}", re.S)
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)

# Compact few-shot prompt sized for a 0.8B model with a 1k–2k context window.
_SYSTEM_PROMPT = """You are Voicebar's offline intent router. Reply with one JSON object and nothing else.

Schema (pick exactly one action):
{"action":"open_app","app":"Finder"}
{"action":"quit_app","app":"Music"}
{"action":"route_app","app":"Claude","text":"the meeting is at noon","send":false}
{"action":"open_url","url":"https://example.com"}
{"action":"search","site":"youtube","q":"rain sounds"}
{"action":"volume","dir":"up"}
{"action":"scroll","dir":"down"}
{"action":"key","key":"escape"}
{"action":"dictate","text":"..."}
{"action":"escalate","text":"..."}
{"action":"answer","text":"..."}
{"action":"ignore","reason":"..."}

Rules:
- Conversational filler before a command is still a command. "Good job, good job, now switch to finder" is open_app Finder, even if a text field is focused.
- Use open_app, quit_app, or route_app only when the user actually named that app. Never pick the frontmost app just because it is open.
- If the user wants another app opened, switched, or focused, use open_app. Do not dictate that sentence.
- Ordinary prose, questions, and messages meant for the focused text field are dictate. Copy the original words into text. Never replace them with a shorter example.
- A question such as "Okay, what is the title now?" is dictate when a text field is focused, unless the user clearly asked to open, quit, or switch an app.
- "tell Claude the meeting is at noon" is route_app. The text must be words the user actually spoke. Set send true only if the user said send it.
- Complex or multi-step tasks local Mac actions cannot do (install apps, check email, fix bugs) are escalate. Keep the request in text. Never invent extra steps.
- volume dir is up, down, or mute. scroll dir is up or down.
- Use ignore only for accidental self-talk with no command and no dictation. If a text field is focused and the words could be typed, choose dictate.
- If unsure and text_field_focused is true, choose dictate. If unsure and it is false, choose escalate.
- Never copy a few-shot JSON example unless it matches this utterance.
"""

_FEW_SHOTS = [
    (
        'utterance: Good job, good job, now switch to finder\ntext_field_focused: true\nfrontmost_app: Claude',
        '{"action":"open_app","app":"Finder"}',
    ),
    (
        'utterance: switch to finder\ntext_field_focused: true\nfrontmost_app: Claude',
        '{"action":"open_app","app":"Finder"}',
    ),
    (
        'utterance: Install YouTube Music\ntext_field_focused: false\nfrontmost_app: Music',
        '{"action":"escalate","text":"Install YouTube Music"}',
    ),
    (
        'utterance: Check my emails\ntext_field_focused: true\nfrontmost_app: Claude',
        '{"action":"escalate","text":"Check my emails"}',
    ),
    (
        'utterance: please write this into the editor\ntext_field_focused: true\nfrontmost_app: Claude',
        '{"action":"dictate","text":"please write this into the editor"}',
    ),
    (
        'utterance: Okay, what is the title now?\ntext_field_focused: true\nfrontmost_app: Grok Bot',
        '{"action":"dictate","text":"Okay, what is the title now?"}',
    ),
    (
        'utterance: tell Claude the meeting is at noon\ntext_field_focused: true\nfrontmost_app: Notes',
        '{"action":"route_app","app":"Claude","text":"the meeting is at noon","send":false}',
    ),
    (
        'utterance: Hey so let us meet after lunch and go over the notes from yesterday\ntext_field_focused: true\nfrontmost_app: Claude',
        '{"action":"dictate","text":"Hey so let us meet after lunch and go over the notes from yesterday"}',
    ),
    (
        'utterance: volume up\ntext_field_focused: false\nfrontmost_app: Music',
        '{"action":"volume","dir":"up"}',
    ),
    (
        'utterance: um okay yeah\ntext_field_focused: false\nfrontmost_app: Finder',
        '{"action":"ignore","reason":"filler"}',
    ),
]

_proc = None
_proc_lock = threading.Lock()
_last_used = 0.0
_idle_thread = None
_idle_stop = threading.Event()
_atexit_registered = False
_last_call = {"action": None, "latency_ms": None, "fallback": None}


def _clean(text: str) -> str:
    t = re.sub(r"[.!?,]+$", "", (text or "").strip()).strip()
    t = FILLER.sub("", t)
    t = re.sub(r"\s+(?:please|for me|now)$", "", t, flags=re.I)
    t = re.sub(r"^(open|launch|start|quit|close|visit|go to)\s+(?:the|my)\s+", r"\1 ", t, flags=re.I)
    return t.strip()


def _normalize_key(name: str) -> str:
    n = (name or "").lower().strip()
    n = n.replace(" arrow", "")
    return n


def _normalize_volume(text: str, args: dict) -> dict:
    t = text.lower()
    if "unmute" in t:
        args["dir"] = "up"
        args["unmute"] = True
    elif args.get("dir") in ("off",) or t.startswith("mute"):
        args["dir"] = "mute"
    return args


def rules(text: str):
    """Return a local action dict if text is a deterministic Mac command, else None."""
    t = _clean(text)
    if not t:
        return None
    for pat, action in RULES:
        m = re.match(pat, t, re.I)
        if not m:
            continue
        args = {k: v for k, v in m.groupdict().items() if v}
        if action == "search":
            args["site"] = args.get("site", "google").lower()
            args["url"] = SITES.get(args["site"], SITES["google"])
        elif action == "key":
            args["key"] = _normalize_key(args.get("key", ""))
        elif action == "volume":
            args = _normalize_volume(t, args)
        elif action == "open_url":
            url = args.get("url", "")
            if not url.lower().startswith(("http://", "https://")):
                url = "https://" + url
            if not is_safe_http_url(url):
                return None
            args["url"] = url
        return {"action": action, **args}
    return None


def is_safe_http_url(url: str) -> bool:
    """True only for http/https URLs with a host and no whitespace or quotes."""
    if not url or any(ch in url for ch in ' \t\r\n"\'\\'):
        return False
    try:
        parsed = urlparse(url)
    except Exception:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    if not parsed.netloc or parsed.netloc.startswith("."):
        return False
    return True


def looks_like_assistant_request(text: str) -> bool:
    """True when the utterance is clearly a command, request, or question for an assistant."""
    raw = " ".join((text or "").split())
    if not raw:
        return False
    if raw.rstrip().endswith("?"):
        return True
    t = _clean(raw)
    return bool(_ASSISTANT_REQUEST.match(t))


def plan(text: str) -> dict:
    """Rules only. Does not start llama-server."""
    p = rules(text)
    if p:
        return p
    if looks_like_assistant_request(text):
        return {"action": "escalate", "text": text}
    return {"action": "unknown"}


def llm_disabled() -> bool:
    """True when Voicebar must not spawn or call the local llama-server."""
    return not bool(getattr(C, "LOCAL_LLM_ENABLED", False))


def llm_port() -> int:
    return int(getattr(C, "LLM_PORT", 8093))


def llm_base_url() -> str:
    """Loopback URL only. Host is never taken from user speech or a remote config."""
    return f"http://{LLM_HOST}:{llm_port()}"


def llm_gguf_path() -> Path:
    return Path(getattr(C, "LLM_GGUF", C.HOME / "models" / "Qwen3.5-0.8B-Q4_K_M.gguf"))


def find_llama_server() -> str | None:
    """Locate llama-server on PATH or in the user's llama.cpp build. Never downloads."""
    configured = getattr(C, "LLAMA_SERVER", None)
    candidates = []
    if configured:
        candidates.append(str(configured))
    which = shutil.which("llama-server")
    if which:
        candidates.append(which)
    candidates.append(str(Path.home() / "llama.cpp" / "build" / "bin" / "llama-server"))
    seen = set()
    for raw in candidates:
        if not raw or raw in seen:
            continue
        seen.add(raw)
        path = Path(raw)
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    return None


def llama_server_argv(binary: str | None = None) -> list[str]:
    """Memory-lean llama-server argv bound to loopback. Never uses a shell."""
    gguf = str(llm_gguf_path())
    ctx = int(getattr(C, "LLM_CTX", 2048))
    if ctx not in (1024, 2048):
        ctx = 2048 if ctx > 1024 else 1024
    cmd = [
        binary or find_llama_server() or "llama-server",
        "-m", gguf,
        "-c", str(ctx),
        "-np", "1",
        "-ngl", "99",
        "--jinja",
        "--chat-template-kwargs", '{"enable_thinking":false}',
        "--host", LLM_HOST,
        "--port", str(llm_port()),
    ]
    return cmd


def last_llm_call() -> dict:
    return dict(_last_call)


def _log(msg: str) -> None:
    if not getattr(C, "DEBUG_LOG", False):
        return
    try:
        path = Path(getattr(C, "HOME", Path.home() / "projects" / "voicebar")) / "voicebar.log"
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [llm] {msg}\n"
        fd = os.open(str(path), os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.fchmod(fd, 0o600)
            os.write(fd, line.encode("utf-8", "replace"))
        finally:
            os.close(fd)
    except Exception:
        pass


def _record_call(action, latency_ms, fallback=None) -> None:
    _last_call["action"] = action
    _last_call["latency_ms"] = latency_ms
    _last_call["fallback"] = fallback
    extra = f" fallback={fallback}" if fallback else ""
    _log(f"llm call: action={action} latency_ms={latency_ms}{extra}")


def _http_json(method: str, path: str, payload=None, timeout: float = 2.0):
    """HTTP to the loopback llama-server only."""
    url = llm_base_url() + path
    parsed = urlparse(url)
    if parsed.hostname != LLM_HOST or parsed.scheme != "http":
        raise RuntimeError("refusing non-loopback LLM URL")
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
        if not raw:
            return {}
        return json.loads(raw.decode("utf-8"))


def _server_healthy(timeout: float = 0.4) -> bool:
    try:
        body = _http_json("GET", "/health", timeout=timeout)
    except Exception:
        return False
    if isinstance(body, dict) and body.get("status") in ("ok", "healthy", None):
        return True
    return True


def _ensure_idle_thread() -> None:
    global _idle_thread
    if _idle_thread is not None and _idle_thread.is_alive():
        return
    _idle_stop.clear()
    _idle_thread = threading.Thread(target=idle_unloader, name="llm-idle-unload", daemon=True)
    _idle_thread.start()


def idle_unloader() -> None:
    """Background loop: unload llama-server after LLM_IDLE_UNLOAD_S of inactivity."""
    interval = 5.0
    while not _idle_stop.wait(interval):
        maybe_idle_unload()


def maybe_idle_unload(now: float | None = None) -> bool:
    """Stop the spawned llama-server if it has been idle long enough. Returns True if unloaded."""
    idle_s = float(getattr(C, "LLM_IDLE_UNLOAD_S", 300))
    if idle_s <= 0:
        return False
    with _proc_lock:
        if _proc is None:
            return False
        last = _last_used
    stamp = time.monotonic() if now is None else now
    if stamp - last < idle_s:
        return False
    _log(f"llm idle unload after {idle_s:.0f}s")
    shutdown_llm()
    return True


def _register_atexit() -> None:
    global _atexit_registered
    if _atexit_registered:
        return
    atexit.register(shutdown_llm)
    _atexit_registered = True


def _ensure_llm() -> tuple[bool, str | None]:
    """Start llama-server lazily. Returns (ok, fallback_reason)."""
    global _proc, _last_used
    if llm_disabled():
        return False, "LOCAL_LLM_ENABLED=False"
    gguf = llm_gguf_path()
    if not gguf.is_file():
        return False, f"LLM_GGUF missing: {gguf}"
    binary = find_llama_server()
    if not binary:
        return False, "llama-server missing"
    _register_atexit()
    with _proc_lock:
        if _proc is not None and _proc.poll() is None and _server_healthy():
            _last_used = time.monotonic()
            return True, None
        if _server_healthy():
            # A loopback server is already up (previous lazy start still healthy).
            _last_used = time.monotonic()
            _ensure_idle_thread()
            return True, None
        if _proc is not None:
            _terminate_proc_locked()
        argv = llama_server_argv(binary)
        if argv[argv.index("--host") + 1] != LLM_HOST:
            return False, "refusing non-loopback llama-server host"
        try:
            _proc = subprocess.Popen(
                argv,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
            )
        except Exception as e:
            _proc = None
            return False, f"llama-server spawn failed: {e!r}"
        _log(f"llm spawn: pid={_proc.pid} argv={argv!r}")
    start_timeout = float(getattr(C, "LLM_START_TIMEOUT_S", 45))
    deadline = time.monotonic() + start_timeout
    while time.monotonic() < deadline:
        if _proc is not None and _proc.poll() is not None:
            shutdown_llm()
            return False, "llama-server exited during startup"
        if _server_healthy(timeout=0.5):
            with _proc_lock:
                _last_used = time.monotonic()
            _ensure_idle_thread()
            return True, None
        time.sleep(0.1)
    shutdown_llm()
    return False, "llama-server start timeout"


def _terminate_proc_locked() -> None:
    global _proc
    proc = _proc
    _proc = None
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except Exception:
                proc.kill()
                try:
                    proc.wait(timeout=2)
                except Exception:
                    pass
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def shutdown_llm() -> None:
    """Terminate the llama-server child. Safe to call more than once."""
    with _proc_lock:
        if _proc is None:
            return
        pid = getattr(_proc, "pid", None)
        _terminate_proc_locked()
    _log(f"llm shutdown pid={pid}")


def build_messages(utterance: str, *, text_field_focused: bool, frontmost_app: str) -> list[dict]:
    messages = [{"role": "system", "content": _SYSTEM_PROMPT}]
    for user, assistant in _FEW_SHOTS:
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": assistant})
    focused = "true" if text_field_focused else "false"
    app = (frontmost_app or "").strip() or "unknown"
    user = (
        f"utterance: {utterance}\n"
        f"text_field_focused: {focused}\n"
        f"frontmost_app: {app}"
    )
    messages.append({"role": "user", "content": user})
    return messages


def parse_llm_json(raw: str) -> dict | None:
    """Extract the first JSON object from a model reply."""
    if not raw:
        return None
    text = _THINK_BLOCK.sub("", str(raw)).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    m = _JSON_OBJECT.search(text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def normalize_plan(obj: dict, utterance: str) -> dict | None:
    """Validate and compact a model plan. Returns None if the action is unusable."""
    if not isinstance(obj, dict):
        return None
    action = str(obj.get("action") or "").strip().lower()
    if action not in ACTIONS or action == "unknown":
        return None
    out = {"action": action}
    if action in ("open_app", "quit_app"):
        app = str(obj.get("app") or "").strip()
        if not app:
            return None
        out["app"] = app
        return out
    if action == "route_app":
        app = str(obj.get("app") or "").strip()
        body = str(obj.get("text") or "").strip()
        if not app:
            return None
        out["app"] = app
        out["text"] = body
        if "send" in obj:
            out["send"] = bool(obj.get("send"))
        return out
    if action == "open_url":
        url = str(obj.get("url") or "").strip()
        if url and "://" not in url and not url.lower().startswith(("http://", "https://")):
            url = "https://" + url
        if not is_safe_http_url(url):
            return None
        out["url"] = url
        return out
    if action == "search":
        site = str(obj.get("site") or "google").strip().lower()
        q = str(obj.get("q") or obj.get("query") or "").strip()
        if not q:
            return None
        if site not in SITES:
            site = "google"
        out["site"] = site
        out["q"] = q
        out["url"] = SITES[site]
        return out
    if action == "volume":
        d = str(obj.get("dir") or "").strip().lower()
        if d in ("off", "mute"):
            d = "mute"
        if d not in ("up", "down", "mute"):
            return None
        out["dir"] = d
        return out
    if action == "scroll":
        d = str(obj.get("dir") or "").strip().lower()
        if d not in ("up", "down"):
            return None
        out["dir"] = d
        return out
    if action == "key":
        key = _normalize_key(str(obj.get("key") or ""))
        if not key:
            return None
        out["key"] = key
        return out
    if action in ("dictate", "escalate", "answer"):
        text = str(obj.get("text") or utterance or "").strip()
        if not text:
            return None
        out["text"] = text
        return out
    if action == "ignore":
        out["reason"] = str(obj.get("reason") or "ignored").strip() or "ignored"
        return out
    return None


_TOKEN = re.compile(r"[A-Za-z0-9']+")
_GENERIC_APP_WORDS = {
    "app", "application", "the", "and", "for", "with", "from", "bot",
}


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text or "")]


def spoken_names_for_app(app: str) -> list[str]:
    """Canonical app name plus configured aliases."""
    names = []
    want = " ".join((app or "").lower().split())
    if app:
        names.append(app)
    for spoken, real in (getattr(C, "APP_ALIASES", {}) or {}).items():
        if not spoken or not real:
            continue
        if " ".join(str(real).lower().split()) == want or " ".join(str(spoken).lower().split()) == want:
            names.append(str(spoken))
            names.append(str(real))
    out, seen = [], set()
    for name in names:
        key = " ".join(str(name).lower().split())
        if key and key not in seen:
            seen.add(key)
            out.append(str(name))
    return out


def app_mentioned_in_transcript(app: str, transcript: str) -> bool:
    """True when the spoken text names the app, an alias, or its significant words."""
    heard = " ".join((transcript or "").lower().split())
    if not app or not heard:
        return False
    heard_tokens = set(_tokens(heard))
    for name in spoken_names_for_app(app):
        n = " ".join(name.lower().split())
        if n and n in heard:
            return True
        words = [w for w in _tokens(n) if len(w) >= 4 and w not in _GENERIC_APP_WORDS]
        if words and all(w in heard_tokens or w in heard for w in words):
            return True
        # Short names such as "TV" still need an exact token match.
        short = [w for w in _tokens(n) if w not in _GENERIC_APP_WORDS]
        if short and all(w in heard_tokens for w in short):
            return True
    return False


def text_grounded_in_transcript(candidate: str, transcript: str) -> bool:
    """True when most words in candidate were actually spoken."""
    words = _tokens(candidate)
    if not words:
        return True
    spoken = set(_tokens(transcript))
    if not spoken:
        return False
    hits = sum(1 for w in words if w in spoken)
    return hits == len(words) or (hits / len(words) >= 0.7 and hits >= 1)


def strip_route_affixes(transcript: str, app: str) -> str:
    """Drop a leading/trailing app-routing phrase and keep the original message words."""
    t = " ".join((transcript or "").split())
    names = spoken_names_for_app(app)
    names = sorted(names, key=len, reverse=True)
    name_re = "|".join(re.escape(n) for n in names if n)
    if not name_re:
        return t
    t = re.sub(
        rf"^(?:hey|ok|okay|please|now|good job)[\s,]+",
        "", t, flags=re.I,
    )
    t = re.sub(
        rf"^(?:please\s+)?(?:tell|ask|message|say to|send(?:\s+a)?(?:\s+message)?\s+to)\s+"
        rf"(?:the\s+)?(?:{name_re})(?:\s+app)?(?:\s+|[,:]\s*)",
        "", t, flags=re.I,
    )
    t = re.sub(
        rf"[\s,]+(?:please\s+)?(?:send(?:\s+it)?|send\s+this|route(?:\s+it)?)\s+to\s+"
        rf"(?:the\s+)?(?:{name_re})(?:\s+app)?(?:\s+[\w'-]+)?[\s.!?]*$",
        "", t, flags=re.I,
    )
    return t.strip(" ,;:-") or " ".join((transcript or "").split())


def ground_llm_plan(plan: dict, utterance: str, *, text_field_focused: bool = False,
                    frontmost_app: str = "") -> dict | None:
    """Reject ungrounded app actions and invented dictate/route text.

    Returns a safe plan, or None so the caller can use the previous fallback path.
    """
    if not isinstance(plan, dict):
        return None
    action = plan.get("action")
    spoken = " ".join((utterance or "").split())
    if action in ("open_app", "quit_app", "route_app"):
        app = str(plan.get("app") or "").strip()
        if not app_mentioned_in_transcript(app, spoken):
            if text_field_focused:
                return {"action": "dictate", "text": spoken}
            return None
        if action == "route_app":
            body = str(plan.get("text") or "").strip()
            if body and not text_grounded_in_transcript(body, spoken):
                front = " ".join((frontmost_app or "").lower().split())
                target = " ".join(app.lower().split())
                if front and (front == target or target in front or front in target):
                    return {"action": "dictate", "text": spoken}
                stripped = strip_route_affixes(spoken, app)
                return {"action": "route_app", "app": app, "text": stripped,
                        "send": bool(plan.get("send"))}
        return plan
    if action == "dictate":
        return {"action": "dictate", "text": spoken}
    if action == "escalate":
        return {"action": "escalate", "text": spoken}
    return plan


def classify(utterance: str, *, text_field_focused: bool = False, frontmost_app: str = "") -> dict | None:
    """Classify an utterance with the local 0.8B model.

    Returns a plan dict, or None to fall back to the previous rule / dictation /
    escalation path. Never contacts anything except 127.0.0.1.
    """
    t0 = time.monotonic()
    text = " ".join((utterance or "").split())
    if not text:
        _record_call(None, 0, "empty utterance")
        return None
    if llm_disabled():
        _record_call(None, int((time.monotonic() - t0) * 1000), "LOCAL_LLM_ENABLED=False")
        return None
    ok, reason = _ensure_llm()
    if not ok:
        _record_call(None, int((time.monotonic() - t0) * 1000), reason)
        return None
    timeout = float(getattr(C, "LLM_TIMEOUT_S", 12))
    payload = {
        "messages": build_messages(
            text, text_field_focused=bool(text_field_focused), frontmost_app=frontmost_app or ""
        ),
        "temperature": 0,
        "max_tokens": 96,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        body = _http_json("POST", "/v1/chat/completions", payload, timeout=timeout)
        content = ""
        choices = body.get("choices") if isinstance(body, dict) else None
        if choices:
            msg = (choices[0] or {}).get("message") or {}
            content = msg.get("content") or ""
        parsed = parse_llm_json(content)
        plan_obj = normalize_plan(parsed or {}, text)
        latency = int((time.monotonic() - t0) * 1000)
        with _proc_lock:
            global _last_used
            _last_used = time.monotonic()
        if not plan_obj:
            _record_call(None, latency, "unparseable LLM reply")
            return None
        grounded = ground_llm_plan(
            plan_obj, text,
            text_field_focused=bool(text_field_focused),
            frontmost_app=frontmost_app or "",
        )
        if grounded is None:
            _record_call(plan_obj.get("action"), latency, "ungrounded LLM app action")
            return None
        if grounded != plan_obj:
            _log(f"llm grounding: raw={plan_obj!r} grounded={grounded!r}")
        _record_call(grounded.get("action"), latency, None)
        return grounded
    except Exception as e:
        latency = int((time.monotonic() - t0) * 1000)
        _record_call(None, latency, f"LLM timeout or error: {e!r}")
        return None


_register_atexit()
