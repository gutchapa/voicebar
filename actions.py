"""Do a local Mac action. Anything that sends, pays, deletes, or quits is asked about first.

Security: never uses a shell, never interpolates speech into AppleScript, and only
opens http/https URLs.
"""
from __future__ import annotations

import subprocess
import urllib.parse
from pathlib import Path

import config as C

RISKY = ("send", "pay", "delete", "remove", "buy", "order", "transfer", "submit")
KEYCODES = {
    "enter": 36, "return": 36, "escape": 53, "tab": 48, "space": 49, "delete": 51,
    "up": 126, "down": 125, "left": 123, "right": 124,
}
OPEN_BIN = "/usr/bin/open"
OSASCRIPT = "/usr/bin/osascript"
SAY_BIN = "/usr/bin/say"

# Volume / mute scripts are fixed strings: the direction is chosen in Python, never
# interpolated from speech.
_VOLUME_SCRIPTS = {
    "mute": "set volume output muted true",
    "unmute": "set volume output muted false",
    "up": "set volume output volume ((output volume of (get volume settings)) + 12)",
    "down": "set volume output volume ((output volume of (get volume settings)) - 12)",
}


def say(text: str):
    """Speak text with macOS `say`. Never raises. Returns the completed process or None."""
    if not text:
        return None
    cmd = [SAY_BIN]
    voice = getattr(C, "VOICE", None)
    if voice:
        cmd.extend(["-v", str(voice)])
    cmd.append(str(text))
    try:
        return subprocess.run(cmd, check=False, timeout=30, capture_output=True)
    except Exception:
        return None


def _osa_argv(script: str, args=()):
    """Run AppleScript with `on run argv` so untrusted strings never enter the source."""
    cmd = [OSASCRIPT, "-e", script, "--"]
    cmd.extend(str(a) for a in args)
    return subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)


def _osa_fixed(script: str):
    """Run a constant AppleScript that contains no user-controlled text."""
    return subprocess.run(
        [OSASCRIPT, "-e", script], capture_output=True, text=True, timeout=15, check=False
    )


_CONFIRM_SCRIPT = """on run argv
set what to item 1 of argv
button returned of (display dialog ("Voicebar wants to: " & what) buttons {"Cancel", "Do it"} default button 1 with title "Voicebar")
end run"""

_QUIT_SCRIPT = """on run argv
set appName to item 1 of argv
tell application appName to quit
end run"""


def confirm(what: str) -> bool:
    """Ask before a risky action. The prompt text is passed as argv, not interpolated."""
    cleaned = " ".join(str(what or "").split())[:180]
    try:
        r = _osa_argv(_CONFIRM_SCRIPT, [cleaned])
    except Exception:
        return False
    return (r.stdout or "").strip() == "Do it"


def is_safe_http_url(url: str) -> bool:
    from brain import is_safe_http_url as _ok
    return _ok(url)


def open_url(url: str) -> tuple[bool, str]:
    if not is_safe_http_url(url):
        return False, "Blocked a non-http(s) URL"
    try:
        r = subprocess.run([OPEN_BIN, url], capture_output=True, text=True, timeout=15, check=False)
    except Exception as e:
        return False, f"open failed: {e!r}"
    if r.returncode:
        return False, f"open failed: {(r.stderr or '').strip()[:120]}"
    return True, f"Opened {url}"


def open_app_path(path: str) -> tuple[bool, str]:
    """Launch an app bundle with /usr/bin/open and an argument list. Never uses a shell."""
    if not path:
        return False, "No app path"
    p = Path(path)
    if p.suffix != ".app":
        return False, "Refusing to open a non-app path"
    try:
        r = subprocess.run([OPEN_BIN, str(p)], capture_output=True, text=True, timeout=15, check=False)
    except Exception as e:
        return False, f"open failed: {e!r}"
    if r.returncode:
        return False, f"open failed: {(r.stderr or '').strip()[:120]}"
    return True, f"Opened {p}"


def quit_app(name: str) -> tuple[bool, str]:
    if not name or any(ch in name for ch in '"\\\n\r'):
        return False, "Refusing to quit an invalid app name"
    try:
        r = _osa_argv(_QUIT_SCRIPT, [name])
    except Exception as e:
        return False, f"quit failed: {e!r}"
    if r.returncode:
        return False, f"quit failed: {(r.stderr or '').strip()[:120]}"
    return True, f"Closed {name}"


def search(site: str, query: str, url_template: str | None = None) -> tuple[bool, str]:
    from brain import SITES
    tmpl = url_template or SITES.get((site or "google").lower(), SITES["google"])
    url = tmpl.format(urllib.parse.quote_plus(query or ""))
    ok, msg = open_url(url)
    if ok:
        return True, f"Searching {site or 'google'}"
    return False, msg


def press_key(key: str) -> tuple[bool, str]:
    code = KEYCODES.get((key or "").lower())
    if code is None:
        return False, f"Unknown key {key!r}"
    # Key code is from a fixed whitelist, so a constant script is safe.
    script = f'tell application "System Events" to key code {int(code)}'
    try:
        r = _osa_fixed(script)
    except Exception as e:
        return False, f"key failed: {e!r}"
    if r.returncode:
        return False, f"key failed: {(r.stderr or '').strip()[:120]}"
    return True, f"Pressed {key}"


def scroll(direction: str) -> tuple[bool, str]:
    d = (direction or "").lower()
    if d not in ("up", "down"):
        return False, "Scroll direction must be up or down"
    # Page Up / Page Down; codes are constants.
    code = 121 if d == "down" else 116
    script = f'tell application "System Events" to key code {int(code)}'
    try:
        r = _osa_fixed(script)
    except Exception as e:
        return False, f"scroll failed: {e!r}"
    if r.returncode:
        return False, f"scroll failed: {(r.stderr or '').strip()[:120]}"
    return True, f"Scrolled {d}"


def volume(direction: str, unmute: bool = False) -> tuple[bool, str]:
    if unmute:
        script = _VOLUME_SCRIPTS["unmute"]
        label = "Unmuted"
    else:
        d = (direction or "").lower()
        if d in ("mute", "off"):
            script = _VOLUME_SCRIPTS["mute"]
            label = "Muted"
        elif d == "up":
            script = _VOLUME_SCRIPTS["up"]
            label = "Volume up"
        elif d == "down":
            script = _VOLUME_SCRIPTS["down"]
            label = "Volume down"
        else:
            return False, "Volume direction must be up, down, or mute"
    try:
        r = _osa_fixed(script)
    except Exception as e:
        return False, f"volume failed: {e!r}"
    if r.returncode:
        return False, f"volume failed: {(r.stderr or '').strip()[:120]}"
    return True, label


def needs_confirmation(heard: str, action: str) -> bool:
    if action == "quit_app":
        return True
    words = set((heard or "").lower().split())
    return any(w in words for w in RISKY)


def run(p: dict, heard: str = ""):
    """Execute a local action dict. Returns a short status string. Does not speak."""
    a = (p or {}).get("action")
    if needs_confirmation(heard, a or "") and not confirm(heard or a or "this action"):
        return "Cancelled"
    if a == "open_url":
        ok, msg = open_url(p.get("url", ""))
        return msg
    if a == "search":
        ok, msg = search(p.get("site", "google"), p.get("q", ""), p.get("url"))
        return msg
    if a == "quit_app":
        ok, msg = quit_app(p.get("app", ""))
        return msg
    if a == "key":
        ok, msg = press_key(p.get("key", ""))
        return msg
    if a == "scroll":
        ok, msg = scroll(p.get("dir", ""))
        return msg
    if a == "volume":
        ok, msg = volume(p.get("dir", ""), unmute=bool(p.get("unmute")))
        return msg
    if a == "open_app":
        path = p.get("path")
        if path:
            ok, msg = open_app_path(path)
            return msg
        return "open_app requires a resolved .app path"
    return f"Unhandled action {a!r}"
