"""Do the action on this Mac. Anything that sends, pays or deletes is asked about first."""
import difflib
import subprocess
import urllib.parse
from pathlib import Path

import config as C

RISKY = ("send", "pay", "delete", "remove", "buy", "order", "transfer", "submit")
KEYCODES = {"enter": 36, "return": 36, "escape": 53, "tab": 48, "space": 49, "delete": 51,
            "up": 126, "down": 125, "left": 123, "right": 124}


APP_DIRS = [Path("/Applications"), Path("/System/Applications"), Path("/System/Applications/Utilities"),
            Path("/Applications/Utilities"), Path.home() / "Applications"]


def find_app(name: str):
    """Find an installed app by spoken name: exact, then close match (\"clock\" -> Clock.app)."""
    apps = {}
    for d in APP_DIRS:
        if d.is_dir():
            for a in d.glob("*.app"):
                apps.setdefault(a.stem.lower(), a)
    n = name.lower().strip()
    if n in apps:
        return apps[n]
    starts = [k for k in apps if k.startswith(n) or n in k.split()]
    if starts:
        return apps[min(starts, key=len)]
    close = difflib.get_close_matches(n, apps.keys(), n=1, cutoff=0.75)
    return apps[close[0]] if close else None


def say(text: str):
    cmd = ["say"] + (["-v", C.VOICE] if C.VOICE else []) + [text]
    subprocess.Popen(cmd)


def _osa(script: str):
    return subprocess.run(["osascript", "-e", script], capture_output=True, text=True)


def _confirm(what: str) -> bool:
    r = _osa(f'button returned of (display dialog "Voicebar wants to: {what.replace(chr(34), "")}" '
             'buttons {"Cancel", "Do it"} default button 1 with title "Voicebar")')
    return r.stdout.strip() == "Do it"


def run(p: dict, heard: str = ""):
    a = p.get("action")
    if any(w in heard.lower().split() for w in RISKY) and not _confirm(heard):
        say("Okay, I won't.")
        return

    if a == "open_app":
        app = find_app(p["app"])
        if not app:
            say(f"I couldn't find {p['app']}")
            return f"No app called “{p['app']}” in Applications"
        r = subprocess.run(["open", str(app)], capture_output=True, text=True)
        if r.returncode:
            say(f"I couldn't open {app.stem}")
            return f"open failed: {r.stderr.strip()[:120]}"
        say(f"Opening {app.stem}")
        return f"Opened {app}"
    elif a == "quit_app":
        app = find_app(p["app"])
        name = app.stem if app else p["app"].title()
        _osa(f'tell application "{name}" to quit')
        say(f"Closed {name}")
        return f"Closed {name}"
    elif a == "open_url":
        u = p["url"] if p["url"].startswith("http") else "https://" + p["url"]
        subprocess.run(["open", u])
    elif a == "search":
        subprocess.run(["open", p["url"].format(urllib.parse.quote_plus(p.get("q", "")))])
        say(f"Searching {p.get('site', 'google')}")
    elif a == "type":
        _osa(f'tell application "System Events" to keystroke "{p["text"].replace(chr(34), "")}"')
    elif a == "key":
        code = KEYCODES.get(p.get("key", "").lower())
        if code is not None:
            _osa(f'tell application "System Events" to key code {code}')
    elif a == "scroll":
        _osa(f'tell application "System Events" to key code {121 if p.get("dir") == "down" else 116}')
    elif a == "volume":
        d = p.get("dir")
        if d in ("mute", "off"):
            _osa("set volume output muted true")
        else:
            step = 12 if d == "up" else -12
            _osa(f"set volume output volume ((output volume of (get volume settings)) + {step})")
    elif a == "answer":
        say(p.get("text") or "I'm not sure.")
    else:
        say("Sorry, I didn't get that.")
