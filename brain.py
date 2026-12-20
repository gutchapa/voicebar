"""Turn what was heard into one action. Rules first; the 0.8B model only when rules miss."""
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import requests

import config as C

ACTIONS = ["open_app", "quit_app", "open_url", "search", "type", "key", "scroll",
           "volume", "answer", "unknown"]

SITES = {
    "youtube": "https://www.youtube.com/results?search_query={}",
    "google": "https://www.google.com/search?q={}",
    "maps": "https://www.google.com/maps/search/{}",
    "amazon": "https://www.amazon.in/s?k={}",
    "wikipedia": "https://en.wikipedia.org/w/index.php?search={}",
}

RULES = [
    (r"^(?:go to|open)\s+(?P<url>[\w-]+\.(?:com|in|org|net|io|dev|co\.in)\S*)$", "open_url"),
    (r"^(?:open|launch|start)\s+(?P<app>[\w .&-]+?)(?:\s+app)?$", "open_app"),
    (r"^(?:quit|close)\s+(?P<app>[\w .&-]+?)(?:\s+app)?$", "quit_app"),
    (r"^(?:search|find|look up)\s+(?P<site>youtube|google|maps|amazon|wikipedia)\s+for\s+(?P<q>.+)$", "search"),
    (r"^(?:search|find|look up)\s+(?P<q>.+?)\s+on\s+(?P<site>youtube|google|maps|amazon|wikipedia)$", "search"),
    (r"^(?:search|google|look up)\s+(?:for\s+)?(?P<q>.+)$", "search"),
    (r"^type\s+(?P<text>.+)$", "type"),
    (r"^(?:press|hit)\s+(?P<key>enter|return|escape|tab|space|delete|up|down|left|right)$", "key"),
    (r"^scroll\s+(?P<dir>up|down)$", "scroll"),
    (r"^(?:volume|turn (?:the )?volume)\s+(?P<dir>up|down|mute|off)$", "volume"),
]


FILLER = re.compile(
    r"^(?:(?:hey|hi|okay|ok|so|um+|uh+)[ ,]+)*"
    r"(?:(?:can|could|would|will) you (?:please )?|please |i want (?:you )?to |i'd like (?:you )?to )?",
    re.I)


def _clean(text: str) -> str:
    t = re.sub(r"[.!?,]+$", "", text.strip()).strip()
    t = FILLER.sub("", t)
    t = re.sub(r"\s+(?:please|for me|now)$", "", t, flags=re.I)
    t = re.sub(r"^(open|launch|start|quit|close)\s+(?:the|my)\s+", r"\1 ", t, flags=re.I)
    return t.strip()


def rules(text: str):
    t = _clean(text)
    for pat, action in RULES:
        m = re.match(pat, t, re.I)
        if m:
            args = {k: v for k, v in m.groupdict().items() if v}
            if action == "search":
                args["site"] = args.get("site", "google").lower()
            return {"action": action, **args}
    return None


# ---- the small model, loaded only when needed --------------------------------------
_proc, _last_used = None, 0.0

SYSTEM = (
    "You control a Mac. Reply with ONE JSON object choosing one action:\n"
    'open_app {"app"}, quit_app {"app"}, open_url {"url"}, search {"site","q"} '
    "(site: youtube/google/maps/amazon/wikipedia), type {\"text\"}, key {\"key\"}, "
    'scroll {"dir": up|down}, volume {"dir": up|down|mute}, answer {"text"} for a short spoken '
    'reply to a question, unknown {} if unsure. Example: {"action":"search","site":"youtube","q":"rain sounds"}'
)

SCHEMA = {"type": "object", "properties": {
    "action": {"type": "string", "enum": ACTIONS},
    "app": {"type": "string"}, "url": {"type": "string"}, "site": {"type": "string"},
    "q": {"type": "string"}, "text": {"type": "string"}, "key": {"type": "string"},
    "dir": {"type": "string"}}, "required": ["action"]}


def _server_bin():
    for p in [shutil.which("llama-server"),
              str(Path.home() / "llama.cpp" / "build" / "bin" / "llama-server")]:
        if p and Path(p).exists():
            return p
    raise RuntimeError("llama-server not found")


def _ensure_llm():
    global _proc
    url = f"http://127.0.0.1:{C.LLM_PORT}"
    if _proc is None or _proc.poll() is not None:
        _proc = subprocess.Popen(
            [_server_bin(), "-m", str(C.LLM_GGUF), "--port", str(C.LLM_PORT), "--host", "127.0.0.1",
             "-c", "2048", "-ngl", "99", "--jinja", "--chat-template-kwargs", '{"enable_thinking":false}'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(60):
            try:
                if requests.get(url + "/health", timeout=1).ok:
                    break
            except Exception:
                time.sleep(0.5)
    return url


def llm(text: str):
    global _last_used
    url = _ensure_llm()
    _last_used = time.time()
    r = requests.post(url + "/v1/chat/completions", timeout=30, json={
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
        "temperature": 0, "max_tokens": 120,
        "response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": SCHEMA}}})
    _last_used = time.time()
    try:
        raw = r.json()["choices"][0]["message"]["content"]
        out = json.loads(raw)
    except Exception as e:
        raw, out = f"{r.status_code} {r.text[:300]} {e!r}", {"action": "unknown"}
    with open(C.HOME / "voicebar.log", "a") as f:       # local log, to see what the model said
        f.write(f"{time.strftime('%H:%M:%S')} heard={text!r} model={raw!r}\n")
    return out if out.get("action") in ACTIONS else {"action": "unknown"}


def idle_unloader():
    global _proc
    while True:
        time.sleep(30)
        if _proc is not None and _proc.poll() is None and time.time() - _last_used > C.LLM_IDLE_UNLOAD_S:
            _proc.terminate()
            _proc = None


def plan(text: str) -> dict:
    p = rules(text) or llm(text)
    if p.get("action") == "search":
        p["url"] = SITES.get(p.get("site", "google"), SITES["google"])
    return p
