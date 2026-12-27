"""Deterministic local command rules. No local model process and no network."""
from __future__ import annotations

import re
from urllib.parse import urlparse

ACTIONS = [
    "open_app", "quit_app", "open_url", "search", "key", "scroll",
    "volume", "dictate", "route_app", "escalate", "answer", "unknown",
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
    """Rules only. Never loads a model and never returns a network call."""
    p = rules(text)
    if p:
        return p
    if looks_like_assistant_request(text):
        return {"action": "escalate", "text": text}
    return {"action": "unknown"}


def llm_disabled() -> bool:
    """Voicebar must not spawn or call a local LLM."""
    return True
