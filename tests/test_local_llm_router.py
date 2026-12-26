"""Unit tests for the offline Qwen3.5-0.8B intent router and llama-server lifecycle."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.macos_stubs import _FakeApp, _NSWorkspace, install as install_macos_stubs

_installed = install_macos_stubs()
FakeApp, NSWorkspace = _installed if _installed else (_FakeApp, _NSWorkspace)

import brain  # noqa: E402
import config as C  # noqa: E402
import voicebar as V  # noqa: E402

V._VOICEBAR_TEST_STUBS = True
C.DEBUG_LOG = False
C.SMART_ROUTER = True
C.SPEAK_FEEDBACK = True
C.ESCALATE_AUTO_SEND = False


AX_TEXT = {
    "role": "AXTextArea", "subrole": None, "editable": True,
    "value_settable": True, "error": None,
}
AX_GROUP = {
    "role": "AXGroup", "subrole": None, "editable": False,
    "value_settable": False, "error": None,
}

FILLER_SWITCH = "Good job, good job, now switch to finder"


def _speech_audio(seconds=0.4):
    return np.full(int(V.RATE * seconds), 0.1, dtype=np.float32)


def _vb(transcript, *, hands_free=False, clip_hands_free=False, target=None, prev=None):
    vb = V.Voicebar.__new__(V.Voicebar)
    vb.hands_free = hands_free
    vb.clip_hands_free = clip_hands_free
    vb.target_app = target
    vb.prev_app = prev
    vb.status = ""
    vb.heard = ""
    vb.did = ""
    vb.mic_name = "test-mic"
    vb.lock = threading.Lock()
    vb._last_whisper = None
    vb._transcribe = lambda _audio: transcript
    return vb


class _FakeHTTPResponse:
    def __init__(self, payload, status=200):
        self._payload = payload if isinstance(payload, (bytes, bytearray)) else json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False


class ParseAndPromptTests(unittest.TestCase):
    def test_filler_switch_is_missed_by_deterministic_route(self):
        app, body, kind = V.parse_app_route(
            FILLER_SWITCH, ["Claude", "Finder"], installed=[]
        )
        self.assertIsNone(app)
        self.assertEqual(kind, None)
        self.assertIsNone(brain.rules(FILLER_SWITCH))

    def test_prompt_includes_utterance_focus_and_frontmost_app(self):
        messages = brain.build_messages(
            FILLER_SWITCH, text_field_focused=True, frontmost_app="Claude"
        )
        blob = "\n".join(m["content"] for m in messages)
        self.assertIn(FILLER_SWITCH, blob)
        self.assertIn("text_field_focused: true", blob)
        self.assertIn("frontmost_app: Claude", blob)
        self.assertIn('{"action":"open_app","app":"Finder"}', blob)
        self.assertNotIn('"text":"hi"', blob)
        self.assertEqual(messages[-1]["role"], "user")

    def test_grounding_rejects_unmentioned_app_and_invented_text(self):
        grounded = brain.ground_llm_plan(
            {"action": "open_app", "app": "Grok Bot"},
            "Okay, what is the title now?",
            text_field_focused=True, frontmost_app="Grok Bot",
        )
        self.assertEqual(grounded["action"], "dictate")
        self.assertEqual(grounded["text"], "Okay, what is the title now?")
        spoken = "Hey so let's meet after lunch and review the notes"
        grounded = brain.ground_llm_plan(
            {"action": "route_app", "app": "Grok Bot", "text": "hi", "send": False},
            spoken, text_field_focused=True, frontmost_app="Claude",
        )
        self.assertEqual(grounded["action"], "dictate")
        self.assertEqual(grounded["text"], spoken)
        grounded = brain.ground_llm_plan(
            {"action": "dictate", "text": "rewritten by the model"},
            "please write this into the editor",
            text_field_focused=True, frontmost_app="Claude",
        )
        self.assertEqual(grounded["text"], "please write this into the editor")
        self.assertTrue(brain.app_mentioned_in_transcript("Finder", FILLER_SWITCH))
        self.assertFalse(brain.app_mentioned_in_transcript("Grok Bot", "Okay, what is the title now?"))
        self.assertTrue(V.is_bare_send_word("Send it.", "send it"))
        self.assertTrue(V.is_bare_send_word("send it!", "send it"))
        self.assertFalse(V.is_bare_send_word("please send it later", "send it"))

    def test_parse_llm_json_from_fenced_or_noisy_reply(self):
        self.assertEqual(
            brain.parse_llm_json('```json\n{"action":"open_app","app":"Finder"}\n```')["app"],
            "Finder",
        )
        self.assertEqual(
            brain.normalize_plan(
                {"action": "dictate", "text": "please write this into the editor"},
                "please write this into the editor",
            )["action"],
            "dictate",
        )
        self.assertIsNone(brain.normalize_plan({"action": "open_url", "url": "file:///etc/passwd"}, "x"))


class ClassifyHttpTests(unittest.TestCase):
    def setUp(self):
        C.LOCAL_LLM_ENABLED = True
        self.addCleanup(lambda: setattr(C, "LOCAL_LLM_ENABLED", False))
        brain.shutdown_llm()

    def tearDown(self):
        brain.shutdown_llm()

    def test_classify_reads_loopback_chat_completions(self):
        reply = {
            "choices": [{"message": {"content": '{"action":"open_app","app":"Finder"}'}}]
        }

        def fake_urlopen(req, timeout=0):
            url = req.full_url if hasattr(req, "full_url") else req.get_full_url()
            self.assertTrue(url.startswith("http://127.0.0.1:"))
            self.assertNotIn("0.0.0.0", url)
            if url.endswith("/health"):
                return _FakeHTTPResponse({"status": "ok"})
            self.assertTrue(url.endswith("/v1/chat/completions"))
            body = json.loads(req.data.decode("utf-8"))
            user = body["messages"][-1]["content"]
            self.assertIn(FILLER_SWITCH, user)
            self.assertIn("text_field_focused: true", user)
            self.assertIn("frontmost_app: Claude", user)
            self.assertEqual(body["chat_template_kwargs"]["enable_thinking"], False)
            return _FakeHTTPResponse(reply)

        with mock.patch.object(brain, "_ensure_llm", return_value=(True, None)), \
             mock.patch.object(brain.urllib.request, "urlopen", side_effect=fake_urlopen):
            plan = brain.classify(
                FILLER_SWITCH, text_field_focused=True, frontmost_app="Claude"
            )
        self.assertEqual(plan, {"action": "open_app", "app": "Finder"})
        call = brain.last_llm_call()
        self.assertEqual(call["action"], "open_app")
        self.assertIsNone(call["fallback"])
        self.assertIsInstance(call["latency_ms"], int)

    def test_classify_falls_back_when_disabled(self):
        with mock.patch.object(C, "LOCAL_LLM_ENABLED", False), \
             mock.patch.object(brain.subprocess, "Popen") as popen:
            plan = brain.classify("Install YouTube Music")
        self.assertIsNone(plan)
        popen.assert_not_called()
        self.assertEqual(brain.last_llm_call()["fallback"], "LOCAL_LLM_ENABLED=False")

    def test_classify_falls_back_when_gguf_missing(self):
        missing = Path(tempfile.gettempdir()) / "voicebar-missing-qwen.gguf"
        if missing.exists():
            missing.unlink()
        with mock.patch.object(C, "LLM_GGUF", missing), \
             mock.patch.object(brain, "find_llama_server", return_value="/usr/bin/true"), \
             mock.patch.object(brain.subprocess, "Popen") as popen:
            plan = brain.classify("Install YouTube Music")
        self.assertIsNone(plan)
        popen.assert_not_called()
        self.assertIn("LLM_GGUF missing", brain.last_llm_call()["fallback"])

    def test_classify_falls_back_when_llama_server_missing(self):
        with tempfile.NamedTemporaryFile(suffix=".gguf") as gguf:
            with mock.patch.object(C, "LLM_GGUF", Path(gguf.name)), \
                 mock.patch.object(brain, "find_llama_server", return_value=None), \
                 mock.patch.object(brain.subprocess, "Popen") as popen:
                plan = brain.classify("hello there")
        self.assertIsNone(plan)
        popen.assert_not_called()
        self.assertEqual(brain.last_llm_call()["fallback"], "llama-server missing")

    def test_classify_falls_back_on_timeout(self):
        def boom(*_a, **_k):
            raise TimeoutError("timed out")

        with mock.patch.object(brain, "_ensure_llm", return_value=(True, None)), \
             mock.patch.object(brain, "_http_json", side_effect=boom):
            plan = brain.classify("please write this into the editor")
        self.assertIsNone(plan)
        self.assertIn("timeout or error", brain.last_llm_call()["fallback"])


class LlamaServerLifecycleTests(unittest.TestCase):
    def setUp(self):
        C.LOCAL_LLM_ENABLED = True
        self.addCleanup(lambda: setattr(C, "LOCAL_LLM_ENABLED", False))
        brain.shutdown_llm()
        self.tmp = tempfile.TemporaryDirectory()
        self.gguf = Path(self.tmp.name) / "Qwen3.5-0.8B-Q4_K_M.gguf"
        self.gguf.write_bytes(b"gguf")
        self.binary = Path(self.tmp.name) / "llama-server"
        self.binary.write_text("#!/bin/sh\n")
        self.binary.chmod(0o755)

    def tearDown(self):
        brain.shutdown_llm()
        self.tmp.cleanup()

    def _fake_proc(self):
        proc = mock.Mock()
        proc.pid = 4242
        proc.poll.return_value = None
        proc.wait.return_value = 0
        return proc

    def test_spawn_uses_lean_loopback_flags_and_devnull(self):
        proc = self._fake_proc()
        health = {"n": 0}

        def healthy(timeout=0.4):
            health["n"] += 1
            return health["n"] > 2

        with mock.patch.object(C, "LLM_GGUF", self.gguf), \
             mock.patch.object(brain, "find_llama_server", return_value=str(self.binary)), \
             mock.patch.object(brain, "_server_healthy", side_effect=healthy), \
             mock.patch.object(brain.subprocess, "Popen", return_value=proc) as popen, \
             mock.patch.object(brain.time, "sleep", return_value=None):
            ok, reason = brain._ensure_llm()
        self.assertTrue(ok, reason)
        argv = popen.call_args[0][0]
        self.assertEqual(argv[0], str(self.binary))
        self.assertEqual(argv[argv.index("-m") + 1], str(self.gguf))
        self.assertIn(argv[argv.index("-c") + 1], ("1024", "2048"))
        self.assertEqual(argv[argv.index("-np") + 1], "1")
        self.assertEqual(argv[argv.index("-ngl") + 1], "99")
        self.assertIn("--jinja", argv)
        self.assertEqual(argv[argv.index("--chat-template-kwargs") + 1], '{"enable_thinking":false}')
        self.assertEqual(argv[argv.index("--host") + 1], "127.0.0.1")
        self.assertEqual(argv[argv.index("--port") + 1], str(C.LLM_PORT))
        self.assertIs(popen.call_args.kwargs.get("stdout"), brain.subprocess.DEVNULL)
        self.assertIs(popen.call_args.kwargs.get("stderr"), brain.subprocess.DEVNULL)
        self.assertFalse(popen.call_args.kwargs.get("shell", False))

    def test_disabled_flag_does_not_spawn(self):
        with mock.patch.object(C, "LOCAL_LLM_ENABLED", False), \
             mock.patch.object(brain.subprocess, "Popen") as popen:
            ok, reason = brain._ensure_llm()
        self.assertFalse(ok)
        self.assertEqual(reason, "LOCAL_LLM_ENABLED=False")
        popen.assert_not_called()

    def test_idle_unload_terminates_spawned_server(self):
        proc = self._fake_proc()
        brain._proc = proc
        brain._last_used = time.monotonic() - 10_000
        with mock.patch.object(C, "LLM_IDLE_UNLOAD_S", 300):
            unloaded = brain.maybe_idle_unload()
        self.assertTrue(unloaded)
        proc.terminate.assert_called()
        self.assertIsNone(brain._proc)

    def test_shutdown_kills_if_terminate_does_not_exit(self):
        proc = self._fake_proc()
        proc.wait.side_effect = [brain.subprocess.TimeoutExpired(cmd="llama-server", timeout=3), 0]
        brain._proc = proc
        brain.shutdown_llm()
        proc.terminate.assert_called()
        proc.kill.assert_called()
        self.assertIsNone(brain._proc)

    def test_restart_shuts_down_llama_server(self):
        vb = V.Voicebar.__new__(V.Voicebar)
        with mock.patch.object(brain, "shutdown_llm") as shut, \
             mock.patch.object(V.subprocess, "Popen"), \
             mock.patch.object(V.rumps, "quit_application"):
            vb.restart()
        shut.assert_called()


class HandleLlmRoutingTests(unittest.TestCase):
    def setUp(self):
        C.LOCAL_LLM_ENABLED = True
        self.addCleanup(lambda: setattr(C, "LOCAL_LLM_ENABLED", False))
        self.claude = FakeApp("Claude", 11, policy=0)
        self.finder = FakeApp("Finder", 3, policy=0)
        self.grok = FakeApp("Grok Bot", 99, policy=0)
        self.music = FakeApp("Music", 7, policy=0)
        NSWorkspace.sharedWorkspace()._front = self.claude
        NSWorkspace.sharedWorkspace()._apps = [self.claude, self.finder, self.grok, self.music]
        self.typed = []
        self.spoken = []
        self.entered = []
        self.patches = [
            mock.patch.object(V, "type_text", side_effect=lambda t: self.typed.append(t)),
            mock.patch.object(V, "press_enter", side_effect=lambda: self.entered.append(True)),
            mock.patch.object(V, "wait_modifiers_released", return_value=[]),
            mock.patch.object(V, "speak_feedback", side_effect=lambda t: self.spoken.append(t)),
            mock.patch.object(V, "discover_installed_apps", return_value=[
                {"name": "Claude", "spoken": ["Claude"], "path": "/Applications/Claude.app"},
                {"name": "Finder", "spoken": ["Finder"], "path": "/System/Library/CoreServices/Finder.app"},
                {"name": "Grok Bot", "spoken": ["Grok Bot"], "path": "/Applications/Grok Bot.app"},
                {"name": "Music", "spoken": ["Music"], "path": "/System/Applications/Music.app"},
            ]),
            mock.patch.object(V.time, "sleep", return_value=None),
            mock.patch.object(V, "running_gui_apps", return_value=[
                self.claude, self.finder, self.grok, self.music,
            ]),
            mock.patch.object(V, "frontmost_app", side_effect=lambda: NSWorkspace.sharedWorkspace().frontmostApplication()),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def test_filler_switch_to_finder_does_not_type_into_claude(self):
        vb = _vb(FILLER_SWITCH, clip_hands_free=True, target=self.claude, prev=self.claude)

        def fake_classify(text, text_field_focused=False, frontmost_app=""):
            self.assertEqual(text, FILLER_SWITCH)
            self.assertTrue(text_field_focused)
            self.assertEqual(frontmost_app, "Claude")
            return {"action": "open_app", "app": "Finder"}

        with mock.patch.object(V, "focused_element_info", return_value=AX_TEXT), \
             mock.patch.object(brain, "classify", side_effect=fake_classify), \
             mock.patch.object(V, "find_running_app", side_effect=lambda name: {
                 "Finder": self.finder, "Claude": self.claude, "Grok Bot": self.grok,
             }.get(name)):
            vb._handle_inner(_speech_audio())
        self.assertEqual(self.typed, [])
        self.assertTrue(self.finder.activated)
        self.assertFalse(self.grok.activated)
        self.assertIn("Finder", vb.did)
        self.assertTrue(any("Finder" in s for s in self.spoken))

    def test_install_youtube_music_escalates_without_auto_enter(self):
        NSWorkspace.sharedWorkspace()._front = self.music
        vb = _vb("Install YouTube Music", clip_hands_free=True, target=self.music, prev=self.music)

        def fake_focus(pid):
            front = NSWorkspace.sharedWorkspace().frontmostApplication()
            return AX_TEXT if front is self.grok else AX_GROUP

        with mock.patch.object(V, "focused_element_info", side_effect=fake_focus), \
             mock.patch.object(brain, "classify", return_value={
                 "action": "escalate", "text": "Install YouTube Music",
             }), \
             mock.patch.object(V, "find_running_app", side_effect=lambda name: {
                 "Grok Bot": self.grok, "Music": self.music, "Claude": self.claude,
             }.get(name)):
            vb._handle_inner(_speech_audio())
        self.assertEqual(self.typed, ["Install YouTube Music"])
        self.assertEqual(self.entered, [])
        self.assertIn("Grok Bot", vb.did)
        self.assertTrue(self.grok.activated)

    def test_ordinary_prose_in_text_field_is_dictated(self):
        vb = _vb("please write this into the editor", clip_hands_free=True,
                 target=self.claude, prev=self.claude)
        with mock.patch.object(V, "focused_element_info", return_value=AX_TEXT), \
             mock.patch.object(brain, "classify", return_value={
                 "action": "dictate", "text": "please write this into the editor",
             }):
            vb._handle_inner(_speech_audio())
        self.assertEqual(self.typed, ["please write this into the editor"])
        self.assertIn("Claude", vb.did)
        self.assertFalse(self.grok.activated)

    def test_dictate_without_text_field_escalates_instead_of_failing_silently(self):
        NSWorkspace.sharedWorkspace()._front = self.music
        vb = _vb("hello there this is dictation", clip_hands_free=True,
                 target=self.music, prev=self.music)

        def fake_focus(pid):
            front = NSWorkspace.sharedWorkspace().frontmostApplication()
            return AX_TEXT if front is self.grok else AX_GROUP

        with mock.patch.object(V, "focused_element_info", side_effect=fake_focus), \
             mock.patch.object(brain, "classify", return_value={
                 "action": "dictate", "text": "hello there this is dictation",
             }), \
             mock.patch.object(V, "find_running_app", side_effect=lambda name: {
                 "Grok Bot": self.grok, "Music": self.music,
             }.get(name)):
            vb._handle_inner(_speech_audio())
        self.assertEqual(self.typed, ["hello there this is dictation"])
        self.assertEqual(self.entered, [])
        self.assertIn("Grok Bot", vb.did)

    def test_route_app_and_escalate_still_honor_send_it(self):
        vb = _vb("tell Claude hi, send it", clip_hands_free=True, target=self.claude, prev=self.claude)
        # Deterministic parse_app_route should catch this before the LLM.
        with mock.patch.object(V, "focused_element_info", return_value=AX_TEXT), \
             mock.patch.object(brain, "classify") as classify, \
             mock.patch.object(V, "find_running_app", return_value=self.claude):
            vb._handle_inner(_speech_audio())
        classify.assert_not_called()
        self.assertEqual(self.typed, ["hi"])
        self.assertEqual(self.entered, [True])

    def test_llm_route_app_honors_send_it(self):
        NSWorkspace.sharedWorkspace()._front = self.music
        vb = _vb("now tell Claude hi, send it", clip_hands_free=True, target=self.music, prev=self.music)
        # "now tell Claude hi" is usually caught by parse_app_route because "now" is a lead-in.
        # Force the LLM path with filler the regex misses.
        vb._transcribe = lambda _audio: "Good job, now tell Claude hi, send it"

        def fake_classify(text, text_field_focused=False, frontmost_app=""):
            self.assertNotIn("send it", text.lower())
            return {"action": "route_app", "app": "Claude", "text": "hi"}

        with mock.patch.object(V, "focused_element_info", return_value=AX_TEXT), \
             mock.patch.object(brain, "classify", side_effect=fake_classify), \
             mock.patch.object(V, "find_running_app", side_effect=lambda name: {
                 "Claude": self.claude, "Music": self.music,
             }.get(name)):
            vb._handle_inner(_speech_audio())
        self.assertEqual(self.typed, ["hi"])
        self.assertEqual(self.entered, [True])

    def test_missing_llm_falls_back_to_escalation_for_install(self):
        NSWorkspace.sharedWorkspace()._front = self.music
        vb = _vb("Install YouTube Music", clip_hands_free=True, target=self.music, prev=self.music)

        def fake_focus(pid):
            front = NSWorkspace.sharedWorkspace().frontmostApplication()
            return AX_TEXT if front is self.grok else AX_GROUP

        with mock.patch.object(V, "focused_element_info", side_effect=fake_focus), \
             mock.patch.object(brain, "classify", return_value=None), \
             mock.patch.object(V, "find_running_app", side_effect=lambda name: {
                 "Grok Bot": self.grok, "Music": self.music,
             }.get(name)):
            vb._handle_inner(_speech_audio())
        self.assertEqual(self.typed, ["Install YouTube Music"])
        self.assertEqual(self.entered, [])
        self.assertIn("Grok Bot", vb.did)

    def test_bare_send_it_presses_enter_without_llm(self):
        NSWorkspace.sharedWorkspace()._front = self.grok
        vb = _vb("Send it.", clip_hands_free=True, target=self.grok, prev=self.grok)
        with mock.patch.object(V, "focused_element_info", return_value=AX_TEXT), \
             mock.patch.object(brain, "classify") as classify, \
             mock.patch.object(V, "find_running_app", return_value=self.grok):
            vb._handle_inner(_speech_audio())
        classify.assert_not_called()
        self.assertEqual(self.typed, [])
        self.assertEqual(self.entered, [True])
        self.assertFalse(self.claude.activated)

    def test_ungrounded_open_app_does_not_switch_frontmost_grok_bot(self):
        NSWorkspace.sharedWorkspace()._front = self.grok
        vb = _vb("Okay, what is the title now?", clip_hands_free=True,
                 target=self.grok, prev=self.grok)
        with mock.patch.object(V, "focused_element_info", return_value=AX_TEXT), \
             mock.patch.object(brain, "classify", return_value={
                 "action": "open_app", "app": "Grok Bot",
             }), \
             mock.patch.object(V, "find_running_app", return_value=self.grok):
            vb._handle_inner(_speech_audio())
        self.assertEqual(self.typed, ["Okay, what is the title now?"])
        self.assertIn("Grok Bot", vb.did)
        self.assertFalse(self.finder.activated)

    def test_invented_route_text_does_not_replace_long_dictation(self):
        NSWorkspace.sharedWorkspace()._front = self.claude
        spoken = (
            "Hey, so let's meet you after lunch and go over the notes from yesterday "
            "before we send the draft to the team this afternoon"
        )
        vb = _vb(spoken, clip_hands_free=True, target=self.claude, prev=self.claude)
        with mock.patch.object(V, "focused_element_info", return_value=AX_TEXT), \
             mock.patch.object(brain, "classify", return_value={
                 "action": "route_app", "app": "Grok Bot", "text": "hi", "send": False,
             }):
            vb._handle_inner(_speech_audio())
        self.assertEqual(self.typed, [spoken])
        self.assertFalse(self.grok.activated)
        self.assertNotIn("hi", self.typed)

    def test_trailing_send_it_to_claude_routes_without_auto_enter(self):
        NSWorkspace.sharedWorkspace()._front = self.music
        spoken = "Please review the quarterly numbers and the launch plan, send it to Claude"
        vb = _vb(spoken, clip_hands_free=True, target=self.music, prev=self.music)
        with mock.patch.object(V, "focused_element_info", return_value=AX_TEXT), \
             mock.patch.object(brain, "classify") as classify, \
             mock.patch.object(V, "find_running_app", side_effect=lambda name: {
                 "Claude": self.claude, "Music": self.music, "Grok Bot": self.grok,
             }.get(name)):
            vb._handle_inner(_speech_audio())
        classify.assert_not_called()
        self.assertEqual(len(self.typed), 1)
        self.assertIn("quarterly numbers", self.typed[0])
        self.assertNotIn("send it to Claude", self.typed[0].lower())
        self.assertEqual(self.entered, [])
        self.assertTrue(self.claude.activated)

    def test_fast_volume_rule_skips_llm(self):
        vb = _vb("volume up", clip_hands_free=True, target=self.claude, prev=self.claude)
        with mock.patch.object(V.actions, "run", return_value="Volume up") as run, \
             mock.patch.object(brain, "classify") as classify, \
             mock.patch.object(V, "focused_element_info", return_value=AX_TEXT):
            vb._handle_inner(_speech_audio())
        classify.assert_not_called()
        run.assert_called()
        self.assertEqual(self.typed, [])


class OfflineConstraintTests(unittest.TestCase):
    def test_http_helper_refuses_non_loopback(self):
        with mock.patch.object(brain, "llm_base_url", return_value="http://example.com:8093"):
            with self.assertRaises(RuntimeError):
                brain._http_json("GET", "/health")

    def test_source_has_no_outbound_hosts_or_shell(self):
        for path in (brain.__file__, V.__file__, C.__file__):
            src = Path(path).read_text()
            self.assertNotIn("shell=True", src)
            self.assertNotIn("ollama", src.lower())
            self.assertNotIn("lm studio", src.lower())
        self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
        self.assertEqual(brain.llm_base_url(), f"http://127.0.0.1:{C.LLM_PORT}")


if __name__ == "__main__":
    unittest.main()
