"""Unit tests for the zero-LLM smart router, escalation, spoken feedback, and action hardening."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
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

import actions  # noqa: E402
import brain  # noqa: E402
import config as C  # noqa: E402
import voicebar as V  # noqa: E402

V._VOICEBAR_TEST_STUBS = True
C.DEBUG_LOG = False
C.SMART_ROUTER = True
C.SPEAK_FEEDBACK = True
C.ESCALATE_AUTO_SEND = False
C.LOCAL_LLM_ENABLED = False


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


AX_TEXT = {
    "role": "AXTextArea", "subrole": None, "editable": True,
    "value_settable": True, "error": None,
}
AX_GROUP = {
    "role": "AXGroup", "subrole": None, "editable": False,
    "value_settable": False, "error": None,
}


class LocalRuleTests(unittest.TestCase):
    def test_volume_scroll_key_search_url_quit(self):
        self.assertEqual(brain.rules("volume up")["action"], "volume")
        self.assertEqual(brain.rules("turn the volume down")["dir"], "down")
        self.assertEqual(brain.rules("mute")["dir"], "mute")
        self.assertEqual(brain.rules("scroll down")["dir"], "down")
        self.assertEqual(brain.rules("press escape")["key"], "escape")
        self.assertEqual(brain.rules("hit up arrow")["key"], "up")
        search = brain.rules("search youtube for rain sounds")
        self.assertEqual(search["action"], "search")
        self.assertEqual(search["site"], "youtube")
        self.assertIn("rain", search["q"])
        url = brain.rules("open example.com")
        self.assertEqual(url["action"], "open_url")
        self.assertTrue(url["url"].startswith("https://"))
        self.assertEqual(brain.rules("quit Music")["action"], "quit_app")

    def test_ordinary_dictation_is_not_a_local_rule(self):
        for text in (
            "please write this into the editor",
            "open the notes I wrote today",
            "search the document for typos",
            "the meeting is at 3",
            "Install YouTube Music",
        ):
            self.assertIsNone(brain.rules(text), text)

    def test_install_youtube_music_looks_like_assistant_request(self):
        self.assertTrue(brain.looks_like_assistant_request("Install YouTube Music"))
        self.assertTrue(brain.looks_like_assistant_request("Check my calendar"))
        self.assertTrue(brain.looks_like_assistant_request("Fix the bug in the router"))
        self.assertTrue(brain.looks_like_assistant_request("Draft an email to Sam"))
        self.assertTrue(brain.looks_like_assistant_request("What's the weather?"))
        self.assertFalse(brain.looks_like_assistant_request("please write this into the editor"))
        self.assertFalse(brain.looks_like_assistant_request("open the notes I wrote today"))

    def test_plan_stays_rules_only_and_classify_is_loopback(self):
        planned = brain.plan("Install YouTube Music")
        self.assertEqual(planned["action"], "escalate")
        src = Path(brain.__file__).read_text()
        self.assertIn("/v1/chat/completions", src)
        self.assertIn("127.0.0.1", src)
        self.assertNotIn("0.0.0.0", src)
        self.assertNotIn("shell=True", src)
        argv = brain.llama_server_argv("/tmp/llama-server")
        self.assertEqual(argv[argv.index("--host") + 1], "127.0.0.1")
        self.assertEqual(argv[argv.index("--port") + 1], str(C.LLM_PORT))
        self.assertIn("-c", argv)
        self.assertIn(argv[argv.index("-c") + 1], ("1024", "2048"))
        self.assertEqual(argv[argv.index("-np") + 1], "1")
        self.assertEqual(argv[argv.index("-ngl") + 1], "99")
        self.assertIn("--jinja", argv)
        self.assertIn("--chat-template-kwargs", argv)
        self.assertIn('{"enable_thinking":false}', argv)


class UrlAndAppleScriptHardeningTests(unittest.TestCase):
    def test_rejects_non_http_urls(self):
        self.assertFalse(brain.is_safe_http_url("file:///etc/passwd"))
        self.assertFalse(brain.is_safe_http_url("javascript:alert(1)"))
        self.assertFalse(brain.is_safe_http_url("https://example.com/foo bar"))
        self.assertTrue(brain.is_safe_http_url("https://example.com/path"))
        ok, msg = actions.open_url("file:///tmp/x")
        self.assertFalse(ok)
        self.assertIn("Blocked", msg)

    def test_open_url_uses_argv_and_never_shell(self):
        fake = mock.Mock(returncode=0, stderr="")
        with mock.patch.object(actions.subprocess, "run", return_value=fake) as run:
            ok, _ = actions.open_url("https://example.com")
        self.assertTrue(ok)
        self.assertEqual(run.call_args[0][0], ["/usr/bin/open", "https://example.com"])
        self.assertFalse(run.call_args.kwargs.get("shell", False))

    def test_quit_and_confirm_pass_speech_as_argv(self):
        fake = mock.Mock(returncode=0, stdout="Do it", stderr="")
        with mock.patch.object(actions.subprocess, "run", return_value=fake) as run:
            actions.confirm('quit "Music" & rm -rf')
            actions.quit_app("Music")
        for call in run.call_args_list:
            cmd = call[0][0]
            self.assertEqual(cmd[0], "/usr/bin/osascript")
            self.assertIn("--", cmd)
            joined = " ".join(cmd)
            self.assertIn("on run argv", joined)
            self.assertFalse(call.kwargs.get("shell", False))
        confirm_cmd = run.call_args_list[0][0][0]
        self.assertEqual(confirm_cmd[-1], 'quit "Music" & rm -rf')
        self.assertNotIn('quit "Music"', " ".join(confirm_cmd[:-1]))

    def test_actions_source_never_uses_shell_or_interpolated_keystroke(self):
        src = Path(actions.__file__).read_text()
        self.assertNotIn("shell=True", src)
        self.assertNotIn("keystroke", src)
        voicebar_src = Path(V.__file__).read_text()
        self.assertNotIn("shell=True", voicebar_src)
        self.assertIn("brain.classify", voicebar_src)
        self.assertIn("brain.shutdown_llm", voicebar_src)

    def test_risky_and_quit_need_confirmation(self):
        self.assertTrue(actions.needs_confirmation("quit Music", "quit_app"))
        self.assertTrue(actions.needs_confirmation("please delete that", "key"))
        self.assertFalse(actions.needs_confirmation("volume up", "volume"))


class EscalationHandleTests(unittest.TestCase):
    def setUp(self):
        self.music = FakeApp("Music", 7, policy=0)
        self.grok = FakeApp("Grok Bot", 99, policy=0)
        self.claude = FakeApp("Claude", 11, policy=0)
        NSWorkspace.sharedWorkspace()._front = self.music
        NSWorkspace.sharedWorkspace()._apps = [self.music, self.grok, self.claude]
        self.typed = []
        self.spoken = []
        self.entered = []
        self.patches = [
            mock.patch.object(V, "type_text", side_effect=lambda t: self.typed.append(t)),
            mock.patch.object(V, "press_enter", side_effect=lambda: self.entered.append(True)),
            mock.patch.object(V, "wait_modifiers_released", return_value=[]),
            mock.patch.object(V, "speak_feedback", side_effect=lambda t: self.spoken.append(t)),
            mock.patch.object(V, "discover_installed_apps", return_value=[
                {"name": "Music", "spoken": ["Music"], "path": "/System/Applications/Music.app"},
                {"name": "Grok Bot", "spoken": ["Grok Bot"], "path": "/Applications/Grok Bot.app"},
                {"name": "Claude", "spoken": ["Claude"], "path": "/Applications/Claude.app"},
            ]),
            mock.patch.object(V.time, "sleep", return_value=None),
            mock.patch.object(C, "LOCAL_LLM_ENABLED", False),
            mock.patch.object(brain, "classify", return_value=None),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def test_install_youtube_music_escalates_to_grok_bot_without_enter(self):
        vb = _vb("Install YouTube Music", hands_free=True, clip_hands_free=True,
                 target=self.music, prev=self.music)
        focus = {"pid": None}

        def fake_focus(pid):
            # Music is on AXGroup; after activation Grok Bot has a text field.
            front = NSWorkspace.sharedWorkspace().frontmostApplication()
            if front is self.grok:
                return AX_TEXT
            return AX_GROUP

        with mock.patch.object(V, "focused_element_info", side_effect=fake_focus), \
             mock.patch.object(V, "running_gui_apps", return_value=[self.music, self.grok, self.claude]), \
             mock.patch.object(V, "frontmost_app", side_effect=lambda: NSWorkspace.sharedWorkspace().frontmostApplication()), \
             mock.patch.object(V, "find_running_app", side_effect=lambda name: {
                 "Grok Bot": self.grok, "Claude": self.claude, "Music": self.music,
             }.get(name)):
            vb._handle_inner(_speech_audio())
        self.assertEqual(self.typed, ["Install YouTube Music"])
        self.assertEqual(self.entered, [])
        self.assertIn("Grok Bot", vb.did)
        self.assertTrue(any("Grok Bot" in s or "Asking" in s for s in self.spoken))
        self.assertTrue(self.grok.activated)

    def test_escalation_presses_enter_only_after_send_it(self):
        vb = _vb("Install YouTube Music, send it", clip_hands_free=True,
                 target=self.music, prev=self.music)

        def fake_focus(pid):
            front = NSWorkspace.sharedWorkspace().frontmostApplication()
            return AX_TEXT if front is self.grok else AX_GROUP

        with mock.patch.object(V, "focused_element_info", side_effect=fake_focus), \
             mock.patch.object(V, "running_gui_apps", return_value=[self.music, self.grok]), \
             mock.patch.object(V, "frontmost_app", side_effect=lambda: NSWorkspace.sharedWorkspace().frontmostApplication()), \
             mock.patch.object(V, "find_running_app", side_effect=lambda name: {
                 "Grok Bot": self.grok, "Music": self.music,
             }.get(name)):
            vb._handle_inner(_speech_audio())
        self.assertEqual(self.typed, ["Install YouTube Music"])
        self.assertEqual(self.entered, [True])

    def test_falls_back_to_claude_when_grok_bot_missing(self):
        NSWorkspace.sharedWorkspace()._apps = [self.music, self.claude]
        vb = _vb("Check my calendar", clip_hands_free=True, target=self.music, prev=self.music)

        def fake_focus(pid):
            front = NSWorkspace.sharedWorkspace().frontmostApplication()
            return AX_TEXT if front is self.claude else AX_GROUP

        with mock.patch.object(V, "focused_element_info", side_effect=fake_focus), \
             mock.patch.object(V, "running_gui_apps", return_value=[self.music, self.claude]), \
             mock.patch.object(V, "frontmost_app", side_effect=lambda: NSWorkspace.sharedWorkspace().frontmostApplication()), \
             mock.patch.object(V, "find_running_app", side_effect=lambda name: {
                 "Claude": self.claude, "Music": self.music,
             }.get(name)), \
             mock.patch.object(V, "installed_app_path", side_effect=lambda name, installed=None: (
                 "/Applications/Claude.app" if name == "Claude" else None
             )), \
             mock.patch.object(C, "ESCALATE_APP", "Grok Bot"):
            vb._handle_inner(_speech_audio())
        self.assertEqual(self.typed, ["Check my calendar"])
        self.assertEqual(self.entered, [])
        self.assertIn("Claude", vb.did)

    def test_dictation_into_text_field_is_not_escalated(self):
        NSWorkspace.sharedWorkspace()._front = self.claude
        vb = _vb("please write this into the editor", clip_hands_free=True,
                 target=self.claude, prev=self.claude)
        with mock.patch.object(V, "focused_element_info", return_value=AX_TEXT), \
             mock.patch.object(V, "running_gui_apps", return_value=[self.claude]), \
             mock.patch.object(V, "frontmost_app", return_value=self.claude):
            vb._handle_inner(_speech_audio())
        self.assertEqual(self.typed, ["please write this into the editor"])
        self.assertIn("Claude", vb.did)
        self.assertFalse(self.grok.activated)

    def test_open_notes_i_wrote_stays_dictation_in_text_field(self):
        NSWorkspace.sharedWorkspace()._front = self.claude
        vb = _vb("open the notes I wrote today", clip_hands_free=True,
                 target=self.claude, prev=self.claude)
        with mock.patch.object(V, "focused_element_info", return_value=AX_TEXT), \
             mock.patch.object(V, "running_gui_apps", return_value=[self.claude]), \
             mock.patch.object(V, "frontmost_app", return_value=self.claude), \
             mock.patch.object(brain.subprocess, "Popen") as popen:
            vb._handle_inner(_speech_audio())
        popen.assert_not_called()
        self.assertEqual(self.typed, ["open the notes I wrote today"])

    def test_axgroup_without_command_still_escalates_instead_of_silent_fail(self):
        vb = _vb("hello there this is dictation", clip_hands_free=True,
                 target=self.music, prev=self.music)

        def fake_focus(pid):
            front = NSWorkspace.sharedWorkspace().frontmostApplication()
            return AX_TEXT if front is self.grok else AX_GROUP

        with mock.patch.object(V, "focused_element_info", side_effect=fake_focus), \
             mock.patch.object(V, "running_gui_apps", return_value=[self.music, self.grok]), \
             mock.patch.object(V, "frontmost_app", side_effect=lambda: NSWorkspace.sharedWorkspace().frontmostApplication()), \
             mock.patch.object(V, "find_running_app", side_effect=lambda name: {
                 "Grok Bot": self.grok, "Music": self.music,
             }.get(name)):
            vb._handle_inner(_speech_audio())
        self.assertEqual(self.typed, ["hello there this is dictation"])
        self.assertEqual(self.entered, [])
        self.assertIn("Grok Bot", vb.did)

    def test_local_volume_rule_runs_without_escalation(self):
        vb = _vb("volume up", clip_hands_free=True, target=self.music, prev=self.music)
        with mock.patch.object(actions, "run", return_value="Volume up") as run, \
             mock.patch.object(V, "focused_element_info", return_value=AX_GROUP), \
             mock.patch.object(V, "running_gui_apps", return_value=[self.music]), \
             mock.patch.object(V, "frontmost_app", return_value=self.music):
            vb._handle_inner(_speech_audio())
        run.assert_called()
        self.assertEqual(run.call_args[0][0]["action"], "volume")
        self.assertEqual(self.typed, [])
        self.assertFalse(self.grok.activated)
        self.assertTrue(any("Volume" in s for s in self.spoken))

    def test_local_llm_disabled_does_not_spawn_during_escalation(self):
        vb = _vb("Install YouTube Music", clip_hands_free=True, target=self.music, prev=self.music)

        def fake_focus(pid):
            front = NSWorkspace.sharedWorkspace().frontmostApplication()
            return AX_TEXT if front is self.grok else AX_GROUP

        with mock.patch.object(C, "LOCAL_LLM_ENABLED", False), \
             mock.patch.object(V, "focused_element_info", side_effect=fake_focus), \
             mock.patch.object(V, "running_gui_apps", return_value=[self.music, self.grok]), \
             mock.patch.object(V, "frontmost_app", side_effect=lambda: NSWorkspace.sharedWorkspace().frontmostApplication()), \
             mock.patch.object(V, "find_running_app", side_effect=lambda name: {
                 "Grok Bot": self.grok, "Music": self.music,
             }.get(name)), \
             mock.patch.object(brain.subprocess, "Popen") as popen:
            vb._handle_inner(_speech_audio())
        popen.assert_not_called()
        self.assertEqual(self.typed, ["Install YouTube Music"])


class SpokenFeedbackAndHandsFreeTests(unittest.TestCase):
    def test_speak_feedback_sets_speaking_flag_until_say_returns(self):
        seen = []

        def fake_say(text):
            seen.append(V.is_speaking())
            return None

        with mock.patch.object(V.actions, "say", side_effect=fake_say):
            V.speak_feedback("Asking Grok Bot.")
        self.assertEqual(seen, [True])
        self.assertFalse(V.is_speaking())

    def test_start_skips_while_speaking(self):
        vb = V.Voicebar.__new__(V.Voicebar)
        vb.hands_free = True
        vb.busy = False
        vb.capped = False
        vb.stream = None
        vb.stt = object()
        vb.state_lock = threading.Lock()
        vb.status = ""
        with mock.patch.object(V, "is_speaking", return_value=True), \
             mock.patch.object(V, "frontmost_app", return_value=None), \
             mock.patch.object(V, "dlog") as dlog:
            V.Voicebar.start(vb)
        self.assertIsNone(vb.stream)
        self.assertTrue(any("spoken feedback" in str(c) for c in dlog.call_args_list))

    def test_hands_free_clears_record_cap_instead_of_stalling(self):
        vb = V.Voicebar.__new__(V.Voicebar)
        vb.hands_free = True
        vb.busy = False
        vb.capped = True
        vb.stream = None
        vb.stt = object()
        vb.hotkey_held = False
        vb.state_lock = threading.Lock()
        vb.prev_app = None
        vb.target_app = None
        vb.clip_hands_free = False
        vb.frames_lock = threading.Lock()
        vb.status = ""
        vb.heard = ""
        vb.did = ""
        started = {}

        class FakeStream:
            def start(self):
                started["ok"] = True

        with mock.patch.object(V, "is_speaking", return_value=False), \
             mock.patch.object(V, "frontmost_app", return_value=None), \
             mock.patch.object(V, "is_regular_gui_app", return_value=False), \
             mock.patch.object(V.sd, "InputStream", return_value=FakeStream()), \
             mock.patch.object(V.threading, "Thread"):
            V.Voicebar.start(vb)
        self.assertFalse(vb.capped)
        self.assertTrue(started.get("ok"))
        self.assertIsNotNone(vb.stream)

    def test_finish_and_handle_clears_busy_if_handle_never_runs(self):
        vb = V.Voicebar.__new__(V.Voicebar)
        vb.busy = True
        vb.state_lock = threading.Lock()
        vb.status = ""
        stream = mock.Mock()
        with mock.patch.object(V.time, "sleep", return_value=None), \
             mock.patch.object(vb, "_audio", side_effect=RuntimeError("boom")), \
             mock.patch.object(V, "dlog"):
            V.Voicebar._finish_and_handle(vb, stream)
        self.assertFalse(vb.busy)

    def test_speak_feedback_disabled_does_not_call_say(self):
        with mock.patch.object(C, "SPEAK_FEEDBACK", False), \
             mock.patch.object(V.actions, "say") as say:
            V.speak_feedback("hello")
        say.assert_not_called()


class OfflineAndLifecycleTests(unittest.TestCase):
    def test_offline_flags_and_local_llm_config(self):
        self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
        self.assertEqual(os.environ.get("HF_HUB_DISABLE_TELEMETRY"), "1")
        src = Path(C.__file__).read_text()
        self.assertIn("DEBUG_LOG = False", src)
        self.assertIn("SMART_ROUTER = True", src)
        self.assertIn("LOCAL_LLM_ENABLED = True", src)
        self.assertIn("LLM_PORT = 8093", src)
        self.assertIn("Qwen3.5-0.8B-Q4_K_M.gguf", src)
        self.assertIn("LLM_IDLE_UNLOAD_S = 300", src)
        self.assertIn('ESCALATE_APP = "Grok Bot"', src)
        self.assertIn("ESCALATE_AUTO_SEND = False", src)
        self.assertIn("SPEAK_FEEDBACK = True", src)
        self.assertEqual(brain.LLM_HOST, "127.0.0.1")
        self.assertTrue(str(C.LLM_GGUF).endswith("Qwen3.5-0.8B-Q4_K_M.gguf"))

    def test_setup_does_not_require_llama_server(self):
        src = Path(ROOT / "setup.sh").read_text()
        self.assertNotIn("llama-server", src)
        self.assertNotIn("gguf", src.lower())
        self.assertNotIn("ollama", src.lower())

    def test_brain_has_idle_unloader_and_clean_teardown(self):
        self.assertTrue(hasattr(brain, "idle_unloader"))
        self.assertTrue(hasattr(brain, "shutdown_llm"))
        self.assertTrue(hasattr(brain, "_proc"))
        src = Path(V.__file__).read_text()
        self.assertIn("brain.shutdown_llm", src)
        self.assertIn("atexit.register", src)
        self.assertIn("is_speaking()", src)
        brain_src = Path(brain.__file__).read_text()
        self.assertIn("stdout=subprocess.DEVNULL", brain_src)
        self.assertIn("stderr=subprocess.DEVNULL", brain_src)
        self.assertIn("proc.terminate()", brain_src)
        self.assertIn("proc.kill()", brain_src)


if __name__ == "__main__":
    unittest.main()
