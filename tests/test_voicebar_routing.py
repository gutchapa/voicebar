"""Unit tests for spoken routing, app discovery/launch, and Hands-free focus guards."""
from __future__ import annotations

import os
import plistlib
import subprocess
import sys
import tempfile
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

import config as C  # noqa: E402
import voicebar as V  # noqa: E402

V._VOICEBAR_TEST_STUBS = True
C.DEBUG_LOG = False
C.LOCAL_LLM_ENABLED = False


LIVE_OPEN_CLOCK = (
    "Hello, can you open the clock app? Papa, you talk to AI, isn't you want to "
    "talk to your daughter? So mean So mean"
)
TELEFONMIERS_LOOP = ", ".join(["Telefonmiers"] * 45)


def _write_app(root: Path, stem: str, display: str | None = None) -> Path:
    bundle = root / f"{stem}.app"
    info = bundle / "Contents"
    info.mkdir(parents=True)
    payload = {"CFBundleName": display or stem, "CFBundleDisplayName": display or stem}
    with open(info / "Info.plist", "wb") as f:
        plistlib.dump(payload, f)
    return bundle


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


class ParseAppRouteTests(unittest.TestCase):
    names = ["Claude", "Grok Bot", "Clock", "Notes"]

    def parse(self, text, names=None):
        return V.parse_app_route(text, names if names is not None else self.names, installed=[])

    def test_live_open_clock_with_leadin_wrapper_and_trailing_chatter(self):
        app, msg, kind = self.parse(LIVE_OPEN_CLOCK)
        self.assertEqual((app, msg, kind), ("Clock", "", "switch"))

    def test_hello_can_you_open_the_clock_app(self):
        self.assertEqual(self.parse("Hello, can you open the clock app?"), ("Clock", "", "switch"))

    def test_app_wrapper_before_name(self):
        self.assertEqual(self.parse("Hello, can you open the app clock?"), ("Clock", "", "switch"))
        self.assertEqual(self.parse("open the app clock"), ("Clock", "", "switch"))
        self.assertEqual(self.parse("open app clock"), ("Clock", "", "switch"))
        self.assertEqual(self.parse("Can you open the application clock?"), ("Clock", "", "switch"))
        app, msg, send, kind = V.route_from_transcript(
            "tell the app claude hi, send it", self.names, "send it", installed=[]
        )
        self.assertEqual((app, msg, send, kind), ("Claude", "hi", True, "message"))

    def test_app_wrapper_before_name_does_not_steal_dictation(self):
        for text in (
            "open the app I downloaded yesterday",
            "the app clock is useful",
            "please open the app and wait",
        ):
            app, body, kind = self.parse(text)
            self.assertIsNone(app, text)
            self.assertEqual(kind, None, text)
            self.assertEqual(body, text)

    def test_please_tell_claude_hi_send_it(self):
        app, msg, send, kind = V.route_from_transcript(
            "Please tell Claude hi, send it", self.names, "send it", installed=[]
        )
        self.assertEqual((app, msg, send, kind), ("Claude", "hi", True, "message"))

    def test_leadins_and_wrappers(self):
        cases = [
            ("hey open Clock", "Clock"),
            ("hi, launch the calculator app", "Calculator"),
            ("please start Calendar", "Calendar"),
            ("Voicebar, open System Settings", "System Settings"),
            ("could you open the Notes application", "Notes"),
            ("would you switch to Claude", "Claude"),
            ("can you please open the clock app", "Clock"),
        ]
        for text, expected in cases:
            app, msg, kind = self.parse(text, self.names + ["Calculator", "Calendar", "System Settings"])
            self.assertEqual((app, msg, kind), (expected, "", "switch"), text)

    def test_tell_keeps_trailing_speech_as_message(self):
        app, msg, kind = self.parse("Please tell Claude hi, and then we can go")
        self.assertEqual(app, "Claude")
        self.assertEqual(kind, "message")
        self.assertIn("hi", msg)
        self.assertIn("then we can go", msg)

    def test_open_notes_i_wrote_is_dictation(self):
        self.assertEqual(self.parse("open the notes I wrote today"), (None, "open the notes I wrote today", None))

    def test_existing_required_phrases(self):
        self.assertEqual(self.parse("tell Claude hi")[:3], ("Claude", "hi", "message"))
        self.assertEqual(self.parse("switch to Claude"), ("Claude", "", "switch"))
        app, msg, send, kind = V.route_from_transcript(
            "send a message to Grok Bot check the logs and send it",
            self.names, "send it", installed=[],
        )
        self.assertEqual(app, "Grok Bot")
        self.assertEqual(kind, "message")
        self.assertTrue(send)
        self.assertIn("check the logs", msg)

    def test_negatives_stay_dictation(self):
        for text in (
            "Claude is great",
            "I told Claude hi",
            "open the door",
            "Send it",
            "tell someone something",
            "the clock app is useful",
        ):
            app, body, kind = self.parse(text)
            self.assertIsNone(app, text)
            self.assertEqual(kind, None, text)
            self.assertEqual(body, text)

    def test_clock_from_aliases_without_running_apps(self):
        app, msg, kind = V.parse_app_route("open the clock app", (), installed=[])
        self.assertEqual((app, msg, kind), ("Clock", "", "switch"))

    def test_discovered_app_name_without_alias(self):
        installed = [{"name": "Pages", "spoken": ["Pages"], "path": "/Applications/Pages.app"}]
        app, msg, kind = V.parse_app_route("open the Pages app", (), installed=installed)
        self.assertEqual((app, msg, kind), ("Pages", "", "switch"))

    def test_open_apple_music_aliases(self):
        self.assertEqual(self.parse("Open Apple Music"), ("Music", "", "switch"))
        self.assertEqual(self.parse("Open Apple Music app"), ("Music", "", "switch"))
        self.assertEqual(self.parse("Open Apple Music app."), ("Music", "", "switch"))
        installed = [{"name": "Music", "spoken": ["Music"], "path": "/System/Applications/Music.app"}]
        app, msg, kind = V.parse_app_route("Open Apple Music", (), installed=installed)
        self.assertEqual((app, msg, kind), ("Music", "", "switch"))

    def test_common_apple_and_office_aliases(self):
        cases = [
            ("open apple notes", "Notes"),
            ("open apple mail", "Mail"),
            ("open apple maps", "Maps"),
            ("open apple tv", "TV"),
            ("open apple books", "Books"),
            ("open apple podcasts", "Podcasts"),
            ("open settings", "System Settings"),
            ("open system preferences", "System Settings"),
            ("open word", "Microsoft Word"),
            ("open excel", "Microsoft Excel"),
            ("open powerpoint", "Microsoft PowerPoint"),
            ("open chrome", "Google Chrome"),
        ]
        for text, expected in cases:
            app, msg, kind = self.parse(text)
            self.assertEqual((app, msg, kind), (expected, "", "switch"), text)

    def test_say_message_to_app_word_order(self):
        self.assertEqual(self.parse("Say hi to Claude"), ("Claude", "hi", "message"))
        app, msg, send, kind = V.route_from_transcript(
            "Say hi to Claude, send it", self.names, "send it", installed=[]
        )
        self.assertEqual((app, msg, send, kind), ("Claude", "hi", True, "message"))
        self.assertEqual(self.parse("Send good morning to Claude"), ("Claude", "good morning", "message"))
        self.assertEqual(self.parse("Write hello in Notes"), ("Notes", "hello", "message"))
        self.assertEqual(self.parse("type hello into Claude"), ("Claude", "hello", "message"))

    def test_trailing_send_it_to_known_app(self):
        names = self.names + ["Claude"]
        app, body, send, kind = V.route_from_transcript(
            "Please review the quarterly numbers and the launch plan, send it to Claude",
            names, "send it", installed=[],
        )
        self.assertEqual(app, "Claude")
        self.assertEqual(kind, "message")
        self.assertFalse(send)
        self.assertIn("quarterly numbers", body)
        self.assertNotIn("send it to Claude", body.lower())
        app, body, send, kind = V.route_from_transcript(
            "Please review the quarterly numbers, send it to Claude Brock",
            names, "send it", installed=[],
        )
        self.assertEqual((app, kind, send), ("Claude", "message", False))
        self.assertIn("quarterly numbers", body)
        app, body, send, kind = V.route_from_transcript(
            "Please review the quarterly numbers, send to Claude",
            names, "send it", installed=[],
        )
        self.assertEqual((app, kind, send), ("Claude", "message", False))
        app, body, kind = V.parse_trailing_app_route(
            "hello there send it to mom", names, installed=[]
        )
        self.assertIsNone(app)
        app, body, kind = V.parse_trailing_app_route(
            "I will send it to Claude tomorrow", names, installed=[]
        )
        self.assertIsNone(app)

    def test_say_message_to_person_stays_dictation(self):
        for text in (
            "Say hi to mom",
            "Say hi to mom, send it",
            "Send good morning to the team",
            "Write hello in the notebook",
        ):
            body, send = V.split_send_command(text, "send it")
            app, msg, kind = self.parse(body if send else text)
            self.assertIsNone(app, text)
            self.assertEqual(kind, None, text)


class DiscoveryAndLaunchTests(unittest.TestCase):
    def test_discovers_clock_calculator_and_nested_apps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            system = root / "SystemApps"
            nested = root / "Applications" / "Utilities"
            system.mkdir()
            nested.mkdir(parents=True)
            clock = _write_app(system, "Clock")
            calc = _write_app(system, "Calculator")
            helper = _write_app(nested, "Activity Monitor")
            found = V.discover_installed_apps([str(system), str(root / "Applications")])
            names = {item["name"] for item in found}
            self.assertEqual(names, {"Clock", "Calculator", "Activity Monitor"})
            self.assertEqual(V.installed_app_path("clock", found), str(clock))
            self.assertEqual(V.installed_app_path("Calculator", found), str(calc))
            self.assertEqual(V.installed_app_path("Activity Monitor", found), str(helper))

    def test_launch_uses_open_argv_and_never_shell(self):
        installed = [{"name": "Clock", "spoken": ["Clock"], "path": "/System/Applications/Clock.app"}]
        fake = mock.Mock(returncode=0, stderr=b"")
        with mock.patch.object(V.subprocess, "run", return_value=fake) as run:
            ok = V.launch_installed_app("Clock", installed=installed)
        self.assertTrue(ok)
        args, kwargs = run.call_args
        self.assertEqual(args[0], ["/usr/bin/open", "/System/Applications/Clock.app"])
        self.assertFalse(kwargs.get("shell", False))
        self.assertNotIn("shell", kwargs)

    def test_launch_falls_back_to_open_dash_a(self):
        fake = mock.Mock(returncode=0, stderr=b"")
        with mock.patch.object(V.subprocess, "run", return_value=fake) as run:
            self.assertTrue(V.launch_installed_app("Clock", installed=[]))
        self.assertEqual(run.call_args[0][0], ["/usr/bin/open", "-a", "Clock"])
        self.assertIs(run.call_args.kwargs.get("shell", False), False)

    def test_launch_source_never_uses_shell_true(self):
        src = Path(V.__file__).read_text()
        self.assertNotIn("shell=True", src)
        self.assertIn('OPEN_BIN = "/usr/bin/open"', src)


class FocusGuardTests(unittest.TestCase):
    def test_focus_allows_text_and_rejects_window(self):
        self.assertTrue(V.focus_allows_typing({"role": "AXTextArea", "subrole": None, "editable": True,
                                               "value_settable": True}))
        self.assertFalse(V.focus_allows_typing({"role": "AXWindow", "subrole": None, "editable": False,
                                                "value_settable": False}))
        self.assertTrue(V.focus_allows_typing({"role": None, "subrole": None, "editable": None,
                                               "value_settable": None}))

    def test_accessory_app_is_not_regular(self):
        accessory = FakeApp("Vegaflow", 67660, policy=1)
        editor = FakeApp("Claude", 11, policy=0)
        voicebar = FakeApp("Voicebar", os.getpid(), policy=1)
        self.assertFalse(V.is_regular_gui_app(accessory))
        self.assertTrue(V.is_regular_gui_app(editor))
        self.assertFalse(V.is_regular_gui_app(voicebar))

    def test_toggle_hands_free_sets_flag_false_before_stop(self):
        vb = V.Voicebar.__new__(V.Voicebar)
        vb.hands_free = True
        vb.stream = object()
        vb.heard_speech = True
        vb.clip_hands_free = True
        vb.status = ""
        stopped = {}

        def fake_stop():
            stopped["hands_free"] = vb.hands_free
            stopped["clip_hands_free"] = vb.clip_hands_free

        vb.stop = fake_stop
        vb.stop_quiet = lambda: None
        V.Voicebar.toggle_hands_free(vb)
        self.assertFalse(vb.hands_free)
        self.assertTrue(vb.clip_hands_free)
        self.assertFalse(stopped["hands_free"])
        self.assertTrue(stopped["clip_hands_free"])


class HandleRoutingTests(unittest.TestCase):
    def setUp(self):
        self.clock = FakeApp("Clock", 42, policy=0)
        self.claude = FakeApp("Claude", 11, policy=0)
        self.vega = FakeApp("Vegaflow", 67660, policy=1)
        self.voice = FakeApp("Voicebar", os.getpid(), policy=1)
        NSWorkspace.sharedWorkspace()._front = self.claude
        NSWorkspace.sharedWorkspace()._apps = [self.claude]
        self.typed = []
        self.launched = []

        self.patches = [
            mock.patch.object(V, "type_text", side_effect=lambda t: self.typed.append(t)),
            mock.patch.object(V, "press_enter"),
            mock.patch.object(V, "wait_modifiers_released", return_value=[]),
            mock.patch.object(V, "focused_element_info", return_value={
                "role": "AXTextArea", "subrole": None, "editable": True,
                "value_settable": True, "error": None,
            }),
            mock.patch.object(V, "discover_installed_apps", return_value=[
                {"name": "Clock", "spoken": ["Clock"], "path": "/System/Applications/Clock.app"},
                {"name": "Claude", "spoken": ["Claude"], "path": "/Applications/Claude.app"},
            ]),
            mock.patch.object(V.time, "sleep", return_value=None),
            mock.patch.object(C, "LOCAL_LLM_ENABLED", False),
        ]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

    def test_open_clock_launches_when_not_running(self):
        NSWorkspace.sharedWorkspace()._apps = []
        NSWorkspace.sharedWorkspace()._front = self.voice

        def fake_launch(name, installed=None):
            self.launched.append(name)
            NSWorkspace.sharedWorkspace()._apps = [self.clock]
            NSWorkspace.sharedWorkspace()._front = self.clock
            return True

        vb = _vb(LIVE_OPEN_CLOCK, hands_free=False, clip_hands_free=True, target=self.vega, prev=self.claude)
        with mock.patch.object(V, "launch_installed_app", side_effect=fake_launch), \
             mock.patch.object(V, "wait_for_running_app", side_effect=lambda name, timeout=0: self.clock), \
             mock.patch.object(V, "find_running_app", side_effect=lambda name: self.clock if self.launched else None), \
             mock.patch.object(V, "running_gui_apps", return_value=[]):
            vb._handle_inner(_speech_audio())
        self.assertEqual(self.launched, ["Clock"])
        self.assertEqual(self.typed, [])
        self.assertIn("Clock", vb.did)
        self.assertTrue(vb.status.startswith("Opened") or "Clock" in vb.status)

    def test_tell_closed_claude_launches_then_types(self):
        def fake_launch(name, installed=None):
            self.launched.append(name)
            NSWorkspace.sharedWorkspace()._apps = [self.claude]
            NSWorkspace.sharedWorkspace()._front = self.claude
            return True

        vb = _vb("Please tell Claude hi, send it", clip_hands_free=True)
        with mock.patch.object(V, "launch_installed_app", side_effect=fake_launch), \
             mock.patch.object(V, "wait_for_running_app", return_value=self.claude), \
             mock.patch.object(V, "find_running_app", side_effect=lambda name: self.claude if self.launched else None), \
             mock.patch.object(V, "running_gui_apps", return_value=[]):
            vb._handle_inner(_speech_audio())
        self.assertEqual(self.launched, ["Claude"])
        self.assertEqual(self.typed, ["hi"])
        V.press_enter.assert_called()

    def test_hands_free_off_still_applies_ax_guard(self):
        NSWorkspace.sharedWorkspace()._front = self.claude
        vb = _vb("hello there this is dictation", hands_free=False, clip_hands_free=True,
                 target=self.claude, prev=self.claude)
        with mock.patch.object(V, "focused_element_info", return_value={
            "role": "AXWindow", "subrole": None, "editable": False,
            "value_settable": False, "error": None,
        }), mock.patch.object(V, "running_gui_apps", return_value=[self.claude]):
            vb._handle_inner(_speech_audio())
        self.assertEqual(self.typed, [])
        self.assertTrue(
            "not a text field" in (vb.did or "")
            or "Escalat" in (vb.did or "")
            or "Asked" in (vb.status or "")
            or "Click" in (vb.status or "")
        )

    def test_hands_free_off_does_not_type_into_accessory_vegaflow(self):
        NSWorkspace.sharedWorkspace()._front = self.voice
        vb = _vb(LIVE_OPEN_CLOCK.replace("open the clock app", "just dictating this sentence"),
                 hands_free=False, clip_hands_free=True, target=self.vega, prev=self.vega)
        with mock.patch.object(V, "running_gui_apps", return_value=[]), \
             mock.patch.object(V, "frontmost_app", return_value=self.voice):
            vb._handle_inner(_speech_audio())
        self.assertEqual(self.typed, [])
        self.assertTrue(
            "Click a text field" in (vb.status or "")
            or "accessory" in (vb.did or "").lower()
            or "regular app" in (vb.status or "").lower()
            or "Escalat" in (vb.did or "")
            or "Asked" in (vb.status or "")
            or "Claude" in (vb.did or "")
            or "Grok Bot" in (vb.did or "")
            or "couldn't" in (vb.status or "").lower()
            or "Couldn't" in (vb.status or "")
        )

    def test_hands_free_clip_retargets_to_front_editor_after_ui_stop(self):
        NSWorkspace.sharedWorkspace()._front = self.claude
        vb = _vb("please write this into the editor", hands_free=False, clip_hands_free=True,
                 target=self.vega, prev=self.claude)
        with mock.patch.object(V, "running_gui_apps", return_value=[self.claude]), \
             mock.patch.object(V, "frontmost_app", return_value=self.claude):
            vb._handle_inner(_speech_audio())
        self.assertEqual(self.typed, ["please write this into the editor"])
        self.assertIn("Claude", vb.did)

    def test_discovered_but_unlaunchable_app_does_not_type_elsewhere(self):
        vb = _vb("open the Pages app", target=self.claude, prev=self.claude)
        pages = [{"name": "Pages", "spoken": ["Pages"], "path": "/Applications/Pages.app"}]
        with mock.patch.object(V, "discover_installed_apps", return_value=pages), \
             mock.patch.object(V, "running_gui_apps", return_value=[self.claude]), \
             mock.patch.object(V, "find_running_app", return_value=None), \
             mock.patch.object(V, "launch_installed_app", return_value=False) as launch:
            vb._handle_inner(_speech_audio())
        launch.assert_called()
        self.assertEqual(self.typed, [])
        self.assertIn("Couldn't open Pages", vb.status)


class HallucinationGuardTests(unittest.TestCase):
    def test_telefonmiers_loop_is_detected(self):
        reason = V.hallucination_reason(TELEFONMIERS_LOOP, duration_s=2.91)
        self.assertIsNotNone(reason)
        self.assertGreater(len(TELEFONMIERS_LOOP), 600)

    def test_legitimate_dictation_is_kept(self):
        samples = [
            "please write this into the editor",
            "no no no that is not what I meant",
            "very very good, send it",
            "Hello, can you open the clock app?",
            "I think I think we should ship this today",
        ]
        for text in samples:
            self.assertIsNone(V.hallucination_reason(text, duration_s=2.91), text)

    def test_implausible_chars_per_second_is_detected(self):
        text = "abcdefghij" * 20  # 200 chars in 2.0s = 100 chars/s
        reason = V.hallucination_reason(text, duration_s=2.0)
        self.assertIsNotNone(reason)
        self.assertIn("chars/s", reason)

    def test_short_clip_does_not_use_chars_per_second(self):
        # Mocked handle tests use 0.4s audio with ordinary sentences.
        self.assertIsNone(V.hallucination_reason("please write this into the editor", duration_s=0.4))

    def test_stt_decode_options_are_offline_anti_hallucination(self):
        kw = V.stt_decode_options()
        self.assertFalse(kw["condition_on_previous_text"])
        self.assertEqual(kw["compression_ratio_threshold"], 2.2)
        self.assertEqual(kw["no_speech_threshold"], 0.6)
        self.assertEqual(kw["logprob_threshold"], -1.0)
        self.assertEqual(kw["path_or_hf_repo"], C.STT_MODEL)
        src = Path(V.__file__).read_text()
        self.assertIn("condition_on_previous_text", src)
        self.assertIn("compression_ratio_threshold", src)
        self.assertIn('os.environ.setdefault("HF_HUB_OFFLINE", "1")', src)

    def test_whisper_noise_segments_are_rejected(self):
        result = {
            "text": "Kil Kaz contribui",
            "segments": [
                {"no_speech_prob": 0.91, "avg_logprob": -1.4, "text": "Kil Kaz contribui"},
            ],
        }
        reason = V.whisper_segment_reject_reason(
            result, rms=0.0109, duration_s=2.22, hands_free_clip=True
        )
        self.assertIsNotNone(reason)
        self.assertIn("no_speech_prob", reason)
        self.assertIn("rms=0.0109", reason)

    def test_whisper_low_logprob_is_rejected(self):
        result = {
            "text": "maybe something",
            "segments": [{"no_speech_prob": 0.2, "avg_logprob": -1.3}],
        }
        reason = V.whisper_segment_reject_reason(
            result, rms=0.04, duration_s=1.5, hands_free_clip=False
        )
        self.assertIsNotNone(reason)
        self.assertIn("avg_logprob", reason)

    def test_push_to_talk_quiet_voice_is_kept_when_whisper_is_confident(self):
        result = {
            "text": "please write this into the editor",
            "segments": [{"no_speech_prob": 0.08, "avg_logprob": -0.22}],
        }
        self.assertIsNone(V.whisper_segment_reject_reason(
            result, rms=0.0109, duration_s=2.22, hands_free_clip=False
        ))

    def test_hands_free_low_rms_short_clip_with_poor_stats_is_rejected(self):
        result = {
            "text": "Kil Kaz contribui",
            "segments": [{"no_speech_prob": 0.52, "avg_logprob": -0.85}],
        }
        reason = V.whisper_segment_reject_reason(
            result, rms=0.0109, duration_s=2.22, hands_free_clip=True
        )
        self.assertIsNotNone(reason)
        self.assertIn("hands-free low rms", reason)

    def test_handle_skips_whisper_noise_hallucination(self):
        grok = FakeApp("Grok Bot", 99, policy=0)
        NSWorkspace.sharedWorkspace()._front = grok
        NSWorkspace.sharedWorkspace()._apps = [grok]
        typed = []
        vb = _vb("Kil Kaz contribui", hands_free=True, clip_hands_free=True, target=grok, prev=grok)

        def fake_transcribe(_audio):
            vb._last_whisper = {
                "text": "Kil Kaz contribui",
                "segments": [{"no_speech_prob": 0.88, "avg_logprob": -1.25}],
            }
            return "Kil Kaz contribui"

        vb._transcribe = fake_transcribe
        quiet = np.full(int(V.RATE * 2.22), 0.0109, dtype=np.float32)
        with mock.patch.object(V, "type_text", side_effect=lambda t: typed.append(t)), \
             mock.patch.object(V, "running_gui_apps", return_value=[grok]), \
             mock.patch.object(V, "frontmost_app", return_value=grok), \
             mock.patch.object(V, "discover_installed_apps", return_value=[]), \
             mock.patch.object(V.time, "sleep", return_value=None), \
             mock.patch.object(C, "LOCAL_LLM_ENABLED", False), \
             mock.patch.object(V, "dlog") as dlog:
            vb._handle_inner(quiet)
        self.assertEqual(typed, [])
        self.assertIn("Didn't catch anything", vb.status)
        logged = " ".join(str(c) for c in dlog.call_args_list)
        self.assertIn("no_speech_prob", logged)
        self.assertIn("avg_logprob", logged)

    def test_handle_skips_typing_telefonmiers_loop(self):
        grok = FakeApp("Grok Bot", 99, policy=0)
        NSWorkspace.sharedWorkspace()._front = grok
        NSWorkspace.sharedWorkspace()._apps = [grok]
        typed = []
        vb = _vb(TELEFONMIERS_LOOP, hands_free=True, clip_hands_free=True, target=grok, prev=grok)
        with mock.patch.object(V, "type_text", side_effect=lambda t: typed.append(t)), \
             mock.patch.object(V, "running_gui_apps", return_value=[grok]), \
             mock.patch.object(V, "frontmost_app", return_value=grok), \
             mock.patch.object(V, "discover_installed_apps", return_value=[]), \
             mock.patch.object(V.time, "sleep", return_value=None), \
             mock.patch.object(C, "LOCAL_LLM_ENABLED", False):
            vb._handle_inner(_speech_audio(2.91))
        self.assertEqual(typed, [])
        self.assertIn("hallucinated", vb.did.lower())
        self.assertIn("Didn't catch anything", vb.status)


class OfflineConstraintTests(unittest.TestCase):
    def test_offline_env_and_debug_log_unchanged(self):
        self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
        self.assertEqual(os.environ.get("HF_HUB_DISABLE_TELEMETRY"), "1")
        src = Path(C.__file__).read_text()
        self.assertIn("DEBUG_LOG = True", src)
        self.assertNotIn("DEBUG_LOG = False", src.split("DEBUG_LOG = True", 1)[0])


if __name__ == "__main__":
    unittest.main()
