"""Unit tests for optional offline IndicConformer speech mode."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import types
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
import download_indic  # noqa: E402
import indic_stt  # noqa: E402
import stt_engine  # noqa: E402
import voicebar as V  # noqa: E402

V._VOICEBAR_TEST_STUBS = True
C.DEBUG_LOG = False
C.LOCAL_LLM_ENABLED = False
C.SPEAK_FEEDBACK = False


AX_TEXT = {
    "role": "AXTextArea", "subrole": None, "editable": True,
    "value_settable": True, "error": None,
}


def _speech_audio(seconds=0.4):
    return np.full(int(V.RATE * seconds), 0.1, dtype=np.float32)


def _vb(transcript, *, target=None):
    vb = V.Voicebar.__new__(V.Voicebar)
    vb.hands_free = False
    vb.clip_hands_free = False
    vb.target_app = target
    vb.prev_app = target
    vb.status = ""
    vb.heard = ""
    vb.did = ""
    vb.mic_name = "test-mic"
    vb.lock = threading.Lock()
    vb._last_whisper = None
    vb._transcribe = lambda _audio: transcript
    vb.stt = object()
    return vb


class EngineDefaultTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.settings = Path(self.tmp.name) / "voicebar_settings.json"
        self.addCleanup(self.tmp.cleanup)
        self._orig = C.SETTINGS_PATH
        C.SETTINGS_PATH = self.settings
        stt_engine.unload_indic()
        stt_engine._whisper = None

    def tearDown(self):
        C.SETTINGS_PATH = self._orig
        C.STT_ENGINE = "whisper"
        C.INDIC_LANGUAGE = "ta"
        stt_engine.unload_indic()
        stt_engine._whisper = None

    def test_english_whisper_is_the_default(self):
        self.assertEqual(C.STT_ENGINE, "whisper")
        self.assertEqual(C.LANGUAGE, "en")
        self.assertEqual(stt_engine.default_engine(), "whisper")
        self.assertEqual(stt_engine.current_engine(), "whisper")
        self.assertFalse(self.settings.exists())
        src = Path(C.__file__).read_text()
        self.assertRegex(src, r'(?m)^STT_ENGINE = "whisper"')
        self.assertRegex(src, r'(?m)^INDIC_LANGUAGE = "ta"')
        self.assertEqual(C.INDIC_LANGUAGE, "ta")
        self.assertEqual(stt_engine.current_indic_language(), "ta")
        self.assertEqual(indic_stt.language_label(), "Tamil")
        self.assertIn("indic-conformer-600m-multilingual", src)

    def test_toggle_persists_indic_then_english(self):
        self.assertEqual(stt_engine.toggle_engine(), "indic")
        self.assertEqual(stt_engine.current_engine(), "indic")
        saved = json.loads(self.settings.read_text())
        self.assertEqual(saved["stt_engine"], "indic")
        self.assertEqual(stt_engine.current_indic_language(), "ta")
        self.assertIn("Tamil", stt_engine.menu_title())
        self.assertEqual(stt_engine.toggle_engine(), "whisper")
        self.assertEqual(json.loads(self.settings.read_text())["stt_engine"], "whisper")

    def test_indic_language_codes_include_requested_defaults(self):
        for code in ("te", "ta", "hi", "kn", "ml", "bn", "mr", "gu"):
            self.assertIn(code, indic_stt.INDIC_LANGS)
        self.assertEqual(indic_stt.normalize_language("ta"), "ta")
        self.assertEqual(indic_stt.normalize_language(None), "ta")
        self.assertEqual(indic_stt.normalize_language("nope"), "ta")


class LazyLoadUnloadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        C.SETTINGS_PATH = Path(self.tmp.name) / "voicebar_settings.json"
        self.addCleanup(self.tmp.cleanup)
        stt_engine.unload_indic()
        stt_engine._whisper = None
        indic_stt.unload()

    def tearDown(self):
        C.STT_ENGINE = "whisper"
        stt_engine.unload_indic()
        stt_engine._whisper = None
        indic_stt.unload()

    def test_indic_is_not_loaded_until_used(self):
        self.assertFalse(indic_stt.loaded())
        self.assertEqual(stt_engine.loaded_engines(), set())
        fake = mock.Mock()
        fake.transcribe.return_value = {"text": "hello"}
        with mock.patch.object(stt_engine, "load_whisper", return_value=fake) as load_w, \
             mock.patch.object(indic_stt, "load") as load_i:
            stt_engine._whisper = fake
            out = stt_engine.transcribe_whisper(np.zeros(8, np.float32), {"path_or_hf_repo": "x"})
        self.assertEqual(out["text"], "hello")
        load_i.assert_not_called()
        load_w.assert_not_called()

    def test_switching_to_indic_unloads_whisper_and_lazy_loads_on_transcribe(self):
        whisper = mock.Mock()
        stt_engine._whisper = whisper
        loaded = {"n": 0}

        def fake_load(root=None):
            loaded["n"] += 1
            indic_stt._session = {"last_used": 0}

        with mock.patch.object(indic_stt, "load", side_effect=fake_load), \
             mock.patch.object(indic_stt, "transcribe", return_value="నమస్తే") as transcribe, \
             mock.patch.object(indic_stt, "loaded", side_effect=lambda: indic_stt._session is not None), \
             mock.patch.object(stt_engine, "unload_whisper", wraps=stt_engine.unload_whisper) as unload_w:
            stt_engine.switch_engine("indic")
            self.assertIsNone(stt_engine._whisper)
            unload_w.assert_called()
            self.assertEqual(loaded["n"], 0)
            text = stt_engine.transcribe_indic(_speech_audio())
        self.assertEqual(text, "నమస్తే")
        self.assertEqual(loaded["n"], 1)
        transcribe.assert_called()
        self.assertNotIn("whisper", stt_engine.loaded_engines())

    def test_never_keeps_both_stt_models_loaded(self):
        stt_engine._whisper = mock.Mock()
        indic_stt._session = {"last_used": 1}
        stt_engine._indic_loaded = True
        with mock.patch.object(indic_stt, "load"):
            stt_engine.load_indic()
        self.assertIsNone(stt_engine._whisper)
        self.assertNotEqual(stt_engine.loaded_engines(), {"whisper", "indic"})

        def fake_whisper():
            stt_engine.unload_indic()
            stt_engine._whisper = mock.Mock()
            return stt_engine._whisper

        indic_stt._session = {"last_used": 1}
        stt_engine._indic_loaded = True
        with mock.patch.object(stt_engine, "load_whisper", side_effect=fake_whisper):
            stt_engine.switch_engine("whisper")
            stt_engine.load_whisper()
        self.assertFalse(indic_stt.loaded())
        self.assertEqual(stt_engine.loaded_engines(), {"whisper"})

    def test_unload_whisper_does_not_import_mlx_when_never_loaded(self):
        stt_engine._whisper = None
        before = {name for name in sys.modules if name == "mlx" or name.startswith("mlx.")
                  or name == "mlx_whisper" or name.startswith("mlx_whisper.")}
        stt_engine.unload_whisper()
        after = {name for name in sys.modules if name == "mlx" or name.startswith("mlx.")
                 or name == "mlx_whisper" or name.startswith("mlx_whisper.")}
        self.assertEqual(after, before)

    def test_idle_unload_drops_indic_session(self):
        indic_stt._session = {"last_used": 1.0}
        stt_engine._indic_loaded = True
        stt_engine._last_indic_used = 10.0
        with mock.patch.object(C, "INDIC_IDLE_UNLOAD_S", 5):
            self.assertFalse(stt_engine.maybe_idle_unload(now=12.0))
            self.assertTrue(stt_engine.maybe_idle_unload(now=16.0))
        self.assertFalse(indic_stt.loaded())
        self.assertFalse(stt_engine.indic_loaded())


class OfflineAndRuntimeTests(unittest.TestCase):
    def test_offline_flags_are_set_before_indic_runtime(self):
        self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
        self.assertEqual(os.environ.get("HF_HUB_DISABLE_TELEMETRY"), "1")
        for path in (C.__file__, V.__file__, indic_stt.__file__, stt_engine.__file__):
            src = Path(path).read_text()
            self.assertIn("HF_HUB_OFFLINE", src)
            self.assertNotIn("shell=True", src)
        setup = (ROOT / "setup.sh").read_text()
        self.assertIn("--indic", setup)
        self.assertIn("download_indic.py", setup)
        default_setup = setup.split('if [ "$INDIC" = 1 ]')[0]
        self.assertNotIn("huggingface.co", default_setup)
        self.assertNotIn("indic-conformer", default_setup)

    def test_setup_reuses_existing_venv_and_never_clears(self):
        setup = (ROOT / "setup.sh").read_text()
        code_lines = [
            line for line in setup.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        code = "\n".join(code_lines)
        self.assertNotIn("--clear", code)
        self.assertIn(".venv/bin/python", setup)
        self.assertRegex(setup, r'if \[ -x \.venv/bin/python \]')
        venv_lines = [line.strip() for line in code_lines if "uv venv" in line]
        self.assertTrue(venv_lines, "setup.sh should still be able to create .venv on a fresh checkout")
        for line in venv_lines:
            self.assertIn("--allow-existing", line)
            self.assertNotIn("--clear", line)
        # The create command must sit in the missing-python branch, not run unconditionally.
        before, _, after = setup.partition("uv venv")
        self.assertIn("if [ -x .venv/bin/python ]", before)
        self.assertIn("else", before)
        self.assertIn("uv pip install --python .venv/bin/python", setup)
        self.assertIn("Info.plist", setup)
        self.assertIn("codesign --force --deep -s -", setup)
        self.assertIn("codesign --verify --deep", setup)
        self.assertIn("download_indic.py", setup)

    def test_setup_parses_otool_without_bsd_awk_character_class(self):
        setup = (ROOT / "setup.sh").read_text()
        code = "\n".join(
            line for line in setup.splitlines()
            if line.strip() and not line.strip().startswith("#")
        )
        self.assertNotIn("awk", code)
        self.assertNotIn("[^/]", setup)
        self.assertIn("Python.framework/Versions/", setup)
        self.assertIn(".venv/bin/python -c", setup)
        self.assertIn("codesign --force --deep -s -", setup)
        self.assertIn("codesign --verify --deep", setup)

    def test_runtime_modules_do_not_download(self):
        for path in (indic_stt.__file__, stt_engine.__file__, V.__file__):
            src = Path(path).read_text()
            self.assertNotIn("snapshot_download", src)
            self.assertNotIn("hf_hub_download", src)
            self.assertNotIn("import huggingface_hub", src)
            self.assertNotIn("from huggingface_hub", src)

    def test_ctc_greedy_emits_native_script(self):
        vocab = [" ", "▁న", "మ", "స్తే", "|"]
        # frames: blank, న, న, మ, blank, స్తే
        logits = np.full((1, 6, 5), -5.0, dtype=np.float32)
        for t, idx in enumerate([4, 1, 1, 2, 4, 3]):
            logits[0, t, idx] = 5.0
        text = indic_stt.ctc_greedy(logits, vocab, blank_id=4)
        self.assertEqual(text, "నమస్తే")

    def test_mel_scale_is_slaney_not_htk(self):
        # Slaney mel(1000 Hz) is exactly 15. HTK mel(1000 Hz) is ~999.985.
        self.assertAlmostEqual(float(indic_stt._hz_to_mel(1000.0)), 15.0, places=5)
        self.assertLess(float(indic_stt._hz_to_mel(1000.0)), 20.0)
        self.assertAlmostEqual(float(indic_stt._mel_to_hz(15.0)), 1000.0, places=4)
        src = Path(indic_stt.__file__).read_text()
        self.assertIn('mel_scale="slaney"', src)
        self.assertNotIn("2595.0 * np.log10", src)

    def test_log_mel_shape_is_conformer_ready(self):
        audio = np.sin(np.linspace(0, 40, 16000, dtype=np.float32))
        feats, n = indic_stt.log_mel(audio)
        self.assertEqual(feats.shape[0], 1)
        self.assertEqual(feats.shape[1], 80)
        self.assertEqual(feats.shape[2], n)
        self.assertGreater(n, 50)

    def test_has_indic_script_detects_telugu_and_not_english(self):
        self.assertTrue(V.has_indic_script("నమస్తే"))
        self.assertTrue(V.has_indic_script("வணக்கம்"))
        self.assertFalse(V.has_indic_script("please write this into the editor"))


class IndicDictationHandleTests(unittest.TestCase):
    def setUp(self):
        NSWorkspace._shared = None
        self.claude = FakeApp("Claude", 202)
        NSWorkspace.sharedWorkspace()._apps = [self.claude]
        NSWorkspace.sharedWorkspace()._front = self.claude
        self.tmp = tempfile.TemporaryDirectory()
        C.SETTINGS_PATH = Path(self.tmp.name) / "voicebar_settings.json"
        self.addCleanup(self.tmp.cleanup)
        stt_engine.set_engine("indic")

    def tearDown(self):
        stt_engine.set_engine("whisper")
        C.STT_ENGINE = "whisper"

    def test_indian_mode_types_native_script_and_does_not_rewrite(self):
        typed = []
        tamil = "வணக்கம் இது சோதனை"
        vb = _vb(tamil, target=self.claude)
        with mock.patch.object(V, "frontmost_app", return_value=self.claude), \
             mock.patch.object(V, "type_text", side_effect=lambda t: typed.append(t)), \
             mock.patch.object(V, "focused_element_info", return_value=AX_TEXT), \
             mock.patch.object(V, "running_gui_apps", return_value=[self.claude]), \
             mock.patch.object(V, "discover_installed_apps", return_value=[]), \
             mock.patch.object(V.brain, "classify") as classify, \
             mock.patch.object(V.time, "sleep", return_value=None):
            vb._handle_inner(_speech_audio())
        classify.assert_not_called()
        self.assertEqual(typed, [tamil])

    def test_runtime_requires_validated_int8_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = root / "assets"
            assets.mkdir()
            (assets / "encoder.onnx").write_bytes(b"fp32")
            (assets / "ctc_decoder.onnx").write_bytes(b"ctc")
            (assets / "vocab.json").write_text("{}", encoding="utf-8")
            (assets / "language_masks.json").write_text("{}", encoding="utf-8")
            self.assertIsNone(indic_stt.encoder_path(root))
            self.assertFalse(indic_stt.model_available(root))
            (assets / "encoder.int8.onnx").write_bytes(b"int8")
            self.assertEqual(indic_stt.encoder_path(root), assets / "encoder.int8.onnx")
            self.assertTrue(indic_stt.model_available(root))

    def test_english_default_still_uses_whisper_path(self):
        stt_engine.set_engine("whisper")
        typed = []
        vb = _vb("please write this into the editor", target=self.claude)
        with mock.patch.object(V, "frontmost_app", return_value=self.claude), \
             mock.patch.object(V, "type_text", side_effect=lambda t: typed.append(t)), \
             mock.patch.object(V, "focused_element_info", return_value=AX_TEXT), \
             mock.patch.object(V, "running_gui_apps", return_value=[self.claude]), \
             mock.patch.object(V, "discover_installed_apps", return_value=[]), \
             mock.patch.object(V.time, "sleep", return_value=None), \
             mock.patch.object(C, "SMART_ROUTER", False):
            vb._handle_inner(_speech_audio())
        self.assertEqual(typed, ["please write this into the editor"])
        self.assertEqual(stt_engine.current_engine(), "whisper")


class IndicConversionTests(unittest.TestCase):
    def _ctc_tree(self, root: Path) -> Path:
        dest = root / "models" / "indic-conformer-600m-multilingual"
        assets = dest / "assets"
        assets.mkdir(parents=True)
        (assets / "encoder.onnx").write_bytes(b"x" * 200)
        (assets / "ctc_decoder.onnx").write_bytes(b"ctc")
        (assets / "vocab.json").write_text("{}", encoding="utf-8")
        (assets / "language_masks.json").write_text("{}", encoding="utf-8")
        (assets / "encoder.fp32.onnx").write_bytes(b"packed")
        (assets / "encoder.fp32.onnx.data").write_bytes(b"packed-data")
        return dest

    def test_quantize_publishes_atomically_and_deletes_packed_fp32(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = self._ctc_tree(Path(tmp))
            assets = dest / "assets"

            def fake_quantize(**kwargs):
                out = Path(kwargs["model_output"])
                self.assertIn(".int8-build", str(out))
                self.assertTrue(kwargs["use_external_data_format"])
                self.assertEqual(Path(kwargs["model_input"]).name, "encoder.onnx")
                out.write_bytes(b"q" * 200)
                (out.parent / "encoder.int8.onnx.data").write_bytes(b"weights")

            fake_quant = types.ModuleType("onnxruntime.quantization")
            fake_quant.QuantType = types.SimpleNamespace(QInt8="QInt8")
            fake_quant.quantize_dynamic = fake_quantize
            fake_ort = types.ModuleType("onnxruntime")
            fake_ort.quantization = fake_quant
            with mock.patch.dict(sys.modules, {
                "onnxruntime": fake_ort,
                "onnxruntime.quantization": fake_quant,
            }), mock.patch.object(download_indic, "_validate_onnx"):
                published = download_indic.pack_and_quantize(dest)
            self.assertEqual(published, assets / "encoder.int8.onnx")
            self.assertTrue((assets / "encoder.int8.onnx").is_file())
            self.assertTrue((assets / "encoder.int8.onnx.data").is_file())
            self.assertFalse((assets / "encoder.fp32.onnx").exists())
            self.assertFalse((assets / "encoder.fp32.onnx.data").exists())
            self.assertFalse((assets / ".int8-build").exists())
            self.assertTrue((assets / "encoder.onnx").is_file())

    def test_failed_quantization_does_not_publish_or_claim_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = self._ctc_tree(root)
            assets = dest / "assets"

            def boom(**_kwargs):
                raise RuntimeError("quantize exploded")

            fake_quant = types.ModuleType("onnxruntime.quantization")
            fake_quant.QuantType = types.SimpleNamespace(QInt8="QInt8")
            fake_quant.quantize_dynamic = boom
            fake_ort = types.ModuleType("onnxruntime")
            fake_ort.quantization = fake_quant
            with mock.patch.object(download_indic, "dest_dir", return_value=dest), \
                 mock.patch.dict(sys.modules, {
                     "onnxruntime": fake_ort,
                     "onnxruntime.quantization": fake_quant,
                 }), \
                 mock.patch("sys.stdout"), \
                 mock.patch("sys.stderr") as err:
                rc = download_indic.main([str(root)])
            self.assertEqual(rc, 1)
            self.assertFalse((assets / "encoder.int8.onnx").exists())
            err_text = "".join(str(c) for c in err.write.call_args_list)
            self.assertIn("Quantization failed", err_text)
            self.assertNotIn("Indian-language mode is ready", err_text)


if __name__ == "__main__":
    unittest.main()
