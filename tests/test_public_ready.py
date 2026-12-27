"""Public-repo defaults: portable paths, generic config, and no owner home directory."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.macos_stubs import install as install_macos_stubs

install_macos_stubs()

import config as C  # noqa: E402
import voicebar as V  # noqa: E402

OWNER_HOME = "/" + "Users/" + "gutchapa"
GENERIC_PROMPT = "Grok, Grok Bot, Claude, Voicebar, MLX, Whisper, Cursor"
PERSONAL_PROMPT_NAMES = ("Gutchapa", "Basil AI", "Bodhana", "Learning Tree")


def _tracked_files() -> list[str]:
    out = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    return [p.decode() for p in out.split(b"\0") if p]


class PublicReadyTests(unittest.TestCase):
    def test_tracked_files_have_no_owner_home_paths(self):
        offenders = []
        for rel in _tracked_files():
            data = (ROOT / rel).read_bytes()
            if OWNER_HOME.encode() in data:
                offenders.append(rel)
        self.assertEqual(offenders, [], f"hardcoded {OWNER_HOME} remains in: {offenders}")

    def test_debug_log_defaults_to_false(self):
        src = Path(C.__file__).read_text()
        self.assertRegex(src, r"(?m)^DEBUG_LOG = False\b")
        self.assertNotRegex(src, r"(?m)^DEBUG_LOG = True\b")
        self.assertIn("owner-only", src)
        self.assertIn("voicebar.log", src)

    def test_initial_prompt_uses_generic_defaults(self):
        src = Path(C.__file__).read_text()
        self.assertIn(f'INITIAL_PROMPT = "{GENERIC_PROMPT}"', src)
        self.assertEqual(C.INITIAL_PROMPT, GENERIC_PROMPT)
        for name in PERSONAL_PROMPT_NAMES:
            self.assertNotIn(name, C.INITIAL_PROMPT)
            self.assertNotIn(name, src)

    def test_home_and_app_paths_are_checkout_relative(self):
        self.assertEqual(Path(C.HOME).resolve(), ROOT)
        self.assertEqual(Path(V.VOICEBAR_APP).resolve(), ROOT / "Voicebar.app")
        self.assertTrue(str(C.LLM_GGUF).startswith(str(ROOT)))
        self.assertTrue(str(C.LLM_GGUF).endswith("models/Qwen3.5-0.8B-Q4_K_M.gguf"))

    def test_launchers_resolve_paths_from_their_own_location(self):
        run_py = (ROOT / "run_voicebar.py").read_text()
        site = (ROOT / "app_support" / "sitecustomize.py").read_text()
        command = (ROOT / "run.command").read_text()
        setup = (ROOT / "setup.sh").read_text()
        plist = (ROOT / "Voicebar.app" / "Contents" / "Info.plist").read_text()
        self.assertIn("Path(__file__).resolve().parent", run_py)
        self.assertIn("Path(__file__).resolve().parent.parent", site)
        self.assertIn('$(cd "$(dirname "$0")" && pwd)', command)
        self.assertIn('$(cd "$(dirname "$0")" && pwd)', setup)
        self.assertNotIn(OWNER_HOME, plist)
        self.assertIn("VOICEBAR_AUTORUN", plist)

    def test_offline_security_invariants_remain(self):
        src = Path(C.__file__).read_text()
        self.assertEqual(os.environ.get("HF_HUB_OFFLINE"), "1")
        self.assertEqual(os.environ.get("HF_HUB_DISABLE_TELEMETRY"), "1")
        self.assertIn('os.environ.setdefault("HF_HUB_OFFLINE", "1")', src)
        self.assertIn('os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")', src)
        self.assertIn("127.0.0.1", src)
        self.assertRegex(src, r"(?m)^LOCAL_LLM_ENABLED = True\b")
        self.assertRegex(src, r"(?m)^SPEAK_FEEDBACK = True\b")

    def test_readme_and_mit_license_are_present(self):
        readme = (ROOT / "README.md").read_text()
        license_text = (ROOT / "LICENSE").read_text()
        self.assertIn("100% offline", readme)
        self.assertIn("Apple Silicon", readme)
        self.assertIn("127.0.0.1", readme)
        self.assertIn("Qwen3.5-0.8B", readme)
        self.assertIn("Right Option", readme)
        self.assertIn("DEBUG_LOG", readme)
        self.assertRegex(license_text, r"MIT License")
        self.assertIn("Copyright (c) 2026 gutchapa", license_text)


if __name__ == "__main__":
    unittest.main()
