"""Launch Voicebar from this checkout, using the local .venv when present."""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
site = ROOT / ".venv" / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
if site.is_dir():
    sys.path.insert(0, str(site))
sys.path.insert(0, str(ROOT))
runpy.run_path(str(ROOT / "voicebar.py"), run_name="__main__")
