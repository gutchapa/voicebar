#!/bin/bash
# One-time setup for Voicebar. From this checkout:  bash setup.sh
# Optional Indian-language model (never automatic):  bash setup.sh --indic
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

INDIC=0
for arg in "$@"; do
  case "$arg" in
    --indic) INDIC=1 ;;
    -h|--help)
      echo "Usage: bash setup.sh [--indic]"
      echo "  --indic  download AI4Bharat IndicConformer (opt-in; needs HF_TOKEN)"
      exit 0
      ;;
  esac
done

command -v uv >/dev/null || brew install uv
# Reuse an existing virtualenv. uv 0.11+ exits 2 if .venv already exists.
# Never wipe a working install.
if [ -x .venv/bin/python ]; then
  echo "Reusing existing .venv"
else
  uv venv --python 3.12 --allow-existing .venv
fi
uv pip install --python .venv/bin/python rumps pynput sounddevice numpy mlx-whisper

mkdir -p models

# LaunchServices needs absolute PYTHONHOME / PYTHONPATH values, so write this
# checkout's paths into Voicebar.app. Re-run setup.sh if you move the repo.
.venv/bin/python - "$ROOT" <<'PY'
import plistlib
import sys
import sysconfig
from pathlib import Path

root = Path(sys.argv[1]).resolve()
plist_path = root / "Voicebar.app" / "Contents" / "Info.plist"
pythonhome = sys.base_prefix
site = sysconfig.get_path("purelib")
pythonpath = ":".join([str(root), site, str(root / "app_support")])

with plist_path.open("rb") as fh:
    info = plistlib.load(fh)
env = dict(info.get("LSEnvironment") or {})
env["PYTHONHOME"] = pythonhome
env["PYTHONPATH"] = pythonpath
env["VOICEBAR_AUTORUN"] = "1"
env["PYTHONUNBUFFERED"] = "1"
info["LSEnvironment"] = env
with plist_path.open("wb") as fh:
    plistlib.dump(info, fh, sort_keys=False)
print(f"Configured Voicebar.app for {root}")
print(f"PYTHONHOME={pythonhome}")
PY

# Point the bundled launcher at this Mac's Python 3.12 framework when needed.
# Parse otool output in Python so macOS BSD awk never sees a regex character class.
BIN="$ROOT/Voicebar.app/Contents/MacOS/Voicebar"
PYTHONHOME="$(.venv/bin/python -c 'import sys; print(sys.base_prefix)')"
PYLIB="$PYTHONHOME/Python"
if command -v otool >/dev/null && command -v install_name_tool >/dev/null && [ -f "$PYLIB" ]; then
  CURRENT="$(otool -L "$BIN" | .venv/bin/python -c '
import sys
for raw in sys.stdin:
    path = raw.strip().split(" ", 1)[0]
    if "/Python.framework/Versions/" in path and path.endswith("/Python"):
        print(path)
        break
')"
  if [ -n "${CURRENT:-}" ] && [ "$CURRENT" != "$PYLIB" ]; then
    install_name_tool -change "$CURRENT" "$PYLIB" "$BIN"
  fi
fi
if command -v codesign >/dev/null; then
  codesign --force --deep -s - "$ROOT/Voicebar.app"
  codesign --verify --deep "$ROOT/Voicebar.app"
fi

chmod +x "$ROOT/run.command" "$ROOT/setup.sh" || true

if [ "$INDIC" = 1 ]; then
  echo
  echo "Downloading optional IndicConformer (gated MIT model; runtime stays offline afterwards)."
  echo "Accept terms at https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual"
  echo "and export HF_TOKEN before this step if the download is unauthorized."
  uv pip install --python .venv/bin/python onnxruntime onnx huggingface_hub
  # Hugging Face download is allowed only for this explicit --indic setup step.
  HF_HUB_OFFLINE=0 HF_HUB_DISABLE_TELEMETRY=1 .venv/bin/python "$ROOT/download_indic.py" "$ROOT"
fi

echo
echo "Done. Start Voicebar with:  open \"$ROOT/Voicebar.app\""
echo "Or double-click run.command in this folder."
echo "On first launch, grant Microphone, Accessibility, and Input Monitoring to Voicebar.app"
echo "(System Settings → Privacy & Security). Keep those grants on Voicebar, not Terminal."
if [ "$INDIC" != 1 ]; then
  echo "Optional Indian-language speech: bash setup.sh --indic"
fi
