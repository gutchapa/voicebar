#!/bin/bash
# One-time setup for Voicebar. Run: bash ~/projects/voicebar/setup.sh
set -e
cd "$(dirname "$0")"

command -v uv >/dev/null || brew install uv
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python rumps pynput sounddevice numpy mlx-whisper

mkdir -p models

echo
echo "Done. Start it with:  ~/projects/voicebar/.venv/bin/python ~/projects/voicebar/voicebar.py"
echo "First run asks for Microphone, Accessibility and Input Monitoring (for Terminal)."
