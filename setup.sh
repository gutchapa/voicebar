#!/bin/bash
# One-time setup for Voicebar. Run: bash ~/projects/voicebar/setup.sh
set -e
cd "$(dirname "$0")"

command -v uv >/dev/null || brew install uv
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python rumps pynput sounddevice numpy requests mlx-whisper

mkdir -p models
[ -f models/Qwen3.5-0.8B-Q4_K_M.gguf ] || curl -L -o models/Qwen3.5-0.8B-Q4_K_M.gguf \
  https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-Q4_K_M.gguf

command -v llama-server >/dev/null || [ -x ~/llama.cpp/build/bin/llama-server ] \
  || { echo "llama-server not found: brew install llama.cpp"; exit 1; }

echo
echo "Done. Start it with:  ~/projects/voicebar/.venv/bin/python ~/projects/voicebar/voicebar.py"
echo "First run asks for Microphone, Accessibility and Input Monitoring (for Terminal)."
