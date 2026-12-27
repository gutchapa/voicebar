#!/bin/zsh
# Start Voicebar as Voicebar.app so macOS permissions belong to Voicebar, not Terminal/Python.
ROOT="$(cd "$(dirname "$0")" && pwd)"
open "$ROOT/Voicebar.app"
