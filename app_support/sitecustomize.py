import os, runpy, sys
# Only the main Voicebar process (launched with no arguments) runs the app.
# Child Python processes (mlx_whisper multiprocessing, -c helpers, etc.)
# inherit PYTHONPATH and must never start another Voicebar.
if os.environ.get("VOICEBAR_AUTORUN") == "1" and len(sys.argv) == 1 and sys.argv[0] == "":
    runpy.run_path("/Users/gutchapa/projects/voicebar/voicebar.py", run_name="__main__")
