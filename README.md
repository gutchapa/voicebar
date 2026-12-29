# Voicebar

Voicebar is a 100% offline macOS menu-bar / floating-bar voice dictation and intent-routing tool for Apple Silicon.

Hold **Right Option**, speak, and release. Voicebar transcribes locally with MLX Whisper, then either types the words, runs a Mac command, or sends an assistant request to Grok Bot or Claude.

## Why it is more than dictation

Plain dictation tools paste whatever they heard into the focused text box. Voicebar sits in front of that step:

1. **Local MLX Whisper** turns speech into text on this Mac.
2. **Fast deterministic rules** catch spoken commands such as `"switch to Finder"`, `"open Apple Music"`, `"send it to Claude"`, volume, scroll, URL, and search actions.
3. **Optional tiny local intent router** — `Qwen3.5-0.8B` as a GGUF, served by `llama-server` on `127.0.0.1` only. It uses about 660 MB RAM and unloads after 5 minutes idle.
4. Unmatched assistant requests escalate to Grok Bot or Claude instead of being typed into whatever field happens to be open.

If the GGUF or `llama-server` is missing, Voicebar keeps the rule / dictation / escalation path and does not call a cloud model.

## Privacy and offline design

- `HF_HUB_OFFLINE=1` and `HF_HUB_DISABLE_TELEMETRY=1` are set before Whisper loads.
- The optional intent router binds only to loopback (`127.0.0.1`).
- No cloud APIs are used for transcription, routing, or actions.
- Audio and screen data never leave your Mac.

Runtime stays offline, so the Whisper snapshot must already be on disk: either `models/whisper-large-v3-turbo/` or the local Hugging Face cache for `mlx-community/whisper-large-v3-turbo`.

## Quick start

Requirements: Apple Silicon Mac, macOS 14+, Homebrew, Python 3.12.

```bash
git clone https://github.com/gutchapa/voicebar.git
cd voicebar
bash setup.sh
```

`setup.sh`:

- creates a Python 3.12 virtualenv in `.venv`, or reuses it if `.venv/bin/python` already exists
- installs `rumps`, `pynput`, `sounddevice`, `numpy`, and `mlx-whisper`
- writes this checkout’s paths into `Voicebar.app` (LaunchServices cannot use a relative `PYTHONPATH`)
- points the bundled launcher at this Mac’s Python 3.12 framework when needed

Then start the app so macOS grants stay on **Voicebar**, not Terminal or Python:

```bash
open Voicebar.app
# or double-click run.command
```

On first launch, allow these for **Voicebar.app** in System Settings → Privacy & Security:

- Microphone
- Accessibility
- Input Monitoring

If you move the repo, run `bash setup.sh` again.

### Optional local intent router

Voicebar works without this. To enable the tiny Qwen router:

1. Install `llama-server` (`brew install llama.cpp`, or a local `~/llama.cpp` build).
2. Place `Qwen3.5-0.8B-Q4_K_M.gguf` in `models/`.

`config.py` defaults: `LOCAL_LLM_ENABLED = True`, `LLM_IDLE_UNLOAD_S = 300`. Set `LOCAL_LLM_ENABLED = False` to skip the model entirely.

### Optional Indian-language mode

English + MLX Whisper stays the default. Indian-language dictation is opt-in and never mixes into English coding dictation.

1. Accept the gated MIT model terms at [ai4bharat/indic-conformer-600m-multilingual](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual).
2. Export a Hugging Face token, then run `bash setup.sh --indic`.
3. Restart Voicebar and use the menu-bar item **Speech: English (Whisper)** to switch to the language in `INDIC_LANGUAGE` (default Tamil).

`setup.sh --indic` downloads the 600M multilingual IndicConformer ONNX checkpoint into `models/indic-conformer-600m-multilingual/`, keeps the CTC path, and writes an int8 encoder. Runtime RAM is about 1.5 GB (measured peak RSS 1,563 MiB on a 16 GB Mac). Conversion quantizes the original external-data encoder in place, writes a temp graph, and publishes int8 only after ONNX validation. Expected conversion peak is under ~3.5 GiB. After a validated int8 encoder exists, setup deletes the packed fp32 copy; the original CTC download stays so conversion can be retried. The full fp32 pack is about 2.4 GB on disk and about 2.6 GB RAM, which is too heavy for this Mac. After setup, transcription stays offline: `HF_HUB_OFFLINE=1`, no Torch/NeMo, ONNX Runtime CPU only.

Supported codes: `as bn brx doi gu hi kn kok ks mai ml mni mr ne or pa sa sat sd ta te ur`. Set `INDIC_LANGUAGE` in `config.py` before toggling. Indian mode types the native-script transcript into the focused app. The Qwen router does not rewrite that text.

## Usage

| Action | How |
| --- | --- |
| Push-to-talk | Hold **Right Option**, speak, release. Or focus the Voicebar window and press Space to start/stop. |
| Hands-free | Menu bar → **Toggle Hands-free**, or the Hands-free button. Speech starts after a short pause in talking. |
| Send | End the utterance with `"send it"` to press Return. |
| Spoken app routing | `"switch to Finder"`, `"open Apple Music"`, `"tell Claude …"`, `"send it to Claude"`. |
| Local Mac actions | `"volume up"`, `"scroll down"`, `"search youtube for …"`, `"open example.com"`. |
| Escalation | Assistant-style requests such as `"Install YouTube Music"` go to Grok Bot, or Claude if Grok Bot is missing. Return is pressed only after `"send it"` unless `ESCALATE_AUTO_SEND` is True. |

Ordinary sentences still dictate into the focused text field.

## Configuration

Edit `config.py`, then restart Voicebar.

| Option | Default | Meaning |
| --- | --- | --- |
| `DEBUG_LOG` | `False` | `True` writes a local owner-only `voicebar.log` for debugging. |
| `LOCAL_LLM_ENABLED` | `True` | Set `False` to disable `llama-server` and the Qwen intent router. |
| `SPEAK_FEEDBACK` | `True` | Brief `say` feedback for actions, escalations, and blocked commands. |
| `INITIAL_PROMPT` | generic product names | Whisper spelling hints. Add your own names and terms here. |
| `SEND_WORD` | `"send it"` | Trailing code word that presses Return. |
| `ESCALATE_APP` | `"Grok Bot"` | App that receives unmatched assistant requests. |
| `ESCALATE_AUTO_SEND` | `False` | Press Return after escalation only when this is True or you said `"send it"`. |
| `STT_ENGINE` | `"whisper"` | `"indic"` starts in Indian-language mode. The menu-bar toggle overrides this and is saved in `voicebar_settings.json`. |
| `INDIC_LANGUAGE` | `"ta"` | IndicConformer language code used while Indian mode is on. Tamil is the Indian-mode default; English Whisper remains the overall STT default. |
| `INDIC_MODEL` | `models/indic-conformer-600m-multilingual` | Local IndicConformer directory. Download only with `bash setup.sh --indic`. |

`HF_HUB_OFFLINE`, `HF_HUB_DISABLE_TELEMETRY`, and the loopback `127.0.0.1` bind stay on.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

macOS UI frameworks are stubbed on Linux, so the suite can run without a Mac.

## License

MIT. See [LICENSE](LICENSE).
