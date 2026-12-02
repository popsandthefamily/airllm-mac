# AirLLM for Mac

A native-feeling macOS app for [AirLLM](https://github.com/lyogavin/airllm): chat with a local model, and browse, check and download models from Hugging Face. No terminal needed once it's installed.

> **Unofficial.** This is a community front end. It is not affiliated with or endorsed by the AirLLM project.

![Discover view](docs/discover.png)

## Features

- **Chat** with streaming output, a system prompt, a context window setting and stop/eject controls.
- **Discover Models** searches Hugging Face (most downloaded, most liked, trending, recent) and shows the model card, size, license and file format.
- **Compatibility check.** Every result is checked against what AirLLM can actually run on a Mac (see below). With **Compatible only** on, the list hides models that won't run, are over your download limit, or don't fit in your free disk space.
- **Downloads** with byte-level progress and cancel. Only the files AirLLM needs are fetched, so duplicate weight formats are skipped.
- **Your Models** lists everything already in your Hugging Face cache, plus any local model folders you add.
- **Settings** (⌘,): appearance, send key, generation length, an optional per-user download size limit, Hugging Face sign-in for gated models, and model management.
- Native window chrome: frosted sidebar, unified title bar, light/dark/system appearance and a Reduce Transparency option.

## Requirements

- A Mac with Apple silicon (AirLLM uses MLX on macOS)
- macOS 13 or later
- Python 3.12 (tested), from `brew install python@3.12` or [uv](https://docs.astral.sh/uv/)
- Disk space: dependencies take about 2.5 GB, plus the models you download. AirLLM needs roughly 2× a model's download size during first load, because it splits the model into per-layer files.

## Install

```sh
git clone https://github.com/popsandthefamily/airllm-mac.git
cd airllm-mac
./scripts/install.sh
open ~/Applications/AirLLM.app
```

The script creates a venv at `~/.venvs/airllm-mac`, installs `requirements.txt`, and builds `~/Applications/AirLLM.app`. The app is a small launcher that runs `airllm_gui.py` from your checkout, so run the script again after you move the folder. You can override paths with `AIRLLM_VENV`, `AIRLLM_APP_DIR` and `AIRLLM_PYTHON`.

To run without the app bundle:

```sh
~/.venvs/airllm-mac/bin/python airllm_gui.py      # AIRLLM_GUI_DEBUG=1 enables the web inspector
```

## What runs on a Mac

On macOS, AirLLM always uses its MLX Llama implementation, whatever the model. The app's compatibility check is built around that, and it's the main thing to know before downloading:

| Works | Doesn't work |
|---|---|
| Llama-architecture models with standard settings (Llama 2, TinyLlama, Vicuna, DeepSeek Coder, many Llama 2 fine-tunes) | Other architectures (Qwen, Gemma, Phi, GPT-2, Mixtral…) |
| `safetensors` full-precision weights | Legacy PyTorch `.bin` weights, custom Transformers code, and pre-quantized weights (GPTQ, AWQ, bitsandbytes, MLX 4-bit) |
| | Models with `rope_theta` ≠ 10000 (**Llama 3/3.1, CodeLlama**). They load but produce garbage, because AirLLM's MLX path ignores this setting |
| | Tied input/output embeddings, `rope_scaling` |

These are upstream AirLLM limitations. Gated repos show as **Gated** until you add a Hugging Face token in Settings, and borderline cases show as **Might work**. If AirLLM's Mac support improves, `check_compat()` in `airllm_gui.py` is the one place to update.

AirLLM loads one layer at a time from disk. That is what lets large models run with little memory, but generation is slow: expect seconds per token on 7B models.

## Where things live

| | |
|---|---|
| Settings | `~/Library/Application Support/AirLLM/settings.json` |
| Log | `~/Library/Logs/AirLLM-GUI.log` |
| Models | your Hugging Face cache (`~/.cache/huggingface/hub` by default; respects `HF_HOME`) |

## Uninstall

```sh
rm -rf ~/Applications/AirLLM.app ~/.venvs/airllm-mac
rm -rf ~/Library/Application\ Support/AirLLM ~/Library/Logs/AirLLM-GUI.log
```

Downloaded models stay in your Hugging Face cache. Remove them from **Settings → Models** first, or with `hf cache rm model/<repo>`.

## Project layout

```
airllm_gui.py      backend: pywebview window, PyObjC native chrome, AirLLM engine, HF browser/downloader
ui/                frontend: index.html, style.css, app.js (no build step, no dependencies)
assets/            app icon (.icns)
scripts/install.sh venv + app bundle builder
tools/make_icon.py regenerates the icon from the AirLLM logo
```

## Contributing

Issues and pull requests are welcome. The UI is plain HTML, CSS and JS with no build step, and the backend is a single Python file. Run with `AIRLLM_GUI_DEBUG=1` to enable the web inspector.

## License

[Apache-2.0](LICENSE), the same license as AirLLM. The app icon is derived from the AirLLM logo. The name and logo belong to the AirLLM project; their use here does not imply endorsement.
