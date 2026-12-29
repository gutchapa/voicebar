"""Download and pack AI4Bharat IndicConformer for offline Voicebar use.

Invoked only from `bash setup.sh --indic`. Runtime Voicebar never imports this
module and never contacts Hugging Face.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ID = "ai4bharat/indic-conformer-600m-multilingual"
CTC_ALLOW = (
    "config.json",
    "assets/encoder.onnx",
    "assets/ctc_decoder.onnx",
    "assets/vocab.json",
    "assets/language_masks.json",
    "assets/Constant_*",
    "assets/layers.*",
    "assets/onnx__*",
    "assets/pre_encode.*",
)


def dest_dir(root: Path) -> Path:
    return root / "models" / "indic-conformer-600m-multilingual"


def _have_ctc_files(dest: Path) -> bool:
    assets = dest / "assets"
    encoder_ok = (assets / "encoder.int8.onnx").is_file() or (assets / "encoder.onnx").is_file()
    return (
        encoder_ok
        and (assets / "ctc_decoder.onnx").is_file()
        and (assets / "vocab.json").is_file()
        and (assets / "language_masks.json").is_file()
    )


def download(dest: Path, token: str | None) -> None:
    from huggingface_hub import snapshot_download

    dest.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=REPO_ID,
        local_dir=str(dest),
        token=token,
        allow_patterns=list(CTC_ALLOW),
    )


def pack_and_quantize(dest: Path) -> Path:
    """Pack split encoder weights and dynamically quantize MatMul ops to int8."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic

    assets = dest / "assets"
    src = assets / "encoder.onnx"
    packed = assets / "encoder.fp32.onnx"
    int8 = assets / "encoder.int8.onnx"
    if int8.is_file() and (assets / "ctc_decoder.onnx").is_file():
        return int8
    model = onnx.load(str(src if src.is_file() else packed), load_external_data=True)
    onnx.save_model(
        model,
        str(packed),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="encoder.fp32.onnx.data",
        size_threshold=1024,
    )
    quantize_dynamic(
        model_input=str(packed),
        model_output=str(int8),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul"],
        extra_options={"EnableSubgraph": True},
    )
    return int8


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    root = Path(argv[0]).resolve() if argv else Path(__file__).resolve().parent
    dest = dest_dir(root)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    print(f"IndicConformer destination: {dest}")
    print("Accept the gated model terms first:")
    print(f"  https://huggingface.co/{REPO_ID}")
    if _have_ctc_files(dest) and (dest / "assets" / "encoder.int8.onnx").is_file():
        print("IndicConformer int8 CTC files already present; skipping download.")
        return 0
    if _have_ctc_files(dest):
        print("IndicConformer CTC files already present; converting encoder to int8.")
    else:
        # Download is the one allowed network step, and only behind --indic.
        os.environ.pop("HF_HUB_OFFLINE", None)
        try:
            download(dest, token)
        except Exception as e:
            print(f"Download failed: {e}", file=sys.stderr)
            print("Set HF_TOKEN after accepting the model terms, then re-run:", file=sys.stderr)
            print("  bash setup.sh --indic", file=sys.stderr)
            return 1
        finally:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    try:
        out = pack_and_quantize(dest)
        print(f"Wrote quantized encoder: {out}")
    except Exception as e:
        print(f"Quantization failed ({e}); keeping fp32 encoder.", file=sys.stderr)
        print("fp32 IndicConformer can use ~2.6 GB RAM. Prefer the int8 pack.", file=sys.stderr)
        if not _have_ctc_files(dest):
            return 1
    print("Indian-language mode is ready. Toggle it from the Voicebar menu bar.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
