"""Download and pack AI4Bharat IndicConformer for offline Voicebar use.

Invoked only from `bash setup.sh --indic`. Runtime Voicebar never imports this
module and never contacts Hugging Face.
"""
from __future__ import annotations

import gc
import os
import shutil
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
PACKED_FP32 = ("encoder.fp32.onnx", "encoder.fp32.onnx.data")


def dest_dir(root: Path) -> Path:
    return root / "models" / "indic-conformer-600m-multilingual"


def _assets(dest: Path) -> Path:
    return dest / "assets"


def int8_ready(dest: Path) -> bool:
    assets = _assets(dest)
    return (
        (assets / "encoder.int8.onnx").is_file()
        and (assets / "ctc_decoder.onnx").is_file()
        and (assets / "vocab.json").is_file()
        and (assets / "language_masks.json").is_file()
    )


def _have_fp32_ctc_files(dest: Path) -> bool:
    assets = _assets(dest)
    return (
        (assets / "encoder.onnx").is_file()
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


def _cleanup_packed_fp32(assets: Path) -> None:
    for name in PACKED_FP32:
        path = assets / name
        if path.is_file():
            path.unlink()


def _validate_onnx(model_path: Path) -> None:
    import onnx

    if not model_path.is_file() or model_path.stat().st_size < 100:
        raise RuntimeError(f"quantized encoder is missing or empty: {model_path}")
    onnx.checker.check_model(str(model_path))


def _publish_int8(build_dir: Path, assets: Path) -> Path:
    tmp_model = build_dir / "encoder.int8.onnx"
    final_model = assets / "encoder.int8.onnx"
    _validate_onnx(tmp_model)
    tmp_data = build_dir / "encoder.int8.onnx.data"
    final_data = assets / "encoder.int8.onnx.data"
    if tmp_data.is_file():
        os.replace(tmp_data, final_data)
    elif final_data.is_file():
        final_data.unlink()
    os.replace(tmp_model, final_model)
    return final_model


def pack_and_quantize(dest: Path) -> Path:
    """Quantize the original external-data encoder to int8 without a packed fp32 copy.

    Writes into assets/.int8-build, validates the ONNX graph, then atomically
    publishes encoder.int8.onnx. Peak conversion RAM should stay well below the
    previous ~5.3 GiB pack-then-quantize path.
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic

    assets = _assets(dest)
    src = assets / "encoder.onnx"
    final = assets / "encoder.int8.onnx"
    if int8_ready(dest):
        _cleanup_packed_fp32(assets)
        return final
    if not src.is_file():
        raise FileNotFoundError(f"missing encoder.onnx under {assets}")

    build_dir = assets / ".int8-build"
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True)
    tmp_model = build_dir / "encoder.int8.onnx"
    try:
        # Pass the original path so ORT can read split external tensors in place.
        # Do not onnx.load() the fp32 graph into a packed copy first.
        quantize_dynamic(
            model_input=str(src),
            model_output=str(tmp_model),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul"],
            extra_options={"EnableSubgraph": True},
            use_external_data_format=True,
        )
        gc.collect()
        published = _publish_int8(build_dir, assets)
    except Exception:
        if tmp_model.is_file():
            tmp_model.unlink()
        raise
    finally:
        if build_dir.exists():
            shutil.rmtree(build_dir, ignore_errors=True)
        gc.collect()
    _cleanup_packed_fp32(assets)
    return published


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    root = Path(argv[0]).resolve() if argv else Path(__file__).resolve().parent
    dest = dest_dir(root)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    print(f"IndicConformer destination: {dest}")
    print("Accept the gated model terms first:")
    print(f"  https://huggingface.co/{REPO_ID}")
    print("Expected conversion peak: under ~3.5 GiB. Runtime int8 peak on Mac: ~1.5 GB.")
    if int8_ready(dest):
        _cleanup_packed_fp32(_assets(dest))
        print("IndicConformer int8 CTC files already present; skipping download.")
        print("Indian-language mode is ready. Toggle it from the Voicebar menu bar.")
        return 0
    if _have_fp32_ctc_files(dest):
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
        print(f"Quantization failed: {e}", file=sys.stderr)
        print("Indian-language mode is not ready. Re-run: bash setup.sh --indic", file=sys.stderr)
        return 1
    if not int8_ready(dest):
        print("Quantization finished without a validated int8 encoder.", file=sys.stderr)
        return 1
    print("Indian-language mode is ready. Toggle it from the Voicebar menu bar.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
