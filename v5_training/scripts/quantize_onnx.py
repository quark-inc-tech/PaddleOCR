#!/usr/bin/env python3
"""Static-INT8 quantize det and rec ONNX models with onnxruntime."""
from pathlib import Path
import numpy as np
from PIL import Image
from onnxruntime.quantization import (
    quantize_static, QuantType, CalibrationDataReader, QuantFormat
)

ROOT = Path(__file__).resolve().parent.parent
RELEASE = ROOT / "output" / "release"
CALIB = ROOT / "output" / "calib"


class DetReader(CalibrationDataReader):
    """Resizes each calib image to 736×736 (matches PP-OCRv5 det preprocess)."""

    def __init__(self, folder):
        self.files = sorted(Path(folder).glob("*.jpg"))
        self.iter = iter(self.files)

    def get_next(self):
        try:
            p = next(self.iter)
        except StopIteration:
            return None
        img = Image.open(p).convert("RGB").resize((736, 736), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        arr = arr.transpose(2, 0, 1)[None].astype(np.float32)
        return {"x": arr}


class RecReader(CalibrationDataReader):
    """Resizes each calib crop to 48×320 (rec image_shape from the config)."""

    def __init__(self, folder):
        self.files = sorted(Path(folder).glob("*.jpg"))
        self.iter = iter(self.files)

    def get_next(self):
        try:
            p = next(self.iter)
        except StopIteration:
            return None
        img = Image.open(p).convert("RGB")
        H, W_target = 48, 320
        w, h = img.size
        ratio = w / h
        new_w = min(W_target, max(8, int(H * ratio)))
        img = img.resize((new_w, H), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        # PaddleOCR rec preprocess: scale to [-1, 1]
        arr = (arr - 0.5) / 0.5
        canvas = np.zeros((H, W_target, 3), dtype=np.float32)
        canvas[:, :new_w, :] = arr
        canvas = canvas.transpose(2, 0, 1)[None].astype(np.float32)
        return {"x": canvas}


def quant(name: str, reader_cls, calib_subdir: str,
          per_channel: bool = True) -> None:
    src = RELEASE / f"{name}.fp32.onnx"
    dst = RELEASE / f"{name}.onnx"
    print(f"\n=== quantizing {src.name} -> {dst.name} "
          f"(per_channel={per_channel}) ===")
    quantize_static(
        model_input=str(src),
        model_output=str(dst),
        calibration_data_reader=reader_cls(CALIB / calib_subdir),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        reduce_range=True,
    )
    fp32 = src.stat().st_size / 1024 / 1024
    int8 = dst.stat().st_size / 1024 / 1024
    print(f"  FP32: {fp32:.1f} MB   INT8: {int8:.1f} MB   "
          f"({100 * int8 / fp32:.1f}% of FP32)")


if __name__ == "__main__":
    # det: per-channel weight quant works fine
    quant("det_v5_server_japan", DetReader, "det", per_channel=True)
    # rec: per-tensor weight quant required.
    # The focused (1 594-logit) classifier head's per-channel scales
    # over-compress the digit columns' weights and cause systematic digit
    # confusion (e.g. "3,640" -> "3,40", "1,820" -> "1,120"). Per-tensor
    # weights preserve digit accuracy at ~0.1 MB extra and ~5-10% slower
    # CPU inference. Verified on a 20-crop sanity: per-tensor 20/20,
    # per-channel 5/20, FP32 20/20.
    quant("rec_v5_server_japan", RecReader, "rec", per_channel=False)
