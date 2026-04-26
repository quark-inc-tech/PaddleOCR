"""
DBNet ONNX inference + DBNet post-processing in pure Python.

Mirrors the AssessMeister production C# pipeline (PaddleOcrOnnxEngine.RunDet):
    - letterbox input to 640x640 RGB
    - subtract ImageNet mean / divide by std
    - run det.onnx -> probability map
    - threshold + connected components + unclip via pyclipper
    - return quad polygons in original image coordinates

CLI:
    python det_inference.py --image <path> [--out boxes.json] [--debug-overlay overlay.png]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import pyclipper
from shapely.geometry import Polygon

# DBNet defaults — match the production AssessMeister engine values.
DET_INPUT_SIZE = 640
DET_THRESH = 0.30
DET_BOX_THRESH = 0.6
DET_UNCLIP_RATIO = 1.5
DET_MAX_CANDIDATES = 1000
DET_MIN_BOX_SIZE = 3

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def _letterbox(img_bgr: np.ndarray, target: int = DET_INPUT_SIZE) -> Tuple[np.ndarray, float, int, int]:
    """Resize keeping aspect ratio, pad with black to (target, target). Return padded image + scale + pad offsets."""
    h, w = img_bgr.shape[:2]
    scale = target / max(h, w)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x = (target - new_w) // 2
    pad_y = (target - new_h) // 2
    canvas = np.zeros((target, target, 3), dtype=resized.dtype)
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas, scale, pad_x, pad_y


def _normalize(img_bgr_uint8: np.ndarray) -> np.ndarray:
    """BGR uint8 [H,W,3] -> RGB float NCHW [1,3,H,W] with ImageNet mean/std."""
    img = cv2.cvtColor(img_bgr_uint8, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img = (img - IMAGENET_MEAN) / IMAGENET_STD
    img = img.transpose(2, 0, 1)[None, ...].astype(np.float32)
    return img


def _get_mini_box(contour: np.ndarray) -> Tuple[List[Tuple[float, float]], float]:
    """Return min-area-rect corners (sorted) and shortest side length."""
    rect = cv2.minAreaRect(contour)
    pts = sorted(cv2.boxPoints(rect).tolist(), key=lambda p: p[0])
    if pts[1][1] > pts[0][1]:
        i1, i4 = 0, 1
    else:
        i1, i4 = 1, 0
    if pts[3][1] > pts[2][1]:
        i2, i3 = 2, 3
    else:
        i2, i3 = 3, 2
    box = [pts[i1], pts[i2], pts[i3], pts[i4]]
    return box, min(rect[1])


def _box_score(prob_map: np.ndarray, box_xy: np.ndarray) -> float:
    """Mean probability inside the polygon (used to filter low-confidence detections)."""
    h, w = prob_map.shape
    box = box_xy.copy()
    xmin = int(np.clip(np.floor(box[:, 0].min()), 0, w - 1))
    xmax = int(np.clip(np.ceil(box[:, 0].max()), 0, w - 1))
    ymin = int(np.clip(np.floor(box[:, 1].min()), 0, h - 1))
    ymax = int(np.clip(np.ceil(box[:, 1].max()), 0, h - 1))
    mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
    box[:, 0] -= xmin
    box[:, 1] -= ymin
    cv2.fillPoly(mask, box.reshape(1, -1, 2).astype(np.int32), 1)
    return float(cv2.mean(prob_map[ymin : ymax + 1, xmin : xmax + 1], mask)[0])


def _unclip(box_xy: np.ndarray, ratio: float) -> List[Tuple[int, int]]:
    """Inflate the polygon by `ratio * area / perimeter` (Vatti clipping). DBNet's standard postprocess."""
    poly = Polygon(box_xy)
    distance = poly.area * ratio / poly.length
    offset = pyclipper.PyclipperOffset()
    offset.AddPath(box_xy.tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    expanded = offset.Execute(distance)
    return expanded


def _decode_boxes(
    prob_map: np.ndarray,
    bin_map: np.ndarray,
    src_w: int,
    src_h: int,
    box_thresh: float = DET_BOX_THRESH,
    unclip_ratio: float = DET_UNCLIP_RATIO,
    min_size: int = DET_MIN_BOX_SIZE,
) -> List[Tuple[np.ndarray, float]]:
    """DBNet contour decoder: probability map + threshold mask -> list of (quad-poly, score)."""
    out_h, out_w = bin_map.shape
    result = []
    contours, _ = cv2.findContours((bin_map * 255).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours[:DET_MAX_CANDIDATES]:
        points, sside = _get_mini_box(contour)
        if sside < min_size:
            continue
        pts = np.array(points, dtype=np.float32)
        score = _box_score(prob_map, pts)
        if score < box_thresh:
            continue
        expanded = _unclip(pts, unclip_ratio)
        if not expanded or len(expanded) > 1:
            continue
        big_box = np.array(expanded[0]).reshape(-1, 1, 2).astype(np.float32)
        box, sside = _get_mini_box(big_box)
        if sside < min_size + 2:
            continue
        box = np.array(box, dtype=np.float32)
        # Map from network coord space (out_w,out_h) back to source image (src_w,src_h)
        box[:, 0] = np.clip(np.round(box[:, 0] / out_w * src_w), 0, src_w)
        box[:, 1] = np.clip(np.round(box[:, 1] / out_h * src_h), 0, src_h)
        result.append((box.astype(np.int32), score))
    return result


class DetEngine:
    """Lightweight DBNet ONNX wrapper. One instance per process."""

    def __init__(self, onnx_path: str | Path, providers: List[str] | None = None) -> None:
        self.session = ort.InferenceSession(
            str(onnx_path),
            providers=providers or ["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name

    def detect(
        self,
        image_bgr: np.ndarray,
        thresh: float = DET_THRESH,
        box_thresh: float = DET_BOX_THRESH,
        unclip_ratio: float = DET_UNCLIP_RATIO,
    ) -> List[dict]:
        """Run det on a single BGR uint8 image. Return list of {poly: 4x2 ints, score: float}.

        Boxes are in the input image's pixel coordinate system."""
        src_h, src_w = image_bgr.shape[:2]
        padded, scale, pad_x, pad_y = _letterbox(image_bgr, DET_INPUT_SIZE)
        nchw = _normalize(padded)
        out = self.session.run(None, {self.input_name: nchw})[0]
        # out shape: [1, 1, H, W] probability map at network resolution (== input)
        prob = out[0, 0]
        bin_map = (prob > thresh).astype(np.uint8)

        # Decode in padded space, then strip the letterbox pad and rescale to source image.
        boxes = _decode_boxes(prob, bin_map, padded.shape[1], padded.shape[0],
                              box_thresh=box_thresh, unclip_ratio=unclip_ratio)

        results = []
        for poly, score in boxes:
            poly = poly.astype(np.float32)
            # Subtract pad offsets, then divide by scale (letterbox scale, not separate x/y)
            poly[:, 0] = (poly[:, 0] - pad_x) / scale
            poly[:, 1] = (poly[:, 1] - pad_y) / scale
            poly[:, 0] = np.clip(poly[:, 0], 0, src_w - 1)
            poly[:, 1] = np.clip(poly[:, 1], 0, src_h - 1)
            results.append({
                "poly": poly.round().astype(np.int32).tolist(),
                "score": float(score),
                "bbox": [
                    int(poly[:, 0].min()),
                    int(poly[:, 1].min()),
                    int(poly[:, 0].max() - poly[:, 0].min()),
                    int(poly[:, 1].max() - poly[:, 1].min()),
                ],
            })
        return results


def _draw_overlay(image_bgr: np.ndarray, boxes: List[dict], out_path: Path) -> None:
    overlay = image_bgr.copy()
    for i, b in enumerate(boxes):
        poly = np.array(b["poly"], dtype=np.int32)
        cv2.polylines(overlay, [poly], True, (0, 255, 255), 2)
        x, y = poly[0]
        cv2.putText(overlay, f"{i}:{b['score']:.2f}", (int(x), int(y) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), overlay)


def main() -> None:
    ap = argparse.ArgumentParser(description="DBNet ONNX inference (Python, no Paddle dep)")
    ap.add_argument("--image", required=True)
    ap.add_argument("--onnx", default=str(Path(__file__).parent.parent / "source" / "det.onnx"))
    ap.add_argument("--out", default=None, help="Write boxes.json to this path. Default: <image>.boxes.json")
    ap.add_argument("--debug-overlay", default=None, help="Optional path for overlay PNG")
    ap.add_argument("--thresh", type=float, default=DET_THRESH)
    ap.add_argument("--box-thresh", type=float, default=DET_BOX_THRESH)
    ap.add_argument("--unclip", type=float, default=DET_UNCLIP_RATIO)
    args = ap.parse_args()

    image = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if image is None:
        raise SystemExit(f"Cannot read image: {args.image}")

    engine = DetEngine(args.onnx)
    boxes = engine.detect(image, thresh=args.thresh, box_thresh=args.box_thresh, unclip_ratio=args.unclip)

    out_path = Path(args.out) if args.out else Path(args.image).with_suffix(".boxes.json")
    out_path.write_text(json.dumps({
        "image": str(args.image),
        "image_size": [image.shape[1], image.shape[0]],
        "boxes": boxes,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[det] {len(boxes)} boxes -> {out_path}")

    if args.debug_overlay:
        _draw_overlay(image, boxes, Path(args.debug_overlay))
        print(f"[det] overlay -> {args.debug_overlay}")


if __name__ == "__main__":
    main()
