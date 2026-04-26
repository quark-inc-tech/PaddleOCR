"""
Match det.onnx text-region boxes to ASM ground-truth labels by spatial position.

Pipeline:
  1. For each *.json in training/generated/extracted/ (paired with a same-stem .png):
       - Load image, run det -> list of boxes (px coords)
       - For each box:
           a. Convert center px -> building mm coords (using ImageSize / ActualSize / ActualPadding)
           b. Match to RoomName (nearest Point within tolerance)
              OR to Dimension band (which band Rectangle contains center -> slot index by cumulative Value)
              OR mark as "(unmatched)" candidate noise
           c. Crop the image at the box (with padding), save under training/generated/proposals/
  2. Write training/generated/proposals.json: list of {image_path, proposed_label, source, score, ...}

Run from anywhere; assumes det.onnx at training/source/det.onnx.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# Reuse our standalone det runner.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from det_inference import DetEngine  # noqa: E402


def _imread_unicode(path: Path) -> Optional[np.ndarray]:
    """cv2.imread on Windows uses ANSI APIs and fails on Japanese paths.
    Workaround: read raw bytes with Python, decode with cv2.imdecode."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:
        return None


def _imwrite_unicode(path: Path, img: np.ndarray) -> bool:
    """Mirror of _imread_unicode for output."""
    ext = path.suffix or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    buf.tofile(str(path))
    return True

# Force UTF-8 stdout on Windows.
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DET_ONNX = REPO_ROOT / "training" / "source" / "det.onnx"
EXTRACTED_DIR = REPO_ROOT / "training" / "generated" / "extracted"
PROPOSALS_DIR = REPO_ROOT / "training" / "generated" / "proposals"
PROPOSALS_JSON = REPO_ROOT / "training" / "generated" / "proposals.json"

# Matching tolerances.
ROOMNAME_MAX_DIST_MM = 600.0   # within this distance in mm, a det box may bind to a RoomName.Point
CROP_PADDING_PX = 4             # extra pixels around det bbox when saving crop


def _get(d: dict, *keys, default=None):
    """Multi-key fallback (e.g. d.get('_width', d.get('Width'))) used because ASM JSON is double-named."""
    for k in keys:
        if isinstance(d, dict) and k in d and d[k] is not None:
            return d[k]
    return default


def _build_mm_to_px_transform(meta: dict):
    """Returns (px_to_mm, mm_to_px) closures, or (None, None) if metadata is missing fields.

    ASM coordinate convention (deduced from inspection):
      - Building occupies (0, 0) -> (ActualSize.W, ActualSize.H) in mm.
      - Dimension bands and labels can sit in NEGATIVE-coord margins (e.g. dimension Rectangle.Y = -900).
      - The embedded ImageSize px raster shows the building PLUS margin.
      - ActualPadding tells us how the building rectangle is offset within the image.
    """
    img = meta.get("ImageSize") or {}
    actual = meta.get("ActualSize") or {}
    pad = meta.get("ActualPadding") or {}

    img_w = _get(img, "_width", "Width")
    img_h = _get(img, "_height", "Height")
    actual_w = _get(actual, "_width", "Width")
    actual_h = _get(actual, "_height", "Height")
    if not all([img_w, img_h, actual_w, actual_h]):
        return None, None

    # ActualPadding fields can be Left/Right/Top/Bottom in mm. If absent, assume zero (image == building).
    pad_left = _get(pad, "Left", "_left", default=0.0) or 0.0
    pad_top = _get(pad, "Top", "_top", default=0.0) or 0.0
    pad_right = _get(pad, "Right", "_right", default=0.0) or 0.0
    pad_bottom = _get(pad, "Bottom", "_bottom", default=0.0) or 0.0

    # Total mm extent depicted by the image.
    image_mm_w = actual_w + pad_left + pad_right
    image_mm_h = actual_h + pad_top + pad_bottom

    sx = img_w / image_mm_w
    sy = img_h / image_mm_h

    def mm_to_px(mm_x: float, mm_y: float) -> tuple[float, float]:
        return ((mm_x + pad_left) * sx, (mm_y + pad_top) * sy)

    def px_to_mm(px_x: float, px_y: float) -> tuple[float, float]:
        return (px_x / sx - pad_left, py := (px_y / sy - pad_top))

    return px_to_mm, mm_to_px


def _match_to_roomname(center_mm: tuple[float, float], room_names: list[dict]) -> Optional[dict]:
    """Return {"label": str, "distance_mm": float, "source": "room"} or None."""
    if not room_names:
        return None
    best = None
    cx, cy = center_mm
    for rn in room_names:
        pt = rn.get("Point") or {}
        rx = _get(pt, "X", "_x")
        ry = _get(pt, "Y", "_y")
        if rx is None or ry is None:
            continue
        d = math.hypot(cx - rx, cy - ry)
        if best is None or d < best[1]:
            best = (rn.get("RoomName") or "", d)
    if best is None or best[1] > ROOMNAME_MAX_DIST_MM:
        return None
    return {"label": best[0], "source": "room", "distance_mm": best[1]}


def _match_to_dimension(center_mm: tuple[float, float], dimensions: list[dict]) -> Optional[dict]:
    """Walk each dim band; if center falls inside its Rectangle, slice by cumulative Value to pick item."""
    cx, cy = center_mm
    for band_idx, band in enumerate(dimensions):
        rect = band.get("Rectangle") or {}
        rx = _get(rect, "X", "_x")
        ry = _get(rect, "Y", "_y")
        rw = _get(rect, "Width", "_width")
        rh = _get(rect, "Height", "_height")
        if None in (rx, ry, rw, rh) or rw <= 0 or rh <= 0:
            continue
        if not (rx <= cx <= rx + rw and ry <= cy <= ry + rh):
            continue
        items = band.get("Items") or []
        if not items:
            continue
        values = [float(_get(it, "Value", "_value", default=0.0) or 0.0) for it in items]
        total = sum(v for v in values if v > 0)
        if total <= 0:
            continue
        horizontal = rw >= rh
        # Position within the band, normalised 0..1
        rel = (cx - rx) / rw if horizontal else (cy - ry) / rh
        rel = max(0.0, min(1.0, rel))
        # Find which slot the relative position falls into
        cum = 0.0
        slot = 0
        for i, v in enumerate(values):
            if v <= 0:
                continue
            slot_end = (cum + v) / total
            if rel <= slot_end + 1e-9:
                slot = i
                break
            cum += v
        else:
            slot = len(values) - 1
        return {"label": str(int(values[slot])) if values[slot].is_integer() else str(values[slot]),
                "source": "dim", "band_idx": band_idx, "slot_idx": slot}
    return None


def _crop_with_padding(image: np.ndarray, bbox: list[int], pad: int = CROP_PADDING_PX) -> np.ndarray:
    """bbox = [x, y, w, h]. Returns the crop with `pad` px on each side, clipped to image bounds."""
    h_img, w_img = image.shape[:2]
    x, y, w, h = bbox
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(w_img, x + w + pad)
    y1 = min(h_img, y + h + pad)
    return image[y0:y1, x0:x1].copy()


def process_one(meta_json: Path, image_path: Path, engine: DetEngine,
                proposals_dir: Path) -> list[dict]:
    meta = json.loads(meta_json.read_text(encoding="utf-8"))
    img = _imread_unicode(image_path)
    if img is None:
        print(f"[skip] cannot read {image_path}")
        return []

    px_to_mm, _ = _build_mm_to_px_transform(meta)
    if px_to_mm is None:
        print(f"[skip] {meta_json.name}: incomplete coordinate metadata")
        return []

    boxes = engine.detect(img)
    print(f"[det] {image_path.name}: {len(boxes)} boxes")

    proposals = []
    for i, b in enumerate(boxes):
        x, y, w, h = b["bbox"]
        cx = x + w / 2
        cy = y + h / 2
        center_mm = px_to_mm(cx, cy)
        match = (
            _match_to_roomname(center_mm, meta.get("RoomNames", []))
            or _match_to_dimension(center_mm, meta.get("Dimensions", []))
        )
        crop = _crop_with_padding(img, [x, y, w, h])
        if crop.size == 0:
            continue
        crop_name = f"{image_path.stem}__box{i:03d}.png"
        crop_path = proposals_dir / crop_name
        if not _imwrite_unicode(crop_path, crop):
            print(f"[warn] failed to write {crop_path}")
            continue

        proposals.append({
            "id": f"{image_path.stem}__{i:03d}",
            "asm_file": meta.get("asm_file"),
            "floor_no": meta.get("floor_no"),
            "source_image": image_path.name,
            "crop_path": f"proposals/{crop_name}",
            "bbox_px": [int(x), int(y), int(w), int(h)],
            "center_mm": [round(center_mm[0], 1), round(center_mm[1], 1)],
            "det_score": round(b["score"], 4),
            "proposed_label": match["label"] if match else "",
            "match_source": match["source"] if match else "unmatched",
            "match_distance_mm": round(match.get("distance_mm", 0), 1) if match else None,
        })
    return proposals


def main() -> None:
    if not DET_ONNX.exists():
        raise SystemExit(f"det.onnx not found at {DET_ONNX}")
    if not EXTRACTED_DIR.exists():
        raise SystemExit(f"Run extract_asm_metadata.py first; missing {EXTRACTED_DIR}")
    PROPOSALS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading det.onnx ...")
    engine = DetEngine(DET_ONNX)

    all_proposals = []
    for meta_json in sorted(EXTRACTED_DIR.glob("*.json")):
        png_path = meta_json.with_suffix(".png")
        if not png_path.exists():
            continue
        all_proposals.extend(process_one(meta_json, png_path, engine, PROPOSALS_DIR))

    PROPOSALS_JSON.write_text(json.dumps(all_proposals, ensure_ascii=False, indent=2), encoding="utf-8")

    # Summary
    matched = sum(1 for p in all_proposals if p["match_source"] != "unmatched")
    unmatched = len(all_proposals) - matched
    by_source = {}
    for p in all_proposals:
        by_source[p["match_source"]] = by_source.get(p["match_source"], 0) + 1
    print(f"\nTotal det boxes: {len(all_proposals)}")
    print(f"Matched: {matched}, Unmatched: {unmatched}")
    print(f"By source: {by_source}")
    print(f"Crops: {PROPOSALS_DIR}")
    print(f"Manifest: {PROPOSALS_JSON}")


if __name__ == "__main__":
    main()
