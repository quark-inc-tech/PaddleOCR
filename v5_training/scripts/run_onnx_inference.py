#!/usr/bin/env python3
"""End-to-end inference using the INT8 ONNX bundle:
    - det_v5_server_japan.onnx -> bounding boxes
    - rec_v5_server_japan.onnx -> Japanese text per box

Reads every JPEG under v5_training/output/gt-asm-preview/images/ and writes
an HTML report at v5_training/output/onnx-inference-preview/index.html with:
- the original image inline
- every detected bbox drawn as a colored rectangle overlay
- a per-image list of decoded texts (sorted top-to-bottom, left-to-right)

Pure stdlib + numpy + opencv-python-headless + pyclipper + onnxruntime + PIL.
No PaddleOCR runtime dependency.
"""
import base64
import io
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pyclipper
from PIL import Image
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parent.parent
RELEASE = ROOT / "output" / "release"
IMAGES_DIR = ROOT / "output" / "gt-asm-preview" / "images"
OUT_DIR = ROOT / "output" / "onnx-inference-preview"
OUT_DIR.mkdir(parents=True, exist_ok=True)

KEYS = [k for k in (RELEASE / "ppocr_keys_v5_japan.txt").read_text(encoding="utf-8").splitlines() if k]


# ---------------------------------------------------------------------------
# Det postprocess: DBPostProcess equivalent (threshold -> contour -> unclip)
# ---------------------------------------------------------------------------
DET_THRESH = 0.3
BOX_THRESH = 0.5
MAX_CANDIDATES = 1000
UNCLIP_RATIO = 1.5
MIN_SIZE = 3


def boxes_from_bitmap(prob_map: np.ndarray, dst_w: int, dst_h: int):
    """Translate a probability map into oriented rectangle proposals.

    Returns a list of (quad_xyxy, score) pairs in destination-image
    coordinates. Mirrors the upstream DBPostProcess logic but in pure numpy.
    """
    bitmap = (prob_map > DET_THRESH).astype(np.uint8)
    src_h, src_w = bitmap.shape
    contours, _ = cv2.findContours(
        bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = contours[:MAX_CANDIDATES]

    out = []
    for c in contours:
        epsilon = 0.002 * cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, epsilon, True)
        points = approx.reshape((-1, 2))
        if len(points) < 4:
            continue

        rect = cv2.minAreaRect(points)
        (cx, cy), (w, h), angle = rect
        if min(w, h) < MIN_SIZE:
            continue
        box = cv2.boxPoints(rect)

        score = box_score_fast(prob_map, box)
        if score < BOX_THRESH:
            continue

        unclipped = unclip(box, UNCLIP_RATIO)
        if unclipped is None or len(unclipped) < 4:
            continue
        rect2 = cv2.minAreaRect(unclipped)
        if min(rect2[1]) < MIN_SIZE + 2:
            continue
        box2 = cv2.boxPoints(rect2)

        # Scale from prob-map (src) -> destination image
        sx = dst_w / src_w
        sy = dst_h / src_h
        box2[:, 0] *= sx
        box2[:, 1] *= sy
        box2[:, 0] = np.clip(box2[:, 0], 0, dst_w - 1)
        box2[:, 1] = np.clip(box2[:, 1], 0, dst_h - 1)
        out.append((box2.astype(np.int32), float(score)))

    return out


def box_score_fast(prob_map: np.ndarray, box: np.ndarray) -> float:
    h, w = prob_map.shape
    xmin = np.clip(int(box[:, 0].min()), 0, w - 1)
    xmax = np.clip(int(box[:, 0].max()), 0, w - 1)
    ymin = np.clip(int(box[:, 1].min()), 0, h - 1)
    ymax = np.clip(int(box[:, 1].max()), 0, h - 1)
    if xmax <= xmin or ymax <= ymin:
        return 0.0
    mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), dtype=np.uint8)
    box_shift = box.copy()
    box_shift[:, 0] -= xmin
    box_shift[:, 1] -= ymin
    cv2.fillPoly(mask, [box_shift.astype(np.int32)], 1)
    return float(prob_map[ymin:ymax + 1, xmin:xmax + 1][mask == 1].mean())


def unclip(box: np.ndarray, unclip_ratio: float):
    poly = Polygon(box)
    if poly.length < 1e-6:
        return None
    distance = poly.area * unclip_ratio / poly.length
    offset = pyclipper.PyclipperOffset()
    offset.AddPath(box.tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
    expanded = offset.Execute(distance)
    if not expanded:
        return None
    return np.array(expanded[0])


# ---------------------------------------------------------------------------
# Rec postprocess: greedy CTC decode against ppocr_keys_v5_japan.txt
# ---------------------------------------------------------------------------
def ctc_decode(logits: np.ndarray) -> tuple[str, float]:
    """logits: [T, 2769]. Returns (decoded text, mean logit confidence)."""
    indices = logits.argmax(axis=-1)
    confs = logits.max(axis=-1)
    out_chars = []
    out_confs = []
    prev = -1
    for idx, c in zip(indices, confs):
        if idx != prev and idx != 0:
            if idx - 1 < len(KEYS):
                out_chars.append(KEYS[idx - 1])
                out_confs.append(c)
            elif idx - 1 == len(KEYS):
                out_chars.append(" ")
                out_confs.append(c)
        prev = idx
    text = "".join(out_chars).strip()
    mean_conf = float(np.mean(out_confs)) if out_confs else 0.0
    return text, mean_conf


# ---------------------------------------------------------------------------
# Crop helpers — rotated bbox -> upright crop suitable for rec
# ---------------------------------------------------------------------------
def crop_oriented(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Warp a quadrilateral region to an axis-aligned crop sized for rec."""
    quad = order_points_clockwise(quad.astype(np.float32))
    w = max(
        np.linalg.norm(quad[0] - quad[1]),
        np.linalg.norm(quad[2] - quad[3]),
    )
    h = max(
        np.linalg.norm(quad[0] - quad[3]),
        np.linalg.norm(quad[1] - quad[2]),
    )
    w, h = int(round(w)), int(round(h))
    if w < 4 or h < 4:
        return None

    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    warped = cv2.warpPerspective(img, M, (w, h))
    # Rotate 90° CW for tall crops so glyphs are upright
    if h * 1.5 > w:
        warped = np.rot90(warped, k=3)
    return warped


def order_points_clockwise(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


# ---------------------------------------------------------------------------
# Inference loop
# ---------------------------------------------------------------------------
print(f"loading: {RELEASE/'det_v5_server_japan.onnx'}")
det_sess = ort.InferenceSession(
    str(RELEASE / "det_v5_server_japan.onnx"),
    providers=["CPUExecutionProvider"],
)
print(f"loading: {RELEASE/'rec_v5_server_japan.onnx'}")
rec_sess = ort.InferenceSession(
    str(RELEASE / "rec_v5_server_japan.onnx"),
    providers=["CPUExecutionProvider"],
)


def pad32(n: int) -> int:
    return ((n + 31) // 32) * 32


def detect(img_bgr: np.ndarray):
    h0, w0 = img_bgr.shape[:2]
    # Cap long side to keep memory reasonable; det handles dynamic input.
    long_side_target = 1280
    scale = min(1.0, long_side_target / max(h0, w0))
    if scale != 1.0:
        det_w = int(w0 * scale)
        det_h = int(h0 * scale)
    else:
        det_w, det_h = w0, h0
    det_w = pad32(det_w)
    det_h = pad32(det_h)
    resized = cv2.resize(img_bgr, (det_w, det_h))
    arr = resized.astype(np.float32) / 255.0
    arr = (arr - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    arr = arr.transpose(2, 0, 1)[None].astype(np.float32)

    out = det_sess.run(None, {"x": arr})[0][0, 0]   # [H, W] prob map
    boxes = boxes_from_bitmap(out, w0, h0)
    return boxes


def recognize(img_bgr: np.ndarray, quad: np.ndarray):
    crop = crop_oriented(img_bgr, quad)
    if crop is None:
        return "", 0.0
    H, W = 48, 320
    ch, cw = crop.shape[:2]
    new_w = min(W, max(8, int(H * cw / ch)))
    crop = cv2.resize(crop, (new_w, H))
    arr = crop.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    canvas = np.zeros((H, W, 3), dtype=np.float32)
    canvas[:, :new_w, :] = arr
    canvas = canvas.transpose(2, 0, 1)[None].astype(np.float32)
    out = rec_sess.run(None, {"x": canvas})[0][0]   # [T, 2769]
    return ctc_decode(out)


# Main loop
images = sorted(IMAGES_DIR.glob("*.jpg"))
print(f"running on {len(images)} images")
records = []
for img_path in images:
    img_pil = Image.open(img_path).convert("RGB")
    w0, h0 = img_pil.size
    img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)
    t0 = time.time()
    boxes = detect(img_bgr)
    t_det = time.time() - t0
    t0 = time.time()
    items = []
    for quad, score in boxes:
        text, conf = recognize(img_bgr, quad)
        items.append({
            "quad": quad.tolist(),
            "score": score,
            "text": text,
            "conf": conf,
        })
    t_rec = time.time() - t0
    # Sort by reading order (top-to-bottom, then left-to-right)
    items.sort(key=lambda it: (
        np.mean([p[1] for p in it["quad"]]),
        np.mean([p[0] for p in it["quad"]]),
    ))
    print(f"  {img_path.name:50s}  {len(items):3d} boxes  "
          f"det={t_det:.1f}s  rec={t_rec:.1f}s")
    records.append({
        "path": img_path,
        "name": img_path.name,
        "w": w0,
        "h": h0,
        "items": items,
    })


# ---------------------------------------------------------------------------
# HTML rendering
# ---------------------------------------------------------------------------
def to_data_uri(img_path: Path, max_w: int = 1800) -> str:
    pil = Image.open(img_path).convert("RGB")
    if pil.size[0] > max_w:
        scale = max_w / pil.size[0]
        pil = pil.resize((int(pil.size[0] * scale), int(pil.size[1] * scale)))
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=82)
    b64 = base64.b64encode(buf.getvalue()).decode()
    return "data:image/jpeg;base64," + b64, pil.size


def render_card(rec: dict) -> str:
    src, (display_w, display_h) = to_data_uri(rec["path"])
    sx = display_w / rec["w"]
    sy = display_h / rec["h"]
    rects = []
    for i, it in enumerate(rec["items"]):
        quad = np.array(it["quad"], dtype=np.float32)
        quad[:, 0] *= sx
        quad[:, 1] *= sy
        x = float(quad[:, 0].min())
        y = float(quad[:, 1].min())
        w = float(quad[:, 0].max() - x)
        h = float(quad[:, 1].max() - y)
        polygon = " ".join(f"{p[0]:.1f},{p[1]:.1f}" for p in quad)
        text = it["text"].replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        rects.append(f"""
        <polygon points="{polygon}" data-i="{i}" data-text="{text}" />
        <text x="{x + w/2:.1f}" y="{y - 2:.1f}" text-anchor="middle"
              class="bb-label">{text}</text>
        """)
    text_list = "".join(
        f'<li><code>[{it["score"]:.2f}|{it["conf"]:.2f}]</code> '
        f'{it["text"].replace("<", "&lt;").replace(">", "&gt;") or "<em>(empty)</em>"}</li>'
        for it in rec["items"]
    )
    rec_count = sum(1 for it in rec["items"] if it["text"])
    return f"""
    <section class="card">
      <header>
        <h2>{rec['name']}</h2>
        <div class="meta">{len(rec['items'])} bboxes &middot; {rec_count} non-empty texts &middot; original {rec['w']}×{rec['h']}px</div>
      </header>
      <div class="img-wrap" style="width:{display_w}px;height:{display_h}px;">
        <img src="{src}" width="{display_w}" height="{display_h}">
        <svg viewBox="0 0 {display_w} {display_h}" preserveAspectRatio="none">
          {''.join(rects)}
        </svg>
      </div>
      <details>
        <summary>Decoded text ({rec_count})</summary>
        <ol class="texts">{text_list}</ol>
      </details>
    </section>
    """


cards_html = "\n".join(render_card(r) for r in records)
total_boxes = sum(len(r["items"]) for r in records)
total_texts = sum(sum(1 for it in r["items"] if it["text"]) for r in records)

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>PP-OCRv5 Japan ONNX inference preview</title>
<style>
  body {{ background:#1a1a1a; color:#ddd; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; margin:0; padding:24px; }}
  h1 {{ font-size:1.4rem; margin:0 0 4px 0; }}
  .summary {{ color:#999; font-size:0.9rem; margin-bottom:24px; }}
  .card {{ background:#222; border-radius:8px; padding:16px; margin-bottom:24px; }}
  .card h2 {{ font-size:1.1rem; margin:0 0 4px 0; }}
  .card .meta {{ color:#888; font-size:0.85rem; margin-bottom:12px; }}
  .img-wrap {{ position:relative; max-width:100%; overflow:auto; background:#000; border:1px solid #333; }}
  .img-wrap img {{ display:block; }}
  .img-wrap svg {{ position:absolute; top:0; left:0; width:100%; height:100%; pointer-events:none; }}
  polygon {{ fill:rgba(255,80,80,0.15); stroke:#ff5050; stroke-width:1.5; }}
  .bb-label {{ fill:#ffea00; font:600 12px/1 sans-serif; paint-order:stroke; stroke:rgba(0,0,0,0.85); stroke-width:3px; }}
  details {{ margin-top:12px; }}
  details summary {{ cursor:pointer; color:#9cf; }}
  ol.texts {{ font-size:0.9rem; line-height:1.6; columns:2; column-gap:32px; }}
  ol.texts li code {{ color:#888; background:#111; padding:1px 4px; border-radius:3px; font-size:0.75rem; }}
</style>
</head>
<body>
<h1>PP-OCRv5 Japan — INT8 ONNX inference preview</h1>
<div class="summary">
  Models: <code>det_v5_server_japan.onnx</code> (22 MB) + <code>rec_v5_server_japan.onnx</code> (20 MB) &middot;
  {len(records)} images &middot; {total_boxes} bboxes detected &middot; {total_texts} non-empty texts decoded.
  Generated {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}.
</div>
{cards_html}
</body>
</html>"""

(OUT_DIR / "index.html").write_text(html, encoding="utf-8")
(OUT_DIR / "results.json").write_text(
    json.dumps(
        [
            {**r, "path": str(r["path"])}
            for r in records
        ],
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)
print(f"\nwrote {OUT_DIR/'index.html'}")
print(f"wrote {OUT_DIR/'results.json'}")
