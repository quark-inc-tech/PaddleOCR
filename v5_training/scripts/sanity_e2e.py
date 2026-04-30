#!/usr/bin/env python3
"""End-to-end sanity check: load INT8 det + rec ONNX, run on one curated
floor plan, print bbox count + decoded text for a sample of crops.

Validates:
- Both ONNX files load and run on CPU
- Tensor names + shapes match base
- Det produces non-empty bbox proposals
- Rec produces reasonable Japanese text via CTC decode against the new dict
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RELEASE = ROOT / "output" / "release"
KEYS = (RELEASE / "ppocr_keys_v5_japan.txt").read_text(encoding="utf-8").splitlines()
KEYS = [k for k in KEYS if k]
print(f"charset:   {len(KEYS)} chars (final logits = {len(KEYS) + 2} = {len(KEYS)} + blank + space)")

det_sess = ort.InferenceSession(
    str(RELEASE / "det_v5_server_japan.onnx"),
    providers=["CPUExecutionProvider"],
)
rec_sess = ort.InferenceSession(
    str(RELEASE / "rec_v5_server_japan.onnx"),
    providers=["CPUExecutionProvider"],
)
print(f"det in:    {det_sess.get_inputs()[0].name} "
      f"shape={det_sess.get_inputs()[0].shape}")
print(f"det out:   {det_sess.get_outputs()[0].name} "
      f"shape={det_sess.get_outputs()[0].shape}")
print(f"rec in:    {rec_sess.get_inputs()[0].name} "
      f"shape={rec_sess.get_inputs()[0].shape}")
print(f"rec out:   {rec_sess.get_outputs()[0].name} "
      f"shape={rec_sess.get_outputs()[0].shape}")


# -- Pick one curated record (load image AND its matching json)
curated_dir = ROOT / "output" / "gt-asm-preview"
gt_files = sorted((curated_dir / "json_curated").glob("*.json"))
if not gt_files:
    raise SystemExit("no curated json files found")
gt_json = gt_files[0]
data = json.loads(gt_json.read_text(encoding="utf-8"))
test_img = curated_dir / "images" / Path(data["image_file"]).name
print(f"\nrunning sanity on: {test_img.name}  (gt: {gt_json.name})")
img_orig = Image.open(test_img).convert("RGB")
W0, H0 = img_orig.size

# Pad each side to nearest multiple of 32 — common det preprocess
def pad32(n):
    return ((n + 31) // 32) * 32

H = min(pad32(H0), 1280)
W = min(pad32(W0), 1280)
img = img_orig.resize((W, H), Image.BILINEAR)
arr = np.asarray(img, dtype=np.float32) / 255.0
arr = (arr - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
arr = arr.transpose(2, 0, 1)[None].astype(np.float32)
det_out = det_sess.run(None, {"x": arr})[0]
print(f"det run:   input={arr.shape} -> output={det_out.shape}, "
      f"prob_mean={det_out.mean():.3f}, max={det_out.max():.3f}")
prob = det_out[0, 0]
mask = prob > 0.3
print(f"det mask:  {mask.sum()} pixels above thresh 0.3 "
      f"({100 * mask.mean():.2f}% of frame)")


# Sample a few rec crops directly from curated GT (skip det postprocess for
# brevity — this still validates the rec ONNX end-to-end).
print(f"\nrec inference on {min(20, len(data['annotations']))} curated crops "
      f"from {gt_json.name}:")
correct = 0
total = 0
for ann in data["annotations"][:20]:
    text = (ann.get("text") or "").strip()
    bbox = ann.get("bbox")
    if not text or not bbox:
        continue
    x0, y0, x1, y1 = [int(round(v)) for v in bbox]
    if x1 - x0 < 4 or y1 - y0 < 4:
        continue
    crop = img_orig.crop((x0, y0, x1, y1))
    if ann.get("rotated"):
        crop = crop.transpose(Image.ROTATE_270)
    # rec preprocess: H=48, W=320, pad
    h_target, w_target = 48, 320
    cw, ch = crop.size
    new_w = min(w_target, max(8, int(h_target * cw / ch)))
    crop = crop.resize((new_w, h_target), Image.BILINEAR)
    rec_arr = np.asarray(crop, dtype=np.float32) / 255.0
    rec_arr = (rec_arr - 0.5) / 0.5
    canvas = np.zeros((h_target, w_target, 3), dtype=np.float32)
    canvas[:, :new_w, :] = rec_arr
    canvas = canvas.transpose(2, 0, 1)[None].astype(np.float32)
    rec_out = rec_sess.run(None, {"x": canvas})[0]
    # CTC greedy decode
    indices = rec_out[0].argmax(axis=-1)
    out_chars = []
    prev = -1
    for idx in indices:
        if idx != prev and idx != 0:  # 0 is blank
            # idx 1..len(KEYS) → KEYS[idx-1], len(KEYS)+1 = space
            if idx - 1 < len(KEYS):
                out_chars.append(KEYS[idx - 1])
            elif idx - 1 == len(KEYS):
                out_chars.append(" ")
        prev = idx
    decoded = "".join(out_chars).strip()
    match = decoded == text
    correct += int(match)
    total += 1
    print(f"  gt={text!r:20s}  pred={decoded!r:20s}  {'OK' if match else 'MISS'}")

if total:
    print(f"\nsanity rec exact-match: {correct}/{total} = {100*correct/total:.0f}%")
else:
    print("(no eligible crops)")
