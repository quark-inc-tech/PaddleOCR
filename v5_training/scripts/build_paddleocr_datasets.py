#!/usr/bin/env python3
"""Build PaddleOCR det+rec training datasets from curated + synthetic JSONs.

Reads:
  v5_training/output/gt-asm-preview/{images,json_curated}/   real, hand-corrected
  v5_training/output/synthetic/{images,json}/                synthetic, generated
  v5_training/output/release/ppocr_keys_v5_japan.txt         target charset

Writes:
  v5_training/output/dataset/
    det/
      images/                          symlinks to source images
      train_label.txt                  90 % split
      eval_label.txt                   10 % split
    rec/
      cropped/                         cropped text-line JPEGs
      train_label.txt                  90 % split
      eval_label.txt                   10 % split

Notes:
- Real-data files (curated) are weighted toward eval (15 % of real lines).
  Synthetic data lands mostly in train (5 % of synth lines reserved for eval).
- Annotations whose text contains characters NOT in the charset are SKIPPED
  for rec (CTC can't learn what it can't represent) but kept for det
  (det is text-agnostic).
- Rotated annotations are unrotated to upright crops for rec; det bboxes
  stay axis-aligned.
"""

import json
import os
import random
import shutil
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "dataset"
CURATED_IMG = ROOT / "output" / "gt-asm-preview" / "images"
CURATED_JSON = ROOT / "output" / "gt-asm-preview" / "json_curated"
SYNTH_IMG = ROOT / "output" / "synthetic" / "images"
SYNTH_JSON = ROOT / "output" / "synthetic" / "json"
CHARSET_FILE = ROOT / "output" / "release" / "ppocr_keys_v5_japan.txt"

if not CHARSET_FILE.exists():
    raise SystemExit(
        f"missing {CHARSET_FILE}; run build_japan_charset.py first"
    )

charset = set(CHARSET_FILE.read_text(encoding="utf-8").splitlines())
charset.discard("")
print(f"charset:        {len(charset)} characters")

(OUT / "det" / "images").mkdir(parents=True, exist_ok=True)
(OUT / "rec" / "cropped").mkdir(parents=True, exist_ok=True)


def axis_aligned_polygon(bbox):
    x0, y0, x1, y1 = bbox
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def read_record(jp: Path, image_root: Path):
    rec = json.loads(jp.read_text(encoding="utf-8"))
    img_path = image_root / Path(rec["image_file"]).name
    return rec, img_path


records = []
# 1) real (curated) — always included
for jp in sorted(CURATED_JSON.glob("*.json")):
    rec, img = read_record(jp, CURATED_IMG)
    if not img.exists():
        print(f"  [skip] curated {jp.name}: source image not found at {img}")
        continue
    records.append(("real", rec, img))

# 2) synthetic
for jp in sorted(SYNTH_JSON.glob("*.json")):
    rec, img = read_record(jp, SYNTH_IMG)
    if not img.exists():
        continue
    records.append(("synth", rec, img))

n_real = sum(1 for s, _, _ in records if s == "real")
n_synth = sum(1 for s, _, _ in records if s == "synth")
print(f"records:        {len(records)} ({n_real} real, {n_synth} synthetic)")

rng = random.Random(0)
det_train, det_eval = [], []
rec_train, rec_eval = [], []
n_skipped_rec = 0

for source, rec, img_path in records:
    project = rec["project"]
    floor = rec.get("floor_no", 1)
    rel_img = f"{project}_floor_{floor}.jpg"
    target_img = OUT / "det" / "images" / rel_img
    if target_img.is_symlink() or target_img.exists():
        # Re-create so old absolute-path symlinks (which don't resolve inside
        # the docker container's bind mount) get replaced with relative ones.
        target_img.unlink()
    # Use a RELATIVE symlink so the link resolves correctly both on the host
    # (./v5_training/...) and inside the docker container (/workspace/PaddleOCR/...).
    rel_target = os.path.relpath(img_path.resolve(), target_img.parent)
    try:
        target_img.symlink_to(rel_target)
    except OSError:
        shutil.copy(img_path, target_img)

    det_polys = []
    # Open the source image once per record so we don't re-open for every crop
    with Image.open(img_path) as full:
        full.load()  # force decode before we slice it
        W, H = full.size
        for i, ann in enumerate(rec["annotations"]):
            text = (ann.get("text") or "").strip()
            bbox = ann.get("bbox")
            if not text or not bbox or len(bbox) != 4:
                continue

            det_polys.append({
                "transcription": text,
                "points": axis_aligned_polygon(bbox),
            })

            # rec: skip if any char is missing from charset
            if any(c not in charset for c in text):
                n_skipped_rec += 1
                continue

            x0, y0, x1, y1 = bbox
            pad = 2
            x0 = max(0, int(x0 - pad))
            y0 = max(0, int(y0 - pad))
            x1 = min(W, int(x1 + pad))
            y1 = min(H, int(y1 + pad))
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            crop = full.crop((x0, y0, x1, y1))
            if ann.get("rotated"):
                crop = crop.transpose(Image.ROTATE_270)

            rec_name = f"{project}_f{floor}_a{i:03d}.jpg"
            crop.convert("RGB").save(
                OUT / "rec" / "cropped" / rec_name, quality=92
            )

            in_eval = (
                (source == "real" and rng.random() < 0.10)
                or (source == "synth" and rng.random() < 0.05)
            )
            (rec_eval if in_eval else rec_train).append(
                f"cropped/{rec_name}\t{text}"
            )

    det_line = (
        f"images/{rel_img}\t"
        f"{json.dumps(det_polys, ensure_ascii=False)}"
    )
    in_eval = (
        (source == "real" and rng.random() < 0.15)
        or (source == "synth" and rng.random() < 0.05)
    )
    (det_eval if in_eval else det_train).append(det_line)

(OUT / "det" / "train_label.txt").write_text(
    "\n".join(det_train) + "\n", encoding="utf-8"
)
(OUT / "det" / "eval_label.txt").write_text(
    "\n".join(det_eval) + "\n", encoding="utf-8"
)
(OUT / "rec" / "train_label.txt").write_text(
    "\n".join(rec_train) + "\n", encoding="utf-8"
)
(OUT / "rec" / "eval_label.txt").write_text(
    "\n".join(rec_eval) + "\n", encoding="utf-8"
)

print(f"det:            train={len(det_train)} eval={len(det_eval)}")
print(f"rec:            train={len(rec_train)} eval={len(rec_eval)} "
      f"(skipped {n_skipped_rec} OOV instances)")
