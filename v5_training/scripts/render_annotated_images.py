#!/usr/bin/env python3
"""Render annotated JPGs with bboxes + decoded text burned into the pixels.

Reads results.json produced by run_onnx_inference.py and writes annotated
copies to v5_training/output/onnx-inference-preview/annotated/.
"""
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "output" / "onnx-inference-preview" / "results.json"
OUT_DIR = ROOT / "output" / "onnx-inference-preview" / "annotated"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

records = json.loads(RESULTS.read_text(encoding="utf-8"))
print(f"loaded {len(records)} records")

for rec in records:
    src = Path(rec["path"])
    img = Image.open(src).convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    long_side = max(img.size)
    # Font size scales with image — readable on both 1500-px and 2400-px plans.
    font_size = max(14, int(long_side * 0.012))
    font = ImageFont.truetype(FONT_PATH, font_size)

    for it in rec["items"]:
        quad = it["quad"]
        text = it["text"]
        # Polygon outline (red, semi-transparent fill)
        draw.polygon(
            [(p[0], p[1]) for p in quad],
            outline=(255, 64, 64, 255),
            fill=(255, 64, 64, 40),
            width=2,
        )
        if not text:
            continue
        # Anchor text just above the top edge of the bbox
        ys = [p[1] for p in quad]
        xs = [p[0] for p in quad]
        x = sum(xs) / 4
        y_top = min(ys) - font_size - 2
        if y_top < 0:
            y_top = max(ys) + 2
        # Measure for background pad
        bbox = draw.textbbox((x, y_top), text, font=font, anchor="ma")
        pad = 2
        draw.rectangle(
            (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad),
            fill=(0, 0, 0, 200),
        )
        draw.text((x, y_top), text, font=font, fill=(255, 234, 0, 255), anchor="ma")

    out_path = OUT_DIR / f"{src.stem}_annotated.jpg"
    img.save(out_path, format="JPEG", quality=88)
    print(f"  {out_path.name}  ({len(rec['items'])} bboxes)")

print(f"\nwrote {len(records)} annotated images to {OUT_DIR}/")
