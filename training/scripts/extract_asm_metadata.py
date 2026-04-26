"""
Extract embedded floor-plan images and labels from .asm project files.

For each .asm in training/source/asm_files/, opens the ZIP, reads
`AssessMeister.Common,ASM.Diagram.json`, and for each Items[i]:
  - Decodes the base64 PNG into an actual PNG file under training/generated/extracted/.
  - Dumps a sibling JSON with ImageSize/ActualSize/ActualPadding/RoomNames/Dimensions
    so downstream scripts don't have to re-open ZIPs.

Output naming:
  training/generated/extracted/<asm_stem>__floor<n>.png
  training/generated/extracted/<asm_stem>__floor<n>.json

Run from anywhere; resolves repo paths relative to this file.
"""
from __future__ import annotations

import base64
import json
import os
import re
import sys
import zipfile
from pathlib import Path

# Force UTF-8 stdout on Windows so Japanese filenames print without CP1252 errors.
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SOURCE_DIR = REPO_ROOT / "training" / "source" / "asm_files"
OUT_DIR = REPO_ROOT / "training" / "generated" / "extracted"
DIAGRAM_ENTRY = "AssessMeister.Common,ASM.Diagram.json"


def _safe_stem(name: str) -> str:
    """Replace filesystem-unfriendly characters in ASM filenames so tools downstream don't choke."""
    stem = Path(name).stem
    # Replace common Japanese brackets and full-width chars that some tools dislike
    return re.sub(r"[【】「」　\(\)（）\s]+", "_", stem).strip("_")


def _decode_image(b64: str) -> bytes:
    if "," in b64[:64]:  # strip "data:image/png;base64," prefix if present
        b64 = b64.split(",", 1)[1]
    return base64.b64decode(b64)


def extract_one(asm_path: Path, out_dir: Path) -> list[Path]:
    """Returns list of .json paths written for this ASM."""
    written = []
    safe_stem = _safe_stem(asm_path.name)
    with zipfile.ZipFile(asm_path) as z:
        try:
            with z.open(DIAGRAM_ENTRY) as f:
                data = json.load(f)
        except KeyError:
            print(f"[skip] {asm_path.name}: no {DIAGRAM_ENTRY}")
            return written

    items = data.get("Items", []) or []
    for it in items:
        floor_no = it.get("FloorNo", -1)
        img_b64 = it.get("Image") or ""
        if not isinstance(img_b64, str) or len(img_b64) < 100:
            continue  # no image payload

        png_path = out_dir / f"{safe_stem}__floor{floor_no}.png"
        json_path = out_dir / f"{safe_stem}__floor{floor_no}.json"
        png_path.write_bytes(_decode_image(img_b64))

        # Strip the heavy Image field before serialising metadata.
        meta = {
            "asm_file": asm_path.name,
            "floor_no": floor_no,
            "image_path": png_path.name,
            "ImageSize": it.get("ImageSize"),
            "ActualSize": it.get("ActualSize"),
            "ActualPadding": it.get("ActualPadding"),
            "ImagePadding": it.get("ImagePadding"),
            "RoomNames": it.get("RoomNames", []) or [],
            "Dimensions": (it.get("GridLines", {}) or {}).get("Dimensions", []) or [],
        }
        json_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        written.append(json_path)
        print(f"[ok] {asm_path.name} -> floor{floor_no} "
              f"(rooms={len(meta['RoomNames'])}, dim_groups={len(meta['Dimensions'])})")
    return written


def main() -> None:
    if not SOURCE_DIR.exists():
        raise SystemExit(f"Source dir not found: {SOURCE_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    asm_files = sorted(SOURCE_DIR.glob("*.asm"))
    if not asm_files:
        raise SystemExit(f"No .asm files in {SOURCE_DIR}")

    print(f"Extracting {len(asm_files)} ASM files into {OUT_DIR}")
    total = 0
    for f in asm_files:
        try:
            total += len(extract_one(f, OUT_DIR))
        except Exception as e:
            print(f"[err] {f.name}: {e}")
    print(f"Done. {total} floor metadata files written.")


if __name__ == "__main__":
    main()
