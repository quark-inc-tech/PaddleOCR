# `training/` — rec_new fine-tune pipeline

Self-contained pipeline that turns the AssessMeister `.asm` files into PaddleOCR training data, with a human-in-the-loop review step.

```
.asm files → embedded image + labels → det.onnx boxes → match-by-position → review UI → train_real.txt
```

## Prerequisites

```bash
pip install --user opencv-python-headless onnxruntime pyclipper shapely numpy
```

(The Docker training image at [`docker/Dockerfile.train`](../docker/Dockerfile.train) has all of these baked in. Use the host Python only for the review-data prep; training itself runs inside the container.)

## Pipeline (run from repo root)

### 1. Extract embedded floor-plan images and labels from .asm files

```bash
python training/scripts/extract_asm_metadata.py
```

For each `*.asm` in `training/source/asm_files/`, opens the ZIP, decodes the embedded base64 PNG, and dumps a sibling JSON with metadata (ImageSize / ActualSize / RoomNames[] / Dimensions[]). Outputs go to `training/generated/extracted/<asm_stem>__floor<n>.{png,json}`.

### 2. Run det.onnx and match boxes to ASM labels

```bash
python training/scripts/match_boxes_to_labels.py
```

For each extracted image:
- Letterbox to 640×640, run `training/source/det.onnx` (Paddle DBNet) → quad polygons in pixel coords
- For each box, convert centre to mm via the ImageSize ↔ ActualSize transform
- Try matching to a `RoomName.Point` (nearest within 600 mm) or to a `Dimension.Rectangle` band (slot index by cumulative `Value`)
- Save the box crop + manifest entry. Boxes that match nothing are flagged `"unmatched"` (candidate noise).

Outputs:
- `training/generated/proposals/<crop>.png`
- `training/generated/proposals.json`

### 3. Review the proposals (UI)

Start a static server inside `training/`:

```bash
cd training
python -m http.server 8765
```

Open **http://localhost:8765/review/** in a browser.

For each crop:
- ✓ Confirm — proposed label is correct, ship it
- ✗ Mark as noise — det fired on a non-text region; trains `rec_new` to output blank
- ✏ Edit the label — type a corrected label in the input box

Use the **Filter** dropdown to walk through "Pending only", "Unmatched (likely noise)", or by source. Click **⬇ Save decisions** to download `decisions.json` (drop it into `training/generated/`).

Decision colour codes (border of each card):
- gray = pending, green = confirmed, red = noise, blue = edited

### 4. Compile the PaddleOCR training list

```bash
python training/scripts/build_train_lists.py
```

Reads `decisions.json` + `proposals.json`, writes `training/generated/train_real.txt` in PaddleOCR `SimpleDataSet` format (one line per sample, tab-separated path / label). Noise-marked entries get a single space `" "` as label so CTC learns to output blank on non-text crops.

Pending (un-reviewed) entries are excluded.

## Output files

| File | Contents | Tracked in git? |
| --- | --- | :---: |
| `source/det.onnx` | Production DBNet detector | yes (large — review on commit) |
| `source/japan_PP-OCRv3_mobile_rec_pretrained.pdparams` | Warm-start checkpoint for Stage 1 | yes (large — review on commit) |
| `source/asm_files/*.asm` | 13 unique ASM project files | yes |
| `source/ppocr_keys_new.txt` | 4399-char output charset | yes |
| `source/roomname_corpus.txt` | 30k room-name strings (synthetic gen source) | yes |
| `scripts/*.py` | Pipeline scripts | yes |
| `review/index.html` | Static review UI | yes |
| `generated/extracted/*.{png,json}` | Per-floor decoded images + metadata | no |
| `generated/proposals/*.png` | Box crops awaiting review | no |
| `generated/proposals.json` | Match manifest | no |
| `generated/decisions.json` | Reviewer's decisions (download from UI) | no |
| `generated/train_real.txt` | Final PaddleOCR training file | no |

## Coordinate system reference (ASM JSON)

Useful when fixing label-matching edge cases:

- `ActualSize._width / _height` — building extent in mm.
- `ActualPadding.{Left,Top,Right,Bottom}` — mm of margin around the building inside the rendered image.
- `ImageSize._width / _height` — pixel dimensions of the embedded PNG (which depicts building + padding).
- `RoomNames[i].Point.{X,Y}` — mm coords (origin = building top-left, can be NEGATIVE if the label sits in a margin).
- `GridLines.Dimensions[j].Rectangle.{X,Y,Width,Height}` — band bbox in mm (also can be negative).
- `GridLines.Dimensions[j].Items[k].Value` — mm length the slot represents (used for proportional slot positioning).

`px_x = (mm_x + ActualPadding.Left) * ImageSize.Width / (ActualSize.Width + ActualPadding.Left + ActualPadding.Right)` (inverse for `px → mm`). Same for Y.
