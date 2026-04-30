# v5 training assets

This directory holds the inputs for the PP-OCRv5 server fine-tuning pipeline
that produces a Japanese-only floor-plan OCR model bundle for AssessMeister.
The end-to-end runbook lives in [fine_tune_agent_guide.md](fine_tune_agent_guide.md).

The big data files (ONNX base models, `.asm` customer plans, generated
synthetic plans, training checkpoints) are NOT tracked in git — they are
either too large for GitHub's 100 MB per-file limit or proprietary. The
committed parts are this README, the agent runbook, the `scripts/` tooling,
and the `data/` sources (vocabulary + Joyo kanji list).

The repo-root `.gitignore` rule:

```
/v5_training/*
!/v5_training/README.md
!/v5_training/fine_tune_agent_guide.md
!/v5_training/scripts/
!/v5_training/data/
```

## Expected layout

```
v5_training/
├── README.md                                   (tracked)
├── fine_tune_agent_guide.md                    (tracked) end-to-end runbook
├── scripts/                                    (tracked)
│   ├── build_gt_preview.py                     extracts per-floor JPEGs +
│   │                                           annotations from each .asm
│   ├── build_japan_charset.py                  composes ppocr_keys_v5_japan.txt
│   │                                           from data/ sources + curated GT
│   └── generate_synthetic.py                   2 000-plan synthetic generator
│                                               (75% vocab + 25% random-char filler)
├── data/                                       (tracked)
│   ├── floor_plan_vocabulary.py                718 canonical floor-plan room
│   │                                           phrases across 10 categories
│   ├── joyo_kanji.txt                          2 136 Joyo kanji (charset source)
│   └── jinmeiyo_kanji.txt                      650 Jinmeiyo (name) kanji
│                                               — reserve, NOT in default charset
├── base_models/                                (ignored)
│   ├── det_v5_server_base.onnx                 ~85 MB  detection base model
│   ├── rec_v5_server_base.onnx                 ~81 MB  recognition base model
│   └── ppocr_keys_v5_server_base.txt           ~92 KB  character dictionary
├── training_data/                              (ignored)
│   ├── 01_woodhouse.asm                        residential
│   ├── 02_hashimasmartoffice.asm               office
│   ├── 03_【非木造】店舗.asm                    shop
│   ├── 04_【非木造】工場.asm                    factory
│   ├── 05_【木造】事務所.asm                    wood office
│   ├── 06_【非木造】ホテル.asm                  hotel
│   ├── 07_事務所店舗用建物.asm                  mixed-use
│   └── …                                       any number of .asm files,
│                                               flat or in subdirs (rglob'd)
└── output/                                     (ignored)
    ├── gt-asm-preview/                         produced by build_gt_preview.py
    │   ├── index.html                          dark-theme curator UI
    │   ├── images/<project>_floor_<n>.jpg      per-floor JPEG (extracted as-is)
    │   ├── json/<project>_floor_<n>.json       auto-generated assumed bboxes
    │   └── json_curated/<project>_floor_<n>.json  manual edits saved here
    ├── synthetic/                              produced by generate_synthetic.py
    │   ├── images/synth_NNNN.jpg               2 000 generated floor plans
    │   └── json/synth_NNNN.json                matching annotation records
    └── release/                                produced by build_japan_charset.py
        └── ppocr_keys_v5_japan.txt             2 767 chars (the rec output dict)
```

## How to populate

- **`base_models/`** — copy the PP-OCRv5 server detection/recognition ONNX
  files and the character dictionary from the AssessMeister model bundle (or
  re-export them from a stock PP-OCRv5 server checkpoint with
  `tools/export_model.py` followed by `paddle2onnx`).
- **`training_data/`** — request the customer plan set from the AssessMeister
  team. Drop `.asm` files directly under `training_data/`; nested subdirs are
  also picked up.

## .asm file structure

Each `.asm` is a zip of seven UTF-8-with-BOM JSON entries (parse with
`utf-8-sig`):

| Entry                                          | Size  | Purpose                                          |
| ---------------------------------------------- | ----- | ------------------------------------------------ |
| `AssessMeister.Common,ASM.Status.json`         | 0.5 K | metadata + signature                             |
| `AssessMeister.Common,ASM.House.json`          | ~90 K | walls / roof / floor / foundation / joinery     |
| `AssessMeister.Common,ASM.Diagram.json`        | ~400 K| ★ per-floor diagram metadata + base64 JPEGs     |
| `AssessMeister.Common,ASM.Equipment.json`      | ~6 K  | building equipment items                         |
| `AssessMeister.Common,ASM.Construction.json`   | ~1 K  | construction items                               |
| `AssessMeister.Common,ASM.Segments.json`       | ~1 M  | ★ 475×475 per-pixel class index map per floor   |
| `AssessMeister.Common,ASM.Master.json`         | ~50 K | ★ master catalogues (incl. room-type catalog)   |

**Diagram.Items[]** — one entry per floor. Each carries:
- `Image` — base64-encoded JPEG of the rendered floor plan (room names and
  dimension callouts are already drawn in — this is the OCR target).
- `ImageSize` (px) and `ActualSize` (mm) — for mm↔px transforms.
- `ActualPadding` / `ImagePadding` — margin in mm / px around the building
  footprint.
- `GridLines.HorizontalValues` / `VerticalValues` — grid spans in mm; the
  printed dimension callouts are these values.

**House.Floor.Items[].Room.Items[]** — one entry per room instance. Each has
`Name` (Japanese) and `InnerWall.Items[]` (point pairs in mm, building-origin
basis). The room's bbox/centroid is the min/max envelope of those points.

**Master.Segments.Items[]** — per-project room-type catalog. Maps a stable
`Code` (e.g. `Living`, `JapaneseRoom`) to a Japanese display `Name`. The
display name varies per ASM context (e.g. `Living` → 「リビング」 in the
woodhouse ASM, 「応接室」 in the office ASM). Used by the segmentation pipeline
to resolve a class index back to a room name.

**Segments.Items[].OriginalSegments** — 475×475 integer matrix of class
indices (the wall-extraction model's output). Each integer indexes into
`Master.Segments.Items[].No`. Useful for segmentation fine-tuning, less so for
text recognition.

## Ground-truth curator tool

`scripts/build_gt_preview.py` walks every `.asm` it finds under
`training_data/`, extracts the embedded floor JPEGs from `Diagram.Items[]`,
writes assumed-bbox JSON, and serves an interactive curator UI for
hand-correcting bboxes and labels.

### Build only (static viewer)

```bash
python v5_training/scripts/build_gt_preview.py
# → open v5_training/output/gt-asm-preview/index.html in a browser
```

In static mode the Save button is disabled (no server to receive POSTs).

### Curate (recommended)

```bash
python v5_training/scripts/build_gt_preview.py --serve
# → http://localhost:8080/  (Ctrl+C to stop)
```

The `--serve` flag rebuilds outputs then starts a localhost-only HTTP server
on port 8080 (override with `--port`). The page loads the manifest from the
server, so the **Save** button on each card POSTs back and the JSON lands in
`json_curated/<project>_floor_<n>.json`.

Re-runnable: each invocation wipes `images/`, `json/`, and `index.html` and
rebuilds from scratch. **`json_curated/` is never touched** — manual edits
survive across rebuilds.

### Resume curation (no rebuild)

```bash
python v5_training/scripts/build_gt_preview.py --serve-only
```

Skips extraction entirely and serves whatever is already in
`output/gt-asm-preview/`. Useful when you've stopped the server mid-session
and want to pick up where you left off without re-decoding all `.asm` files.
Errors out if `json/` is empty (run without `--serve-only` first).

### Curator UI

Each floor renders as a full-width card stacked vertically. Per card:
- **Status badge**: `✓ curated` (green) when a curated file exists, or
  `⚠ no curated file (showing assumed bboxes)` (red) when only the auto JSON
  is available, or `● unsaved changes` (yellow) after any edit.
- **+ Add bbox**: toggle add-mode, then click on the image to drop a new
  bbox at that point (default 100×32 px, type `room_name`, text `NEW`).
- **💾 Save**: POST the current annotation list to
  `/api/save/<file>.json` → server writes `json_curated/<file>.json`.

Interaction:
- **Click** a bbox to select it (handles appear, editor bar shows below).
- **Drag** a bbox body to move; **drag** any of the 8 handles to resize.
- **Edit** text in the editor bar input — updates live.
- **Type select** changes annotation type (`room_name` / `grid_horizontal` /
  `grid_vertical`).
- **Delete** button or `Del`/`Backspace` key removes the selected bbox.
- **Esc** deselects.
- Header checkboxes toggle visibility of all bboxes / all text overlays.

## Vocabulary + charset (data/ directory)

The rec model's output charset and the synthetic generator's room-name
vocabulary are both sourced from files under `data/`:

- **`data/floor_plan_vocabulary.py`** — 718 canonical Japanese floor-plan
  phrases organised in 10 categories (residential 143, office 138,
  commercial 82, industrial 87, medical 76, educational 59, hospitality 55,
  public 35, floor labels 80, abbreviations 38). The `flatten()` helper
  returns the deduped union. Extend a category list to add new vocabulary;
  no other code change is required.
- **`data/joyo_kanji.txt`** — the 2 136 official Joyo kanji (常用漢字, 2010
  reform). One char per line, UTF-8. This is the kanji backbone of the
  charset — every Japanese newspaper, official document, and architectural
  plan effectively limits itself to this set.
- **`data/jinmeiyo_kanji.txt`** — the 650 Jinmeiyo (人名漢字) name kanji.
  Reserve list, **not** included in the default charset. If you find real-
  plan labels with name kanji being misread, append the missing chars to
  `build_japan_charset.py`'s sources.

Build the rec output dictionary:

```bash
python v5_training/scripts/build_japan_charset.py
# → v5_training/output/release/ppocr_keys_v5_japan.txt  (2 767 characters)
# Composition: 88 hiragana + 95 katakana + 59 halfwidth katakana +
#              94 fullwidth Latin/digits + 95 ASCII printable +
#              31 CJK punctuation + 248 measurement/symbol +
#              2 140 CJK kanji (Joyo + floor-plan extras)
```

The PaddleOCR rec head adds `+1` for the CTC blank automatically; with
`use_space_char: true` it adds another `+1`. **Final classifier output
dimension = 2 767 + 2 = 2 769 logits.**

## Synthetic data generator

`scripts/generate_synthetic.py` produces new floor-plan-like training images
that draw their vocabulary from a union of the curated AssessMeister GT and
the canonical `data/floor_plan_vocabulary.py` (~759 unique phrases). Use it
to bulk up the rec fine-tune set with adversarial samples.

```bash
python v5_training/scripts/generate_synthetic.py --count 50 --seed 1
# → v5_training/output/synthetic/images/synth_NNNN.jpg
# → v5_training/output/synthetic/json/synth_NNNN.json
```

**Sampling strategy** (each room placement on each plan):

- **75 %**: `rng.choice(rooms)` from the 759-phrase vocabulary pool.
- **25 %**: `random_filler_string()` drawing from the 2 282 charset
  characters that don't appear in any vocab/measurement phrase. This
  guarantees every charset logit gets gradient signal during rec training,
  preventing the CRNN-with-CTC failure mode where dead logits drift
  arbitrarily at inference.

Each invocation generates `--count` plans, each with a unique random layout:

- Building footprint: random rectangle with optional notch/wing for irregular
  outlines. Recursive partition into 4–10 rooms, each labelled with a sampled
  name (mixed orientation: tall rooms get rotated CCW labels).
- Multiple Japanese fonts cycled per text element. On Linux the script
  uses `fonts-noto-cjk` / `fonts-noto-cjk-extra` (Noto Sans CJK Regular /
  Medium / Bold / DemiLight / Light + Noto Serif CJK Regular / Medium /
  Bold = 8 fonts). On Windows it uses Yu Gothic, Meiryo, MS Gothic, MS
  Mincho, BIZ-UD families. Both font sets ship as `.ttc` files that
  cover the full Joyo + hiragana + katakana ranges.
- Realistic decorations: door arcs, stair tread lines, diagonal hatch fills
  (tatami / tile feel), section markers (A-A', B-B') with dashed lines and
  circle endpoints.
- Perimeter dimension callouts on all four sides, mirroring the comma-grouped
  mm format from real plans.
- **Disorientation pass**: 18-30 % of placed labels get a thin horizontal or
  vertical line that grazes the bbox edge, plus 15-40 random scattered noise
  segments (solid + dashed) — emulating the dimension extension lines and
  measurement ticks that frequently overlap text in real construction plans.
- **Document-condition distortions**: each plan rolls a random "style" from
  14 recipes that simulate how the floor plan reaches the OCR pipeline in the
  wild. The chosen style is recorded on the JSON (`"distortion": "..."`) so
  you can stratify evaluation by style.

  | Style | Effect stack |
  | --- | --- |
  | `clean` | no post-processing (≈28 % of plans) |
  | `photocopy_grey` | grey tint + speckle + slight contrast bump |
  | `old_paper_yellow` | warm tint + grain + mild contrast drop |
  | `faded_scan` | very light tint + small blur + low contrast |
  | `blurry_scan` | Gaussian blur (radius 0.8-1.6) |
  | `noisy_scan` | grain + salt-pepper + heavy JPEG artifacts |
  | `dim_lighting` | brightness drop + optional vignette |
  | `high_contrast` | contrast boost (1.35-1.75×) |
  | `speckled` | dense dot peppering + grain |
  | `sepia` | desaturate + warm tint |
  | `bluish_print` | partial desaturate + cool tint (blueprint feel) |
  | `dirty_photocopy` | tint + speckle + salt-pepper + horizontal streaks |
  | `vignette_aged` | warm tint + strong vignette + grain |
  | `streaky_photocopy` | roller streaks + grey wash + speckle |

  All effects are applied *after* the rendering pass, so bounding boxes
  remain pixel-accurate. Bbox annotations are not translated, scaled, or
  rotated by the distortion stack.

  Numpy is used for grain, speckle, salt-pepper, and vignette. If numpy
  isn't installed, those particular effects degrade gracefully (no-op);
  tints, blur, contrast, JPEG, and streaks all still apply.

Output schema matches the curated JSON format (with a `"synthetic": true`
flag) so the resulting (image, JSON) pairs feed directly into the existing
training pipeline.

### View synthetic plans in the curator UI

The curator's `--serve-only` mode now regenerates `index.html` from whatever
records it finds, so it works on any output directory:

```bash
# 1. Generate
python v5_training/scripts/generate_synthetic.py --count 20 --seed 1

# 2. View at http://localhost:8080/
python v5_training/scripts/build_gt_preview.py --serve-only --out v5_training/output/synthetic
```

Saves on a synthetic plan land in `output/synthetic/json_curated/` (the server
creates the dir on first POST), so you can hand-correct generated bboxes the
same way as real plans.

### Annotation types

Every record in `json/<project>_floor_<n>.json` (and the curated overlay)
carries an `annotations` list. Each annotation has a `type`:

| Type          | Source                                       | Bbox accuracy |
| ------------- | -------------------------------------------- | ------------- |
| `room_name`   | `House.Floor.Items[].Room.Items[]`           | centroid-anchored, sized heuristically by char count and clamped to the room polygon |
| `measurement` | `Diagram.Items[].GridLines.{Horizontal,Vertical}Values` | placed mid-span in the top (horizontal) or left (vertical) padding strip; `axis: "horizontal" \| "vertical"` recorded on the annotation |

The auto-generated bboxes are heuristic — the `.asm` does not store the
rendered text extent directly. The curator UI exists precisely to hand-correct
these into actual OCR ground truth.
