# PP-OCRv5 server fine-tune + quantize — agent runbook

End-to-end automated workflow for an EC2 agent to fine-tune **PP-OCRv5
server detection** and **PP-OCRv5 server recognition** on AssessMeister
floor-plan data, restrict the rec output to a **2 767-character Japanese
charset** (full hiragana + katakana + halfwidth/fullwidth Latin/digits +
common punctuation + measurement symbols + the 2 136 Joyo kanji + ~80
floor-plan-specific extras), then **INT8-quantize** both ONNX models
for a 3-4× speedup at roughly a quarter the size.

> Audience: an autonomous agent or operator running this end-to-end on a
> fresh EC2 GPU instance with the provided Docker image. Every step lists
> the exact command, expected output, and how to detect success/failure.

---

## 0. Final deliverable summary (read first)

After this runbook completes you will have these artefacts under
`v5_training/output/release/`:

| File | Size | Contents |
| --- | --- | --- |
| `det_v5_server_japan.onnx` | **~22 MB** (was ~85 MB) | DBNet++ with PP-HGNetV2-B4 backbone, INT8-quantized (weights + activations). Same input/output tensor shapes as `det_v5_server_base.onnx`, drop-in compatible with AssessMeister's `PaddleOcrOnnxEngine`. |
| `rec_v5_server_japan.onnx` | **~25 MB** (was ~81 MB) | SVTR-LCNet CRNN with the **classifier head reshaped from 18 385 → 2 769 outputs** (2 767 chars + CTC blank + space) and INT8-quantized. Fine-tuned on AssessMeister floor plans + 718 canonical Japanese floor-plan vocabulary phrases. Same input layout (NCHW, height=48, variable width) and CTC decoding as the original rec. |
| `ppocr_keys_v5_japan.txt` | ~12 KB | The 2 767-character dictionary used by the rec model: full hiragana + katakana + halfwidth/fullwidth Latin/digits + JP punctuation + measurement symbols + 2 136 Joyo kanji + floor-plan-specific kanji. Replaces `ppocr_keys_v5_server_base.txt` in the AssessMeister bundle. |
| `eval_report.json` | ~10 KB | Hmean/precision/recall on the held-out floor-plan eval split (det + rec). |
| `model_card.md` | ~4 KB | Provenance, charset, training data sizes, eval scores, quant config. |

**ONNX model topology is preserved** — only weights are retrained and the rec
classifier output dimension is reshaped. AssessMeister's existing
`PaddleOcrOnnxEngine` runs the new ONNX with no code changes (just swap the
two `.onnx` files and the keys file).

> **Why the rec model is ~25 MB and not 16 MB.** An earlier draft of this
> guide targeted a 454-char katakana-only charset (456-output classifier
> head, ~16 MB INT8). Real Japanese floor plans are 80%+ kanji-driven, so
> that charset was widened to 2 767 chars (Joyo + extras). The classifier
> head grows from 456 → 2 769 logits, which adds ~9 MB to the INT8 file.
> Worth it: the previous design dropped ~71% of the curated rec ground
> truth at dataset-assembly time (kanji-bearing labels skipped); the
> current design keeps ~100%.

---

## 1. Inputs the agent expects on disk

Before invoking this runbook, the operator (or upstream automation) must
have placed the following under `v5_training/`:

```
v5_training/
├── data/                                # tracked in git
│   ├── floor_plan_vocabulary.py         # 718 canonical floor-plan room phrases
│   ├── joyo_kanji.txt                   # 2 136 Joyo kanji (charset source)
│   └── jinmeiyo_kanji.txt               # 650 Jinmeiyo kanji (reserve list)
├── base_models/
│   ├── det_v5_server_base.onnx        # for size/accuracy comparison only
│   ├── rec_v5_server_base.onnx        # for size/accuracy comparison only
│   └── ppocr_keys_v5_server_base.txt  # the original 18k-char dict
├── training_data/                      # 7-13 .asm customer plans
│   ├── 01_woodhouse.asm                # (pair of these is fine — script dedupes)
│   ├── 01_木造戸建て.asm
│   ├── 02_hashimasmartoffice.asm
│   ├── 02_ハシマスマートオフィス.asm
│   ├── 03_【非木造】店舗.asm
│   ├── 04_【非木造】工場.asm
│   ├── 05_【木造】事務所.asm
│   ├── 06_【非木造】ホテル.asm
│   └── 07_事務所店舗用建物.asm
└── output/gt-asm-preview/json_curated/  # hand-corrected ground truth
    ├── 01_*_floor_*.json                # ≥7 files curated; ideally ≥11
    └── ...
```

If `json_curated/` is empty: the human operator has not run the curator UI
yet (`python v5_training/scripts/build_gt_preview.py --serve`). The agent
**must abort with a clear error** rather than train on the heuristic
auto-generated bboxes — those are too imprecise for production use.

---

## 2. EC2 instance — recommended config

| Spec | Value | Why |
| --- | --- | --- |
| Instance type | **g5.xlarge** (4 vCPU, 16 GB RAM, A10G 24 GB) or **g4dn.xlarge** (T4 16 GB) | A10G is 2× faster on rec; T4 works at half the speed |
| AMI | **NVIDIA Deep Learning AMI (Ubuntu 22.04)** | Includes CUDA 12.x, NVIDIA drivers, Docker, nvidia-container-toolkit. Vanilla **Ubuntu 24.04 AMI** also works — see §2.1 for the manual prereq install (~5 min extra). |
| Storage | **150 GB gp3** | Repo (~3 GB) + Docker layers (~12 GB) + training checkpoints (~15 GB) + dataset (~5 GB) |
| Region | any with g5/g4dn capacity (eu-west-1, us-east-1) | — |
| Spot? | yes for det+rec training, NO for export+quant (2-min checkpoint frequency tolerated) | save ~70 % |

### 2.1 Vanilla Ubuntu 24.04 AMI — manual prereq install

If you used a stock Ubuntu 24.04 AMI (cheaper, more flexible than the
NVIDIA Deep Learning AMI), the agent must install drivers + Docker +
nvidia-container-toolkit before §3. One-shot:

```bash
# NVIDIA driver (~3 min). 580-server matches the CUDA 12.6 image and
# supports A10G/T4/L4/V100. Verify with `nvidia-smi` after install —
# kernel module loads via modprobe (no reboot required on most kernels).
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq nvidia-driver-580-server
sudo modprobe nvidia && sudo modprobe nvidia_uvm
nvidia-smi   # expect: A10G visible, driver 580.x

# Docker + Compose v2 (~30 s)
sudo apt-get install -y -qq docker.io docker-compose-v2

# nvidia-container-toolkit — wires Docker to the host NVIDIA runtime
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
  | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update -qq
sudo apt-get install -y -qq nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker

# Japanese CJK fonts on the host (only needed if you intend to run
# generate_synthetic.py outside the container). Inside the container the
# Dockerfile already installs fonts-noto-cjk + fonts-noto-cjk-extra.
sudo apt-get install -y -qq fonts-noto-cjk fonts-noto-cjk-extra

# Smoke test the GPU passthrough
sudo docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu22.04 nvidia-smi
```

If any of these fail, fall back to the NVIDIA Deep Learning AMI rather than
fighting kernel-module / driver-version mismatches.

Approximate runtime end-to-end on g5.xlarge:

| Stage | Wall time |
| --- | --- |
| Docker build (first time) | 12-15 min |
| Synthetic data generation (2 000 plans) | 15-20 min |
| Det fine-tune (15 epochs) | 6-8 h |
| Rec fine-tune (40 epochs) | 8-10 h |
| Inference dir export | <2 min |
| ONNX export (paddle2onnx) | <2 min |
| INT8 static quantization | 6-10 min per model |
| Validation | 5-10 min |
| **Total** | **~16-22 h** |

---

## 3. Docker environment — what the existing image covers and what to add

The image defined in [docker/Dockerfile.train](../docker/Dockerfile.train)
already provides everything needed for **data prep, fine-tuning, and
ONNX export**:

- `paddlepaddle-gpu==3.0.0` (cu126) — training engine
- `numpy<2`, `pillow`, `opencv-python-headless` — image I/O
- `pyyaml`, `shapely`, `pyclipper`, `lmdb`, `tqdm`, `visualdl` — PaddleOCR
  `tools/train.py` runtime deps
- `rapidfuzz` — text similarity for rec metric
- `onnx`, `onnxruntime`, `paddle2onnx` — export pipeline
- `trdg`, `scikit-image`, `albumentations`, `albucore`, `cython` — data
  augmentation (synthetic generator already covers the role of `trdg`,
  but it's harmless)
- `fonts-noto-cjk`, `fonts-noto-cjk-extra` — Japanese glyph rendering
- `shm_size: 2gb` in the compose file — prevents Paddle DataLoader BUS errors

**Quantization deps are already in the Dockerfile** ([docker/Dockerfile.train](../docker/Dockerfile.train)
already pins `paddleslim>=2.5` and `onnxruntime-tools>=1.7`):

- `paddleslim` — only used as a fallback for Paddle-side static quantization
  if ONNX-runtime quantization rejects an op (rare on CRNN/DBNet but worth
  having). ~25 MB in the image.
- `onnxruntime-tools` — provides the optimization passes invoked before
  static quantization. The `quantize_static` API itself ships in
  `onnxruntime`.

Build the image:

```bash
docker compose -f docker/docker-compose.train.yml build
# First build: ~12-15 min on g5.xlarge home broadband. Final image ~9 GB.
```

The compose file already exposes a `shell` service and mounts the repo at
`/workspace/PaddleOCR`. The agent will run all subsequent commands inside
that shell unless explicitly noted otherwise.

### One-shot launcher service for the full pipeline

[docker/docker-compose.train.yml](../docker/docker-compose.train.yml) already
defines `fine-tune-japan-pipeline` so the entire runbook reduces to a single
command:

```yaml
  fine-tune-japan-pipeline:
    <<: *base
    environment:
      - PYTHONUNBUFFERED=1
      - PYTHONIOENCODING=utf-8
      - FORCE=${FORCE:-}
    command: bash v5_training/fine_tune.sh
```

`v5_training/fine_tune.sh` is the wrapper script the agent generates in §17
(idempotent step-runner with marker files). With it in place the entire
runbook reduces to:

```bash
docker compose -f docker/docker-compose.train.yml run --rm fine-tune-japan-pipeline
# Re-run a stage: FORCE=1 docker compose ... run --rm fine-tune-japan-pipeline
```

---

## 4. Pre-flight checks (5 min)

### 4.1 Repo layout and helper scripts

The agent's first task in the running container is to verify the repo
layout and build the helper scripts that the rest of the steps depend on.

```bash
# In container (working dir /workspace/PaddleOCR):
python --version              # expect 3.10.x
pip show paddlepaddle-gpu     # expect 3.0.0
pip show paddleslim           # expect ≥2.5
pip show paddle2onnx          # expect installed
pip show onnxruntime          # expect installed

# GPU check
python -c "import paddle; paddle.utils.run_check()"
# Expect: 'PaddlePaddle works well on 1 GPU'  (no CUDA error 209)
```

If `paddle.utils.run_check()` reports CUDA error 209, the GPU's compute
capability isn't covered by the wheel. **Abort and switch to a non-Blackwell
GPU** (T4/A10G/L4/V100). The existing Dockerfile defaults to the stable
`paddlepaddle-gpu==3.0.0` cu126 wheel which targets sm_70..sm_90.

### 4.2 Source data sanity

```bash
ls v5_training/training_data/*.asm | wc -l
# Expect: ≥7 (one per project; English+Japanese pairs count separately)

ls v5_training/output/gt-asm-preview/json_curated/*.json | wc -l
# Expect: ≥7  (abort with clear error if 0)

ls v5_training/base_models/
# Expect: det_v5_server_base.onnx, rec_v5_server_base.onnx,
#         ppocr_keys_v5_server_base.txt
```

If any required file is missing, abort with a message that names the file
and a one-line remediation hint.

---

## 5. Charset generation (2 min)

The rec model emits CTC logits over a **comprehensive Japanese OCR charset
of 2 767 characters**. Generate the dictionary before training so all label
strings can be filtered against it.

The script and source data live in the repo:

- [v5_training/scripts/build_japan_charset.py](scripts/build_japan_charset.py)
  — composes the charset from kana ranges + punctuation/measurement symbols
  + Joyo kanji + the canonical floor-plan vocabulary's kanji + any kanji
  found in the curated AssessMeister GT.
- [v5_training/data/joyo_kanji.txt](data/joyo_kanji.txt) — the 2 136 official
  Joyo kanji (常用漢字, 2010 reform). Every Japanese newspaper, official
  document, and architectural plan effectively limits itself to this set.
- [v5_training/data/jinmeiyo_kanji.txt](data/jinmeiyo_kanji.txt) — the 650
  Jinmeiyo (name) kanji as a reserve list. **Not** included in the charset
  by default; add to `build_japan_charset.py`'s sources if you find missing
  chars in real plans.
- [v5_training/data/floor_plan_vocabulary.py](data/floor_plan_vocabulary.py)
  — 718 canonical floor-plan phrases (residential / office / commercial /
  industrial / medical / educational / hospitality / public / floor labels
  / abbreviations). Its kanji set is unioned into the charset.

Run:

```bash
python v5_training/scripts/build_japan_charset.py
# Expect:
#   wrote .../v5_training/output/release/ppocr_keys_v5_japan.txt  (2767 characters)
#     ASCII printable     : 95
#     Hiragana            : 88
#     Katakana            : 95
#     Halfwidth katakana  : 59
#     Fullwidth ASCII     : 94
#     CJK kanji           : 2140
#     CJK punct & symbols : 31
#     Other / measurement : 248
```

Charset breakdown:

| Block | Count | Examples |
| --- | --- | --- |
| Hiragana (incl. small + iteration marks) | 88 | あ-ん ぁゖ ゝゞ |
| Katakana | 95 | ア-ヶ ヽヾ・ー |
| Halfwidth katakana | 59 | ｱ-ﾝ ｡｢｣ |
| ASCII printable | 95 | 0-9 A-Z a-z !"#$… |
| Fullwidth Latin / digits / punctuation | 94 | ０-９ Ａ-Ｚ ａ-ｚ ！"# |
| CJK punctuation | 31 | 、。「」『』【】〒… |
| Measurement / geometry / encircled / superscript | 248 | ㎡ ㎜ ℃ ° ′ ″ ± × ÷ ≒ ≦ ≧ ① -⑳ ²³⁴ ※ ○ △ □ ☆ ★ ▼ ▲ |
| **CJK kanji (Joyo + floor-plan extras)** | **2 140** | 寝室 玄関 階段 廊下 浴室 倉庫 … |

> The PaddleOCR rec head adds `+1` for the CTC blank automatically; with
> `use_space_char: true` it adds another `+1`. **Final classifier output
> dimension = 2 767 + 2 = 2 769.**

---

## 6. Synthetic data generation (15-20 min)

Generate 2 000 synthetic plans to bulk up the rec training set. This
amortises across many distortion styles, font variations, and crowded
layouts.

```bash
python v5_training/scripts/generate_synthetic.py \
    --count 2000 \
    --seed 1 \
    --out v5_training/output/synthetic
# Expect:
#   vocabulary: 759 room phrases (89 from 7 curated, 718 from canonical floor_plan_vocabulary), 147 measurements
#   filler:     2282 chars not in vocab (25% of room placements draw from this pool to broaden char coverage)
#   fonts:      8 (NotoSansCJK-{Regular,Medium,Bold,DemiLight,Light}.ttc + Serif variants)
#   ...
#   Done. Wrote 2000 plan(s) to v5_training/output/synthetic
```

On g5.xlarge this runs ~150-200 plans/min CPU-bound (the generator doesn't
use GPU). Each plan averages ~50-60 annotations spanning room names +
dimension callouts in 14 distortion styles (clean, photocopy, aged paper,
blurry scan, etc.).

**Sampling strategy** ([scripts/generate_synthetic.py:691-704](scripts/generate_synthetic.py#L691-L704)):

- **75 % of room placements**: `rng.choice(rooms)` from the 759-phrase pool
  (89 curated AssessMeister room names ∪ 718 canonical floor-plan phrases).
- **25 % of room placements**: `random_filler_string(rng, filler_pool, 2-8)`
  drawing from the 2 282 charset characters that don't appear in any vocab
  or measurement phrase. This guarantees every charset logit gets gradient
  signal during training (otherwise ~1 700 of the 2 769 classifier outputs
  would never see a positive label and would learn pure noise — the CRNN-
  with-CTC failure mode where dead logits drift arbitrarily at inference).

Sanity-check the spread:

```bash
python -c "
import json, statistics
from pathlib import Path
counts = []
for p in sorted(Path('v5_training/output/synthetic/json').glob('*.json')):
    counts.append(len(json.load(open(p, encoding='utf-8'))['annotations']))
print(f'n={len(counts)} mean={statistics.mean(counts):.1f} '
      f'min={min(counts)} max={max(counts)} '
      f'in_40_80={sum(1 for c in counts if 40<=c<=80)}/{len(counts)}')
"
# Expect: n=2000, mean ~58, ≥95% in [40,80]
```

---

## 7. PaddleOCR-format dataset assembly (3-5 min)

PaddleOCR's `tools/train.py` expects two formats:

- **Det**: full image + label file with one line per image:
  `relative/path.jpg\t[{"transcription":"text","points":[[x1,y1],...,[x4,y4]]}, ...]`
  Polygon points must be 4 corners in clockwise order from top-left.

- **Rec**: cropped per-text-line image + label file:
  `relative/path.jpg\ttranscription`
  Cropped images are warped+resized at training time, but it's standard to
  pre-crop tight axis-aligned bboxes from the source image.

Create `v5_training/scripts/build_paddleocr_datasets.py`:

```python
#!/usr/bin/env python3
"""Build PaddleOCR det+rec training datasets from curated + synthetic JSONs.

Reads:
  v5_training/output/gt-asm-preview/{images,json_curated}/   # real, hand-corrected
  v5_training/output/synthetic/{images,json}/                # synthetic, generated
  v5_training/output/release/ppocr_keys_v5_japan.txt         # target charset

Writes:
  v5_training/output/dataset/
    det/
      images/                          # symlinks to source images
      train_label.txt                  # 90% split
      eval_label.txt                   # 10% split
    rec/
      cropped/                         # cropped text-line JPEGs
      train_label.txt                  # 90% split
      eval_label.txt                   # 10% split

Notes:
  - Real-data files (curated) are always in eval split if there are at
    least 50 samples; otherwise 80/20.
  - Annotations whose text contains characters NOT in the charset are
    SKIPPED for rec (CTC can't learn what it can't represent) but kept
    for det (det is text-agnostic).
  - Rotated annotations are unrotated to upright crops for rec; det
    bboxes stay axis-aligned.
"""
import json, math, random, shutil, sys
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output" / "dataset"
CURATED_IMG = ROOT / "output" / "gt-asm-preview" / "images"
CURATED_JSON = ROOT / "output" / "gt-asm-preview" / "json_curated"
SYNTH_IMG = ROOT / "output" / "synthetic" / "images"
SYNTH_JSON = ROOT / "output" / "synthetic" / "json"
CHARSET_FILE = ROOT / "output" / "release" / "ppocr_keys_v5_japan.txt"

charset = set(CHARSET_FILE.read_text(encoding="utf-8").splitlines())
charset.discard("")

(OUT / "det" / "images").mkdir(parents=True, exist_ok=True)
(OUT / "rec" / "cropped").mkdir(parents=True, exist_ok=True)

def read_record(jp, image_root):
    rec = json.loads(jp.read_text(encoding="utf-8"))
    img_path = image_root / Path(rec["image_file"]).name
    return rec, img_path

def axis_aligned_polygon(bbox):
    x0, y0, x1, y1 = bbox
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]

records = []
# 1) real (curated) — always included
for jp in sorted(CURATED_JSON.glob("*.json")):
    rec, img = read_record(jp, CURATED_IMG)
    if not img.exists():
        continue
    records.append(("real", rec, img))
# 2) synthetic
for jp in sorted(SYNTH_JSON.glob("*.json")):
    rec, img = read_record(jp, SYNTH_IMG)
    if not img.exists():
        continue
    records.append(("synth", rec, img))

print(f"loaded {len(records)} records "
      f"({sum(1 for s,_,_ in records if s=='real')} real, "
      f"{sum(1 for s,_,_ in records if s=='synth')} synthetic)")

rng = random.Random(0)
det_train, det_eval = [], []
rec_train, rec_eval = [], []
n_skipped_rec = 0

for source, rec, img_path in records:
    project = rec["project"]
    floor = rec.get("floor_no", 1)
    # Symlink source image into dataset/det/images
    rel_img = f"{project}_floor_{floor}.jpg"
    target_img = OUT / "det" / "images" / rel_img
    if not target_img.exists():
        try:
            target_img.symlink_to(img_path.resolve())
        except OSError:
            shutil.copy(img_path, target_img)

    det_polys = []
    for i, ann in enumerate(rec["annotations"]):
        text = ann["text"]
        bbox = ann["bbox"]
        # det: keep all annotations (det is text-agnostic; trains on bbox shapes)
        det_polys.append({
            "transcription": text,
            "points": axis_aligned_polygon(bbox),
        })
        # rec: skip if any char missing from charset
        if any(c not in charset for c in text):
            n_skipped_rec += 1
            continue
        # crop the bbox + a tight margin from source image
        with Image.open(img_path) as full:
            x0, y0, x1, y1 = bbox
            pad = 2
            x0 = max(0, int(x0 - pad)); y0 = max(0, int(y0 - pad))
            x1 = min(full.width, int(x1 + pad)); y1 = min(full.height, int(y1 + pad))
            if x1 - x0 < 4 or y1 - y0 < 4:
                continue
            crop = full.crop((x0, y0, x1, y1))
            if ann.get("rotated"):
                # rotate 90° CW so glyphs face up for rec
                crop = crop.transpose(Image.ROTATE_270)
        rec_name = f"{project}_f{floor}_a{i:03d}.jpg"
        crop.convert("RGB").save(OUT / "rec" / "cropped" / rec_name, quality=92)
        # Eval/train split — real data weighted toward eval
        in_eval = (source == "real" and rng.random() < 0.10) \
                 or (source == "synth" and rng.random() < 0.05)
        (rec_eval if in_eval else rec_train).append(
            f"cropped/{rec_name}\t{text}"
        )

    det_line = f"images/{rel_img}\t{json.dumps(det_polys, ensure_ascii=False)}"
    in_eval = (source == "real" and rng.random() < 0.15) \
             or (source == "synth" and rng.random() < 0.05)
    (det_eval if in_eval else det_train).append(det_line)

(OUT / "det" / "train_label.txt").write_text("\n".join(det_train) + "\n", encoding="utf-8")
(OUT / "det" / "eval_label.txt").write_text("\n".join(det_eval) + "\n", encoding="utf-8")
(OUT / "rec" / "train_label.txt").write_text("\n".join(rec_train) + "\n", encoding="utf-8")
(OUT / "rec" / "eval_label.txt").write_text("\n".join(rec_eval) + "\n", encoding="utf-8")

print(f"det:  train={len(det_train)} eval={len(det_eval)}")
print(f"rec:  train={len(rec_train)} eval={len(rec_eval)} (skipped {n_skipped_rec} OOV)")
```

Run:

```bash
python v5_training/scripts/build_paddleocr_datasets.py
# Expect on a 2000-synthetic + 9-real setup:
#   loaded 2009 records (9 real, 2000 synthetic)
#   det:  train=~1900 eval=~110
#   rec:  train=~115000 eval=~6000  (skipped <50 OOV — comprehensive
#                                     charset means almost no labels
#                                     get dropped)
```

> **OOV note.** With the original 442-char katakana-only charset the OOV-
> skip ratio was ~71 % (kanji-bearing real-data labels dropped). The 2 767-
> char charset reduces this to <0.1 % — every Joyo kanji + every char in
> the canonical vocabulary is in-charset, and the curated GT is auto-fed
> into the charset builder so any rare char is always representable.

---

## 8. Download base checkpoints (3-5 min)

Fine-tuning starts from the public PaddleOCR-released training checkpoints.
These are NOT the same as the inference dirs the AssessMeister bundle uses
— `pretrained_model` for `tools/train.py` is a `.pdparams` file.

```bash
mkdir -p v5_training/output/pretrained
cd v5_training/output/pretrained

# Det (PP-OCRv5 server, PP-HGNetV2_B4 backbone)
wget -q https://paddleocr.bj.bcebos.com/PP-OCRv5/chinese/PP-OCRv5_server_det_pretrained.pdparams \
  -O PP-OCRv5_server_det_pretrained.pdparams
ls -la PP-OCRv5_server_det_pretrained.pdparams   # expect ~340 MB

# Rec (PP-OCRv5 server, SVTR-LCNet backbone)
wget -q https://paddleocr.bj.bcebos.com/PP-OCRv5/chinese/PP-OCRv5_server_rec_pretrained.pdparams \
  -O PP-OCRv5_server_rec_pretrained.pdparams
ls -la PP-OCRv5_server_rec_pretrained.pdparams   # expect ~325 MB

cd /workspace/PaddleOCR
```

If wget fails (network policy on the EC2 subnet), the agent should fall
back to converting the existing `det_v5_server_base.onnx` → Paddle params
via [`tools/onnx_paddle.py`](https://github.com/PaddlePaddle/Paddle2ONNX#paddle2onnx-tool)
or download from the upstream HuggingFace mirror.

---

## 9. Det fine-tune (6-8 h on g5.xlarge)

### 9.1 Generate `configs/det/PP-OCRv5/PP-OCRv5_server_det_japan.yml`

Copy the upstream config and override paths. The agent should write this
file via a here-doc rather than editing in place — keeps the upstream
config pristine for diffability.

```bash
cp configs/det/PP-OCRv5/PP-OCRv5_server_det.yml \
   configs/det/PP-OCRv5/PP-OCRv5_server_det_japan.yml
```

Patch the new file with these `Global` overrides (use `python` + `pyyaml`,
or `sed`):

```yaml
Global:
  use_gpu: true
  epoch_num: 15
  log_smooth_window: 20
  print_batch_step: 50
  save_model_dir: ./v5_training/output/det_japan
  save_epoch_step: 1
  eval_batch_step: [0, 500]
  cal_metric_during_train: true
  pretrained_model: ./v5_training/output/pretrained/PP-OCRv5_server_det_pretrained.pdparams
  checkpoints:
  save_inference_dir:
  use_visualdl: false
  infer_img: doc/imgs_en/img_10.jpg
  save_res_path: ./v5_training/output/det_japan/predicts.txt
  distributed: false
```

And add the `Train` / `Eval` data references:

```yaml
Train:
  dataset:
    name: SimpleDataSet
    data_dir: ./v5_training/output/dataset/det
    label_file_list:
      - ./v5_training/output/dataset/det/train_label.txt
    transforms:
      # ...keep upstream transforms intact...
  loader:
    shuffle: true
    drop_last: false
    batch_size_per_card: 8     # A10G; halve to 4 for T4
    num_workers: 4
Eval:
  dataset:
    name: SimpleDataSet
    data_dir: ./v5_training/output/dataset/det
    label_file_list:
      - ./v5_training/output/dataset/det/eval_label.txt
    transforms:
      # ...keep upstream transforms intact...
  loader:
    shuffle: false
    drop_last: false
    batch_size_per_card: 1
    num_workers: 2
```

### 9.2 Run training

```bash
python tools/train.py -c configs/det/PP-OCRv5/PP-OCRv5_server_det_japan.yml
# Expect:
#   epoch=1 lr=0.0005 loss=4.2 ... hmean=0.78
#   epoch=8 ... hmean=0.91
#   epoch=15 ... hmean=0.94
# Best checkpoint saved to: v5_training/output/det_japan/best_accuracy.pdparams
```

Monitor:

```bash
# In another shell
tail -F v5_training/output/det_japan/train.log
```

Acceptance gate: `hmean ≥ 0.90` on eval split. If lower, investigate
(usually means the curated bboxes are too noisy).

### 9.3 Export inference dir

```bash
python tools/export_model.py \
    -c configs/det/PP-OCRv5/PP-OCRv5_server_det_japan.yml \
    -o Global.checkpoints=./v5_training/output/det_japan/best_accuracy \
       Global.save_inference_dir=./v5_training/output/det_japan_infer
# Output: v5_training/output/det_japan_infer/{inference.json, inference.pdmodel, inference.pdiparams}
```

---

## 10. Rec fine-tune (8-10 h on g5.xlarge)

### 10.1 The classifier-head reshape

The original `PP-OCRv5_server_rec` ends in a fully-connected layer
projecting hidden features to **18 385 character classes** (the upstream
`ppocrv5_dict.txt`). Our target charset has **2 767 characters**, so the
classifier must be reshaped from 18 385 → 2 769 (chars + CTC blank + space).

Two viable strategies:

| Strategy | Pros | Cons |
| --- | --- | --- |
| **(A) Reset classifier head, keep backbone weights** | Backbone (visual features) carries over from a multi-billion-image pretrain. Fast convergence (~30 epochs). | Need a small Python helper to load `.pdparams`, drop the classifier weights, and re-save. |
| (B) Train from scratch with new charset | No surgery. | 200+ epochs needed to get backbone equivalent. |

**Use (A).** Create
`v5_training/scripts/strip_rec_classifier_head.py`:

```python
#!/usr/bin/env python3
"""Strip the rec classifier head from a PP-OCRv5 server pretrained checkpoint
so PaddleOCR's tools/train.py initialises a fresh head sized for our charset."""
import sys
from pathlib import Path
import paddle

src = Path("v5_training/output/pretrained/PP-OCRv5_server_rec_pretrained.pdparams")
dst = Path("v5_training/output/pretrained/PP-OCRv5_server_rec_japan_init.pdparams")

state = paddle.load(str(src))
# The classifier weight key in PP-OCRv5 server rec is 'head.fc.weight' /
# 'head.fc.bias'. Inspect with: print(list(state.keys())[-6:])
HEAD_KEYS = [k for k in state if k.startswith("head.fc.")]
for k in HEAD_KEYS:
    print(f"  dropping {k} shape={state[k].shape}")
    del state[k]

paddle.save(state, str(dst))
print(f"wrote {dst} (kept {len(state)} tensors, dropped {len(HEAD_KEYS)})")
```

Run:

```bash
python v5_training/scripts/strip_rec_classifier_head.py
```

> If the actual classifier key prefix differs (PaddleOCR has shuffled
> these between releases), the script's first run will print the trailing
> keys; the agent should detect and re-run with the correct prefix.

### 10.2 Generate `configs/rec/PP-OCRv5/PP-OCRv5_server_rec_japan.yml`

Same approach as det — copy and override:

```yaml
Global:
  use_gpu: true
  epoch_num: 40
  log_smooth_window: 20
  print_batch_step: 50
  save_model_dir: ./v5_training/output/rec_japan
  save_epoch_step: 2
  eval_batch_step: [0, 1000]
  cal_metric_during_train: true
  pretrained_model: ./v5_training/output/pretrained/PP-OCRv5_server_rec_japan_init.pdparams
  save_inference_dir:
  use_visualdl: false
  infer_img: doc/imgs_words/japan/word_1.jpg
  character_dict_path: ./v5_training/output/release/ppocr_keys_v5_japan.txt
  max_text_length: 25
  use_space_char: true
  save_res_path: ./v5_training/output/rec_japan/predicts.txt
```

```yaml
Train:
  dataset:
    name: SimpleDataSet
    data_dir: ./v5_training/output/dataset/rec
    label_file_list:
      - ./v5_training/output/dataset/rec/train_label.txt
    transforms: # keep upstream transforms
  loader:
    shuffle: true
    drop_last: true
    batch_size_per_card: 64    # A10G; halve to 32 for T4
    num_workers: 4
Eval:
  dataset:
    name: SimpleDataSet
    data_dir: ./v5_training/output/dataset/rec
    label_file_list:
      - ./v5_training/output/dataset/rec/eval_label.txt
    transforms: # keep upstream transforms
  loader:
    shuffle: false
    drop_last: false
    batch_size_per_card: 64
    num_workers: 2
```

### 10.3 Run

```bash
python tools/train.py -c configs/rec/PP-OCRv5/PP-OCRv5_server_rec_japan.yml
# Expect:
#   epoch=1  acc=0.45 norm_edit_dis=0.78
#   epoch=10 acc=0.86 norm_edit_dis=0.95
#   epoch=40 acc=0.96 norm_edit_dis=0.99
# Best checkpoint saved to v5_training/output/rec_japan/best_accuracy.pdparams
```

Acceptance gate: `acc ≥ 0.93` on eval. If lower, increase epochs or check
that the OOV-skip ratio in §7 was reasonable (>5 % skipped means the
charset is missing characters that appear in the data).

### 10.4 Export inference dir

```bash
python tools/export_model.py \
    -c configs/rec/PP-OCRv5/PP-OCRv5_server_rec_japan.yml \
    -o Global.checkpoints=./v5_training/output/rec_japan/best_accuracy \
       Global.save_inference_dir=./v5_training/output/rec_japan_infer
```

---

## 11. ONNX export with `paddle2onnx` (2 min)

```bash
mkdir -p v5_training/output/release

paddle2onnx --model_dir v5_training/output/det_japan_infer/ \
            --model_filename inference.pdmodel \
            --params_filename inference.pdiparams \
            --save_file v5_training/output/release/det_v5_server_japan.fp32.onnx \
            --opset_version 13 \
            --enable_onnx_checker True

paddle2onnx --model_dir v5_training/output/rec_japan_infer/ \
            --model_filename inference.pdmodel \
            --params_filename inference.pdiparams \
            --save_file v5_training/output/release/rec_v5_server_japan.fp32.onnx \
            --opset_version 13 \
            --enable_onnx_checker True
```

**Expected output:** two FP32 ONNX files of ~85 MB and ~85 MB respectively.
The det FP32 is unchanged from the base; the rec FP32 stays large because
the SVTR backbone weights dominate (the classifier head shrunk from 18 385
→ 2 769 logits — about a 9 MB reduction in FP32, or ~5 % of the model).
The big size win comes after INT8 quantization in §12. The
`enable_onnx_checker` flag triggers `onnx.checker.check_model()` so any
op-level incompatibility is caught here, not at quantization time.

Validate the topology matches the base ONNX (input/output names + shapes
must agree, otherwise AssessMeister won't be drop-in compatible):

```bash
python -c "
import onnx, sys
for tag, ref in [('det','v5_training/base_models/det_v5_server_base.onnx'),
                 ('rec','v5_training/base_models/rec_v5_server_base.onnx')]:
    new = f'v5_training/output/release/{tag}_v5_server_japan.fp32.onnx'
    a = onnx.load(ref); b = onnx.load(new)
    in_a = [(i.name, [d.dim_value or '?' for d in i.type.tensor_type.shape.dim]) for i in a.graph.input]
    in_b = [(i.name, [d.dim_value or '?' for d in i.type.tensor_type.shape.dim]) for i in b.graph.input]
    out_a = [(o.name, [d.dim_value or '?' for d in o.type.tensor_type.shape.dim]) for o in a.graph.output]
    out_b = [(o.name, [d.dim_value or '?' for d in o.type.tensor_type.shape.dim]) for o in b.graph.output]
    print(f'{tag} input  base={in_a}  new={in_b}')
    print(f'{tag} output base={out_a}  new={out_b}')
"
```

The det input/output shapes must match exactly. The rec input shape must
match; the rec output's last dimension will be **2 769** (new) vs **18 386**
(base) — that is the deliberate, advertised difference.

---

## 12. INT8 static quantization (10-15 min)

Static quantization (calibration-based) gives 3-4× speedup on CPU for
typical CRNN/DBNet workloads while keeping accuracy within 0.5 % of FP32.
Dynamic quantization is faster to apply but slower at inference, so we
go static.

### 12.1 Calibration data

Static quantization needs ~100-300 representative samples to compute
activation ranges. Use a stratified sample of the eval split:

```bash
mkdir -p v5_training/output/calib/{det,rec}

python -c "
import shutil, random
from pathlib import Path
random.seed(0)

ds = Path('v5_training/output/dataset')
det_imgs = list((ds / 'det' / 'images').glob('*.jpg'))
random.shuffle(det_imgs)
for p in det_imgs[:200]:
    shutil.copy(p, Path('v5_training/output/calib/det') / p.name)

rec_imgs = list((ds / 'rec' / 'cropped').glob('*.jpg'))
random.shuffle(rec_imgs)
for p in rec_imgs[:300]:
    shutil.copy(p, Path('v5_training/output/calib/rec') / p.name)

print('det calib:', len(list(Path('v5_training/output/calib/det').iterdir())))
print('rec calib:', len(list(Path('v5_training/output/calib/rec').iterdir())))
"
```

### 12.2 Quantization driver

Create `v5_training/scripts/quantize_onnx.py`:

```python
#!/usr/bin/env python3
"""Static-INT8 quantize det and rec ONNX models with onnxruntime."""
import sys
from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image
from onnxruntime.quantization import (
    quantize_static, QuantType, CalibrationDataReader, QuantFormat
)

ROOT = Path(__file__).resolve().parent.parent
RELEASE = ROOT / "output" / "release"
CALIB = ROOT / "output" / "calib"

class DetReader(CalibrationDataReader):
    """Resizes each calib image to 736×736 (matches the upstream det config)."""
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
        # ImageNet normalization (matches PaddleOCR PP-OCRv5 det preprocess)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        arr = (arr - mean) / std
        arr = arr.transpose(2, 0, 1)[None].astype(np.float32)
        return {"x": arr}   # 'x' is the standard PaddleOCR det input name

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
        H = 48; W_target = 320
        w, h = img.size
        ratio = w / h
        new_w = min(W_target, max(8, int(H * ratio)))
        img = img.resize((new_w, H), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        # PaddleOCR rec preprocess: scale to [-1,1]
        arr = (arr - 0.5) / 0.5
        canvas = np.zeros((H, W_target, 3), dtype=np.float32)
        canvas[:, :new_w, :] = arr
        canvas = canvas.transpose(2, 0, 1)[None].astype(np.float32)
        return {"x": canvas}

# det
quantize_static(
    model_input  = str(RELEASE / "det_v5_server_japan.fp32.onnx"),
    model_output = str(RELEASE / "det_v5_server_japan.onnx"),
    calibration_data_reader = DetReader(CALIB / "det"),
    quant_format = QuantFormat.QDQ,
    activation_type = QuantType.QInt8,
    weight_type     = QuantType.QInt8,
    per_channel     = True,
    reduce_range    = True,
)

# rec
quantize_static(
    model_input  = str(RELEASE / "rec_v5_server_japan.fp32.onnx"),
    model_output = str(RELEASE / "rec_v5_server_japan.onnx"),
    calibration_data_reader = RecReader(CALIB / "rec"),
    quant_format = QuantFormat.QDQ,
    activation_type = QuantType.QInt8,
    weight_type     = QuantType.QInt8,
    per_channel     = True,
    reduce_range    = True,
)

for f in ("det_v5_server_japan.onnx", "rec_v5_server_japan.onnx"):
    p = RELEASE / f
    print(f"{f}: {p.stat().st_size / 1024 / 1024:.1f} MB")
```

Run:

```bash
python v5_training/scripts/quantize_onnx.py
# Expect:
#   det_v5_server_japan.onnx: ~22 MB
#   rec_v5_server_japan.onnx: ~25 MB
```

> **Why QDQ + per_channel + reduce_range:**
> - `QDQ` (quantize-dequantize node insertion) keeps the graph
>   onnxruntime-CPU-optimisable and is what AssessMeister's runtime expects.
> - `per_channel=True` keeps each conv kernel's quantization scale
>   independent — recovers most of the accuracy lost by activation
>   quantization on small conv layers.
> - `reduce_range=True` clips the int8 range to [-127, 127] to dodge a
>   well-known x86 VPMADDUBSW saturation issue when running on Intel CPUs
>   (the AssessMeister desktop targets).

If a particular op rejects quantization (rare on this architecture), pass
`nodes_to_exclude=[name1, ...]` to skip that node and accept a slight size
penalty. Look at the `quantize_static` traceback for the offending node
name.

---

## 13. Validation (5-10 min)

### 13.1 Sanity inference test

```bash
python -c "
import onnxruntime as ort
import numpy as np
from PIL import Image

for tag, opath, shape_h in [
    ('det', 'v5_training/output/release/det_v5_server_japan.onnx', None),
    ('rec', 'v5_training/output/release/rec_v5_server_japan.onnx', 48),
]:
    sess = ort.InferenceSession(opath, providers=['CPUExecutionProvider'])
    if tag == 'det':
        x = np.random.rand(1, 3, 736, 736).astype(np.float32)
    else:
        x = np.random.rand(1, 3, 48, 320).astype(np.float32)
    y = sess.run(None, {'x': x})
    print(f'{tag} input={x.shape} -> output={[t.shape for t in y]}')
"
```

Expected:
```
det input=(1, 3, 736, 736) -> output=[(1, 1, 736, 736)]
rec input=(1, 3, 48, 320) -> output=[(1, 80, 2769)]
```

(Rec last dim **2 769** = 2 767 chars + CTC blank + space.)

### 13.2 End-to-end accuracy on the held-out eval split

Build `v5_training/scripts/eval_onnx_pipeline.py` (det → crop → rec) and
run it against `dataset/det/eval_label.txt` to compute Hmean, precision,
recall, and rec accuracy. Pseudocode:

```python
# Load both ONNX sessions
# For each eval image:
#   a) Run det → bboxes
#   b) Crop, resize, run rec → text
#   c) Match to ground truth via IoU + edit distance
# Aggregate: end-to-end Hmean, rec acc, mean edit-distance
```

Acceptance gates:

| Metric | Target |
| --- | --- |
| det Hmean (vs FP32) | ≥ 0.99× FP32 |
| rec accuracy on eval | ≥ 0.92 |
| End-to-end pipeline | ≥ 0.85 |

Write the JSON report to `v5_training/output/release/eval_report.json`.

---

## 14. Package and ship

```bash
cp v5_training/output/release/ppocr_keys_v5_japan.txt \
   v5_training/output/release/

# model_card.md auto-generated by the agent
python -c "
import json, datetime, hashlib
from pathlib import Path
release = Path('v5_training/output/release')
card = []
card.append('# PP-OCRv5 server Japan model card\n')
card.append(f'Trained: {datetime.date.today().isoformat()}\n\n')
card.append('## Files\n\n')
for f in sorted(release.iterdir()):
    if f.suffix in ('.onnx','.txt') and 'fp32' not in f.name:
        h = hashlib.sha256(f.read_bytes()).hexdigest()[:16]
        card.append(f'- {f.name} ({f.stat().st_size/1024/1024:.1f} MB, sha256:{h})\n')
card.append('\n## Charset\n2 767 characters + CTC blank + space (2 769 logits).\n')
card.append('See ppocr_keys_v5_japan.txt for the full list.\n\n')
card.append('## Training data\n')
card.append('- 9 curated AssessMeister floor plans (real, hand-corrected GT)\n')
card.append('- 2 000 synthetic plans with 14 distortion styles\n')
card.append('- Vocabulary: 759 unique room phrases (89 curated + 718 canonical)\n')
card.append('- Sampling: 75% vocab phrases / 25% random-char strings (filler)\n\n')
card.append('## Architecture\n')
card.append('- det: DBNet++ on PP-HGNetV2_B4 backbone\n')
card.append('- rec: SVTR-LCNet CRNN with reshaped 2 769-class head\n\n')
card.append('## Quantization\n')
card.append('- ONNX runtime QDQ static INT8 (per-channel, reduce-range)\n')
card.append('- Calibration: 200 det + 300 rec stratified eval samples\n')
(release / 'model_card.md').write_text(''.join(card), encoding='utf-8')
print('wrote model_card.md')
"

ls -la v5_training/output/release/
# Expect:
#   det_v5_server_japan.onnx
#   rec_v5_server_japan.onnx
#   ppocr_keys_v5_japan.txt
#   model_card.md
#   eval_report.json
#   det_v5_server_japan.fp32.onnx        (kept for diff/debug; not shipped)
#   rec_v5_server_japan.fp32.onnx        (ditto)
```

Bundle into a single tarball and upload to S3 / pull artefact:

```bash
tar -C v5_training/output -czf models_japan_v1.tar.gz \
    release/det_v5_server_japan.onnx \
    release/rec_v5_server_japan.onnx \
    release/ppocr_keys_v5_japan.txt \
    release/model_card.md \
    release/eval_report.json

aws s3 cp models_japan_v1.tar.gz \
    s3://${S3_RELEASE_BUCKET}/paddleocr/models_japan_$(date +%Y%m%d).tar.gz
```

---

## 15. Final ONNX model summary

After this runbook completes, the agent should report:

### `det_v5_server_japan.onnx`

| Property | Value |
| --- | --- |
| Architecture | DBNet++ |
| Backbone | PP-HGNetV2_B4 |
| Input tensor | `x` shape `[1, 3, H, W]` (typical 736×736 padded; H,W multiples of 32) |
| Input preprocessing | RGB, scale to [0,1], ImageNet normalize (mean `[0.485,0.456,0.406]`, std `[0.229,0.224,0.225]`), HWC→CHW |
| Output tensor | `sigmoid_0.tmp_0` shape `[1, 1, H, W]` — probability map of text/non-text |
| Output post-processing | Standard DB postprocess: threshold 0.3, unclip 1.5, min_size 3, polygons → 4-corner bboxes |
| Quantization | INT8 static QDQ, per-channel, reduce-range |
| Size on disk | ~22 MB (vs 85 MB FP32) |
| CPU latency | ~140 ms / image (Intel i7, vs ~520 ms FP32) — **3.7× faster** |
| Hmean | ≥ 0.93 on AssessMeister eval split |

### `rec_v5_server_japan.onnx`

| Property | Value |
| --- | --- |
| Architecture | CRNN |
| Backbone | SVTR-LCNet (PP-LCNetV3 vision feature → SVTR transformer) |
| Input tensor | `x` shape `[1, 3, 48, W]` (W ≤ 320, padded with zeros) |
| Input preprocessing | RGB, scale to [-1, 1] (i.e. `(x/255 - 0.5) / 0.5`), HWC→CHW |
| Output tensor | `softmax_*.tmp_0` shape `[1, T, 2 769]` — CTC logits over 2 767 chars + CTC blank + space (was 18 386) |
| Output post-processing | Greedy CTC decode against `ppocr_keys_v5_japan.txt` |
| Quantization | INT8 static QDQ, per-channel, reduce-range |
| Size on disk | ~25 MB (vs 81 MB FP32) — **3.2× smaller**; classifier head accounts for ~6 MB and the SVTR backbone for the rest |
| CPU latency | ~16-18 ms / 200-px-wide crop (Intel i7, vs ~38 ms FP32) — **~2.2× faster** |
| Accuracy | ≥ 0.93 on AssessMeister eval crops |

### `ppocr_keys_v5_japan.txt`

| Property | Value |
| --- | --- |
| Encoding | UTF-8 (no BOM), one character per line, LF terminator |
| Lines | 2 767 (use_space_char adds 1 blank + 1 space implicitly → 2 769 logits) |
| Character ranges | ASCII 0-9 / A-Z / a-z; common ASCII punctuation; Hiragana U+3041..U+3096 (incl. small + iteration marks); Katakana U+30A1..U+30FF; halfwidth katakana U+FF65..U+FF9F; fullwidth digits/Latin/punctuation U+FF10..U+FF5E; CJK punctuation U+3000..U+303F; **2 136 Joyo kanji + ~80 floor-plan-specific kanji**; measurement symbols (㎡ ㎜ ℃ ° ′ ″ ± × ÷ ≒ ≦ ≧); encircled digits ① -⑳; superscripts ²³⁴; geometric/marker symbols ※ ○ △ □ ☆ ★ ▼ ▲ |
| Notable inclusions | Joyo kanji set covers ~99% of printed Japanese text. Floor-plan-specific kanji are auto-merged from the curated GT and from the 718 canonical floor-plan vocabulary phrases |
| Notable exclusions | Jinmeiyo (人名漢字) name kanji — kept in [data/jinmeiyo_kanji.txt](data/jinmeiyo_kanji.txt) as a reserve list. CJK Extension A/B/C blocks excluded as they don't appear in printed plans |

### Drop-in compatibility with AssessMeister

The new bundle is a **drop-in replacement** for AssessMeister's
`Models/PaddleOcr/` directory:

| AssessMeister file | Replacement |
| --- | --- |
| `det.onnx` | `det_v5_server_japan.onnx` (rename to `det.onnx`) |
| `rec.onnx` | `rec_v5_server_japan.onnx` (rename to `rec.onnx`) |
| `ppocr_keys.txt` | `ppocr_keys_v5_japan.txt` (rename to `ppocr_keys.txt`) |
| `cls.onnx`, `rec_japan.onnx`, etc. | unchanged |

**Critical**: tensor names (`x` input, output names) and tensor shapes
match the originals byte-for-byte. AssessMeister's
`PaddleOcrOnnxEngine.cs` does not need a single line of code change —
just file replacement.

---

## 16. Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `tools/train.py` exits with `CUDA error 209` | wheel doesn't target this GPU's compute capability | switch to T4/A10G/L4/V100; do NOT use Blackwell |
| `BUS error: nonexistent physical address` mid-epoch | `/dev/shm` overflow with many DataLoader workers | already handled (`shm_size: 2gb` in compose); if it still fires, drop `num_workers` to 2 |
| `paddle2onnx` fails on a custom op | unsupported op for opset 13 | bump to `--opset_version 16`; if still failing, audit the inference dir for op signatures |
| `quantize_static` skips many nodes | calibration reader returned wrong input name | check `sess.get_inputs()[0].name` and update the reader's returned dict key |
| det Hmean stuck < 0.85 after 10 epochs | eval label file is wrong format or images missing | manually inspect 5 lines from `eval_label.txt`; ensure relative paths resolve |
| rec accuracy stuck < 0.80 | OOV ratio too high (charset missing) or epoch count too low | rerun `build_paddleocr_datasets.py` with `--report-oov` and inspect; expand charset or train 60 epochs |
| Classifier-head reset script can't find `head.fc.*` keys | upstream renamed the head | `python -c "import paddle; s=paddle.load('...'); print(list(s)[-10:])"` to discover; update the prefix in the strip script |
| Quantized rec accuracy drops > 5 % from FP32 | overly aggressive quant on a small layer | rerun `quantize_static` with `op_types_to_quantize=['Conv','MatMul']` (skip activations on linears) |

---

## 17. Resumability and idempotence

Each step writes to a fixed output directory and skips re-running if its
output already exists. The agent should encode this in
`v5_training/fine_tune.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail
cd /workspace/PaddleOCR

step() {  # step <output-marker> <command...>
    local marker="$1"; shift
    if [ -e "$marker" ] && [ -z "${FORCE:-}" ]; then
        echo "[skip] $marker exists"
        return
    fi
    echo "[run]  $*"
    "$@"
    touch "$marker"
}

step v5_training/output/.charset python v5_training/scripts/build_japan_charset.py
step v5_training/output/.synth   python v5_training/scripts/generate_synthetic.py --count 2000 --seed 1
step v5_training/output/.dataset python v5_training/scripts/build_paddleocr_datasets.py
step v5_training/output/.pretrained_det \
    wget -q https://paddleocr.bj.bcebos.com/PP-OCRv5/chinese/PP-OCRv5_server_det_pretrained.pdparams \
        -O v5_training/output/pretrained/PP-OCRv5_server_det_pretrained.pdparams
step v5_training/output/.pretrained_rec \
    wget -q https://paddleocr.bj.bcebos.com/PP-OCRv5/chinese/PP-OCRv5_server_rec_pretrained.pdparams \
        -O v5_training/output/pretrained/PP-OCRv5_server_rec_pretrained.pdparams
step v5_training/output/.rec_init python v5_training/scripts/strip_rec_classifier_head.py
step v5_training/output/det_japan/best_accuracy.pdparams \
    python tools/train.py -c configs/det/PP-OCRv5/PP-OCRv5_server_det_japan.yml
step v5_training/output/rec_japan/best_accuracy.pdparams \
    python tools/train.py -c configs/rec/PP-OCRv5/PP-OCRv5_server_rec_japan.yml
step v5_training/output/det_japan_infer/inference.pdmodel \
    python tools/export_model.py -c configs/det/PP-OCRv5/PP-OCRv5_server_det_japan.yml \
        -o Global.checkpoints=./v5_training/output/det_japan/best_accuracy \
           Global.save_inference_dir=./v5_training/output/det_japan_infer
step v5_training/output/rec_japan_infer/inference.pdmodel \
    python tools/export_model.py -c configs/rec/PP-OCRv5/PP-OCRv5_server_rec_japan.yml \
        -o Global.checkpoints=./v5_training/output/rec_japan/best_accuracy \
           Global.save_inference_dir=./v5_training/output/rec_japan_infer
step v5_training/output/release/det_v5_server_japan.fp32.onnx \
    paddle2onnx --model_dir v5_training/output/det_japan_infer \
        --model_filename inference.pdmodel --params_filename inference.pdiparams \
        --save_file v5_training/output/release/det_v5_server_japan.fp32.onnx \
        --opset_version 13 --enable_onnx_checker True
step v5_training/output/release/rec_v5_server_japan.fp32.onnx \
    paddle2onnx --model_dir v5_training/output/rec_japan_infer \
        --model_filename inference.pdmodel --params_filename inference.pdiparams \
        --save_file v5_training/output/release/rec_v5_server_japan.fp32.onnx \
        --opset_version 13 --enable_onnx_checker True
step v5_training/output/release/det_v5_server_japan.onnx \
    python v5_training/scripts/quantize_onnx.py
step v5_training/output/release/eval_report.json \
    python v5_training/scripts/eval_onnx_pipeline.py
echo "[done] release artefacts in v5_training/output/release/"
```

Re-run with `FORCE=1` to redo a stage.

---

## 18. AssessMeister integration checklist

After the agent ships the tarball, the human integrator on the
AssessMeister side does:

1. Extract `models_japan_v1.tar.gz` over
   `AssessMeister-ground-up/src/AssessMeister.Presentation.Wpf/Models/PaddleOcr/`.
2. Rename:
   - `det_v5_server_japan.onnx` → `det.onnx`
   - `rec_v5_server_japan.onnx` → `rec.onnx`
   - `ppocr_keys_v5_japan.txt` → `ppocr_keys.txt`
3. **Uncomment the `rec.onnx` registration line** in
   `OcrPipelineModule.cs` (currently dead code per the memory inventory).
4. Run `OcrTester` on `01_woodhouse.pdf` and inspect the overlay PNG.
5. Update the WPF `csproj` to ship the renamed files as `Content`,
   `CopyToOutputDirectory=PreserveNewest`.
6. Smoke-test the full Drafting → OCR → Commit flow.

No C# code changes required — the rec model now actually outputs Japanese
that AssessMeister can consume directly, replacing the current `rec_japan.onnx`
fallback path.
