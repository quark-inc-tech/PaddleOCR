# Training Docker setup

Same image runs on:

- **Local Win11 + Docker Desktop + RTX 5060** — for dev/iteration. GPU support depends on whether the Paddle nightly wheel includes sm_120 (Blackwell). If it doesn't, training falls back to CPU-only here (very slow); use EC2 instead.
- **EC2 g5.xlarge (A10G 24 GB) or similar non-Blackwell GPU** — for actual training runs. Always works.

## Build

From repo root:

```bash
docker compose -f docker/docker-compose.train.yml build
```

First build pulls ~4 GB of base image and installs Paddle GPU + deps, ~10–15 min on home broadband.

## Smoke-test GPU support

```bash
docker compose -f docker/docker-compose.train.yml run --rm gpu-check
```

Look for `PaddlePaddle works well on 1 GPU.` **and no `CUDA error 209` lines above it**. If you see error 209s, the wheel doesn't have kernels for your GPU's compute capability. The success line is misleading — Paddle has CPU fallbacks.

## Interactive shell (for ad-hoc commands)

```bash
docker compose -f docker/docker-compose.train.yml run --rm shell
```

Drops you in `/workspace/PaddleOCR` with the repo mounted live.

## Available compose services

```bash
docker compose -f docker/docker-compose.train.yml run --rm <service>
```

| Service | What it runs |
| --- | --- |
| `gpu-check` | `paddle.utils.run_check()` — confirms GPU is wired through |
| `shell` | Interactive bash in `/workspace/PaddleOCR` with the repo mounted |
| `train-finetune` | `tools/train.py -c configs/rec/multi_language/rec_new_finetune.yml` |
| `train-finetune-stage2` | Stage-2 rec fine-tune (real data) |
| `export-rec-new` | Export trained rec to Paddle inference dir |
| `export-rec-new-stage2` | Same, for stage-2 checkpoint |
| `fine-tune-japan-pipeline` | **Full PP-OCRv5 server fine-tune + INT8 ONNX quantize** end-to-end (runs `v5_training/fine_tune.sh` — see [v5_training/fine_tune_agent_guide.md](../v5_training/fine_tune_agent_guide.md)). Idempotent; rerun a stage with `FORCE=1`. |

## Why this layout

- **Repo is mounted, not COPY'd** — code changes don't trigger image rebuilds. Same image works for dev iteration and production training.
- **No data baked into the image** — `v5_training/data/` ships with the repo (small) and `v5_training/output/` + `v5_training/training_data/` are git-ignored (regenerated on demand from scripts, or operator-supplied).
- **GPU passthrough via `deploy.resources` block** — works on Docker Compose v2+ with the nvidia-container-toolkit installed (Docker Desktop ships this on Windows; EC2 NVIDIA Deep Learning AMI has it pre-installed; vanilla Ubuntu AMIs need ~5 min of manual setup — see [v5_training/fine_tune_agent_guide.md §2.1](../v5_training/fine_tune_agent_guide.md)).

## EC2 deployment

```bash
# On a fresh g5.xlarge with NVIDIA Deep Learning AMI (or after running the
# §2.1 prereq install on a vanilla Ubuntu 24.04 AMI):
git clone <fork-url> && cd PaddleOCR

# Drop the operator-supplied inputs in place:
#   v5_training/base_models/{det,rec}_v5_server_base.onnx + ppocr_keys_v5_server_base.txt
#   v5_training/training_data/*.asm
#   v5_training/output/gt-asm-preview/json_curated/*.json   (hand-corrected GT)

docker compose -f docker/docker-compose.train.yml build
docker compose -f docker/docker-compose.train.yml run --rm gpu-check
docker compose -f docker/docker-compose.train.yml run --rm fine-tune-japan-pipeline
# → release artefacts land in v5_training/output/release/
```
