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

## Run training

After data prep is done (see `../training/README.md` once those scripts exist):

```bash
# Stage 1: synthetic pre-train (~10 hr on A10G)
docker compose -f docker/docker-compose.train.yml run --rm train-stage1

# Stage 2: real-data fine-tune (~2 hr on A10G)
docker compose -f docker/docker-compose.train.yml run --rm train-stage2

# Export trained checkpoint to Paddle inference dir, then to ONNX
docker compose -f docker/docker-compose.train.yml run --rm export-rec-new
```

## Why this layout

- **Repo is mounted, not COPY'd** — code changes don't trigger image rebuilds. Same image works for dev iteration and production training.
- **No data baked into the image** — `training/source/` is in the repo (small, ~30 MB) and `training/generated/` is git-ignored (regenerated on demand from scripts).
- **GPU passthrough via `deploy.resources` block** — works on Docker Compose v2+ with the nvidia-container-toolkit installed (Docker Desktop ships this on Windows; EC2 NVIDIA Deep Learning AMI has it pre-installed).

## EC2 deployment

```bash
# On a fresh g5.xlarge with NVIDIA Deep Learning AMI:
git clone <fork-url> && cd PaddleOCR
docker compose -f docker/docker-compose.train.yml build
docker compose -f docker/docker-compose.train.yml run --rm shell -c "
  python training/scripts/extract_asm_crops.py &&
  python training/scripts/generate_synthetic_dimensions.py &&
  python training/scripts/generate_synthetic_room_names.py &&
  python training/scripts/build_train_lists.py
"
docker compose -f docker/docker-compose.train.yml run --rm train-stage1
docker compose -f docker/docker-compose.train.yml run --rm train-stage2
docker compose -f docker/docker-compose.train.yml run --rm export-rec-new
```
