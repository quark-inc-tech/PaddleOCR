# Instructions for an AI agent training `rec_new` on EC2

You are an AI agent (Claude Code, Cursor, etc.) running on a fresh EC2 GPU instance with `git clone`'d access to this repo and an extracted training-data tarball at the repo root. Your job is to **run a fine-tune of the `rec_new` Japanese OCR recognizer**, verify it doesn't crash, save the trained ONNX, and shut down cleanly.

This document is the runbook. Follow it top-to-bottom; do not improvise the training command.

---

## Step 1 — Verify the environment BEFORE starting anything

The single most expensive failure mode is starting a long training run that crashes after 5+ min of init. The verifier catches every pre-flight failure mode we've already hit on this project.

```bash
python training/scripts/verify_environment.py
```

This is a host-level check (no Docker yet). It validates:

- All required source files exist with reasonable sizes:
  - `training/source/det.onnx` (~85 MB)
  - `training/source/japan_PP-OCRv3_mobile_rec_pretrained.pdparams` (~119 MB)
  - `training/source/ppocr_keys_new.txt`, `roomname_corpus.txt`, `asm_files/*.asm`
  - `configs/rec/multi_language/rec_new_finetune.yml`
- Generated data manifests are present and non-trivial:
  - `training/generated/synthetic_proposals.json` + `synthetic/*.png` (~3000)
  - `training/generated/proposals.json` + `proposals/*.png` (~800)
  - `training/generated/decisions.json` (user's reviewed real labels)
- Charset consistency: every char in every label appears in `ppocr_keys_new.txt`. Out-of-charset chars cause `CTCLabelEncode` to crash mid-training.
- GPU: `nvidia-smi` shows a non-Blackwell GPU (sm_70 / 75 / 80 / 86 / 89 / 90 — i.e. T4 / V100 / A100 / A10G / L4 / etc).
- Docker: CLI on PATH, `nvidia` runtime registered, GPU visible inside containers.

**If the verifier exits non-zero, do NOT proceed.** Read the output, fix what's missing, re-run. The most common fix is:

| Failure | Fix |
| --- | --- |
| `training/source/det.onnx` missing | Extract `train_data_*.tar.gz` again, or `cp` from AssessMeister |
| `training/source/japan_PP-OCRv3_mobile_rec_pretrained.pdparams` missing | `wget https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/japan_PP-OCRv3_mobile_rec_pretrained.pdparams -O training/source/japan_PP-OCRv3_mobile_rec_pretrained.pdparams` |
| `synthetic_proposals.json` missing | Run `python training/scripts/generate_synthetic.py --seed 42` (after building image) |
| `proposals.json` missing | Run `python training/scripts/match_boxes_to_labels.py` (needs `det.onnx`) |
| `train_list.txt` missing | Run `python training/scripts/compile_train_data.py` |
| GPU is Blackwell (sm_120) | Wrong instance type. **Switch instance** — pick a g4dn / g5 / g6 / p3. Do not try to work around it. |
| `nvidia` runtime not registered | The AMI is wrong. Use the NVIDIA Deep Learning AMI (Ubuntu 22.04). |

---

## Step 2 — Build the training Docker image

```bash
docker compose -f docker/docker-compose.train.yml build
```

This pulls `nvidia/cuda:12.6.0-cudnn-devel-ubuntu22.04` and installs PaddlePaddle 3.0 stable cu126 + the training deps. **Do NOT pass `--build-arg PADDLE_CHANNEL=nightly`**. Stable is the right choice for any non-Blackwell GPU; the nightly was added only to chase Blackwell support and has unrelated regressions.

Expect **~10–15 min on first build**. Subsequent builds reuse cached layers.

---

## Step 3 — Verify GPU + run a 1-iteration training smoke test (CRITICAL)

```bash
docker compose -f docker/docker-compose.train.yml run --rm shell \
    -c "python training/scripts/verify_environment.py --in-container"
```

The `--in-container` flag adds two checks the host-level run cannot do:

1. **Paddle runtime check** — `paddle.utils.run_check()` plus `paddle.device.cuda.device_count()`.
2. **Smoke training** — runs `tools/train.py -c configs/rec/multi_language/rec_new_finetune.yml` for **one iteration** with `Global.epoch_num=1` overridden. Takes 3–5 min. **If this passes, the actual training will not crash on a missing GPU kernel.** If it crashes here with "not compiled for SM xx" or `thrust::system_error`, the Paddle build is missing kernels for this GPU — the only fix is a different instance type or a different Paddle build.

`paddle.utils.run_check()` alone is NOT sufficient evidence — it passes on Blackwell where actual training crashes. The 1-iteration training step is the real signal.

---

## Step 4 — Compile train/val lists if not present

```bash
docker compose -f docker/docker-compose.train.yml run --rm shell \
    -c "python training/scripts/compile_train_data.py"
```

Produces `training/generated/train_list.txt` (~2800 samples, ~90% of total) and `training/generated/val_list.txt` (~310 samples, 10% holdout). Deterministic with `--seed 42`.

This step is idempotent and safe to run if you're unsure whether it was done. Skip if `train_list.txt` already exists.

---

## Step 5 — Run the actual fine-tune

```bash
docker compose -f docker/docker-compose.train.yml run --rm train-finetune
```

What this does (defined in `docker-compose.train.yml`):

```
python tools/train.py -c configs/rec/multi_language/rec_new_finetune.yml
```

Expected runtime by GPU:

| GPU | Training time (10 epochs, ~2800 samples, batch 64) |
| --- | --- |
| g4dn.xlarge (T4 16 GB) | ~25–35 min |
| g5.xlarge (A10G 24 GB) | ~15–25 min |
| g6.xlarge (L4 24 GB) | ~15–25 min |
| p3.2xlarge (V100 16 GB) | ~10–20 min |

Watch for in the log:

| Pattern | Meaning |
| --- | --- |
| `train with paddle <ver> and device Place(gpu:0)` | GPU detected ✓ |
| `loading pretrained model from ./training/source/japan_PP-OCRv3_mobile_rec_pretrained` | Warm-start working ✓ |
| `epoch: [1/10]` followed by per-step losses | Training is running ✓ |
| `cur best_accuracy_metric: ... acc:0.8...` (gradually rising over epochs) | Healthy convergence ✓ |
| `acc` plateaus or decreases after epoch 5 | **Stop early** — save the best checkpoint, don't keep training. The pretrained weights are starting to forget. |
| `CUDA out of memory` | Reduce `Train.loader.batch_size_per_card` in the YAML to 32, rebuild image |
| `CUDA error 209` / `not compiled for SM xx` | Wrong GPU. Should have been caught at Step 3. |

Checkpoints land in `training/output/rec_new_finetune/` after each epoch:

- `latest.pdparams` — most recent epoch
- `best_accuracy.pdparams` — best val accuracy seen so far (this is what you ship)

---

## Step 6 — Export to ONNX

```bash
docker compose -f docker/docker-compose.train.yml run --rm export-rec-new
```

This runs `tools/export_model.py` with `Global.checkpoints=./training/output/rec_new_finetune/best_accuracy` and produces a Paddle inference dir at `training/output/inference/rec_new/` with `inference.pdmodel` + `inference.pdiparams`.

Then convert to ONNX:

```bash
docker compose -f docker/docker-compose.train.yml run --rm shell \
    -c "paddle2onnx --model_dir training/output/inference/rec_new \
                    --model_filename inference.pdmodel \
                    --params_filename inference.pdiparams \
                    --save_file training/output/inference/rec_new/rec_new.onnx \
                    --opset_version 11 \
                    --enable_onnx_checker True"
```

**Sanity-check the resulting ONNX**:

```bash
docker compose -f docker/docker-compose.train.yml run --rm shell -c "
python -c '
import onnx
m = onnx.load(\"training/output/inference/rec_new/rec_new.onnx\")
inp = m.graph.input[0]
out = m.graph.output[0]
print(\"Input :\", inp.name, [d.dim_value or d.dim_param for d in inp.type.tensor_type.shape.dim])
print(\"Output:\", out.name, [d.dim_value or d.dim_param for d in out.type.tensor_type.shape.dim])
'"
```

Expected:

- Input shape: `[N, 3, 48, 320]` (or with dynamic N) — height MUST be 48 to match the AssessMeister C# engine constants.
- Output shape: `[N, T, 4400]` where T is the time dimension and 4400 = 4399 charset chars + 1 CTC blank.

If input height is 32, the YAML's `RecResizeImg.image_shape` was overridden somewhere or you used the wrong base config — re-train.

---

## Step 7 — Package the artifacts for return transfer

```bash
mkdir -p ~/rec_new_artifacts
cp training/output/inference/rec_new/rec_new.onnx ~/rec_new_artifacts/
cp training/source/ppocr_keys_new.txt ~/rec_new_artifacts/
cp training/output/rec_new_finetune/train.log ~/rec_new_artifacts/  # if present

# Also copy the val accuracy curve for inspection
cat training/output/rec_new_finetune/best_accuracy_metric.txt 2>/dev/null \
    >> ~/rec_new_artifacts/training_summary.txt || true

tar -czf ~/rec_new_artifacts.tar.gz -C ~ rec_new_artifacts
ls -la ~/rec_new_artifacts.tar.gz
```

Tell the user the path. They will `scp` it back to their local machine and drop the ONNX into the AssessMeister Models folder.

---

## Step 8 — Terminate the instance

EC2 GPU instances bill per-second-with-1-min-minimum. Once the user has the artifact tarball, terminate immediately:

```bash
# from the user's local machine, NOT from inside the EC2 instance:
aws ec2 terminate-instances --instance-ids <instance-id>
```

Or via the AWS console. **Always remind the user to do this** — leaving a g5.xlarge running unattended at $1/hr is the most common avoidable cost on this kind of project.

---

## Failure-mode cheat sheet

| Symptom | Diagnosis | Fix |
| --- | --- | --- |
| `nvidia-smi` works on host but not inside container | Missing nvidia-container-toolkit | `sudo apt-get install nvidia-container-toolkit && sudo systemctl restart docker` |
| `paddle.utils.run_check()` says success but training crashes | sm_xxx not in CUB → THRUST mismatch | Wrong instance type. Use g4dn/g5/g6/p3. |
| `CUDA error 209: no kernel image is available` | Same as above | Same fix |
| `OOM` during training | Batch size too high for VRAM | `batch_size_per_card: 32` in the YAML, then rebuild |
| Training loss is `nan` from step 1 | Pretrained model didn't load (often because path is wrong) | Verify `Global.pretrained_model: ./training/source/japan_PP-OCRv3_mobile_rec_pretrained` (no extension) and the file exists |
| Training accuracy is high but val accuracy is dropping | Catastrophic forgetting — too many epochs, or LR too high | Stop early, ship `best_accuracy.pdparams` |
| `CTCLabelEncode` raises KeyError on a character | A label has chars not in `ppocr_keys_new.txt` | Re-run `verify_environment.py` Step 1 — should have caught this. Either remove offending samples or extend the charset (which means retraining the output layer dim — non-trivial) |

---

## Decision rules summary

- **Verifier fails** → stop, fix, re-verify. Do not skip.
- **Smoke training fails** → wrong GPU. Switch instance type, do not try to work around it.
- **Real training crashes** → if smoke training passed, it's likely OOM or label/charset mismatch. Re-run verifier.
- **Training completes but val acc < 0.5** → either dataset is too small or pretrained didn't load. Inspect logs for "loading pretrained model" line.
- **Done and verified** → terminate the instance.

---

## What NOT to do

- Don't manually edit `tools/train.py` or anything in `ppocr/` — those are the upstream PaddleOCR sources, vendored as-is.
- Don't change `ppocr_keys_new.txt` on EC2 — it's the production charset, locked. Charset changes require a coordinated update on the AssessMeister side and re-training of the output layer.
- Don't add data on EC2 (synthetic regen with a different seed, manual labels, etc.) without explicit user instruction. Determinism matters for reproducibility.
- Don't push checkpoints back to git. They're large, gitignored for a reason.
- Don't pass `--build-arg PADDLE_CHANNEL=nightly`. Stable is the default for a reason — see `local_environment.md` in the AI memory if curious.

---

## Annex A — 2026-04-26 session log (rec_new + Stage 2 digit-hardening)

A successful end-to-end run on a fresh EC2 g4dn.xlarge (Tesla T4, sm_75). Captures every deviation from the runbook above so a future agent doesn't re-derive them. Four commits landed on `AssessMeisterModels` during this session — they're now part of the canonical pipeline.

### Environment bring-up (added work — AMI was bare)

- Host AMI did **not** ship Docker or NVIDIA Container Toolkit; the runbook assumes the NVIDIA Deep Learning AMI which does. Installed both manually:
  - Docker Engine 29.4.1 from `download.docker.com`.
  - `nvidia-container-toolkit` from `nvidia.github.io/libnvidia-container`.
  - `nvidia-ctk runtime configure --runtime=docker && systemctl restart docker`.
  - `usermod -aG docker ubuntu`.
- Group membership doesn't apply inside the existing agent shell (each `Bash` call is a new subshell, but the parent process predates the group add). Workaround: prefix every docker/compose call with `sg docker -c "..."`. `sudo docker` also works but creates root-owned files in mounted volumes.

### Verifier first-pass failures and fixes

- **Charset failure**: 52 synthetic + 2 unreviewed real labels carried `㎡` / `侣` (out-of-charset). Runbook's locked-charset rule made "extend the charset" inadmissible. Fix landed as commit `0abce088`:
  - `compile_train_data.py` now drops any sample whose label contains a non-charset char (space allowed). `[oov] Dropped N samples` line in stdout.
  - `verify_environment.py` now charset-checks the **compiled** `train_list.txt` / `val_list.txt` when present, falling back to source manifests only when lists aren't compiled. Source manifests can legitimately carry OOV chars while the compiled lists are clean.
- **`docker info` failure inside container**: false positive — the training image deliberately doesn't ship the docker client. Fix in commit `7602288b`: `verify_environment.py` skips `check_docker()` when `--in-container`.

### Docker shared-memory ceiling (real bug — not in runbook)

- Default Docker `/dev/shm` is 64 MB; Paddle DataLoader workers (`num_workers: 4`, batch 64) overflow it within ~5 iterations and crash with `Unexpected BUS error encountered in DataLoader worker` followed by `SystemError: Blocking queue is killed`. Symptom can look like a Paddle bug; it isn't.
- Fix in commit `ed80eae3`: `shm_size: "2gb"` on the `base` anchor in `docker/docker-compose.train.yml`. Inherits to every service.

### Paddle 3.0 export-format change (runbook out of date)

- Runbook's `paddle2onnx` invocation passes `--model_filename inference.pdmodel`. **Paddle 3.0 emits `inference.json` + `inference.pdiparams`** — there is no `.pdmodel`. Use `--model_filename inference.json`. The script also installs `onnx_graphsurgeon` on first run; that's expected, not a failure.

### ONNX output dim is 4401, not 4400

- Runbook says `[N, T, 4400]`. Actual output dim is **4401** = 4399 charset + 1 space (because `use_space_char: true`) + 1 CTC blank.
- The upstream `japan_PP-OCRv3_mobile_rec_pretrained` already has 4401 — the pretrained loaded cleanly into our 4401-dim head, confirming this is the production-correct shape.
- **Downstream impact**: the C# `PaddleOcrCtcDecoder.GreedyDecode` mapped slot 4400 to `?` because its bounds check was `idx < charset.Characters.Count` where `Count == 4399`. Every space token rec_japan has ever emitted has been silently corrupted. Fix is one inserted branch (`else if (idx == charset.Characters.Count) sb.Append(' ');`). Saved as `feedback_ctc_decoder_space_slot.md` in the agent memory. **Apply the C# fix before validating any new ONNX**, otherwise the regression tests will misattribute decoder bugs to the model.

### Stage 1 fine-tune — actuals vs runbook

| | Runbook expectation | Actual |
|---|---|---|
| Wall time on T4 | 25–35 min | ~3.5 min (10 epochs, 2735 train, 303 val) |
| Throughput | not specified | ~170 samples/s steady-state |
| Pretrained-load log line | `loading pretrained model from ...` | actual is `load pretrain successful from ...` (filter accordingly) |
| Final val acc | "> 0.5" floor | 0.7360 at epoch 10 (ep5: 0.6931 → ep10: 0.7360, monotone-up) |
| Output ONNX | `[N,3,48,320]` static W | `[N,3,48,dynamic_W]` — Paddle exports W as dynamic. C# engine handles either. |

### Stage 2 — digit-confusable hardening (new — added in commit `363c4d80`)

User-driven follow-up to reduce 5/6 (and 3/8, 0/8, 9/4) confusion. Architecture identical to Stage 1 so checkpoints load cleanly.

- **Generator changes** (`generate_synthetic.py`):
  - Linux Noto-CJK font fallback (was Windows-fonts-only). 14 weights available in the training image at `/usr/share/fonts/opentype/noto/NotoSansCJK-*.ttc` and `NotoSerifCJK-*.ttc`.
  - `gen_digits_hard()`: 4–5 digit numbers each containing both members of one confusable pair, plus 2-3 digit variants, bare pairs, single confusable digits, random digits as control. Smaller font sizes (14–22 px) — the regime where 5/6 collapses.
  - `--mode digits-hard`: distribution 60 % digits-hard / 25 % dim / 15 % room. Use a **different `--seed`** (we used `--seed 43`) and a **different `--out-dir`** (we used `synthetic_stage2/`) to avoid clobbering Stage 1 data.
- **Compile changes** (`compile_train_data.py`):
  - `--stage 2`: combines all real reviewed labels + ~50 % of Stage 1 synthetic (`--stage2-keep-fraction`, default 0.5, prevents forgetting) + 100 % of `synthetic_stage2_proposals.json`. Writes `train_list_stage2.txt`, `val_list_stage2.txt`, `train_data_summary_stage2.json`.
- **Stage 2 config** (`configs/rec/multi_language/rec_new_finetune_stage2.yml`):
  - `pretrained_model: ./training/output/rec_new_finetune/best_accuracy` (Stage 1 best — NOT the upstream japan pretrained).
  - `learning_rate: 0.00001` (10× lower than Stage 1).
  - `epoch_num: 6`. Output dir `training/output/rec_new_finetune_stage2/` — Stage 1 untouched.
- **Compose services**: `train-finetune-stage2` and `export-rec-new-stage2`.
- **Result**: 2.3 min wall time. Single eval at step 200 → val acc 0.7500 / edit-dist 0.8779 (vs Stage 1 final 0.7360 / 0.8790 → +1.4 pp val acc, edit-dist tied). Different val set distribution (37 % is digits-hard) so the lift isn't directly comparable; truth comes from C# golden tests.

### Repeatable Stage 2 invocation (assumes Stage 1 already done)

```bash
# in container
docker compose -f docker/docker-compose.train.yml run --rm shell -c \
    "python training/scripts/generate_synthetic.py --mode digits-hard --count 2000 --seed 43 \
     --out-dir training/generated/synthetic_stage2 \
     --manifest training/generated/synthetic_stage2_proposals.json"

docker compose -f docker/docker-compose.train.yml run --rm shell -c \
    "python training/scripts/compile_train_data.py --stage 2"

docker compose -f docker/docker-compose.train.yml run --rm train-finetune-stage2

docker compose -f docker/docker-compose.train.yml run --rm export-rec-new-stage2

docker compose -f docker/docker-compose.train.yml run --rm shell -c \
    "paddle2onnx --model_dir training/output/inference/rec_new_stage2 \
                 --model_filename inference.json --params_filename inference.pdiparams \
                 --save_file training/output/inference/rec_new_stage2/rec_new_stage2.onnx \
                 --opset_version 11 --enable_onnx_checker True"
```

### Operational gotchas worth remembering

- **Don't combine `&` with `run_in_background: true`** in tool calls. The wrapper's `&` short-circuits the parent shell, returns "completed" immediately, but the actual command keeps running and writes to the same logfile, doubling disk usage. Symptom seen: two `docker compose build` instances ran concurrently on the first attempt and filled `/dev/root` to 79 %.
- **Build cache reclaims slowly**. After the duplicate builds, `docker builder prune -af` reported `0B reclaimed` but `df` showed 17 GB freed. Trust `df`, ignore the reclaim line.
- **Phantom CRLF↔LF diffs** appear on `training/source/ppocr_keys_new.txt` and `roomname_corpus.txt` after a Linux checkout because origin stores them with CRLF (Windows-authored). Don't commit. Reset with `git checkout --` before terminating.

### Final state and artifacts

- 4 commits on `AssessMeisterModels` (not pushed at session end): `0abce088`, `ed80eae3`, `7602288b`, `363c4d80`.
- Two artifact tarballs in `~/`:
  - `rec_new_artifacts.tar.gz` (Stage 1 ONNX + charset + log + summary)
  - `rec_new_stage2_artifacts.tar.gz` (Stage 2 equivalent)
- `~/.claude/.../memory/feedback_ctc_decoder_space_slot.md` — the decoder bug, separate from this repo.

