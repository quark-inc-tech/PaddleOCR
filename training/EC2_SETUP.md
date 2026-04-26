# Training `rec_new` on EC2

Repeatable recipe for training the AssessMeister `rec_new` model on a fresh EC2 GPU instance. The image we use is the same one in `docker/Dockerfile.train` that runs locally — only the GPU changes.

## Choosing an instance

| Instance | GPU | VRAM | $ /hr (on-demand) | Why pick it |
| --- | --- | --: | --: | --- |
| `g4dn.xlarge` | T4 | 16 GB | ~$0.526 | Cheapest GPU; fits all our models comfortably; ~25 min run |
| **`g5.xlarge`** | A10G | 24 GB | ~$1.006 | **Best $/throughput** for our model; ~10–15 min run |
| `g6.xlarge` | L4 | 24 GB | ~$0.805 | Newer than A10G, similar speed |
| `p3.2xlarge` | V100 | 16 GB | ~$3.06 | Overkill — only pick if you're already on it |

Recommended AMI: **NVIDIA Deep Learning AMI (Ubuntu 22.04)** — comes with Docker, NVIDIA Container Toolkit, and nvidia-docker pre-installed. No driver setup needed.

## One-time setup on the instance

```bash
# Verify the GPU is visible
nvidia-smi

# Verify Docker can see the GPU
docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu22.04 nvidia-smi
```

If both show the GPU, you're ready.

## Get the code on EC2

```bash
git clone https://github.com/<your-fork>/PaddleOCR.git
cd PaddleOCR
git checkout <branch>      # or main
```

## Get the data on EC2

Pick one of the three options.

### Option A — `scp` a single tarball (simplest)

On your local machine:

```powershell
python training/scripts/build_data_tarball.py --mode full
# produces train_data_full.tar.gz at repo root (~250 MB)

scp -i your-key.pem train_data_full.tar.gz ec2-user@<EC2_IP>:~/
```

On EC2 (inside the cloned repo):

```bash
tar -xzf ~/train_data_full.tar.gz
```

### Option B — S3 (best for repeated runs)

On your local machine:

```powershell
python training/scripts/build_data_tarball.py --mode full --out train_data_full.tar.gz
aws s3 cp train_data_full.tar.gz s3://<your-bucket>/paddle-ocr/
```

On EC2:

```bash
aws s3 cp s3://<your-bucket>/paddle-ocr/train_data_full.tar.gz .
tar -xzf train_data_full.tar.gz
```

### Option C — Slim ship + regenerate on EC2

On your local machine:

```powershell
python training/scripts/build_data_tarball.py --mode slim
# produces train_data_slim.tar.gz (~125 MB — only inputs)
scp -i your-key.pem train_data_slim.tar.gz ec2-user@<EC2_IP>:~/
```

On EC2:

```bash
tar -xzf ~/train_data_slim.tar.gz

# Build the docker image
docker compose -f docker/docker-compose.train.yml build

# Regenerate proposals + synthetic inside the container
docker compose -f docker/docker-compose.train.yml run --rm shell -c "
    pip install pillow opencv-python-headless onnxruntime pyclipper shapely &&
    python training/scripts/extract_asm_metadata.py &&
    python training/scripts/match_boxes_to_labels.py &&
    python training/scripts/generate_synthetic.py --seed 42
"
```

(Same `--seed 42` as local → same synthetic dataset.)

## Build the training image and verify GPU

```bash
docker compose -f docker/docker-compose.train.yml build      # ~5 min
docker compose -f docker/docker-compose.train.yml run --rm gpu-check
```

Look for `PaddlePaddle works well on 1 GPU.` **and no `CUDA error 209` lines above it**. If you see error 209s the wheel doesn't have kernels for this GPU's compute capability — pick a different instance type or ask for a Paddle build that includes the architecture.

## Run training

Compile your reviewed real labels into a PaddleOCR train list (only needed if you didn't already commit `train_real.txt`):

```bash
docker compose -f docker/docker-compose.train.yml run --rm shell -c "
    python training/scripts/build_train_lists.py
"
```

Then run training:

```bash
docker compose -f docker/docker-compose.train.yml run --rm train-stage1
```

Checkpoints land in `training/output/rec_new_stage1/`. After training finishes, export to ONNX:

```bash
docker compose -f docker/docker-compose.train.yml run --rm export-rec-new
```

ONNX file: `training/output/inference/rec_new/rec_new.onnx`.

## Get artifacts back to your local machine

```bash
# from local
scp -i your-key.pem -r ec2-user@<EC2_IP>:~/PaddleOCR/training/output/inference/rec_new ./local-rec-new
```

Drop the resulting `rec_new.onnx` into `D:\Projects\Quark\Hashima\AssessMeister-ground-up\src\AssessMeister.Presentation.Wpf\Models\PaddleOcr\` and run the AssessMeister acceptance tests (Phase A regression + golden tests — see `.dev-docs/rec_new_finetune_datasets.md` for the gates).

## When done — terminate to stop charges

```bash
# from local
aws ec2 terminate-instances --instance-ids i-xxxxxxxxxxxx
```

Or via the AWS console. EC2 GPU instances bill per-second-with-1-min-minimum, so terminate the moment training finishes.
