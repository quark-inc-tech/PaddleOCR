#!/usr/bin/env bash
# Run det fine-tune → det export → rec fine-tune → rec export sequentially.
# Designed to run inside the paddleocr-train container, detached from the host
# shell. Each stage writes a ".done_<stage>" marker so a re-run skips finished
# stages (idempotent — for stage X to re-run, delete .done_X and restart).
set -euo pipefail

cd /workspace/PaddleOCR

LOG_DIR=v5_training/output/_pipeline_logs
mkdir -p "$LOG_DIR"

step() {  # step <name> <command...>
    local name="$1"; shift
    local marker="$LOG_DIR/.done_$name"
    local logfile="$LOG_DIR/${name}.log"
    if [ -e "$marker" ] && [ -z "${FORCE:-}" ]; then
        echo "[skip] $name (marker exists)"
        return
    fi
    echo "[run]  $name  -> $logfile"
    if "$@" >> "$logfile" 2>&1; then
        touch "$marker"
        echo "[ok]   $name"
    else
        echo "[FAIL] $name (see $logfile tail below)"
        tail -25 "$logfile"
        exit 1
    fi
}

step det_train python tools/train.py \
    -c configs/det/PP-OCRv5/PP-OCRv5_server_det_japan.yml

step det_export python tools/export_model.py \
    -c configs/det/PP-OCRv5/PP-OCRv5_server_det_japan.yml \
    -o Global.checkpoints=./v5_training/output/det_japan/best_accuracy \
       Global.save_inference_dir=./v5_training/output/det_japan_infer

step rec_train python tools/train.py \
    -c configs/rec/PP-OCRv5/PP-OCRv5_server_rec_japan.yml

step rec_export python tools/export_model.py \
    -c configs/rec/PP-OCRv5/PP-OCRv5_server_rec_japan.yml \
    -o Global.checkpoints=./v5_training/output/rec_japan/best_accuracy \
       Global.save_inference_dir=./v5_training/output/rec_japan_infer

echo "[done] all stages complete; inference dirs in v5_training/output/{det,rec}_japan_infer"
