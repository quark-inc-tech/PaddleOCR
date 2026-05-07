#!/usr/bin/env bash
# PP-OCRv5 mobile fine-tune pipeline (det + rec + export to inference dirs).
# FP32 only — no INT8 quantization. Designed to run inside the
# paddleocr-train container, detached from the host shell.
#
# Each stage writes a ".done_mobile_<stage>" marker so a re-run skips
# finished stages. Idempotent — to re-run a stage, delete its marker.
# Note marker names are namespaced with "mobile_" so they don't collide
# with the server pipeline's markers.
set -euo pipefail

cd /workspace/PaddleOCR

LOG_DIR=v5_training/output/_pipeline_logs
mkdir -p "$LOG_DIR"

step() {
    local name="$1"; shift
    local marker="$LOG_DIR/.done_mobile_$name"
    local logfile="$LOG_DIR/mobile_${name}.log"
    if [ -e "$marker" ] && [ -z "${FORCE:-}" ]; then
        echo "[skip] mobile_$name (marker exists)"
        return
    fi
    echo "[run]  mobile_$name  -> $logfile"
    if "$@" >> "$logfile" 2>&1; then
        touch "$marker"
        echo "[ok]   mobile_$name"
    else
        echo "[FAIL] mobile_$name (see $logfile tail below)"
        tail -25 "$logfile"
        exit 1
    fi
}

step det_train python tools/train.py \
    -c configs/det/PP-OCRv5/PP-OCRv5_mobile_det_japan.yml

step det_export python tools/export_model.py \
    -c configs/det/PP-OCRv5/PP-OCRv5_mobile_det_japan.yml \
    -o Global.checkpoints=./v5_training/output/det_mobile_japan/best_accuracy \
       Global.save_inference_dir=./v5_training/output/det_mobile_japan_infer

step rec_train python tools/train.py \
    -c configs/rec/PP-OCRv5/PP-OCRv5_mobile_rec_japan.yml

step rec_export python tools/export_model.py \
    -c configs/rec/PP-OCRv5/PP-OCRv5_mobile_rec_japan.yml \
    -o Global.checkpoints=./v5_training/output/rec_mobile_japan/best_accuracy \
       Global.save_inference_dir=./v5_training/output/rec_mobile_japan_infer

echo "[done] mobile pipeline complete; inference dirs in v5_training/output/{det,rec}_mobile_japan_infer"
