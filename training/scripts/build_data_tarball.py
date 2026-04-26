"""
Build a tarball with only what an EC2 training run needs — for shipping over scp / S3.

Usage:
    python training/scripts/build_data_tarball.py [--mode full|slim] [--out path]

Modes:
    full  (default) — ships the prebuilt synthetic + proposals so EC2 can train immediately
                      (~250 MB). Use this for one-shot training runs.

    slim            — ships only the irreplaceable inputs (.asm files, charset, corpus,
                      decisions.json, pretrained checkpoint) and lets EC2 regenerate
                      proposals/synthetic via the data-prep scripts (~125 MB). Use this
                      when you'll iterate on the generator on EC2.
"""
from __future__ import annotations

import argparse
import sys
import tarfile
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

FULL_PATHS = [
    "training/source",                                 # asm_files, charset, corpus, det.onnx, pdparams
    "training/generated/synthetic",                    # ~3000 PNGs
    "training/generated/synthetic_proposals.json",
    "training/generated/proposals",                    # ~842 PNGs (det + ASM matched)
    "training/generated/proposals.json",
    "training/generated/decisions.json",               # may not exist if user hasn't reviewed
]

SLIM_PATHS = [
    "training/source/asm_files",
    "training/source/ppocr_keys_new.txt",
    "training/source/roomname_corpus.txt",
    "training/source/japan_PP-OCRv3_mobile_rec_pretrained.pdparams",
    "training/source/det.onnx",                        # needed if EC2 will re-run match_boxes_to_labels
    "training/generated/decisions.json",
]


def build(mode: str, out: Path) -> None:
    paths = FULL_PATHS if mode == "full" else SLIM_PATHS
    out.parent.mkdir(parents=True, exist_ok=True)

    total_bytes = 0
    n_files = 0
    n_missing = 0
    print(f"Mode: {mode}  -> {out}")
    print(f"Adding {len(paths)} top-level entries...")

    with tarfile.open(out, "w:gz", compresslevel=6) as tar:
        for rel in paths:
            p = REPO_ROOT / rel
            if not p.exists():
                print(f"  [skip] {rel} (not present)")
                n_missing += 1
                continue
            print(f"  [add ] {rel}")
            tar.add(p, arcname=rel)
            if p.is_file():
                n_files += 1
                total_bytes += p.stat().st_size
            else:
                for child in p.rglob("*"):
                    if child.is_file():
                        n_files += 1
                        total_bytes += child.stat().st_size

    out_size = out.stat().st_size
    print()
    print(f"Done.")
    print(f"  Source files:      {n_files}")
    print(f"  Source uncompressed: {total_bytes / 1024 / 1024:.1f} MB")
    print(f"  Tarball size:      {out_size / 1024 / 1024:.1f} MB")
    if n_missing:
        print(f"  Skipped missing:   {n_missing}")
    print()
    print("Ship to EC2:")
    print(f"  scp -i your-key.pem {out.name} ec2-user@<EC2_IP>:~/")


def main() -> None:
    ap = argparse.ArgumentParser(description="Tarball the rec_new training data for EC2 transfer.")
    ap.add_argument("--mode", choices=["full", "slim"], default="full")
    ap.add_argument("--out", default=None, help="Output tarball path (default: train_data_<mode>.tar.gz at repo root)")
    args = ap.parse_args()

    out = Path(args.out) if args.out else REPO_ROOT / f"train_data_{args.mode}.tar.gz"
    build(args.mode, out)


if __name__ == "__main__":
    main()
