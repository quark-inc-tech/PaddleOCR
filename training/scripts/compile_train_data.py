"""
Compile a single train_list.txt + val_list.txt for the rec_new fine-tune.

Combines:
  1. The user's reviewed real labels from decisions.json + proposals.json.
     Confirmed/edited entries get their proposed (or edited) label.
     Noise-flagged entries get a single-space " " label so CTC learns blank.
     Pending (un-reviewed) real entries are EXCLUDED.
  2. All synthetic samples from synthetic_proposals.json. The synthetic
     manifest is treated as ground-truth (it was generated, not reviewed).

Output (relative to training/generated/, which is the SimpleDataSet's data_dir):
  train_list.txt  — tab-separated <relative_path>\\t<label>, ~90% of samples
  val_list.txt    — same format, ~10% holdout for catastrophic-forgetting check

Determinism: random.seed(42) so re-runs produce identical splits.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
GEN_DIR = REPO_ROOT / "training" / "generated"
PROPOSALS_JSON = GEN_DIR / "proposals.json"
DECISIONS_JSON = GEN_DIR / "decisions.json"
SYNTHETIC_JSON = GEN_DIR / "synthetic_proposals.json"
SYNTHETIC_STAGE2_JSON = GEN_DIR / "synthetic_stage2_proposals.json"
TRAIN_LIST = GEN_DIR / "train_list.txt"
VAL_LIST = GEN_DIR / "val_list.txt"
TRAIN_LIST_STAGE2 = GEN_DIR / "train_list_stage2.txt"
VAL_LIST_STAGE2 = GEN_DIR / "val_list_stage2.txt"
SUMMARY_JSON = GEN_DIR / "train_data_summary.json"
SUMMARY_JSON_STAGE2 = GEN_DIR / "train_data_summary_stage2.json"


def _load_charset() -> set[str]:
    p = REPO_ROOT / "training/source/ppocr_keys_new.txt"
    return {c for c in p.read_text(encoding="utf-8").split("\n") if c}


def _drop_oov(samples: list[tuple[str, str, str]],
              charset: set[str]) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    """Returns (kept, dropped). A sample is dropped if its label contains any
    character not in the charset (space is always allowed)."""
    kept, dropped = [], []
    for path, label, kind in samples:
        bad = [c for c in label if c not in charset and c != " "]
        (dropped if bad else kept).append((path, label, kind))
    return kept, dropped


def collect_real_samples() -> list[tuple[str, str, str]]:
    """Returns list of (crop_path, label, kind) for confirmed/edited/noise entries."""
    if not PROPOSALS_JSON.exists():
        print(f"[warn] {PROPOSALS_JSON} missing — skipping real samples")
        return []
    if not DECISIONS_JSON.exists():
        print(f"[warn] {DECISIONS_JSON} missing — skipping real samples (review nothing yet)")
        return []
    proposals = {p["id"]: p for p in json.loads(PROPOSALS_JSON.read_text(encoding="utf-8"))}
    decisions = json.loads(DECISIONS_JSON.read_text(encoding="utf-8"))

    out = []
    for pid, dec in decisions.items():
        state = dec.get("state", "pending")
        if state == "pending":
            continue
        prop = proposals.get(pid)
        if not prop:
            continue
        if state == "noise":
            label = " "
            kind = "real-noise"
        else:
            label = (dec.get("label") or "").strip()
            if not label:
                continue   # don't pollute with empty labels
            kind = "real-confirmed" if state == "confirmed" else "real-edited"
        out.append((prop["crop_path"], label, kind))
    return out


def collect_synthetic_samples(manifest: Path = SYNTHETIC_JSON,
                              kind_prefix: str = "synth") -> list[tuple[str, str, str]]:
    """Returns list of (crop_path, label, kind) for every synthetic sample in *manifest*."""
    if not manifest.exists():
        print(f"[warn] {manifest} missing — skipping synthetic samples")
        return []
    out = []
    for p in json.loads(manifest.read_text(encoding="utf-8")):
        label = p.get("proposed_label", "")
        if not label and p.get("match_source") != "noise":
            # noise samples have label " "; everything else needs non-empty
            continue
        if not label:
            label = " "
        out.append((p["crop_path"], label, f"{kind_prefix}-{p.get('match_source','?')}"))
    return out


def write_list(path: Path, samples: list[tuple[str, str, str]]) -> None:
    """Each line: <path>\\t<label>\\n"""
    lines = [f"{rel_path}\t{label}" for rel_path, label, _ in samples]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--val-fraction", type=float, default=0.1,
                    help="Fraction held out for validation (default 0.1)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stage", type=int, choices=[1, 2], default=1,
                    help="1 (default) = original train_list.txt from real + full synthetic. "
                         "2 = stage-2 train_list_stage2.txt = real + 50%% of stage-1 synthetic "
                         "(forgetting prevention) + 100%% of synthetic_stage2_proposals.json "
                         "(digits-hard supplementary).")
    ap.add_argument("--stage2-keep-fraction", type=float, default=0.5,
                    help="In --stage 2 mode, fraction of stage-1 synthetic to keep (default 0.5)")
    args = ap.parse_args()

    random.seed(args.seed)

    real = collect_real_samples()
    syn = collect_synthetic_samples(SYNTHETIC_JSON, kind_prefix="synth")

    print(f"Real reviewed samples: {len(real)}")
    print(f"Stage-1 synthetic:     {len(syn)}")

    if args.stage == 2:
        # Subsample stage-1 synthetic to prevent forgetting without overwhelming the new
        # digit-hard data. Random-sample but seeded for reproducibility.
        random.shuffle(syn)
        keep = max(1, int(len(syn) * args.stage2_keep_fraction))
        syn = syn[:keep]
        print(f"Stage-1 synthetic kept: {len(syn)} ({args.stage2_keep_fraction:.0%})")

        if not SYNTHETIC_STAGE2_JSON.exists():
            raise SystemExit(
                f"--stage 2 requires {SYNTHETIC_STAGE2_JSON}. Run "
                f"`generate_synthetic.py --mode digits-hard --out-dir training/generated/synthetic_stage2 "
                f"--manifest training/generated/synthetic_stage2_proposals.json` first.")
        syn2 = collect_synthetic_samples(SYNTHETIC_STAGE2_JSON, kind_prefix="syn2")
        print(f"Stage-2 synthetic:     {len(syn2)}")
        all_samples = real + syn + syn2
        train_path, val_path, summary_path = TRAIN_LIST_STAGE2, VAL_LIST_STAGE2, SUMMARY_JSON_STAGE2
    else:
        all_samples = real + syn
        train_path, val_path, summary_path = TRAIN_LIST, VAL_LIST, SUMMARY_JSON

    charset = _load_charset()
    all_samples, dropped = _drop_oov(all_samples, charset)
    if dropped:
        from collections import Counter
        bad_chars = Counter(c for _, label, _ in dropped for c in label if c not in charset and c != " ")
        print(f"\n[oov] Dropped {len(dropped)} samples with out-of-charset chars.")
        print(f"      Top out-of-charset chars: {bad_chars.most_common(10)}")

    if not all_samples:
        raise SystemExit("No samples found. Run the data-prep scripts and review at least some real crops first.")

    random.shuffle(all_samples)
    n_val = max(1, int(len(all_samples) * args.val_fraction))
    val = all_samples[:n_val]
    train = all_samples[n_val:]

    write_list(train_path, train)
    write_list(val_path, val)

    from collections import Counter
    train_kinds = Counter(k for _, _, k in train)
    val_kinds = Counter(k for _, _, k in val)
    print()
    print(f"Train: {len(train)} samples -> {train_path}")
    for k, n in sorted(train_kinds.items()): print(f"  {k:25s} {n}")
    print(f"\nVal:   {len(val)} samples -> {val_path}")
    for k, n in sorted(val_kinds.items()): print(f"  {k:25s} {n}")

    summary_path.write_text(json.dumps({
        "stage": args.stage,
        "train_total": len(train),
        "val_total": len(val),
        "train_by_kind": dict(train_kinds),
        "val_by_kind": dict(val_kinds),
        "seed": args.seed,
        "val_fraction": args.val_fraction,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSummary: {summary_path}")


if __name__ == "__main__":
    main()
