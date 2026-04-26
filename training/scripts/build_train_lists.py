"""
Compile reviewed crops into PaddleOCR-format training lists.

Inputs:
  - training/generated/proposals.json  (from match_boxes_to_labels.py)
  - training/generated/decisions.json  (downloaded from review/index.html)

Output (PaddleOCR `SimpleDataSet` format — one line per sample):
  training/generated/train_real.txt   <relative_image_path>\\t<text_label>

Decisions states handled:
  confirmed -> use proposed_label (or whatever input shows after edit)
  edited    -> use the edited label
  noise     -> use single space " "
  pending   -> EXCLUDED (un-reviewed)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
GENERATED = REPO_ROOT / "training" / "generated"
PROPOSALS = GENERATED / "proposals.json"
DECISIONS = GENERATED / "decisions.json"
OUT_TRAIN = GENERATED / "train_real.txt"


def main() -> None:
    if not PROPOSALS.exists():
        raise SystemExit(f"Missing {PROPOSALS}")
    if not DECISIONS.exists():
        raise SystemExit(f"Missing {DECISIONS} — download from the review UI first")

    proposals = {p["id"]: p for p in json.loads(PROPOSALS.read_text(encoding="utf-8"))}
    decisions = json.loads(DECISIONS.read_text(encoding="utf-8"))

    counts = {"confirmed": 0, "edited": 0, "noise": 0, "pending": 0, "missing_proposal": 0}
    lines = []
    for pid, dec in decisions.items():
        state = dec.get("state", "pending")
        counts[state] = counts.get(state, 0) + 1
        if state == "pending":
            continue
        prop = proposals.get(pid)
        if not prop:
            counts["missing_proposal"] += 1
            continue
        # Decision label: noise gets single space; confirmed/edited keeps user-set label
        if state == "noise":
            label = " "
        else:
            label = (dec.get("label") or "").strip()
            if not label:
                continue  # empty after edit — skip rather than pollute training
        # Path is relative to training/generated/ (where SimpleDataSet's data_dir will point)
        crop_rel = prop["crop_path"]
        # Tab between path and label
        lines.append(f"{crop_rel}\t{label}")

    OUT_TRAIN.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    print(f"Wrote {len(lines)} samples to {OUT_TRAIN}")
    print(f"Decision counts: {counts}")
    # Distribution of labels (for sanity)
    by_label_kind = {"noise(blank)": 0, "digits_only": 0, "japanese": 0, "mixed": 0}
    for l in lines:
        _, lab = l.split("\t", 1)
        if lab == " " or not lab.strip():
            by_label_kind["noise(blank)"] += 1
        elif all(c.isdigit() or c in ",." for c in lab):
            by_label_kind["digits_only"] += 1
        elif any("぀" <= c <= "ヿ" or "一" <= c <= "鿿" for c in lab):
            by_label_kind["japanese"] += 1
        else:
            by_label_kind["mixed"] += 1
    print(f"Label kind distribution: {by_label_kind}")


if __name__ == "__main__":
    main()
