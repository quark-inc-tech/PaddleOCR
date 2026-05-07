#!/usr/bin/env python3
"""Build the TIGHT charset: only chars that actually appear in vocabulary
or curated GT + a small set of measurement essentials.

Sources unioned (every char in any of these lands in the charset):
  - v5_training/data/word-dataset.txt              (primary supervisor wordlist)
  - v5_training/data/floor_plan_vocabulary.py      (canonical secondary vocab)
  - v5_training/output/gt-asm-preview/json_curated (real curated GT labels)
  - measurement essentials: digits 0-9, comma, period, hyphen, ASCII letters
    (for codes like WIC/LDK/EV), space, parens, slash, basic CJK punct

NO general kanji backfill — pure vocab union. The model literally cannot
output any character outside this set, so behavior is fully predictable.

Final classifier output dim = len(file) + 1 (CTC blank) + 1 (space).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT_DIR = ROOT / "output" / "release"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Always-include essentials (measurements + codes + minimal punctuation)
# ---------------------------------------------------------------------------
ESSENTIALS = (
    list("0123456789")                      # digits for measurement callouts
    + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")     # ASCII upper for codes (WIC/LDK/EV/PS/MB)
    + list("abcdefghijklmnopqrstuvwxyz")     # ASCII lower (rare on plans but cheap)
    + list(",.-/()' :")                      # punctuation that appears in real callouts
    + list("、。「」")                          # Japanese punctuation that frequently appears
    + list("０１２３４５６７８９")                 # fullwidth digits (some renders use these)
    + list("（）")                              # fullwidth parens (in word-dataset.txt)
    + list("㎡㎜㎝㎞㎏℃°²³")                       # measurement units typically seen on plans
)


def collect_vocab_chars() -> set[str]:
    chars: set[str] = set()
    p = DATA / "word-dataset.txt"
    if p.exists():
        chars.update(p.read_text(encoding="utf-8"))
    sys.path.insert(0, str(DATA))
    try:
        import floor_plan_vocabulary as fpv
        for phrase in fpv.flatten():
            chars.update(phrase)
    except ImportError:
        pass
    cur = ROOT / "output" / "gt-asm-preview" / "json_curated"
    if cur.is_dir():
        for jp in cur.glob("*.json"):
            try:
                d = json.loads(jp.read_text(encoding="utf-8"))
            except Exception:
                continue
            for ann in d.get("annotations", []):
                chars.update((ann.get("text") or ""))
    chars.discard("")
    chars.discard("\n")
    chars.discard("\r")
    chars.discard("\t")
    return chars


def main() -> None:
    chars: list[str] = []
    seen: set[str] = set()

    def add(c: str) -> None:
        if c and c not in seen:
            seen.add(c)
            chars.append(c)

    # Order: essentials first (so digits + ASCII letters are at low indices)
    for c in ESSENTIALS:
        add(c)
    # Then vocabulary chars in code-point order for stability
    for c in sorted(collect_vocab_chars(), key=ord):
        add(c)

    out = OUT_DIR / "ppocr_keys_v5_japan.txt"
    out.write_text("\n".join(chars) + "\n", encoding="utf-8")

    # Diagnostic
    cats = Counter()
    for c in chars:
        cp = ord(c)
        if 0x0020 <= cp <= 0x007E:
            cats["ASCII printable"] += 1
        elif 0x3041 <= cp <= 0x309F:
            cats["Hiragana"] += 1
        elif 0x30A0 <= cp <= 0x30FF:
            cats["Katakana"] += 1
        elif 0xFF01 <= cp <= 0xFF5E:
            cats["Fullwidth ASCII"] += 1
        elif 0x3000 <= cp <= 0x303F:
            cats["CJK punct"] += 1
        elif 0x4E00 <= cp <= 0x9FFF:
            cats["CJK kanji"] += 1
        elif 0x3300 <= cp <= 0x33FF:
            cats["CJK compat units"] += 1
        elif 0x2070 <= cp <= 0x209F:
            cats["Super/subscripts"] += 1
        else:
            cats[f"other"] += 1

    print(f"wrote {out}  ({len(chars)} characters)")
    print()
    print("category breakdown:")
    for k, v in sorted(cats.items(), key=lambda kv: -kv[1]):
        print(f"  {v:5d}  {k}")
    print()
    print(f"final classifier output dim (chars + blank + space) = {len(chars) + 2}")


if __name__ == "__main__":
    main()
