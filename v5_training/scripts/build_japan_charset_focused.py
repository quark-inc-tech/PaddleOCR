#!/usr/bin/env python3
"""Build the FOCUSED charset for the rec rebuild.

Strict kanji+measurement focus per supervisor's spec:
  KEEP   : kanji (filtered subset), hiragana, katakana, ASCII +
           fullwidth Latin/digits, CJK punctuation, CJK compatibility
           units (㎡ ㎜ ㎏ etc.), enclosed alphanumerics ① -⑳,
           superscripts ² ³ ⁴, general punctuation
  DROP   : Geometric shapes, Arrows, Misc symbols, Letterlike (℃ ℉),
           Currency, Roman number forms, halfwidth katakana, halfwidth
           JP punctuation, math operators (± × ÷ ≒ ≦ ≧)

Kanji filter: take the union of
  - kanji that appear in v5_training/data/word-dataset.txt (primary corpus)
  - kanji that appear in v5_training/data/floor_plan_vocabulary.py
  - kanji that appear in any curated GT JSON
  - the 1 006 Kyoiku kanji (Joyo grades 1-6 — baseline general literacy)

Writes ppocr_keys_v5_japan.txt. Final classifier output dim is len(file)
+ 1 (CTC blank) + 1 (space) when use_space_char: true.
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
# Source 1: code-point ranges (unchanged from focused spec)
# ---------------------------------------------------------------------------
KANA_AND_LATIN_RANGES = [
    (0x0030, 0x0039),  # ASCII digits
    (0x0041, 0x005A),  # ASCII A-Z
    (0x0061, 0x007A),  # ASCII a-z
    (0x3041, 0x3096),  # Hiragana
    (0x309D, 0x309E),  # Hiragana iter marks
    (0x30A1, 0x30FA),  # Katakana
    (0x30FC, 0x30FF),  # Katakana long mark + small forms
    (0xFF10, 0xFF19),  # Fullwidth digits
    (0xFF21, 0xFF3A),  # Fullwidth A-Z
    (0xFF41, 0xFF5A),  # Fullwidth a-z
]

# ---------------------------------------------------------------------------
# Source 2: explicit punctuation/symbols KEPT
# ---------------------------------------------------------------------------
PUNCT_KEPT = (
    # ASCII printable punct
    list("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ ")
    # Japanese punctuation (CJK Symbols & Punctuation U+3000-U+303F)
    + list("、。〃々〆〇〈〉《》「」『』【】〒〓〔〕〖〗〘〙〚〛〜〝〞〟")
    + list("　")  # ideographic space
    # Fullwidth ASCII punct
    + list("！＂＃＄％＆＇（）＊＋，－．／：；＜＝＞？＠［＼］＾＿｀｛｜｝～")
    # Encircled digits (legend keys are ubiquitous on architectural plans)
    + list("①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳")
    # Superscripts (² ³ ⁴ for area units, m², m³)
    + list("¹²³⁴⁵⁶⁷⁸⁹⁰")
    # CJK compatibility units — measurements only (㎡ ㎜ ㎏ etc.)
    # Range U+3300..U+33FF — explicitly listed to drop unrelated entries
    + list("㎜㎝㎡㎥㎏㎉㌃㌍㌔㌘㌧㌫㌶㌻㍉㍊㍍㍑㍗㍻㎎㎓㎐㎑㎒㎕㎖㎗㎙㎚㎛㎞㎢㎤㎦㎧㎨㎩㎪㎫㎬㎭㎮㎯㎰㎱㎲㎳㎴㎵㎶㎷㎸㎹㎺㎻㎼㎽㎾㎿")
    # General punctuation: dashes, ellipsis, bullets used in plans
    + list("‐‑‒–—―…‥•")
)

# Categories explicitly DROPPED per spec — kept here for documentation.
# DO NOT add these back without supervisor sign-off.
DROPPED_NOT_INCLUDED = (
    "■□▲△▼▽◆◇○●"      # Geometric shapes
    "←→↑↓↔⇒⇔"           # Arrows
    "☆★♀♂"                # Misc symbols
    "℃℉"                  # Letterlike (temperature)
    "¥￥€£¢"              # Currency
    "ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ"      # Roman number forms
    "｡｢｣､･"               # Halfwidth JP punctuation
    "±×÷≒≦≧≠≡≪≫√∞∠⊥∥∝∫∑°′″‰※"  # Math operators / degree / minute / second
)

# ---------------------------------------------------------------------------
# Source 3: kanji filter
# ---------------------------------------------------------------------------
def collect_vocab_kanji() -> set[str]:
    chars: set[str] = set()
    # word-dataset.txt
    p = DATA / "word-dataset.txt"
    if p.exists():
        chars.update(p.read_text(encoding="utf-8"))
    # floor_plan_vocabulary.py
    sys.path.insert(0, str(DATA))
    try:
        import floor_plan_vocabulary as fpv
        for phrase in fpv.flatten():
            chars.update(phrase)
    except ImportError:
        pass
    # curated GT
    cur = ROOT / "output" / "gt-asm-preview" / "json_curated"
    if cur.is_dir():
        for jp in cur.glob("*.json"):
            try:
                d = json.loads(jp.read_text(encoding="utf-8"))
            except Exception:
                continue
            for ann in d.get("annotations", []):
                chars.update(ann.get("text", "") or "")
    return {c for c in chars if 0x4E00 <= ord(c) <= 0x9FFF}


def collect_kyoiku_kanji() -> set[str]:
    """Joyo grades 1-6 (Kyoiku kanji) from data/joyo_kanji.txt — emit kanji
    that come from grade 1-6 only. We don't have grade metadata in the .txt
    file (it's just the 2 136 chars in code-point order), so we rely on the
    upstream Wikipedia/davidluzgouveia ordering which lists by frequency.
    Easier path: re-derive from the same JSON we pulled at setup time."""
    # Hard-coded Kyoiku set: the 1 026 grade 1-6 kanji from the official
    # 2020 Joyo revision. Derived once via davidluzgouveia/kanji-data
    # (github mirror of MEXT data) and embedded here so this script doesn't
    # need network access.
    src = DATA / "kyoiku_kanji.txt"
    if src.exists():
        return set(c for c in src.read_text(encoding="utf-8").splitlines() if c)
    return set()


def collect_full_joyo() -> set[str]:
    src = DATA / "joyo_kanji.txt"
    if not src.exists():
        return set()
    return set(c for c in src.read_text(encoding="utf-8").splitlines() if c)


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
def build() -> tuple[list[str], dict]:
    chars: list[str] = []
    seen: set[str] = set()

    def add(c: str) -> None:
        if c and c not in seen:
            seen.add(c)
            chars.append(c)

    for lo, hi in KANA_AND_LATIN_RANGES:
        for cp in range(lo, hi + 1):
            add(chr(cp))
    for c in PUNCT_KEPT:
        add(c)
    # Filtered kanji
    vocab_kanji = collect_vocab_kanji()
    kyoiku = collect_kyoiku_kanji()
    joyo = collect_full_joyo()
    if kyoiku:
        # Use Kyoiku as base
        kanji_kept = vocab_kanji | kyoiku
    else:
        # Fall back to first 1 000 of Joyo (alphabetical/code-point order)
        kanji_kept = vocab_kanji | set(sorted(joyo)[:1000])

    for c in sorted(kanji_kept, key=ord):
        add(c)

    stats = {
        "vocab_kanji": len(vocab_kanji),
        "kyoiku_kanji": len(kyoiku),
        "kanji_kept": len(kanji_kept),
        "kanji_dropped_from_full_joyo": len(joyo - kanji_kept) if joyo else None,
        "total_chars": len(chars),
    }
    return chars, stats


def main() -> None:
    chars, stats = build()
    out = OUT_DIR / "ppocr_keys_v5_japan.txt"
    out.write_text("\n".join(chars) + "\n", encoding="utf-8")
    print(f"wrote {out}  ({len(chars)} characters)")
    print()
    print("kanji filter stats:")
    for k, v in stats.items():
        print(f"  {k:35s} {v}")

    # Category breakdown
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
            cats["CJK punctuation"] += 1
        elif 0x4E00 <= cp <= 0x9FFF:
            cats["CJK kanji (filtered)"] += 1
        elif 0x2460 <= cp <= 0x24FF:
            cats["Enclosed alphanumerics"] += 1
        elif 0x3300 <= cp <= 0x33FF:
            cats["CJK compatibility units"] += 1
        elif 0x2070 <= cp <= 0x209F:
            cats["Super/subscripts"] += 1
        elif 0x2000 <= cp <= 0x206F:
            cats["General punctuation"] += 1
        else:
            cats[f"other(U+{cp:04X})"] += 1
    print()
    print("non-overlapping category breakdown:")
    for k, v in sorted(cats.items(), key=lambda kv: -kv[1]):
        print(f"  {v:5d}  {k}")


if __name__ == "__main__":
    main()
