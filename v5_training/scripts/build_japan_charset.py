#!/usr/bin/env python3
"""Emit ppocr_keys_v5_japan.txt — the rec model's output charset.

Coverage rationale (driven by the floor-plan OCR target):

- **Full hiragana + katakana** (incl. small forms, halfwidth katakana) so
  every kana ligature in any room name or fixture label is representable.
- **ASCII** (digits, A-Z, a-z, common punctuation) for codes like LDK, EV1,
  WC, '1F', 'X1', '910', '3,640', '2,500.5', 'A-A''.
- **Fullwidth Latin / digits** (the same code points the AssessMeister
  diagram renderer emits when rendering Japanese-locale text).
- **Common Japanese punctuation + symbols** that show up on plans:
  brackets, fullwidth comma/period, 「」『』・ーー、。, math/measurement
  marks (㎡, ㎜, ℃, °, ′, ″, ±, ×, ÷, ≒, ≦, ≧), encircled digits ②-⑩,
  superscripts ²³⁴, geometric marks ※◯△□☆★▼▲▼.
- **Joyo kanji** (2 136 chars, the official 2010-revision common-use set —
  every Japanese newspaper, official document and architectural plan
  effectively limits itself to this set + jinmeiyo). This is the load-bearing
  source of recognisable kanji breadth.
- **Floor-plan-specific kanji** that appear in the curated AssessMeister
  data + the canonical floor_plan_vocabulary.py — auto-merged so any rare
  kanji used in a real-world room label is always in the output charset.

Total: ~2 600 - 2 800 chars depending on overlaps.

The result is written to v5_training/output/release/ppocr_keys_v5_japan.txt
(one char per line, UTF-8, LF terminator). PaddleOCR's rec head adds +1 for
the CTC blank and (when `use_space_char: true`) another +1 for space, giving
a final classifier output dimension of ~2 600 + 2.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT_DIR = ROOT / "output" / "release"

# ---------------------------------------------------------------------------
# Source 1: code-point ranges for kana / digits / Latin / halfwidth
# ---------------------------------------------------------------------------
KANA_RANGES = [
    (0x0030, 0x0039),  # ASCII digits 0-9
    (0x0041, 0x005A),  # ASCII A-Z
    (0x0061, 0x007A),  # ASCII a-z
    (0x3041, 0x3096),  # Hiragana (incl. small ぁ-ゖ)
    (0x309D, 0x309E),  # Hiragana iteration marks ゝゞ
    (0x30A1, 0x30FA),  # Katakana
    (0x30FC, 0x30FF),  # Katakana long mark + small forms ヽヾ・ー
    (0xFF65, 0xFF9F),  # Halfwidth katakana
    (0xFF10, 0xFF19),  # Fullwidth digits 0-9
    (0xFF21, 0xFF3A),  # Fullwidth A-Z
    (0xFF41, 0xFF5A),  # Fullwidth a-z
]

# ---------------------------------------------------------------------------
# Source 2: explicit punctuation / symbols seen on Japanese floor plans
# ---------------------------------------------------------------------------
PUNCT = (
    # ASCII punctuation
    list("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ ")
    # Japanese punctuation (CJK Symbols and Punctuation U+3000-U+303F)
    + list("、。〃々〆〇〈〉《》「」『』【】〒〓〔〕〖〗〘〙〚〛〜〝〞〟")
    + list("　")  # ideographic space
    # Halfwidth versions of common Japanese punctuation
    + list("｡｢｣､･")
    # Fullwidth ASCII punctuation often used on plans
    + list("！＂＃＄％＆＇（）＊＋，－．／：；＜＝＞？＠［＼］＾＿｀｛｜｝～")
    # Math, measurement, geometry
    + list("±×÷≒≦≧≠≡≪≫√∞∠⊥∥∝∫∑°′″‰※○◯●△▲▽▼□■◇◆☆★♂♀")
    + list("←→↑↓↔⇒⇔")
    # Currency
    + list("¥￥＄€£¢")
    # Superscripts / fractions / encircled
    + list("¹²³⁴⁵⁶⁷⁸⁹⁰")
    + list("①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳")
    + list("ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ")
    # Architecture / measurement-specific (CJK Compatibility / Number Forms)
    + list("㎜㎝㎡㎥㎏㎉㌃㌍㌔㌘㌧㌫㌶㌻㍉㍊㍍㍑㍗㍻㎎㎓㎐㎑㎒㎕㎖㎗㎙㎚㎛㎞㎢㎤㎦㎧㎨㎩㎪㎫㎬㎭㎮㎯㎰㎱㎲㎳㎴㎵㎶㎷㎸㎹㎺㎻㎼㎽㎾㎿")
    + list("℃℉")
    # Misc dashes and hyphens
    + list("‐‑‒–—―…‥•")
    # Brackets that show up in plan callouts
    + list("〔〕〘〙〚〛")
    # Common "no kanji" replacements for missing data
    + list("→↓↑←")
)


# ---------------------------------------------------------------------------
# Source 3: Joyo kanji — checked-in data file
# ---------------------------------------------------------------------------
JOYO_FILE = DATA / "joyo_kanji.txt"


# ---------------------------------------------------------------------------
# Source 4: the canonical floor-plan vocabulary's kanji (always-include)
# ---------------------------------------------------------------------------
def _vocab_chars() -> set[str]:
    sys.path.insert(0, str(DATA))
    try:
        import floor_plan_vocabulary as fpv
    except ImportError:
        return set()
    chars: set[str] = set()
    for phrase in fpv.flatten():
        chars.update(phrase)
    return chars


# ---------------------------------------------------------------------------
# Source 5: kanji actually used in curated GT (always-include)
# ---------------------------------------------------------------------------
def _curated_chars() -> set[str]:
    cur = ROOT / "output" / "gt-asm-preview" / "json_curated"
    if not cur.is_dir():
        return set()
    chars: set[str] = set()
    for jp in cur.glob("*.json"):
        try:
            data = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        for ann in data.get("annotations", []):
            text = (ann.get("text") or "")
            chars.update(text)
    return chars


def build_charset() -> list[str]:
    seen: set[str] = set()
    out: list[str] = []

    def add(c: str) -> None:
        if c and c not in seen:
            seen.add(c)
            out.append(c)

    # Kana / digits / Latin / halfwidth — via ranges
    for lo, hi in KANA_RANGES:
        for cp in range(lo, hi + 1):
            add(chr(cp))

    # Punctuation / symbols / measurement marks — explicit
    for c in PUNCT:
        add(c)

    # Joyo kanji
    if JOYO_FILE.exists():
        for line in JOYO_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                add(line)
    else:
        print(f"WARNING: {JOYO_FILE} missing — kanji coverage will be limited",
              file=sys.stderr)

    # Floor-plan vocabulary kanji (subset of Joyo in practice but include
    # explicitly so any future rare addition is automatically covered)
    for c in sorted(_vocab_chars()):
        add(c)

    # Curated GT kanji — the fail-safe: every char that appears in real
    # ground truth MUST be representable, otherwise rec lines get dropped.
    for c in sorted(_curated_chars()):
        add(c)

    return out


def main() -> None:
    chars = build_charset()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    target = OUT_DIR / "ppocr_keys_v5_japan.txt"
    target.write_text("\n".join(chars) + "\n", encoding="utf-8")
    print(f"wrote {target}  ({len(chars)} characters)")

    # Diagnostic breakdown
    def cnt(pred):
        return sum(1 for c in chars if pred(c))
    print(f"  ASCII printable     : {cnt(lambda c: 0x20 <= ord(c) <= 0x7E)}")
    print(f"  Hiragana            : {cnt(lambda c: 0x3041 <= ord(c) <= 0x309F)}")
    print(f"  Katakana            : {cnt(lambda c: 0x30A0 <= ord(c) <= 0x30FF)}")
    print(f"  Halfwidth katakana  : {cnt(lambda c: 0xFF65 <= ord(c) <= 0xFF9F)}")
    print(f"  Fullwidth ASCII     : {cnt(lambda c: 0xFF01 <= ord(c) <= 0xFF5E)}")
    print(f"  CJK kanji           : {cnt(lambda c: 0x4E00 <= ord(c) <= 0x9FFF)}")
    print(f"  CJK punct & symbols : {cnt(lambda c: 0x3000 <= ord(c) <= 0x303F)}")
    print(f"  Other / measurement : {cnt(lambda c: ord(c) > 0x9FFF or 0x2000 <= ord(c) <= 0x2FFF)}")


if __name__ == "__main__":
    main()
