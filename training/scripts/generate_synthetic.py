"""
Synthetic training-data generator for rec_new.

Mirrors the distribution we see in real AssessMeister floor plans:
  - 40% architectural dimensions (heavily biased to multiples of 910 mm = 1/2 ken)
  - 33% room names sampled from the 30k fastText corpus
  - 10% mixed measurements (帖, 畳, ㎡, F/階)
  - 12% single-token / short Japanese (vocabulary breadth)
  -  5% noise crops (label = " " to teach rec to output blank on garbage)

Output schema matches `match_boxes_to_labels.py`'s proposals.json so the same review UI
can be used to spot-check synthetic quality before training.

Usage:
    python training/scripts/generate_synthetic.py [--count 3000] [--out-dir <path>]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SOURCE_DIR = REPO_ROOT / "training" / "source"
OUT_DIR_DEFAULT = REPO_ROOT / "training" / "generated" / "synthetic"
MANIFEST_DEFAULT = REPO_ROOT / "training" / "generated" / "synthetic_proposals.json"

# Windows Japanese fonts with weight variation — 8 distinct shapes good for vocab generalisation.
FONTS_WIN = [
    "C:/Windows/Fonts/YuGothR.ttc",     # Yu Gothic Regular
    "C:/Windows/Fonts/YuGothM.ttc",     # Yu Gothic Medium
    "C:/Windows/Fonts/YuGothB.ttc",     # Yu Gothic Bold
    "C:/Windows/Fonts/meiryo.ttc",      # Meiryo
    "C:/Windows/Fonts/meiryob.ttc",     # Meiryo Bold
    "C:/Windows/Fonts/msgothic.ttc",    # MS Gothic
    "C:/Windows/Fonts/msmincho.ttc",    # MS Mincho (serif)
    "C:/Windows/Fonts/NotoSansJP-VF.ttf",
    "C:/Windows/Fonts/BIZ-UDGothicR.ttc",
]

# Linux fallback (the docker training image installs fonts-noto-cjk + extra here).
# Lets the script run in-container on EC2 where Windows paths don't exist.
FONTS_LINUX = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Light.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-DemiLight.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Thin.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Black.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Light.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Medium.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-SemiBold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Black.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-ExtraLight.ttc",
]

# -------- text generators ---------------------------------------------------

# Multiples of 910 mm dominate Japanese floor plans (1 ken = 1820 mm).
MODULE_910 = [910 * k for k in range(1, 22)]                # 910, 1820, ... 19110
MODULE_455 = [455 * k for k in range(1, 11) if 455 * k % 910 != 0]  # in-between
ROUND_VALUES = list(range(1000, 30001, 500))                # 1000, 1500, ... 30000


def _format_dim(value: int, *, comma_chance: float = 0.3) -> str:
    if random.random() < comma_chance:
        return f"{value:,}"
    return str(value)


def gen_dim() -> str:
    """Architectural dimension (digit-only or comma-separated)."""
    pool_choice = random.choices(["910", "455", "round"], weights=[0.6, 0.15, 0.25])[0]
    if pool_choice == "910":
        v = random.choice(MODULE_910)
    elif pool_choice == "455":
        v = random.choice(MODULE_455)
    else:
        v = random.choice(ROUND_VALUES)
    return _format_dim(v)


# Pairs of digits the rec_japan / rec_new model is most likely to confuse, in priority order.
# Heavily over-sampling these in 'digits-hard' mode forces the network to attend to the small
# distinguishing features (5/6 = curve at top vs bottom; 3/8 = closed loop; 0/8 = stroke
# count; 9/4 = tail vs gap).
CONFUSABLE_PAIRS = [("5", "6"), ("3", "8"), ("0", "8"), ("9", "4")]


def _safe_first_digit(d: str) -> str:
    """Avoid leading-zero strings — they're never seen in real dimension labels."""
    return d if d != "0" else str(random.randint(1, 9))


def gen_digits_hard() -> str:
    """Digit-only label biased toward confusable-pair coverage.

    Emits a mix of:
      - 4-5 digit numbers each containing both members of one confusable pair (the main case)
      - 2-3 digit numbers, same constraint (small-context pressure)
      - bare digit pairs / triplets (e.g. "56", "656")
      - single confusable digit (worst-case shape recognition)
      - random 2-5 digit numbers (so the model doesn't just learn "always has a 5 or 6")
    """
    kind = random.choices(
        ["pair_long", "pair_short", "pair_alone", "single", "random"],
        weights=[0.30, 0.22, 0.13, 0.15, 0.20],
    )[0]

    if kind == "single":
        return random.choice("3456890")  # confusable digits over-represented

    if kind == "random":
        length = random.randint(2, 5)
        digits = [str(random.randint(0, 9)) for _ in range(length)]
        digits[0] = _safe_first_digit(digits[0])
        return "".join(digits)

    a, b = random.choice(CONFUSABLE_PAIRS)
    if kind == "pair_alone":
        seq = [a, b]
        if random.random() < 0.5:
            seq.reverse()
        # Occasionally triple it to stress repetition: "566", "565", "655"
        if random.random() < 0.3:
            seq.append(random.choice([a, b]))
        return "".join(seq)

    length = random.choice([4, 5]) if kind == "pair_long" else random.choice([2, 3])
    digits = [str(random.randint(0, 9)) for _ in range(length)]
    if length >= 2:
        positions = random.sample(range(length), 2)
        digits[positions[0]] = a
        digits[positions[1]] = b
    digits[0] = _safe_first_digit(digits[0])
    return "".join(digits)


def gen_mixed() -> str:
    """Things like '12.5帖', '8畳', '25㎡', '1F', '2階'."""
    kind = random.choice(["jou", "tatami", "sqm", "floor_en", "floor_jp"])
    if kind == "jou":
        n = random.choice([6, 8, 10, 12, 14, 6.5, 8.5, 10.5, 12.5])
        return f"{n}帖"
    if kind == "tatami":
        n = random.choice([4, 6, 8, 10, 12, 4.5, 6.5, 8.5])
        return f"{n}畳"
    if kind == "sqm":
        # Use 'm' + superscript-2 (both in charset) instead of the SQUARE M codepoint U+33A1
        # which is NOT in ppocr_keys_new.txt. Production AssessMeister output uses 'm²' too.
        n = random.choice([10, 15, 20, 25, 30, 35, 50, 75, 100, 12.5, 18.5, 25.3])
        return f"{n}m²"
    if kind == "floor_en":
        return random.choice(["1F", "2F", "3F", "4F", "B1F", "B2F", "RF", "PH"])
    return random.choice(["1階", "2階", "3階", "地下1階", "屋上", "1F", "2F"])


def _is_valid_for_charset(s: str, charset: set[str]) -> bool:
    return all(c in charset or c in (" ", "　") for c in s)


def load_room_corpus() -> list[str]:
    """30k labelled lines: '__label__ROOM 廊下-A' → '廊下-A'. Filter to lengths 1..16."""
    lines = (SOURCE_DIR / "roomname_corpus.txt").read_text(encoding="utf-8").splitlines()
    out = []
    for ln in lines:
        if "__label__ROOM" in ln:
            text = ln.split(" ", 1)[1].strip() if " " in ln else ""
        elif "__label__OTHER" in ln:
            text = ln.split(" ", 1)[1].strip() if " " in ln else ""
        else:
            text = ln.strip()
        if 1 <= len(text) <= 16:
            out.append(text)
    return out


def load_charset() -> set[str]:
    return set((SOURCE_DIR / "ppocr_keys_new.txt").read_text(encoding="utf-8").rstrip("\n"))


# -------- rendering ---------------------------------------------------------

def _rand_bg() -> tuple[int, int, int]:
    r = random.random()
    if r < 0.6:
        return (255, 255, 255)
    if r < 0.8:
        v = random.randint(248, 254)
        return (v, v, v)
    v = random.randint(220, 245)
    return (v, v, v)


def _draw_text(text: str, font_path: str, font_size: int,
               bg: tuple[int, int, int], pad_xy: tuple[int, int]) -> Image.Image:
    """Render text into a tightly-cropped image with given padding."""
    font = ImageFont.truetype(font_path, font_size)
    # Probe size on dummy canvas
    dummy = Image.new("RGB", (10, 10))
    bbox = ImageDraw.Draw(dummy).textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    pad_x, pad_y = pad_xy
    img_w = text_w + 2 * pad_x
    img_h = text_h + 2 * pad_y
    img = Image.new("RGB", (img_w, img_h), bg)
    ImageDraw.Draw(img).text((pad_x - bbox[0], pad_y - bbox[1]), text,
                              font=font, fill=(20, 20, 20))
    return img


def _add_cell_borders(img: Image.Image) -> Image.Image:
    """Overlay vertical dimension-cell borders that make rec_japan misclassify digits."""
    arr = np.array(img)
    h, w = arr.shape[:2]
    # 1-2 thin vertical lines at random positions, dark color
    n = random.randint(1, 3)
    for _ in range(n):
        x = random.randint(2, max(3, w - 3))
        thickness = 1 if random.random() < 0.7 else 2
        color = random.randint(0, 60)
        cv2.line(arr, (x, 0), (x, h - 1), (color, color, color), thickness)
    # Sometimes a horizontal cell-divider too
    if random.random() < 0.3:
        y = random.choice([0, h - 1])
        cv2.line(arr, (0, y), (w - 1, y), (40, 40, 40), 1)
    return Image.fromarray(arr)


def _augment(img: Image.Image) -> Image.Image:
    """Apply a random subset of augmentations."""
    arr = np.array(img)

    # Brightness / contrast jitter
    if random.random() < 0.4:
        alpha = random.uniform(0.7, 1.3)   # contrast
        beta = random.randint(-25, 25)      # brightness
        arr = np.clip(arr.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    # Cell borders (target the dim band failure mode)
    if random.random() < 0.18:
        arr = np.array(_add_cell_borders(Image.fromarray(arr)))

    # Salt and pepper
    if random.random() < 0.30:
        noise_pct = random.uniform(0.001, 0.02)
        n_pix = int(arr.shape[0] * arr.shape[1] * noise_pct)
        ys = np.random.randint(0, arr.shape[0], n_pix)
        xs = np.random.randint(0, arr.shape[1], n_pix)
        vals = np.random.choice([0, 255], n_pix)
        arr[ys, xs] = vals[:, None]

    # Gaussian blur
    if random.random() < 0.50:
        sigma = random.uniform(0.3, 2.2)
        k = max(3, int(2 * round(sigma * 2) + 1))
        arr = cv2.GaussianBlur(arr, (k, k), sigma)

    # Motion blur
    if random.random() < 0.15:
        ksize = random.choice([3, 5, 7])
        kernel = np.zeros((ksize, ksize), np.float32)
        if random.random() < 0.5:
            kernel[ksize // 2, :] = 1.0 / ksize
        else:
            kernel[:, ksize // 2] = 1.0 / ksize
        arr = cv2.filter2D(arr, -1, kernel)

    # Small rotation (CRNN tolerates ±a few degrees; bigger angles need explicit aug)
    if random.random() < 0.40:
        angle = random.uniform(-3.0, 3.0)
        h, w = arr.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        arr = cv2.warpAffine(arr, m, (w, h), borderValue=tuple(int(c) for c in arr[0, 0]))

    # JPEG compression (sim photo capture)
    if random.random() < 0.35:
        q = random.randint(35, 80)
        ok, buf = cv2.imencode(".jpg", arr, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        if ok:
            arr = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    return Image.fromarray(arr)


def _render_noise() -> tuple[Image.Image, str]:
    """Make a tiny, label-less crop that still 'looks like text' to a flaky det.
    Label is a single space — CTC learns to output blank for non-text inputs."""
    h = random.randint(20, 40)
    w = random.randint(28, 80)
    bg = _rand_bg()
    arr = np.full((h, w, 3), bg, dtype=np.uint8)
    # Random shapes
    n_shapes = random.randint(1, 5)
    for _ in range(n_shapes):
        kind = random.choice(["dot", "line", "blob"])
        c = random.randint(0, 80)
        if kind == "dot":
            cv2.circle(arr, (random.randint(0, w), random.randint(0, h)),
                       random.randint(1, 3), (c, c, c), -1)
        elif kind == "line":
            cv2.line(arr,
                     (random.randint(0, w), random.randint(0, h)),
                     (random.randint(0, w), random.randint(0, h)),
                     (c, c, c), random.randint(1, 2))
        else:
            x, y = random.randint(0, w - 6), random.randint(0, h - 6)
            cv2.rectangle(arr, (x, y), (x + random.randint(2, 6), y + random.randint(2, 6)),
                          (c, c, c), -1)
    return _augment(Image.fromarray(arr)), " "


# -------- main --------------------------------------------------------------

def _imwrite_unicode(path: Path, img: Image.Image) -> bool:
    """Mirror of match_boxes_to_labels' writer for Windows/Unicode-safe writes."""
    arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate synthetic rec training crops.")
    ap.add_argument("--count", type=int, default=3000, help="Total samples to generate")
    ap.add_argument("--out-dir", default=str(OUT_DIR_DEFAULT))
    ap.add_argument("--manifest", default=str(MANIFEST_DEFAULT))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mode", choices=["full", "digits-hard"], default="full",
                    help="full = original mixed distribution; digits-hard = stage-2 "
                         "supplementary set biased toward confusable digits (5/6, 3/8, 0/8, 9/4)")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    out_dir = Path(args.out_dir)
    manifest_path = Path(args.manifest)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Prefer Windows fonts when present (matches Stage 1 generation environment); fall back to
    # the Linux Noto CJK family installed in the docker training image so this can also run
    # on EC2 inside the container. Different glyph shapes between the two — flag in summary
    # if you mix Stage 1 (Windows) and Stage 2 (Linux) data.
    fonts = [f for f in FONTS_WIN + FONTS_LINUX if Path(f).exists()]
    if not fonts:
        raise SystemExit("No CJK fonts found — neither Windows paths nor /usr/share/fonts/opentype/noto/")
    print(f"Using {len(fonts)} fonts")

    charset = load_charset()
    rooms = load_room_corpus()
    rooms = [r for r in rooms if _is_valid_for_charset(r, charset)]
    print(f"Room corpus: {len(rooms)} valid strings (after charset filter)")

    n = args.count

    if args.mode == "full":
        # Existing behaviour: mixed-domain training set.
        n_dim = int(n * 0.40)
        n_room = int(n * 0.33)
        n_mixed = int(n * 0.10)
        n_short_jp = int(n * 0.12)
        n_noise = n - (n_dim + n_room + n_mixed + n_short_jp)
        plan = [("dim", n_dim, gen_dim, False),
                ("room", n_room, lambda: random.choice(rooms), False),
                ("mixed", n_mixed, gen_mixed, False),
                ("short_jp", n_short_jp, lambda: random.choice(rooms), False),
                ("noise", n_noise, None, False)]
        print(f"Plan (full): {n_dim} dim / {n_room} room / {n_mixed} mixed / "
              f"{n_short_jp} short-jp / {n_noise} noise")
    else:
        # Stage-2: confusable-digit-heavy. Keep some non-digit content to prevent the
        # model forgetting room names / ㎡ patterns.
        n_digits_hard = int(n * 0.60)
        n_dim = int(n * 0.25)
        n_room = n - (n_digits_hard + n_dim)   # ~15%
        plan = [("digits_hard", n_digits_hard, gen_digits_hard, True),
                ("dim", n_dim, gen_dim, True),
                ("room", n_room, lambda: random.choice(rooms), False)]
        print(f"Plan (digits-hard): {n_digits_hard} digits-hard / {n_dim} dim / {n_room} room")

    proposals = []

    def emit(text: str, source: str, idx: int, prefer_small: bool) -> None:
        font_path = random.choice(fonts)
        # 5/6 confusion is worst at small scales; bias the digit-heavy buckets toward
        # font sizes that recreate that regime in synthetic data.
        if prefer_small:
            font_size = random.choices(
                [14, 16, 18, 20, 22, 24, 28, 32],
                weights=[15, 18, 18, 16, 12, 10, 6, 5],
            )[0]
        else:
            font_size = random.randint(18, 34)
        pad = (random.randint(4, 10), random.randint(3, 7))
        bg = _rand_bg()
        try:
            img = _draw_text(text, font_path, font_size, bg, pad)
        except Exception as e:
            print(f"[skip] render failed for {text!r}: {e}")
            return
        img = _augment(img)
        crop_name = f"{source}_{idx:05d}.png"
        if not _imwrite_unicode(out_dir / crop_name, img):
            print(f"[warn] write failed for {crop_name}")
            return
        proposals.append({
            "id": f"syn__{source}__{idx:05d}",
            "source_image": "synthetic",
            "crop_path": f"{out_dir.name}/{crop_name}",
            "bbox_px": [0, 0, img.size[0], img.size[1]],
            "det_score": 1.0,
            "proposed_label": text,
            "match_source": source,
            "match_distance_mm": None,
        })

    for source, count, gen_fn, prefer_small in plan:
        if count <= 0:
            continue
        if source == "noise":
            print("Generating noise...")
            for i in range(count):
                img, lbl = _render_noise()
                crop_name = f"noise_{i:05d}.png"
                if not _imwrite_unicode(out_dir / crop_name, img):
                    continue
                proposals.append({
                    "id": f"syn__noise__{i:05d}",
                    "source_image": "synthetic",
                    "crop_path": f"{out_dir.name}/{crop_name}",
                    "bbox_px": [0, 0, img.size[0], img.size[1]],
                    "det_score": 1.0,
                    "proposed_label": lbl,
                    "match_source": "noise",
                    "match_distance_mm": None,
                })
        else:
            print(f"Generating {source} ({count})...")
            for i in range(count):
                emit(gen_fn(), source, i, prefer_small)

    manifest_path.write_text(json.dumps(proposals, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nGenerated {len(proposals)} crops -> {out_dir}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
