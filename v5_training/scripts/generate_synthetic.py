#!/usr/bin/env python3
"""Synthesise floor-plan-like images for OCR fine-tuning.

Reads vocabulary (room names + dimension callouts) from the curated training
samples, then generates new plan images with:

  - Random building footprints (rectangles, with optional notches/wings).
  - Recursive room partitioning, each room labelled with a sampled name in a
    randomly selected font/size/rotation.
  - Perimeter dimension callouts derived from the partition, formatted in the
    same comma-grouped mm style as real plans (e.g. "1,820", "910").
  - Architectural decorations (door arcs, window double-lines, stairs hatching,
    section markers, hatch fills) — many of which deliberately cross text
    bounding boxes to introduce occlusion challenges for the OCR model.

Each invocation produces a different plan; pass --count N to generate N images.
Outputs match the curated JSON schema so the resulting (image, JSON) pairs can
be dropped into the existing training pipeline without further conversion.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import random
import sys
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:  # graceful degrade — speckle/vignette skipped without numpy
    HAS_NUMPY = False

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
DEFAULT_CURATED = ROOT / "output" / "gt-asm-preview" / "json_curated"
DEFAULT_OUT = ROOT / "output" / "synthetic"

# 9 source samples (everything up to and including 06_F1, except the last two
# images that were not fully verified). Files that don't exist are skipped.
SOURCE_STEMS = [
    "01_woodhouse_floor_1",
    "01_woodhouse_floor_2",
    "01_木造戸建て_floor_1",
    "01_木造戸建て_floor_2",
    "02_ハシマスマートオフィス_floor_1",
    "02_ハシマスマートオフィス_floor_2",
    "03_【非木造】店舗_floor_1",
    "04_【非木造】工場_floor_1",
    "05_【木造】事務所_floor_1",
]

# Fonts that cover Japanese glyphs. Windows paths used on dev boxes; the
# Linux paths below match `fonts-noto-cjk` / `fonts-noto-cjk-extra` packages
# (the same ones the training Docker image installs).
FONT_CANDIDATES = [
    r"C:\Windows\Fonts\YuGothM.ttc",
    r"C:\Windows\Fonts\YuGothR.ttc",
    r"C:\Windows\Fonts\YuGothB.ttc",
    r"C:\Windows\Fonts\meiryo.ttc",
    r"C:\Windows\Fonts\meiryob.ttc",
    r"C:\Windows\Fonts\msgothic.ttc",
    r"C:\Windows\Fonts\msmincho.ttc",
    r"C:\Windows\Fonts\BIZ-UDGothicR.ttc",
    r"C:\Windows\Fonts\BIZ-UDGothicB.ttc",
    r"C:\Windows\Fonts\BIZ-UDMinchoM.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-DemiLight.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Light.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Medium.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
]


# --- Vocabulary loading ----------------------------------------------------

def _load_canonical_vocab() -> list[str]:
    """Load the canonical Japanese floor-plan vocabulary (~600+ phrases).

    Returns [] if the data file isn't available — older curated-only behaviour
    still works as a fallback. The returned phrases are unioned with the
    curated rooms, so a curated phrase that isn't in the canonical list still
    contributes to training (and vice-versa).
    """
    data_dir = Path(__file__).resolve().parent.parent / "data"
    if not (data_dir / "floor_plan_vocabulary.py").exists():
        return []
    sys.path.insert(0, str(data_dir))
    try:
        import floor_plan_vocabulary as fpv
        return list(fpv.flatten())
    except ImportError:
        return []


def _load_primary_vocab() -> list[str]:
    """Load the supervisor-curated 'primary' word list (word-dataset.txt).

    Each placement on a synthetic plan is drawn from this list 80% of the
    time. The remaining 20% pulls from the broader canonical vocabulary
    (`floor_plan_vocabulary.py`) so the rec model still sees the long-tail
    rare-kanji distribution, while heavily over-representing the supervisor's
    target wordlist.
    """
    p = Path(__file__).resolve().parent.parent / "data" / "word-dataset.txt"
    if not p.exists():
        return []
    seen: set[str] = set()
    out: list[str] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and line not in seen:
            seen.add(line)
            out.append(line)
    return out


def _load_charset() -> list[str]:
    """Load the rec model's full output charset (build_japan_charset.py output).

    Used to compute the **filler char pool** — characters in the charset that
    do NOT appear in any vocabulary/measurement phrase. Returning [] disables
    the random-char filler pass and synth runs with vocab phrases only.
    """
    p = Path(__file__).resolve().parent.parent / "output" / "release" / "ppocr_keys_v5_japan.txt"
    if not p.exists():
        return []
    return [c for c in p.read_text(encoding="utf-8").splitlines() if c]


def load_vocab(curated_dir: Path) -> dict:
    rooms: list[str] = []
    measurements: list[str] = []
    used = []
    for stem in SOURCE_STEMS:
        p = curated_dir / f"{stem}.json"
        if not p.exists():
            continue
        used.append(stem)
        d = json.loads(p.read_text(encoding="utf-8"))
        for a in d.get("annotations", []):
            t = (a.get("text") or "").strip()
            if not t:
                continue
            if a.get("type") == "room_name":
                rooms.append(t)
            elif a.get("type") == "measurement":
                measurements.append(t)

    # Two-tier vocabulary for the focused rec rebuild:
    #   PRIMARY (80% of placements)   : word-dataset.txt, supervisor-curated
    #   SECONDARY (20% of placements) : curated GT rooms ∪ canonical 700-phrase
    #                                   floor-plan vocabulary, providing the
    #                                   long-tail char coverage
    primary = _load_primary_vocab()
    canonical = _load_canonical_vocab()
    seen = set(rooms) | set(primary)
    secondary = list(rooms)  # curated GT first
    for phrase in canonical:
        if phrase and phrase not in seen:
            seen.add(phrase)
            secondary.append(phrase)

    rooms_extended = list(primary) + list(secondary)
    if primary:
        # Primary list takes precedence; fall back to legacy single-list mode
        # only if word-dataset.txt is missing.
        rooms_for_choice = None  # signals the placement loop to use 80/20 split
    else:
        rooms_for_choice = rooms_extended

    if not rooms_extended or not measurements:
        raise SystemExit(
            f"no vocabulary found under {curated_dir}; "
            f"populate the curated JSONs first"
        )

    # Compute the filler char pool: every char in the rec model's output
    # charset that does NOT already appear in some vocab or measurement phrase.
    # The synthetic generator draws a small fraction of room placements as
    # random strings from this pool so every charset character sees gradient
    # signal during training, not just the ones lucky enough to land in a
    # vocab word.
    vocab_chars: set[str] = set()
    for phrase in rooms_extended + measurements:
        vocab_chars.update(phrase)
    full_charset = _load_charset()
    filler_chars: list[str] = [c for c in full_charset if c not in vocab_chars]

    return {
        "rooms": rooms_extended,
        "rooms_primary": primary,
        "rooms_secondary": secondary,
        "measurements": measurements,
        "sources": used,
        "canonical_count": len(canonical),
        "curated_room_count": len(rooms),
        "primary_count": len(primary),
        "secondary_count": len(secondary),
        "filler_chars": filler_chars,
    }


def random_filler_string(rng: random.Random, pool: list[str],
                         min_len: int = 2, max_len: int = 8) -> str:
    """Synthesise a label-like string from chars NOT used in vocab phrases.

    The string mixes glyphs the model would otherwise see ~zero training
    examples of. Length is biased short (2-8 chars) to look like a typical
    floor-plan callout (room code, abbreviation, custom label).
    """
    if not pool:
        return ""
    n = rng.randint(min_len, max_len)
    return "".join(rng.choices(pool, k=n))


def available_fonts() -> list[str]:
    out = [p for p in FONT_CANDIDATES if Path(p).exists()]
    if not out:
        raise SystemExit("no Japanese fonts found on this system")
    return out


# --- Geometry helpers ------------------------------------------------------

def random_partition(rect, depth: int, min_side: int, rng: random.Random):
    """Recursively bisect a rectangle. Returns a list of leaf rectangles."""
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    can_h = w >= 2 * min_side
    can_v = h >= 2 * min_side
    if depth <= 0 or (not can_h and not can_v):
        return [rect]
    # Bias towards splitting along the longer axis so rooms stay roughly square.
    if can_h and can_v:
        split_horizontally = w >= h if rng.random() < 0.7 else rng.random() < 0.5
    else:
        split_horizontally = can_h
    if split_horizontally:
        s = rng.randint(int(x0 + min_side), int(x1 - min_side))
        return (
            random_partition((x0, y0, s, y1), depth - 1, min_side, rng)
            + random_partition((s, y0, x1, y1), depth - 1, min_side, rng)
        )
    else:
        s = rng.randint(int(y0 + min_side), int(y1 - min_side))
        return (
            random_partition((x0, y0, x1, s), depth - 1, min_side, rng)
            + random_partition((x0, s, x1, y1), depth - 1, min_side, rng)
        )


def boxes_overlap(a, b, tol=0.0):
    return not (
        a[2] <= b[0] + tol or b[2] <= a[0] + tol
        or a[3] <= b[1] + tol or b[3] <= a[1] + tol
    )


# --- Drawing primitives ----------------------------------------------------

# Bbox margin around glyph bounds. ~18 % of text height matches the visual
# breathing room real plans leave around dimension callouts and room labels,
# and gives the OCR model a small tolerance for slight bbox drift in the GT.
BBOX_PAD_PCT = 0.18
BBOX_PAD_MIN = 2


def _padded(bbox, font_size: float) -> tuple[float, float, float, float]:
    pad = max(BBOX_PAD_MIN, int(round(font_size * BBOX_PAD_PCT)))
    return (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad)


def draw_text_upright(img: Image.Image, text: str, font, x: float, y: float,
                      fill=(0, 0, 0)) -> tuple[float, float, float, float]:
    """Draw text at (x, y) baseline-top-left. Returns its bbox (with padding)."""
    draw = ImageDraw.Draw(img)
    bbox = draw.textbbox((x, y), text, font=font)
    draw.text((x, y), text, font=font, fill=fill)
    return _padded(bbox, font.size)


def measure_text(font, text: str) -> tuple[int, int]:
    """Return (width, height) of `text` rendered in `font`."""
    m = ImageDraw.Draw(Image.new("RGB", (1, 1))).textbbox((0, 0), text, font=font)
    return m[2] - m[0], m[3] - m[1]


def fit_text(rng: random.Random, fonts: list[str], text: str,
             max_extent: int, target_size: int,
             min_size: int = 8) -> tuple[ImageFont.FreeTypeFont | None, int, int]:
    """Pick a font + size whose rendered text width is ≤ `max_extent` px.

    Starts from `target_size` and steps down by 2 px until it fits or we hit
    `min_size`. Returns (font, w, h) on success, (None, 0, 0) if even at
    `min_size` the text would still overflow — caller should drop the label.
    """
    if max_extent <= 0:
        return None, 0, 0
    font_path = rng.choice(fonts)
    size = max(min_size, target_size)
    while size >= min_size:
        font = ImageFont.truetype(font_path, size)
        w, h = measure_text(font, text)
        if w <= max_extent:
            return font, w, h
        size -= 2
    return None, 0, 0


def draw_text_rotated(img: Image.Image, text: str, font,
                      cx: float, cy: float, fill=(0, 0, 0)) -> tuple[float, float, float, float]:
    """Render text rotated 90° CCW, centred at (cx, cy). Returns its bbox (padded)."""
    measure = ImageDraw.Draw(img).textbbox((0, 0), text, font=font)
    tw = measure[2] - measure[0]
    th = measure[3] - measure[1]
    pad = 4
    layer = Image.new("RGBA", (tw + 2 * pad, th + 2 * pad), (0, 0, 0, 0))
    ImageDraw.Draw(layer).text((pad, pad), text, font=font, fill=fill)
    rotated = layer.rotate(90, expand=True)
    px = int(cx - rotated.width / 2)
    py = int(cy - rotated.height / 2)
    img.paste(rotated, (px, py), rotated)
    return _padded((px, py, px + rotated.width, py + rotated.height), font.size)


def draw_door_arc(draw: ImageDraw.ImageDraw, hinge: tuple[int, int],
                  radius: int, start_deg: float, sweep_deg: float = 90.0,
                  width: int = 1):
    """Draw a quarter-arc door swing centred at hinge."""
    x, y = hinge
    bbox = (x - radius, y - radius, x + radius, y + radius)
    draw.arc(bbox, start_deg, start_deg + sweep_deg, fill="black", width=width)
    # Door leaf line
    end_x = x + radius * math.cos(math.radians(start_deg))
    end_y = y + radius * math.sin(math.radians(start_deg))
    draw.line([(x, y), (end_x, end_y)], fill="black", width=width)


def hatch_fill(draw: ImageDraw.ImageDraw, rect, spacing: int, angle_deg: float,
               width: int = 1, fill="black"):
    """Diagonal hatch lines within rect."""
    x0, y0, x1, y1 = rect
    dx = math.cos(math.radians(angle_deg))
    dy = math.sin(math.radians(angle_deg))
    diag = math.hypot(x1 - x0, y1 - y0)
    n = max(2, int(diag / spacing))
    nx, ny = -dy, dx  # perpendicular direction
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    for i in range(-n, n + 1):
        ox = cx + i * spacing * nx
        oy = cy + i * spacing * ny
        # line through (ox, oy) in direction (dx, dy), clipped to rect
        seg = clip_line((ox - 2 * diag * dx, oy - 2 * diag * dy),
                        (ox + 2 * diag * dx, oy + 2 * diag * dy), rect)
        if seg:
            draw.line(seg, fill=fill, width=width)


def clip_line(p0, p1, rect):
    """Cohen-Sutherland line clipping against an axis-aligned rect."""
    x0, y0 = p0
    x1, y1 = p1
    xmin, ymin, xmax, ymax = rect

    def code(x, y):
        c = 0
        if x < xmin: c |= 1
        elif x > xmax: c |= 2
        if y < ymin: c |= 4
        elif y > ymax: c |= 8
        return c

    c0, c1 = code(x0, y0), code(x1, y1)
    while True:
        if not (c0 | c1):
            return [(x0, y0), (x1, y1)]
        if c0 & c1:
            return None
        c = c0 or c1
        if c & 8:
            x = x0 + (x1 - x0) * (ymax - y0) / (y1 - y0); y = ymax
        elif c & 4:
            x = x0 + (x1 - x0) * (ymin - y0) / (y1 - y0); y = ymin
        elif c & 2:
            y = y0 + (y1 - y0) * (xmax - x0) / (x1 - x0); x = xmax
        else:
            y = y0 + (y1 - y0) * (xmin - x0) / (x1 - x0); x = xmin
        if c == c0:
            x0, y0 = x, y; c0 = code(x0, y0)
        else:
            x1, y1 = x, y; c1 = code(x1, y1)


def draw_dashed(draw: ImageDraw.ImageDraw, p0, p1, dash=12, gap=8,
                width: int = 1, fill="black"):
    x0, y0 = p0
    x1, y1 = p1
    total = math.hypot(x1 - x0, y1 - y0)
    if total <= 0:
        return
    dx = (x1 - x0) / total
    dy = (y1 - y0) / total
    t = 0.0
    while t < total:
        a = (x0 + dx * t, y0 + dy * t)
        b_t = min(t + dash, total)
        b = (x0 + dx * b_t, y0 + dy * b_t)
        draw.line([a, b], fill=fill, width=width)
        t += dash + gap


# --- Distortion pipeline ---------------------------------------------------
# Post-render effects that simulate the conditions under which OCR receives
# real floor plans: photocopies, faded scans, aged paper, dim camera shots,
# etc. Each style applies a stack of effects; bboxes stay accurate because
# nothing translates or rotates the image.

DISTORTION_STYLES = [
    # name, weight (relative probability)
    ("clean", 28),
    ("photocopy_grey", 8),
    ("old_paper_yellow", 8),
    ("faded_scan", 7),
    ("blurry_scan", 6),
    ("noisy_scan", 6),
    ("dim_lighting", 5),
    ("high_contrast", 5),
    ("speckled", 5),
    ("sepia", 4),
    ("bluish_print", 4),
    ("dirty_photocopy", 5),
    ("vignette_aged", 4),
    ("streaky_photocopy", 5),
]


def pick_style(rng: random.Random) -> str:
    names = [n for n, _ in DISTORTION_STYLES]
    weights = [w for _, w in DISTORTION_STYLES]
    return rng.choices(names, weights=weights, k=1)[0]


def _tint(img: Image.Image, color, alpha: float) -> Image.Image:
    overlay = Image.new("RGB", img.size, color)
    return Image.blend(img, overlay, alpha)


def _gauss_blur(img: Image.Image, radius: float) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=radius))


def _contrast(img: Image.Image, factor: float) -> Image.Image:
    return ImageEnhance.Contrast(img).enhance(factor)


def _brightness(img: Image.Image, factor: float) -> Image.Image:
    return ImageEnhance.Brightness(img).enhance(factor)


def _color(img: Image.Image, factor: float) -> Image.Image:
    return ImageEnhance.Color(img).enhance(factor)


def _jpeg_artifact(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def _speckle(img: Image.Image, rng: random.Random,
             density: float, dark_only: bool = True) -> Image.Image:
    """Random small dots (1-2 px) scattered across the image."""
    if not HAS_NUMPY:
        return img
    arr = np.array(img)
    H, W = arr.shape[:2]
    n = int(W * H * density)
    if n <= 0:
        return img
    ys = np.random.randint(0, H, n)
    xs = np.random.randint(0, W, n)
    if dark_only:
        v = np.random.randint(40, 160, n).astype(np.uint8)
        arr[ys, xs] = np.stack([v, v, v], axis=-1)
    else:
        v = np.random.randint(0, 256, n).astype(np.uint8)
        arr[ys, xs] = np.stack([v, v, v], axis=-1)
    return Image.fromarray(arr)


def _salt_pepper(img: Image.Image, ratio: float) -> Image.Image:
    if not HAS_NUMPY:
        return img
    arr = np.array(img)
    H, W = arr.shape[:2]
    half = max(1, int(W * H * ratio / 2))
    ys = np.random.randint(0, H, half); xs = np.random.randint(0, W, half)
    arr[ys, xs] = 255
    ys = np.random.randint(0, H, half); xs = np.random.randint(0, W, half)
    arr[ys, xs] = 0
    return Image.fromarray(arr)


def _vignette(img: Image.Image, strength: float) -> Image.Image:
    """Darken corners gradually toward edges."""
    if not HAS_NUMPY:
        return img
    arr = np.array(img).astype(np.float32)
    H, W = arr.shape[:2]
    yy, xx = np.ogrid[:H, :W]
    cy, cx = H / 2, W / 2
    r = np.sqrt(((xx - cx) / W) ** 2 + ((yy - cy) / H) ** 2)
    mask = np.clip(1.0 - r * strength * 1.6, 0.4, 1.0)
    arr *= mask[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _streaks(img: Image.Image, rng: random.Random) -> Image.Image:
    """Horizontal stripe darkening, like photocopier roller marks."""
    out = img.copy()
    draw = ImageDraw.Draw(out, "RGBA")
    n = rng.randint(2, 5)
    for _ in range(n):
        y = rng.randint(0, img.size[1] - 1)
        h = rng.randint(2, 8)
        a = rng.randint(20, 55)
        draw.rectangle((0, y, img.size[0], y + h), fill=(60, 60, 60, a))
    return out.convert("RGB")


def _grain(img: Image.Image, rng: random.Random, sigma: float) -> Image.Image:
    """Additive Gaussian noise."""
    if not HAS_NUMPY:
        return img
    arr = np.array(img).astype(np.float32)
    noise = np.random.normal(0, sigma, arr.shape)
    return Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))


def apply_distortions(img: Image.Image, rng: random.Random,
                      style: str | None = None) -> tuple[Image.Image, str]:
    """Pick (or accept) a style, apply its effect stack, return (img, style)."""
    if style is None:
        style = pick_style(rng)
    img = img.convert("RGB")

    if style == "clean":
        return img, style

    # Each style is a small recipe of effects with a bit of randomness.
    if style == "photocopy_grey":
        img = _tint(img, (215, 215, 215), rng.uniform(0.10, 0.20))
        img = _speckle(img, rng, density=rng.uniform(0.004, 0.010))
        img = _contrast(img, rng.uniform(1.05, 1.25))

    elif style == "old_paper_yellow":
        img = _tint(img, (250, 235, 195), rng.uniform(0.20, 0.40))
        img = _grain(img, rng, sigma=rng.uniform(2.0, 5.0))
        img = _contrast(img, rng.uniform(0.85, 0.95))

    elif style == "faded_scan":
        img = _tint(img, (245, 240, 225), rng.uniform(0.10, 0.25))
        img = _gauss_blur(img, rng.uniform(0.3, 0.9))
        img = _contrast(img, rng.uniform(0.65, 0.85))
        img = _brightness(img, rng.uniform(0.95, 1.05))

    elif style == "blurry_scan":
        img = _gauss_blur(img, rng.uniform(0.8, 1.6))
        img = _contrast(img, rng.uniform(0.85, 1.0))
        if rng.random() < 0.5:
            img = _tint(img, (240, 240, 240), 0.1)

    elif style == "noisy_scan":
        img = _grain(img, rng, sigma=rng.uniform(4.0, 9.0))
        img = _salt_pepper(img, ratio=rng.uniform(0.0008, 0.0025))
        img = _jpeg_artifact(img, quality=rng.randint(35, 55))

    elif style == "dim_lighting":
        img = _brightness(img, rng.uniform(0.65, 0.85))
        img = _contrast(img, rng.uniform(0.80, 0.95))
        if rng.random() < 0.5:
            img = _vignette(img, rng.uniform(0.3, 0.5))

    elif style == "high_contrast":
        img = _contrast(img, rng.uniform(1.35, 1.75))
        img = _brightness(img, rng.uniform(0.95, 1.05))

    elif style == "speckled":
        img = _speckle(img, rng, density=rng.uniform(0.012, 0.025))
        img = _grain(img, rng, sigma=rng.uniform(2.0, 4.0))

    elif style == "sepia":
        img = _color(img, 0.0)  # desaturate first
        img = _tint(img, (240, 215, 170), rng.uniform(0.30, 0.50))

    elif style == "bluish_print":
        img = _color(img, 0.5)
        img = _tint(img, (200, 215, 240), rng.uniform(0.20, 0.40))
        img = _contrast(img, rng.uniform(0.90, 1.05))

    elif style == "dirty_photocopy":
        img = _tint(img, (220, 218, 210), rng.uniform(0.15, 0.30))
        img = _speckle(img, rng, density=rng.uniform(0.010, 0.020))
        img = _salt_pepper(img, ratio=rng.uniform(0.0005, 0.0015))
        img = _streaks(img, rng)
        img = _contrast(img, rng.uniform(1.05, 1.20))

    elif style == "vignette_aged":
        img = _tint(img, (250, 230, 195), rng.uniform(0.20, 0.35))
        img = _vignette(img, rng.uniform(0.35, 0.55))
        img = _grain(img, rng, sigma=rng.uniform(2.0, 4.0))

    elif style == "streaky_photocopy":
        img = _streaks(img, rng)
        img = _tint(img, (225, 225, 225), rng.uniform(0.10, 0.20))
        img = _speckle(img, rng, density=rng.uniform(0.005, 0.012))

    # Universal final pass: a small chance of mild extra blur or grain to
    # produce edge-cases that combine multiple effects subtly.
    if rng.random() < 0.15:
        img = _gauss_blur(img, rng.uniform(0.2, 0.5))
    if rng.random() < 0.10:
        img = _grain(img, rng, sigma=rng.uniform(1.5, 3.0))

    return img, style


# --- Plan synthesis --------------------------------------------------------

def pick_font(rng: random.Random, fonts: list[str], size: int):
    return ImageFont.truetype(rng.choice(fonts), size)


def synthesise_plan(plan_id: int, rng: random.Random, vocab: dict,
                    fonts: list[str]) -> tuple[Image.Image, list[dict], dict]:
    # Canvas
    W = rng.randint(1800, 2400)
    H = rng.randint(1200, 1700)
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Building footprint with margin for callouts
    pad_l = rng.randint(180, 320)
    pad_r = rng.randint(180, 320)
    pad_t = rng.randint(120, 220)
    pad_b = rng.randint(150, 260)
    bx0, by0 = pad_l, pad_t
    bx1, by1 = W - pad_r, H - pad_b

    wall_w = rng.randint(3, 5)
    draw.rectangle((bx0, by0, bx1, by1), outline=(0, 0, 0), width=wall_w)

    # Optional notch/wing on one edge for irregular footprint
    if rng.random() < 0.5:
        side = rng.choice(["top", "right", "bottom", "left"])
        if side == "top":
            nx0 = rng.randint(bx0 + 100, bx1 - 300)
            nx1 = nx0 + rng.randint(150, 280)
            ny0 = by0 - rng.randint(80, 160)
            draw.rectangle((nx0, ny0, nx1, by0), outline=(0, 0, 0), width=wall_w)
        elif side == "bottom":
            nx0 = rng.randint(bx0 + 100, bx1 - 300)
            nx1 = nx0 + rng.randint(150, 280)
            ny1 = by1 + rng.randint(80, 160)
            draw.rectangle((nx0, by1, nx1, ny1), outline=(0, 0, 0), width=wall_w)
        elif side == "right":
            ny0 = rng.randint(by0 + 80, by1 - 200)
            ny1 = ny0 + rng.randint(120, 220)
            nx1 = bx1 + rng.randint(60, 120)
            draw.rectangle((bx1, ny0, nx1, ny1), outline=(0, 0, 0), width=wall_w)
        else:  # left
            ny0 = rng.randint(by0 + 80, by1 - 200)
            ny1 = ny0 + rng.randint(120, 220)
            nx0 = bx0 - rng.randint(60, 120)
            draw.rectangle((nx0, ny0, bx0, ny1), outline=(0, 0, 0), width=wall_w)

    # Partition into rooms. We pick a target total annotation count uniform
    # over [50, 100] (raw prediction before label-fit drops) which produces an
    # actual annotation count of ~40-80 after the fit-to-segment pass discards
    # callouts that won't fit in narrow segments.
    target_total = rng.randint(50, 100)

    def _est_total(rects):
        rooms = len(rects)
        cxs = {r[0] for r in rects if bx0 < r[0] < bx1} | {bx1}
        rys = {r[1] for r in rects if by0 < r[1] < by1} | {by1}
        return rooms + 2 * (len(cxs) + len(rys)) + 3  # +1 title +2 outer totals

    rooms_rects = None
    best, best_diff = None, float("inf")
    for _ in range(12):
        depth = rng.randint(3, 5)
        side = rng.randint(120, 230)
        cand = random_partition((bx0, by0, bx1, by1), depth, side, rng)
        diff = abs(_est_total(cand) - target_total)
        if diff < best_diff:
            best, best_diff = cand, diff
        if diff <= 5:  # within ±5 of target — good enough
            rooms_rects = cand
            break
    if rooms_rects is None:
        rooms_rects = best
    # Draw inner walls
    for r in rooms_rects:
        draw.rectangle(r, outline=(0, 0, 0), width=2)

    annotations: list[dict] = []

    # Place room labels.
    #
    # Sampling strategy (mobile rebuild, supervisor spec):
    #   100% of placements -> vocabulary draw (no random-char filler).
    #   Within vocab: 60% primary (word-dataset.txt) / 40% secondary
    #     (curated GT + canonical floor-plan vocabulary).
    #   Perimeter measurements are placed separately further down and
    #   continue using vocab["measurements"] uniform-random as before.
    primary = vocab.get("rooms_primary") or []
    secondary = vocab.get("rooms_secondary") or []
    PRIMARY_PROB = 0.60 if primary else 0.0
    for rect in rooms_rects:
        x0, y0, x1, y1 = rect
        rw, rh = x1 - x0, y1 - y0
        if rw < 80 or rh < 60:
            continue
        if primary and (rng.random() < PRIMARY_PROB or not secondary):
            text = rng.choice(primary)
        elif secondary:
            text = rng.choice(secondary)
        else:
            text = rng.choice(vocab["rooms"])
        # Decide rotation: taller-than-wide rooms with longish text → rotate.
        rotated = rh > 1.4 * rw and len(text) >= 2 and rng.random() < 0.7
        # Heavily biased toward smaller text (~60 % of rooms) so the OCR model
        # sees lots of half-size glyphs — these are the cases real plans most
        # often produce after photocopying / camera capture.
        if rng.random() < 0.60:
            size = rng.randint(8, 18)   # small variant (60 %)
        else:
            size = rng.randint(20, 38)  # normal (40 %)
        if rotated:
            size = min(size, max(8, int(rw * 0.55)))
        else:
            size = min(size, max(8, int(rh * 0.45)), max(8, int(rw / max(1, len(text)) * 1.4)))
        font = pick_font(rng, fonts, size)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if rotated:
            bbox = draw_text_rotated(img, text, font, cx, cy)
        else:
            measure = draw.textbbox((0, 0), text, font=font)
            tw = measure[2] - measure[0]
            th = measure[3] - measure[1]
            tx = cx - tw / 2
            ty = cy - th / 2
            bbox = draw_text_upright(img, text, font, tx, ty)
        annotations.append({
            "type": "room_name",
            "rotated": rotated,
            "text": text,
            "bbox": [round(v, 2) for v in bbox],
        })

    # Doors at random inner walls
    inner_edges = []
    xs = sorted({r[0] for r in rooms_rects} | {r[2] for r in rooms_rects})
    ys = sorted({r[1] for r in rooms_rects} | {r[3] for r in rooms_rects})
    for x in xs:
        if bx0 < x < bx1:
            inner_edges.append(("v", x))
    for y in ys:
        if by0 < y < by1:
            inner_edges.append(("h", y))
    rng.shuffle(inner_edges)
    n_doors = min(len(inner_edges), rng.randint(3, 8))
    for orient, coord in inner_edges[:n_doors]:
        radius = rng.randint(28, 50)
        if orient == "v":
            y = rng.randint(by0 + 60, by1 - 60)
            angle = rng.choice([0, 180])  # swing into left or right room
            draw_door_arc(draw, (int(coord), y), radius, angle, 90, width=1)
        else:
            x = rng.randint(bx0 + 60, bx1 - 60)
            angle = rng.choice([90, 270])
            draw_door_arc(draw, (x, int(coord)), radius, angle, 90, width=1)

    # Hatch fill in 1-2 rooms (e.g. tatami / tile) — heavy occlusion candidate
    n_hatch = rng.randint(0, 2)
    for _ in range(n_hatch):
        rect = rng.choice(rooms_rects)
        # Inset slightly to keep walls clean
        inset = 8
        rect_in = (rect[0] + inset, rect[1] + inset, rect[2] - inset, rect[3] - inset)
        spacing = rng.randint(14, 28)
        angle = rng.choice([45, -45, 30, -30, 60, -60])
        hatch_fill(draw, rect_in, spacing, angle, width=1, fill=(120, 120, 120))

    # Stairs in one slim room
    slim_rooms = [r for r in rooms_rects if (r[2] - r[0]) > 60 and 80 < (r[3] - r[1]) < 220]
    if slim_rooms and rng.random() < 0.7:
        sr = rng.choice(slim_rooms)
        sx0, sy0, sx1, sy1 = sr
        steps = rng.randint(8, 14)
        step_h = (sy1 - sy0 - 16) / steps
        for i in range(1, steps):
            y = sy0 + 8 + i * step_h
            draw.line([(sx0 + 6, y), (sx1 - 6, y)], fill=(0, 0, 0), width=1)

    # Section markers (A-A', B-B') — long dashed lines crossing the plan with
    # circle markers + letters at each end. These often graze text bboxes.
    n_sections = rng.randint(1, 2)
    for s_idx in range(n_sections):
        letter = chr(ord("A") + s_idx)
        if rng.random() < 0.5:
            # Horizontal section
            y = rng.randint(by0 + 80, by1 - 80)
            draw_dashed(draw, (bx0 - 60, y), (bx1 + 60, y), dash=20, gap=10, width=1)
            for end_x in (bx0 - 60, bx1 + 60):
                draw.ellipse((end_x - 14, y - 14, end_x + 14, y + 14),
                             outline=(0, 0, 0), width=1)
                lf = pick_font(rng, fonts, 18)
                draw.text((end_x - 5, y - 9), letter + ("'" if end_x > bx1 else ""),
                          fill=(0, 0, 0), font=lf)
        else:
            x = rng.randint(bx0 + 80, bx1 - 80)
            draw_dashed(draw, (x, by0 - 60), (x, by1 + 60), dash=20, gap=10, width=1)
            for end_y in (by0 - 60, by1 + 60):
                draw.ellipse((x - 14, end_y - 14, x + 14, end_y + 14),
                             outline=(0, 0, 0), width=1)
                lf = pick_font(rng, fonts, 18)
                draw.text((x - 5, end_y - 9), letter + ("'" if end_y > by1 else ""),
                          fill=(0, 0, 0), font=lf)

    # Perimeter dimension callouts. Use the room-partition column boundaries as
    # span breakpoints; sample mm values from vocabulary.
    def fmt_mm_sample():
        return rng.choice(vocab["measurements"])

    col_xs = sorted({r[0] for r in rooms_rects if bx0 < r[0] < bx1}) + [bx1]
    row_ys = sorted({r[1] for r in rooms_rects if by0 < r[1] < by1}) + [by1]

    # Size pickers for measurement labels — biased toward small text. The
    # ~60/40 split (small/normal) produces a heavier tail at 8-14 px which is
    # the size band most underrepresented in real photocopied/scanned plans.
    def pick_msmt_size():
        if rng.random() < 0.60:
            return rng.randint(8, 14)
        return rng.randint(14, 22)

    def pick_total_size():
        # Outer totals are still nominally larger but allow some smaller too.
        if rng.random() < 0.45:
            return rng.randint(12, 20)
        return rng.randint(18, 28)

    # Buffer between adjacent labels so padded bboxes don't collide. Reserves
    # ~2× max bbox padding (≈8 px at 22 px font) plus a visual gutter.
    GAP_BUFFER = 12

    # ---- Top callouts ----
    prev = bx0
    top_band_y = by0 - max(40, pad_t // 3)
    for cx in col_xs:
        cx = int(cx)
        mid = (prev + cx) / 2
        text = fmt_mm_sample()
        max_w = max(0, (cx - prev) - GAP_BUFFER)
        font, tw, th = fit_text(rng, fonts, text, max_w, pick_msmt_size())
        # Ticks regardless of whether label fits, to preserve dimension scaffolding
        draw.line([(prev, by0 - 14), (prev, by0 - 4)], fill=(0, 0, 0), width=1)
        prev = cx
        if font is None:
            continue
        tx = mid - tw / 2
        ty = top_band_y - th / 2
        bbox = draw_text_upright(img, text, font, tx, ty)
        annotations.append({"type": "measurement", "axis": "horizontal", "rotated": False,
                            "text": text, "bbox": [round(v, 2) for v in bbox]})
    draw.line([(bx1, by0 - 14), (bx1, by0 - 4)], fill=(0, 0, 0), width=1)
    # Top outer total — spans the entire building width, no neighbour to collide with
    total_text = fmt_mm_sample()
    font, tw, th = fit_text(rng, fonts, total_text,
                             max(40, (bx1 - bx0) - 20), pick_total_size())
    if font is not None:
        tx = (bx0 + bx1) / 2 - tw / 2
        ty = max(8, top_band_y - th - 28)
        bbox = draw_text_upright(img, total_text, font, tx, ty)
        annotations.append({"type": "measurement", "axis": "horizontal", "rotated": False,
                            "text": total_text, "bbox": [round(v, 2) for v in bbox]})

    # ---- Bottom callouts ----
    prev = bx0
    bot_band_y = by1 + max(40, pad_b // 3)
    for cx in col_xs:
        cx = int(cx)
        mid = (prev + cx) / 2
        text = fmt_mm_sample()
        max_w = max(0, (cx - prev) - GAP_BUFFER)
        font, tw, th = fit_text(rng, fonts, text, max_w, pick_msmt_size())
        draw.line([(prev, by1 + 4), (prev, by1 + 14)], fill=(0, 0, 0), width=1)
        prev = cx
        if font is None:
            continue
        tx = mid - tw / 2
        ty = bot_band_y - th / 2
        bbox = draw_text_upright(img, text, font, tx, ty)
        annotations.append({"type": "measurement", "axis": "horizontal", "rotated": False,
                            "text": text, "bbox": [round(v, 2) for v in bbox]})
    draw.line([(bx1, by1 + 4), (bx1, by1 + 14)], fill=(0, 0, 0), width=1)

    # ---- Left callouts (rotated) — fit into segment HEIGHT ----
    prev = by0
    left_band_x = bx0 - max(50, pad_l // 3)
    for cy in row_ys:
        cy = int(cy)
        mid = (prev + cy) / 2
        text = fmt_mm_sample()
        max_h = max(0, (cy - prev) - GAP_BUFFER)
        # For rotated text the constraint is the SEGMENT HEIGHT; rendered text
        # width becomes the bbox height after rotation. fit_text measures the
        # un-rotated text width so we just pass the segment-height limit there.
        font, _, _ = fit_text(rng, fonts, text, max_h, pick_msmt_size())
        draw.line([(bx0 - 14, prev), (bx0 - 4, prev)], fill=(0, 0, 0), width=1)
        prev = cy
        if font is None:
            continue
        bbox = draw_text_rotated(img, text, font, left_band_x, mid)
        annotations.append({"type": "measurement", "axis": "vertical", "rotated": True,
                            "text": text, "bbox": [round(v, 2) for v in bbox]})
    draw.line([(bx0 - 14, by1), (bx0 - 4, by1)], fill=(0, 0, 0), width=1)
    # Left outer total
    total_text = fmt_mm_sample()
    font, _, _ = fit_text(rng, fonts, total_text,
                           max(40, (by1 - by0) - 20), pick_total_size())
    if font is not None:
        bbox = draw_text_rotated(img, total_text, font,
                                  max(20, left_band_x - 60), (by0 + by1) / 2)
        annotations.append({"type": "measurement", "axis": "vertical", "rotated": True,
                            "text": total_text, "bbox": [round(v, 2) for v in bbox]})

    # ---- Right callouts (rotated) ----
    prev = by0
    right_band_x = bx1 + max(50, pad_r // 3)
    for cy in row_ys:
        cy = int(cy)
        mid = (prev + cy) / 2
        text = fmt_mm_sample()
        max_h = max(0, (cy - prev) - GAP_BUFFER)
        font, _, _ = fit_text(rng, fonts, text, max_h, pick_msmt_size())
        draw.line([(bx1 + 4, prev), (bx1 + 14, prev)], fill=(0, 0, 0), width=1)
        prev = cy
        if font is None:
            continue
        bbox = draw_text_rotated(img, text, font, right_band_x, mid)
        annotations.append({"type": "measurement", "axis": "vertical", "rotated": True,
                            "text": text, "bbox": [round(v, 2) for v in bbox]})
    draw.line([(bx1 + 4, by1), (bx1 + 14, by1)], fill=(0, 0, 0), width=1)

    # Plan title
    title_text = rng.choice(["1階平面図 1/100", "2階平面図 1/100",
                              "1階平面図 1/70", "S=1:100", "平面図",
                              "1F PLAN", "FLOOR PLAN"])
    size = pick_total_size()
    font = pick_font(rng, fonts, size)
    tx = bx1 - 200
    ty = H - max(28, pad_b // 4)
    bbox = draw_text_upright(img, title_text, font, tx, ty)
    annotations.append({"type": "room_name", "rotated": False,
                        "text": title_text, "bbox": [round(v, 2) for v in bbox]})

    # ---- Disorientation pass: noise lines that brush through some labels ----
    # Pick a fraction of annotations and draw a 1-2px line that intersects the
    # bbox by a small amount. Skip if the line would obliterate the text.
    crossing_targets = rng.sample(
        annotations, k=max(1, int(len(annotations) * rng.uniform(0.18, 0.30)))
    )
    for a in crossing_targets:
        x0, y0, x1, y1 = a["bbox"]
        bw = x1 - x0; bh = y1 - y0
        # Choose horizontal or vertical brush
        if rng.random() < 0.5:
            # horizontal grazing line
            if a.get("rotated"):
                gy = rng.choice([y0 + bh * 0.05, y1 - bh * 0.05])
            else:
                gy = rng.choice([y0 + bh * 0.1, y1 - bh * 0.1])
            x_left = x0 - rng.randint(40, 200)
            x_right = x1 + rng.randint(40, 200)
            draw.line([(x_left, gy), (x_right, gy)],
                      fill=(0, 0, 0), width=rng.choice([1, 1, 2]))
        else:
            if a.get("rotated"):
                gx = rng.choice([x0 + bw * 0.1, x1 - bw * 0.1])
            else:
                gx = rng.choice([x0 + bw * 0.05, x1 - bw * 0.05])
            y_top = y0 - rng.randint(40, 200)
            y_bot = y1 + rng.randint(40, 200)
            draw.line([(gx, y_top), (gx, y_bot)],
                      fill=(0, 0, 0), width=rng.choice([1, 1, 2]))

    # Random scattered noise lines (not specifically targeted at text)
    for _ in range(rng.randint(15, 40)):
        x0 = rng.randint(0, W); y0 = rng.randint(0, H)
        length = rng.randint(40, 200)
        ang = rng.uniform(0, 2 * math.pi)
        x1 = x0 + length * math.cos(ang)
        y1 = y0 + length * math.sin(ang)
        if rng.random() < 0.5:
            draw_dashed(draw, (x0, y0), (x1, y1), dash=rng.randint(6, 14),
                        gap=rng.randint(4, 10), width=1)
        else:
            draw.line([(x0, y0), (x1, y1)],
                      fill=rng.choice([(0, 0, 0), (110, 110, 110)]),
                      width=rng.choice([1, 1, 2]))

    record = {
        "project": f"synth_{plan_id:04d}",
        "floor_no": 1,
        "image_file": f"images/synth_{plan_id:04d}.jpg",
        "image_size": {"width": W, "height": H},
        "actual_size_mm": {"width": (bx1 - bx0) * 10, "height": (by1 - by0) * 10},
        "padding_mm": {"left": pad_l * 10, "top": pad_t * 10,
                       "right": pad_r * 10, "bottom": pad_b * 10},
        "grid_lines": {"horizontal_values_mm": [], "vertical_values_mm": []},
        "annotations": annotations,
        "synthetic": True,
    }
    return img, annotations, record


# --- CLI ------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--count", type=int, default=1,
                    help="number of synthetic plans to generate")
    ap.add_argument("--curated",
                    default=str(DEFAULT_CURATED),
                    help="directory of curated JSONs to draw vocabulary from")
    ap.add_argument("--out", default=str(DEFAULT_OUT),
                    help="output directory")
    ap.add_argument("--seed", type=int, default=None,
                    help="seed for reproducibility (default: time-based)")
    ap.add_argument("--start-id", type=int, default=0,
                    help="starting plan id (so reruns can extend a set)")
    args = ap.parse_args()

    curated = Path(args.curated)
    out = Path(args.out)
    images_dir = out / "images"
    json_dir = out / "json"
    images_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    vocab = load_vocab(curated)
    fonts = available_fonts()
    print(
        f"vocabulary: {vocab.get('primary_count', 0)} primary (word-dataset.txt) + "
        f"{vocab.get('secondary_count', 0)} secondary "
        f"(curated GT + canonical floor_plan_vocabulary), "
        f"{len(vocab['measurements'])} measurements"
    )
    print(
        f"sampling:   100% vocab (no filler) -> 60% primary / 40% secondary"
    )
    print(f"fonts:      {len(fonts)} ({', '.join(Path(f).name for f in fonts)})")

    rng = random.Random(args.seed)
    for i in range(args.count):
        plan_id = args.start_id + i
        # Use a fresh seed per plan derived from the master rng so each plan
        # is reproducible from the master seed but they're independent.
        local_rng = random.Random(rng.randint(0, 2**32 - 1))
        img, _, record = synthesise_plan(plan_id, local_rng, vocab, fonts)
        # Apply post-render distortions (paper tints, blur, speckle, etc.) so
        # the rec model trains on a wide range of document conditions.
        img, style = apply_distortions(img, local_rng)
        record["distortion"] = style
        img.save(images_dir / f"synth_{plan_id:04d}.jpg", quality=88)
        (json_dir / f"synth_{plan_id:04d}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"  synth_{plan_id:04d}: "
              f"[{style:>20s}] "
              f"{record['image_size']['width']}x{record['image_size']['height']} "
              f"{len(record['annotations'])} labels")

    print(f"\nDone. Wrote {args.count} plan(s) to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
