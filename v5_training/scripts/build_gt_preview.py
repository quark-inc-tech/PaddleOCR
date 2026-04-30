#!/usr/bin/env python3
"""Build a ground-truth preview for every .asm under training_data/.

For each .asm (a zip of UTF-8-with-BOM JSON entries):
  - Reads the embedded floor-plan JPEGs out of `AssessMeister.Common,ASM.Diagram.json`
    (`Items[].Image`, base64 JPEG). These are the canonical OCR-target images —
    room names and dimension callouts are already rendered in.
  - Pulls room records from `ASM.House.json` (`Floor.Items[].Room.Items[]`); each
    room's bbox/centroid is computed from its `InnerWall.Items` point pairs (mm,
    building-origin basis). Room name → label annotation per room instance.
  - Approximates bounding boxes for grid dimension labels from `GridLines`
    (projected into the padding strips around the building footprint).

Output layout:
    <out>/images/<project>_floor_<n>.jpg            JPEG per floor (extracted as-is)
    <out>/json/<project>_floor_<n>.json             auto-generated assumed bboxes
    <out>/json_curated/<project>_floor_<n>.json     manual edits (server writes here)
    <out>/index.html                                dark-theme curator UI

Pass `--serve` to start a localhost-only HTTP server hosting the curator. The
curator UI lets you drag/resize/add/delete bboxes and edit labels; clicking
Save POSTs the record to the server, which persists it under `json_curated/`.

Re-runnable: each invocation wipes `images/`, `json/`, and `index.html` and
rebuilds from scratch. `json_curated/` is NEVER touched, so manual edits
survive across rebuilds.
"""
from __future__ import annotations

import argparse
import base64
import http.server
import json
import shutil
import socketserver
import sys
import urllib.parse
import zipfile
from pathlib import Path

# Force UTF-8 stdout so Japanese filenames and room names print on Windows cp1252 consoles.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
DEFAULT_TRAINING_DATA = ROOT / "training_data"
DEFAULT_OUTPUT = ROOT / "output" / "gt-asm-preview"

DIAGRAM_ENTRY = "AssessMeister.Common,ASM.Diagram.json"
HOUSE_ENTRY = "AssessMeister.Common,ASM.House.json"


def _read_json(zf: zipfile.ZipFile, name: str) -> dict:
    try:
        raw = zf.read(name)
    except KeyError:
        return {}
    return json.loads(raw.decode("utf-8-sig"))


def parse_asm(asm_path: Path) -> tuple[dict, dict]:
    with zipfile.ZipFile(asm_path) as zf:
        diagram = _read_json(zf, DIAGRAM_ENTRY) or {"Items": []}
        house = _read_json(zf, HOUSE_ENTRY)
    return diagram, house


def _collect_points(obj, out: list[tuple[float, float]]) -> None:
    """Walk a sub-tree and collect every {_x, _y} point pair."""
    if isinstance(obj, dict):
        if (
            len(obj) == 2
            and "_x" in obj
            and "_y" in obj
            and isinstance(obj["_x"], (int, float))
            and isinstance(obj["_y"], (int, float))
        ):
            out.append((obj["_x"], obj["_y"]))
            return
        for v in obj.values():
            _collect_points(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _collect_points(v, out)


def index_floor_rooms(house: dict) -> dict:
    """Map FloorNo -> list of {name, bbox_mm, centroid_mm} from House.Floor.Items."""
    out: dict[int, list[dict]] = {}
    for fl in (house.get("Floor") or {}).get("Items") or []:
        floor_no = fl.get("FloorNo")
        rooms_out: list[dict] = []
        for room in (fl.get("Room") or {}).get("Items") or []:
            name = room.get("Name") or ""
            if not name:
                continue
            pts: list[tuple[float, float]] = []
            _collect_points(room.get("InnerWall"), pts)
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            bbox = (min(xs), min(ys), max(xs), max(ys))
            rooms_out.append(
                {
                    "id": room.get("Id"),
                    "name": name,
                    "bbox_mm": bbox,
                    "centroid_mm": (
                        (bbox[0] + bbox[2]) / 2,
                        (bbox[1] + bbox[3]) / 2,
                    ),
                }
            )
        if floor_no is not None:
            out[floor_no] = rooms_out
    return out


def cumulative(values: list[int]) -> list[int]:
    out = [0]
    for v in values:
        out.append(out[-1] + v)
    return out


def fmt_mm(value: int) -> str:
    return f"{value:,}"


def grid_label_annotations(
    item: dict, total_w_mm: float, total_h_mm: float, img_w: int, img_h: int
) -> list[dict]:
    """Place a label per GridLines span, centred in the corresponding padding strip.

    The .asm doesn't carry explicit pixel positions for the dimension callouts, so
    these bboxes are heuristic — they approximate where the renderer prints each
    span value. They're a starting point for visual sanity-checking, not exact OCR
    ground truth.
    """
    pad = item["ActualPadding"]
    grid = item.get("GridLines") or {}
    h_vals = grid.get("HorizontalValues") or []
    v_vals = grid.get("VerticalValues") or []
    if total_w_mm <= 0 or total_h_mm <= 0:
        return []
    sx = img_w / total_w_mm
    sy = img_h / total_h_mm
    out: list[dict] = []

    cum = cumulative(h_vals)
    band_y_mm = pad["Top"] * 0.5
    band_h_mm = max(min(pad["Top"] * 0.6, 220), 120)
    for i, span in enumerate(h_vals):
        if span <= 0:
            continue
        cx_mm = (cum[i] + cum[i + 1]) / 2
        box_w_mm = max(min(span * 0.7, 800), 200)
        out.append(
            {
                "type": "measurement",
                "axis": "horizontal",
                "rotated": False,
                "text": fmt_mm(span),
                "raw_value_mm": span,
                "bbox": [
                    round((cx_mm - box_w_mm / 2) * sx, 2),
                    round((band_y_mm - band_h_mm / 2) * sy, 2),
                    round((cx_mm + box_w_mm / 2) * sx, 2),
                    round((band_y_mm + band_h_mm / 2) * sy, 2),
                ],
            }
        )

    cum = cumulative(v_vals)
    band_x_mm = pad["Left"] * 0.5
    band_w_mm = max(min(pad["Left"] * 0.6, 500), 200)
    for i, span in enumerate(v_vals):
        if span <= 0:
            continue
        cy_mm = (cum[i] + cum[i + 1]) / 2
        box_h_mm = max(min(span * 0.7, 800), 200)
        out.append(
            {
                "type": "measurement",
                "axis": "vertical",
                "rotated": True,
                "text": fmt_mm(span),
                "raw_value_mm": span,
                "bbox": [
                    round((band_x_mm - band_w_mm / 2) * sx, 2),
                    round((cy_mm - box_h_mm / 2) * sy, 2),
                    round((band_x_mm + band_w_mm / 2) * sx, 2),
                    round((cy_mm + box_h_mm / 2) * sy, 2),
                ],
            }
        )
    return out


def room_name_annotations(
    rooms: list[dict],
    item: dict,
    total_w_mm: float,
    total_h_mm: float,
    img_w: int,
    img_h: int,
) -> list[dict]:
    """Project room centroids (from House.json InnerWall points) into image pixels.

    Each room contributes one annotation placed at the centroid of its inner-wall
    polygon. The bbox is a heuristic text box sized by character count — the .asm
    doesn't store the rendered text extent, so the inner-wall polygon bbox is
    used as an upper bound and the text box is clamped to fit inside it.
    """
    if not rooms:
        return []
    pad = item["ActualPadding"]
    sx = img_w / total_w_mm
    sy = img_h / total_h_mm
    out: list[dict] = []
    for r in rooms:
        text = r["name"]
        cx_mm, cy_mm = r["centroid_mm"]
        # Shift building-origin coords into image-origin coords (with padding).
        cx_px = (cx_mm + pad["Left"]) * sx
        cy_px = (cy_mm + pad["Top"]) * sy
        # Polygon bbox in pixels — used to clamp the text box.
        bx0_px = (r["bbox_mm"][0] + pad["Left"]) * sx
        by0_px = (r["bbox_mm"][1] + pad["Top"]) * sy
        bx1_px = (r["bbox_mm"][2] + pad["Left"]) * sx
        by1_px = (r["bbox_mm"][3] + pad["Top"]) * sy
        room_w = max(1.0, bx1_px - bx0_px)
        room_h = max(1.0, by1_px - by0_px)
        # Heuristic: ~22 px per CJK char wide, 28 px tall, never larger than the room.
        text_w = min(max(40.0, len(text) * 22.0), room_w * 0.9)
        text_h = min(28.0, room_h * 0.6)
        out.append(
            {
                "type": "room_name",
                "rotated": False,
                "text": text,
                "room_id": r.get("id"),
                "point": [round(cx_px, 2), round(cy_px, 2)],
                "bbox": [
                    round(cx_px - text_w / 2, 2),
                    round(cy_px - text_h / 2, 2),
                    round(cx_px + text_w / 2, 2),
                    round(cy_px + text_h / 2, 2),
                ],
                "room_polygon_bbox_px": [
                    round(bx0_px, 2),
                    round(by0_px, 2),
                    round(bx1_px, 2),
                    round(by1_px, 2),
                ],
            }
        )
    return out


def process_floor(
    project: str,
    item: dict,
    rooms_for_floor: list[dict],
    images_dir: Path,
    json_dir: Path,
) -> dict | None:
    if not item.get("Image"):
        return None
    floor_no = item.get("FloorNo", item.get("Id", "x"))
    img_size = item.get("ImageSize") or {}
    img_w = img_size.get("_width")
    img_h = img_size.get("_height")
    if not img_w or not img_h:
        print(f"  floor {floor_no}: ImageSize missing, skipped")
        return None
    actual = item["ActualSize"]
    pad = item["ActualPadding"]
    total_w_mm = actual["_width"] + pad["Left"] + pad["Right"]
    total_h_mm = actual["_height"] + pad["Top"] + pad["Bottom"]

    img_bytes = base64.b64decode(item["Image"])
    base_name = f"{project}_floor_{floor_no}"
    img_file = f"{base_name}.jpg"
    (images_dir / img_file).write_bytes(img_bytes)

    annotations: list[dict] = []
    annotations += grid_label_annotations(item, total_w_mm, total_h_mm, img_w, img_h)
    annotations += room_name_annotations(
        rooms_for_floor, item, total_w_mm, total_h_mm, img_w, img_h
    )

    record = {
        "project": project,
        "floor_no": floor_no,
        "image_file": f"images/{img_file}",
        "image_size": {"width": img_w, "height": img_h},
        "actual_size_mm": {"width": actual["_width"], "height": actual["_height"]},
        "padding_mm": {
            "left": pad["Left"],
            "top": pad["Top"],
            "right": pad["Right"],
            "bottom": pad["Bottom"],
        },
        "grid_lines": {
            "horizontal_values_mm": (item.get("GridLines") or {}).get(
                "HorizontalValues", []
            ),
            "vertical_values_mm": (item.get("GridLines") or {}).get(
                "VerticalValues", []
            ),
        },
        "annotations": annotations,
    }
    (json_dir / f"{base_name}.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return record


HTML_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>v5 training — ASM bbox curator</title>
<style>
  :root {
    --bg: #0f1115;
    --panel: #1a1d24;
    --panel-2: #232730;
    --panel-3: #15171c;
    --border: #000;
    --fg: #e6e6e6;
    --fg-dim: #9aa0a6;
    --accent: #6ee7b7;
    --warn: #ff5577;
    --modified: #ffce4a;
    --bbox-grid: #ffce4a;
    --bbox-room: #6ee7b7;
    --bbox-selected: #ffffff;
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--fg);
         font: 14px/1.5 system-ui, -apple-system, "Segoe UI", "Hiragino Sans",
                       "Yu Gothic UI", "Meiryo", sans-serif; }
  header.app-header { position: sticky; top: 0; z-index: 100;
           background: var(--panel); border-bottom: 1px solid var(--border);
           padding: 12px 24px; display: flex; gap: 24px; align-items: center;
           flex-wrap: wrap; }
  header.app-header h1 { margin: 0; font-size: 16px; font-weight: 600; }
  .controls { display: flex; gap: 16px; }
  .controls label { display: flex; align-items: center; gap: 6px;
                    cursor: pointer; user-select: none; }
  .summary { color: var(--fg-dim); margin-left: auto; font-size: 13px; }
  .global-status { font-size: 12px; padding: 4px 10px; border-radius: 4px; font-weight: 600; }
  .global-status.online { background: #0c2a1c; color: var(--accent); }
  .global-status.offline { background: #3a1a1f; color: var(--warn); }
  main { padding: 24px; display: flex; flex-direction: column; gap: 28px; }
  .card { background: var(--panel); border-radius: 8px; overflow: hidden;
          border: 1px solid var(--border); }
  .card-header { display: flex; align-items: center; gap: 12px;
                 padding: 10px 16px; background: var(--panel-2);
                 border-bottom: 1px solid var(--border); flex-wrap: wrap; }
  .card-title { font-size: 14px; font-weight: 600; }
  .card-meta { color: var(--fg-dim); font-size: 12px; }
  .card-status { font-size: 12px; padding: 3px 10px; border-radius: 12px;
                 font-weight: 600; }
  .card-status.curated  { background: #0c2a1c; color: var(--accent); }
  .card-status.missing  { background: #3a1a1f; color: var(--warn); }
  .card-status.modified { background: #3a2f0f; color: var(--modified); }
  .card-status.saving   { background: #233; color: var(--fg-dim); }
  .card-actions { margin-left: auto; display: flex; gap: 8px; }
  .btn { background: var(--panel-2); color: var(--fg); border: 1px solid #444;
         padding: 6px 14px; border-radius: 4px; font: inherit; cursor: pointer; }
  .btn:hover:not(:disabled) { background: #2a2f3a; }
  .btn.primary { background: var(--accent); color: #001a10; border-color: var(--accent); }
  .btn.primary:hover:not(:disabled) { filter: brightness(1.1); }
  .btn.toggle-active { background: var(--accent); color: #001a10;
                       border-color: var(--accent); }
  .btn.danger { color: var(--warn); border-color: var(--warn); }
  .btn.danger:hover { background: #3a1a1f; }
  .btn:disabled { opacity: 0.4; cursor: not-allowed; }
  .stage { position: relative; width: 100%; background: #000;
           user-select: none; }
  .stage img { display: block; width: 100%; height: auto;
               -webkit-user-drag: none; }
  .stage.add-mode { cursor: crosshair; }
  .stage.add-mode img { cursor: crosshair; }
  .overlay { position: absolute; inset: 0; pointer-events: none; }
  .overlay.toggle-off { display: none; }
  .bbox { position: absolute; border: 1.5px solid var(--bbox-grid);
          pointer-events: auto; cursor: grab; }
  .bbox.room { border-color: var(--bbox-room); }
  .bbox.selected { border-color: var(--bbox-selected); border-width: 2px; z-index: 5; }
  .bbox.dragging { cursor: grabbing; }
  .bbox .handle { position: absolute; width: 10px; height: 10px;
                  background: var(--bbox-selected); border: 1px solid #000;
                  display: none; box-sizing: border-box; }
  .bbox.selected .handle { display: block; }
  .bbox .handle.nw { left: -5px; top: -5px; cursor: nwse-resize; }
  .bbox .handle.ne { right: -5px; top: -5px; cursor: nesw-resize; }
  .bbox .handle.sw { left: -5px; bottom: -5px; cursor: nesw-resize; }
  .bbox .handle.se { right: -5px; bottom: -5px; cursor: nwse-resize; }
  .bbox .handle.n  { left: 50%; top: -5px; transform: translateX(-50%); cursor: ns-resize; }
  .bbox .handle.s  { left: 50%; bottom: -5px; transform: translateX(-50%); cursor: ns-resize; }
  .bbox .handle.w  { left: -5px; top: 50%; transform: translateY(-50%); cursor: ew-resize; }
  .bbox .handle.e  { right: -5px; top: 50%; transform: translateY(-50%); cursor: ew-resize; }
  .ann-text { position: absolute; color: #fff; font: 600 11px/1 monospace;
              white-space: nowrap; pointer-events: none;
              text-shadow: 0 0 2px #000, 0 0 2px #000, 0 0 2px #000;
              transform: translate(0, -100%); padding-bottom: 1px; }
  .ann-text.room { color: var(--bbox-room); }
  /* rotated = text glyphs in the source image are rotated 90° CCW (read by
     tilting head right). The overlay label rotates -90° around its top-left
     so it sits just above the bbox top-left, reading bottom-to-top. */
  .ann-text.rotated { transform: rotate(-90deg); transform-origin: 0 0; }
  .bbox.rotated::before { content: "↺"; position: absolute; top: -2px; left: 2px;
                          color: var(--bbox-selected); font: 10px/1 monospace;
                          text-shadow: 0 0 2px #000, 0 0 2px #000;
                          pointer-events: none; }
  /* Editor bar floats over the stage as a popup anchored just below the selected
     bbox (or above, when the bbox sits in the bottom of the image). */
  .editor-bar { position: absolute; z-index: 50;
                padding: 8px 12px; display: flex; gap: 10px; align-items: center;
                background: var(--panel-3); border: 1px solid var(--accent);
                border-radius: 6px; box-shadow: 0 8px 24px rgba(0,0,0,0.6);
                width: max-content; max-width: 92%; flex-wrap: wrap; }
  .editor-bar.hidden { display: none; }
  .editor-bar label { color: var(--fg-dim); font-size: 12px; }
  .editor-bar input[type=text] { background: var(--panel-2); border: 1px solid #444;
                                  color: var(--fg); padding: 5px 10px; border-radius: 4px;
                                  font: inherit; min-width: 240px; }
  .editor-bar select { background: var(--panel-2); border: 1px solid #444;
                       color: var(--fg); padding: 5px 8px; border-radius: 4px;
                       font: inherit; }
  .bbox-info { color: var(--fg-dim); font-size: 11px; font-family: monospace;
               margin-left: auto; }
  .empty { color: var(--fg-dim); padding: 60px; text-align: center; }
  .help { color: var(--fg-dim); font-size: 12px; }
</style>
</head>
<body>
<header class="app-header">
  <h1>ASM bbox curator</h1>
  <div class="controls">
    <label><input type="checkbox" id="toggle-bbox" checked> bounding boxes</label>
    <label><input type="checkbox" id="toggle-text" checked> annotation text</label>
  </div>
  <span class="help">click to select · drag to move · handles to resize · Del to remove · Esc to deselect</span>
  <div class="summary" id="summary"></div>
  <div id="server-status" class="global-status offline">offline</div>
</header>
<main id="grid"></main>
<script>
const EMBEDDED_RECORDS = __MANIFEST_JSON__;

const state = {
  records: [],
  online: false,
  selected: null,
  modified: new Set(),
  toggleBbox: true,
  toggleText: true,
};

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c =>
    ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
}
function pct(value, total) {
  return total ? (100 * value / total).toFixed(4) + "%" : "0%";
}
function imgScale(imgEl) {
  return {
    sx: imgEl.naturalWidth  / Math.max(1, imgEl.clientWidth),
    sy: imgEl.naturalHeight / Math.max(1, imgEl.clientHeight),
  };
}

async function loadManifest() {
  try {
    const r = await fetch('/api/manifest', { cache: 'no-store' });
    if (r.ok) {
      state.online = true;
      return (await r.json()).records;
    }
  } catch (e) {}
  state.online = false;
  return EMBEDDED_RECORDS.records.map(rec => ({
    ...rec, curated: false, curated_error: null,
  }));
}

async function saveRecord(rec) {
  const base = rec.image_file.split('/').pop().replace(/\.jpg$/, '');
  const url = '/api/save/' + encodeURIComponent(base + '.json');
  const body = {
    project: rec.project,
    floor_no: rec.floor_no,
    image_file: rec.image_file,
    image_size: rec.image_size,
    actual_size_mm: rec.actual_size_mm,
    padding_mm: rec.padding_mm,
    grid_lines: rec.grid_lines,
    annotations: rec.annotations,
  };
  const r = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error('HTTP ' + r.status);
  return r.json();
}

function statusHtml(rec, recordIdx) {
  if (state.modified.has(recordIdx))
    return '<span class="card-status modified">● unsaved changes</span>';
  if (rec.curated_error)
    return '<span class="card-status missing">⚠ load error: ' + escapeHtml(rec.curated_error) + '</span>';
  if (rec.curated)
    return '<span class="card-status curated">✓ curated</span>';
  return '<span class="card-status missing">⚠ no curated file (showing assumed bboxes)</span>';
}

function renderBbox(rec, ann, idx, recordIdx) {
  const w = rec.image_size.width, h = rec.image_size.height;
  const isSel = state.selected
    && state.selected.recordIdx === recordIdx
    && state.selected.annIdx === idx;
  const cls = ['bbox'];
  if (ann.type === 'room_name') cls.push('room');
  if (ann.rotated) cls.push('rotated');
  if (isSel) cls.push('selected');
  return `<div class="${cls.join(' ')}" data-idx="${idx}"
    style="left:${pct(ann.bbox[0], w)};top:${pct(ann.bbox[1], h)};
    width:${pct(ann.bbox[2]-ann.bbox[0], w)};height:${pct(ann.bbox[3]-ann.bbox[1], h)}">
    <div class="handle nw"></div><div class="handle n"></div><div class="handle ne"></div>
    <div class="handle w"></div><div class="handle e"></div>
    <div class="handle sw"></div><div class="handle s"></div><div class="handle se"></div>
  </div>`;
}

function renderText(rec, ann, idx) {
  const w = rec.image_size.width, h = rec.image_size.height;
  const cls = ['ann-text'];
  if (ann.type === 'room_name') cls.push('room');
  if (ann.rotated) cls.push('rotated');
  return `<div class="${cls.join(' ')}" data-idx="${idx}"
    style="left:${pct(ann.bbox[0], w)};top:${pct(ann.bbox[1], h)}">${escapeHtml(ann.text)}</div>`;
}

function renderEditorBar(rec, recordIdx) {
  const sel = state.selected;
  if (!sel || sel.recordIdx !== recordIdx) {
    return '<div class="editor-bar hidden"></div>';
  }
  const ann = rec.annotations[sel.annIdx];
  if (!ann) return '<div class="editor-bar hidden"></div>';
  return `<div class="editor-bar">
    <label>text:</label>
    <input type="text" class="text-input" value="${escapeHtml(ann.text)}">
    <label>type:</label>
    <select class="type-select">
      <option value="room_name" ${ann.type === 'room_name' ? 'selected' : ''}>room_name</option>
      <option value="measurement" ${ann.type !== 'room_name' ? 'selected' : ''}>measurement</option>
    </select>
    <label><input type="checkbox" class="rotated-input" ${ann.rotated ? 'checked' : ''}> rotated 90° CCW</label>
    <button class="btn danger delete-btn">Delete</button>
    <span class="bbox-info">bbox: [${ann.bbox.map(v => Math.round(v)).join(', ')}]</span>
  </div>`;
}

function renderCard(rec, recordIdx) {
  const ann = rec.annotations || [];
  const bboxHtml = ann.map((a, i) => renderBbox(rec, a, i, recordIdx)).join('');
  const textHtml = ann.map((a, i) => renderText(rec, a, i)).join('');
  return `<section class="card" data-idx="${recordIdx}">
    <div class="card-header">
      <span class="card-title">${escapeHtml(rec.project)} &mdash; floor ${escapeHtml(String(rec.floor_no))}</span>
      <span class="card-meta">${rec.image_size.width}×${rec.image_size.height}px · ${ann.length} labels</span>
      ${statusHtml(rec, recordIdx)}
      <div class="card-actions">
        <button class="btn add-btn">+ Add bbox</button>
        <button class="btn primary save-btn" ${state.online ? '' : 'disabled'}>💾 Save</button>
      </div>
    </div>
    <div class="stage">
      <img src="${escapeHtml(rec.image_file)}" alt="">
      <div class="overlay bboxes ${state.toggleBbox ? '' : 'toggle-off'}">${bboxHtml}</div>
      <div class="overlay texts ${state.toggleText ? '' : 'toggle-off'}">${textHtml}</div>
      ${renderEditorBar(rec, recordIdx)}
    </div>
  </section>`;
}

function positionEditorBar() {
  if (!state.selected) return;
  const card = document.querySelector(`.card[data-idx="${state.selected.recordIdx}"]`);
  if (!card) return;
  const stage = card.querySelector('.stage');
  const bboxEl = card.querySelector(`.bbox[data-idx="${state.selected.annIdx}"]`);
  const popup = card.querySelector('.editor-bar');
  if (!stage || !bboxEl || !popup) return;
  // Compute bbox position relative to the stage (works regardless of CSS scaling).
  const sRect = stage.getBoundingClientRect();
  const bRect = bboxEl.getBoundingClientRect();
  const bLeft = bRect.left - sRect.left;
  const bTop = bRect.top - sRect.top;
  const bBottom = bTop + bRect.height;
  const popW = popup.offsetWidth;
  const popH = popup.offsetHeight;
  const margin = 6;
  // Default: place popup just below the bbox, aligned with its left edge.
  let left = bLeft;
  let top = bBottom + margin;
  // Flip above if no room below within the stage.
  if (top + popH > sRect.height - margin) {
    top = bTop - popH - margin;
  }
  // Clamp horizontally so the popup never escapes the stage.
  if (left + popW > sRect.width - margin) left = sRect.width - popW - margin;
  if (left < margin) left = margin;
  if (top < margin) top = margin;
  popup.style.left = left + 'px';
  popup.style.top  = top  + 'px';
}

function rerender() {
  document.getElementById('grid').innerHTML =
    state.records.map((r, i) => renderCard(r, i)).join('');
  document.getElementById('summary').textContent =
    `${state.records.length} floors · ${new Set(state.records.map(r => r.project)).size} projects`;
  const ss = document.getElementById('server-status');
  ss.className = 'global-status ' + (state.online ? 'online' : 'offline');
  ss.textContent = state.online ? '● server connected' : '● server offline';
  attachEvents();
  // Position the floating editor popup before focusing, so it lays out correctly.
  positionEditorBar();
  // Auto-focus the text input if a selection is active. Use preventScroll so
  // re-renders after a drag/resize don't jolt the viewport to the editor bar.
  if (state.selected) {
    const card = document.querySelector(`.card[data-idx="${state.selected.recordIdx}"]`);
    const inp = card && card.querySelector('.text-input');
    if (inp) {
      inp.focus({ preventScroll: true });
      inp.select();
    }
  }
}

let drag = null;

function startDrag(recordIdx, annIdx, mode, ev, bboxEl) {
  const card = bboxEl.closest('.card');
  const imgEl = card.querySelector('.stage img');
  const textEl = card.querySelector(`.ann-text[data-idx="${annIdx}"]`);
  const popupEl = card.querySelector('.editor-bar');
  const ann = state.records[recordIdx].annotations[annIdx];
  drag = {
    recordIdx, annIdx, mode,
    startX: ev.clientX, startY: ev.clientY,
    startBbox: ann.bbox.slice(),
    imgEl, bboxEl, textEl,
    moved: false,
  };
  bboxEl.classList.add('dragging');
  // Hide the popup while dragging — re-shown by rerender on mouseup.
  if (popupEl) popupEl.style.visibility = 'hidden';
  ev.preventDefault();
  ev.stopPropagation();
}

function onMouseMove(e) {
  if (!drag) return;
  const { sx, sy } = imgScale(drag.imgEl);
  const dx = (e.clientX - drag.startX) * sx;
  const dy = (e.clientY - drag.startY) * sy;
  if (Math.abs(dx) > 1 || Math.abs(dy) > 1) drag.moved = true;
  let [x0, y0, x1, y1] = drag.startBbox;
  switch (drag.mode) {
    case 'move': x0 += dx; y0 += dy; x1 += dx; y1 += dy; break;
    case 'nw':   x0 += dx; y0 += dy; break;
    case 'ne':   x1 += dx; y0 += dy; break;
    case 'sw':   x0 += dx; y1 += dy; break;
    case 'se':   x1 += dx; y1 += dy; break;
    case 'n':    y0 += dy; break;
    case 's':    y1 += dy; break;
    case 'w':    x0 += dx; break;
    case 'e':    x1 += dx; break;
  }
  if (x1 < x0) [x0, x1] = [x1, x0];
  if (y1 < y0) [y0, y1] = [y1, y0];
  const W = drag.imgEl.naturalWidth, H = drag.imgEl.naturalHeight;
  x0 = Math.max(0, Math.min(W, x0));
  x1 = Math.max(0, Math.min(W, x1));
  y0 = Math.max(0, Math.min(H, y0));
  y1 = Math.max(0, Math.min(H, y1));
  drag.bboxEl.style.left   = pct(x0, W);
  drag.bboxEl.style.top    = pct(y0, H);
  drag.bboxEl.style.width  = pct(x1 - x0, W);
  drag.bboxEl.style.height = pct(y1 - y0, H);
  if (drag.textEl) {
    drag.textEl.style.left = pct(x0, W);
    drag.textEl.style.top  = pct(y0, H);
  }
  drag.lastBbox = [x0, y0, x1, y1];
}

function onMouseUp() {
  if (!drag) return;
  if (drag.moved && drag.lastBbox) {
    const ann = state.records[drag.recordIdx].annotations[drag.annIdx];
    ann.bbox = drag.lastBbox;
    // Auto-flag rotated based on the resized aspect ratio: tall = rotated,
    // wide = upright. Saves toggling the checkbox manually. The user can
    // override afterwards via the checkbox if they disagree.
    const w = drag.lastBbox[2] - drag.lastBbox[0];
    const h = drag.lastBbox[3] - drag.lastBbox[1];
    if (w < h) ann.rotated = true;
    else if (w > h) ann.rotated = false;
    state.modified.add(drag.recordIdx);
  }
  drag.bboxEl.classList.remove('dragging');
  const card = drag.bboxEl.closest('.card');
  const popupEl = card && card.querySelector('.editor-bar');
  const moved = drag.moved;
  drag = null;
  if (moved) {
    rerender();
  } else if (popupEl) {
    // Click-without-move on an already-selected bbox: just unhide the popup.
    popupEl.style.visibility = '';
    positionEditorBar();
  }
}

function attachEvents() {
  document.querySelectorAll('.card').forEach(card => {
    const recordIdx = parseInt(card.dataset.idx, 10);
    const stage = card.querySelector('.stage');
    const img = stage.querySelector('img');

    card.querySelectorAll('.bbox').forEach(bbox => {
      const annIdx = parseInt(bbox.dataset.idx, 10);
      bbox.addEventListener('mousedown', (e) => {
        const handleClass = e.target.classList.contains('handle')
          ? [...e.target.classList].find(c => /^(nw|ne|sw|se|n|s|w|e)$/.test(c))
          : null;
        const mode = handleClass || 'move';
        // Selecting now also re-renders so the editor bar appears with handles.
        const wasSelected = state.selected
          && state.selected.recordIdx === recordIdx
          && state.selected.annIdx === annIdx;
        if (!wasSelected) {
          state.selected = { recordIdx, annIdx };
          rerender();
          // After rerender, the original bboxEl is gone — pick up the new one.
          const fresh = document
            .querySelector(`.card[data-idx="${recordIdx}"] .bbox[data-idx="${annIdx}"]`);
          if (fresh) startDrag(recordIdx, annIdx, mode, e, fresh);
        } else {
          startDrag(recordIdx, annIdx, mode, e, bbox);
        }
      });
    });

    stage.addEventListener('mousedown', (e) => {
      // Only fires when the click started on the image itself (bbox mousedowns
      // call stopPropagation). Used for add-mode and deselect.
      if (e.target.closest('.bbox') || e.target.closest('.editor-bar')) return;
      if (stage.classList.contains('add-mode')) {
        const r = img.getBoundingClientRect();
        const { sx, sy } = imgScale(img);
        const cx = (e.clientX - r.left) * sx;
        const cy = (e.clientY - r.top)  * sy;
        const hw = 50, hh = 16;
        const W = img.naturalWidth, H = img.naturalHeight;
        const bbox = [
          Math.max(0, cx - hw), Math.max(0, cy - hh),
          Math.min(W, cx + hw), Math.min(H, cy + hh),
        ];
        const rec = state.records[recordIdx];
        rec.annotations.push({ type: 'room_name', rotated: false, text: 'NEW', bbox });
        state.modified.add(recordIdx);
        state.selected = { recordIdx, annIdx: rec.annotations.length - 1 };
        stage.classList.remove('add-mode');
        card.querySelector('.add-btn').classList.remove('toggle-active');
        rerender();
      } else if (state.selected && state.selected.recordIdx === recordIdx) {
        state.selected = null;
        rerender();
      }
    });

    card.querySelector('.add-btn').addEventListener('click', () => {
      stage.classList.toggle('add-mode');
      card.querySelector('.add-btn').classList.toggle('toggle-active');
    });

    const saveBtn = card.querySelector('.save-btn');
    saveBtn.addEventListener('click', async () => {
      saveBtn.disabled = true;
      const orig = saveBtn.textContent;
      saveBtn.textContent = 'Saving…';
      try {
        await saveRecord(state.records[recordIdx]);
        state.modified.delete(recordIdx);
        state.records[recordIdx].curated = true;
        state.records[recordIdx].curated_error = null;
        rerender();
      } catch (e) {
        alert('Save failed: ' + e.message);
        saveBtn.disabled = false;
        saveBtn.textContent = orig;
      }
    });

    const textInput = card.querySelector('.text-input');
    if (textInput) {
      textInput.addEventListener('input', (e) => {
        const sel = state.selected;
        if (!sel || sel.recordIdx !== recordIdx) return;
        state.records[recordIdx].annotations[sel.annIdx].text = e.target.value;
        state.modified.add(recordIdx);
        const t = card.querySelector(`.ann-text[data-idx="${sel.annIdx}"]`);
        if (t) t.textContent = e.target.value;
        const status = card.querySelector('.card-status');
        if (status) {
          status.className = 'card-status modified';
          status.textContent = '● unsaved changes';
        }
      });
    }
    const typeSelect = card.querySelector('.type-select');
    if (typeSelect) {
      typeSelect.addEventListener('change', (e) => {
        const sel = state.selected;
        if (!sel || sel.recordIdx !== recordIdx) return;
        state.records[recordIdx].annotations[sel.annIdx].type = e.target.value;
        state.modified.add(recordIdx);
        rerender();
      });
    }
    const rotatedInput = card.querySelector('.rotated-input');
    if (rotatedInput) {
      rotatedInput.addEventListener('change', (e) => {
        const sel = state.selected;
        if (!sel || sel.recordIdx !== recordIdx) return;
        state.records[recordIdx].annotations[sel.annIdx].rotated = e.target.checked;
        state.modified.add(recordIdx);
        rerender();
      });
    }
    const delBtn = card.querySelector('.delete-btn');
    if (delBtn) {
      delBtn.addEventListener('click', () => {
        const sel = state.selected;
        if (!sel || sel.recordIdx !== recordIdx) return;
        state.records[recordIdx].annotations.splice(sel.annIdx, 1);
        state.modified.add(recordIdx);
        state.selected = null;
        rerender();
      });
    }
  });
}

function attachGlobalEvents() {
  document.addEventListener('mousemove', onMouseMove);
  document.addEventListener('mouseup', onMouseUp);
  document.addEventListener('keydown', (e) => {
    const tag = (e.target.tagName || '').toUpperCase();
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT') {
      if (e.key === 'Escape') e.target.blur();
      return;
    }
    if ((e.key === 'Delete' || e.key === 'Backspace') && state.selected) {
      const { recordIdx, annIdx } = state.selected;
      state.records[recordIdx].annotations.splice(annIdx, 1);
      state.modified.add(recordIdx);
      state.selected = null;
      rerender();
      e.preventDefault();
    } else if (e.key === 'Escape' && state.selected) {
      state.selected = null;
      rerender();
    }
  });
  document.getElementById('toggle-bbox').addEventListener('change', (e) => {
    state.toggleBbox = e.target.checked;
    document.querySelectorAll('.overlay.bboxes').forEach(o =>
      o.classList.toggle('toggle-off', !state.toggleBbox));
  });
  document.getElementById('toggle-text').addEventListener('change', (e) => {
    state.toggleText = e.target.checked;
    document.querySelectorAll('.overlay.texts').forEach(o =>
      o.classList.toggle('toggle-off', !state.toggleText));
  });
  window.addEventListener('beforeunload', (e) => {
    if (state.modified.size > 0) {
      e.preventDefault();
      e.returnValue = '';
    }
  });
  // Reposition the popup when the layout changes (window resize, image reflow).
  window.addEventListener('resize', positionEditorBar);
}

(async () => {
  state.records = await loadManifest();
  rerender();
  attachGlobalEvents();
})();
</script>
</body>
</html>
"""


def build_html(records: list[dict], out_dir: Path) -> None:
    payload = json.dumps({"records": records}, ensure_ascii=False)
    # Defensive: prevent any text containing </script> from breaking the embed.
    payload = payload.replace("</", "<\\/")
    html_text = HTML_TEMPLATE.replace("__MANIFEST_JSON__", payload)
    (out_dir / "index.html").write_text(html_text, encoding="utf-8")


# --- Local server (curator save endpoint) ---------------------------------

def _annotations_for(
    rec: dict, curated_dir: Path
) -> tuple[list[dict], bool, str | None]:
    """Resolve which annotations to serve: curated overlay if present, else assumed."""
    base = Path(rec["image_file"]).stem
    curated_path = curated_dir / f"{base}.json"
    if not curated_path.exists():
        return rec["annotations"], False, None
    try:
        data = json.loads(curated_path.read_text(encoding="utf-8"))
        return data.get("annotations", rec["annotations"]), True, None
    except Exception as e:
        return rec["annotations"], False, str(e)


def make_handler_class(out_dir: Path, curated_dir: Path, records: list[dict]):
    class _Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(out_dir), **kwargs)

        # Quieter access log.
        def log_message(self, fmt, *args):  # noqa: A003
            sys.stderr.write(f"  {self.address_string()} - {fmt % args}\n")

        def _send_json(self, obj: dict, status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/api/manifest":
                payload_records = []
                for rec in records:
                    ann, curated, err = _annotations_for(rec, curated_dir)
                    r = dict(rec)
                    r["annotations"] = ann
                    r["curated"] = curated
                    r["curated_error"] = err
                    payload_records.append(r)
                self._send_json({"records": payload_records})
                return
            super().do_GET()

        def do_POST(self):  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            prefix = "/api/save/"
            if not parsed.path.startswith(prefix):
                self.send_error(404)
                return
            name = urllib.parse.unquote(parsed.path[len(prefix):])
            # Reject path traversal and non-JSON names.
            if (
                not name.endswith(".json")
                or "/" in name
                or "\\" in name
                or ".." in name
            ):
                self.send_error(400, "Invalid filename")
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                data = json.loads(body.decode("utf-8"))
            except Exception:
                self.send_error(400, "Invalid JSON body")
                return
            data["curated"] = True
            curated_dir.mkdir(parents=True, exist_ok=True)
            target = curated_dir / name
            target.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self._send_json({"ok": True, "saved": str(target.name)})

    return _Handler


class _ThreadingTCPServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True


def serve(
    out_dir: Path, curated_dir: Path, records: list[dict], port: int
) -> None:
    handler_cls = make_handler_class(out_dir, curated_dir, records)
    addr = ("127.0.0.1", port)
    with _ThreadingTCPServer(addr, handler_cls) as srv:
        url = f"http://localhost:{port}/"
        print(f"\nServing {out_dir} at {url}")
        print(f"Curated saves go to {curated_dir}")
        print("Press Ctrl+C to stop.")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--training-data",
        default=str(DEFAULT_TRAINING_DATA),
        help="Path to training_data/ (default: %(default)s)",
    )
    ap.add_argument(
        "--out",
        default=str(DEFAULT_OUTPUT),
        help="Output directory (default: %(default)s)",
    )
    ap.add_argument(
        "--serve",
        action="store_true",
        help="After building, start a localhost-only HTTP server hosting the curator UI",
    )
    ap.add_argument(
        "--serve-only",
        action="store_true",
        help="Skip build (no .asm extraction, no wipe) and serve whatever is already in --out. "
        "Implies --serve. Useful for resuming curation without re-running extraction.",
    )
    ap.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port for --serve (default: %(default)s)",
    )
    args = ap.parse_args()

    out = Path(args.out)
    images_dir = out / "images"
    json_dir = out / "json"
    curated_dir = out / "json_curated"

    if args.serve_only:
        if not json_dir.exists() or not any(json_dir.glob("*.json")):
            print(
                f"--serve-only: no records in {json_dir}. Run without --serve-only first.",
                file=sys.stderr,
            )
            return 2
        curated_dir.mkdir(parents=True, exist_ok=True)
        records = []
        for jp in sorted(json_dir.glob("*.json")):
            try:
                records.append(json.loads(jp.read_text(encoding="utf-8")))
            except Exception as e:
                print(f"  skip {jp.name}: {e}", file=sys.stderr)
        # Regenerate index.html so the latest UI template is in place. This
        # also makes --serve-only work on directories that never had one
        # (e.g. output/synthetic/ produced by generate_synthetic.py).
        build_html(records, out)
        print(f"Loaded {len(records)} record(s) from {json_dir}")
        serve(out, curated_dir, records, args.port)
        return 0

    src = Path(args.training_data)
    if not src.exists():
        print(f"training_data dir not found: {src}", file=sys.stderr)
        return 2

    # Wipe script-managed outputs so re-runs reflect the current training_data.
    # NOTE: curated_dir is intentionally never wiped — it holds manual edits.
    for d in (images_dir, json_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    curated_dir.mkdir(parents=True, exist_ok=True)
    index_html = out / "index.html"
    if index_html.exists():
        index_html.unlink()

    # Pick up .asm files directly under training_data/, plus any nested in subdirs
    # (older layout). Each .asm becomes one project keyed by its filename stem.
    asm_files = sorted({p.resolve() for p in src.rglob("*.asm")})
    if not asm_files:
        print(f"no .asm files found under {src}", file=sys.stderr)
        return 2

    records: list[dict] = []
    for asm in asm_files:
        project = asm.stem
        print(f"processing {project} ({asm.name})")
        diagram, house = parse_asm(asm)
        rooms_by_floor = index_floor_rooms(house)
        for item in diagram.get("Items", []):
            floor_no = item.get("FloorNo")
            rooms = rooms_by_floor.get(floor_no, [])
            rec = process_floor(project, item, rooms, images_dir, json_dir)
            if rec is not None:
                records.append(rec)
                room_ann = sum(1 for a in rec["annotations"] if a["type"] == "room_name")
                grid_ann = len(rec["annotations"]) - room_ann
                print(
                    f"  floor {floor_no}: {grid_ann} grid + {room_ann} room labels"
                )

    build_html(records, out)
    print(f"\nDone. {len(records)} floor(s) written to {out}")

    if args.serve:
        serve(out, curated_dir, records, args.port)
    else:
        print(f"Open: {out / 'index.html'}")
        print("Tip: run with --serve for the editable curator (Save writes to json_curated/).")
        print("     run with --serve-only to skip the build and serve existing output.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
