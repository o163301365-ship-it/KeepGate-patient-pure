#!/usr/bin/env python3
"""Tile the 10 TCGA-LIHC pilot slides into the HiST 80x64 grid.

Each diagnostic slide is cropped to the tissue bounding box, padded so
height/width is 1.25, then split into 80 rows by 64 columns. Every cell
is read with OpenSlide and resized to 224. Cells that are padding or
almost white are marked empty. The decoder still sees the full grid;
the empty mask is only for the later slide average.

This is the grid the existing weights were trained on. It is not a
Visium spot grid.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import openslide
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from keepgate_paths import TCGA_ROOT as ROOT, TCGA_WORK as OUT
ROWS, COLS = 80, 64
SIZE = 224
WHITE = 230


def tissue_bbox(slide):
    level = slide.level_count - 1
    w, h = slide.level_dimensions[level]
    arr = np.asarray(slide.read_region((0, 0), level, (w, h)).convert("RGB"))
    gray = arr.mean(axis=2)
    mx = arr.max(axis=2).astype(np.int16)
    mn = arr.min(axis=2).astype(np.int16)
    sat = (mx - mn) / np.maximum(mx, 1)
    tissue = (gray < 210) & (gray > 15) & ((sat > 0.04) | (gray < 170))
    ys, xs = np.where(tissue)
    ds = float(slide.level_downsamples[level])
    if len(xs) < 50:
        return 0, 0, slide.level_dimensions[0][0], slide.level_dimensions[0][1]
    x0 = int(xs.min() * ds)
    x1 = int((xs.max() + 1) * ds)
    y0 = int(ys.min() * ds)
    y1 = int((ys.max() + 1) * ds)
    return x0, y0, x1, y1


def pad_to_grid(x0, y0, x1, y1):
    """Pad the box so height/width = 80/64 = 1.25. Cells then are square."""
    bw = max(x1 - x0, 1)
    bh = max(y1 - y0, 1)
    if bw * 1.25 >= bh:
        extra = bw * 1.25 - bh
        y0 -= extra / 2
        y1 += extra / 2
    else:
        extra = bh / 1.25 - bw
        x0 -= extra / 2
        x1 += extra / 2
    return x0, y0, x1, y1


def read_cell(slide, x0, y0, x1, y1, sw, sh):
    ix0, iy0 = int(np.floor(x0)), int(np.floor(y0))
    ix1, iy1 = int(np.ceil(x1)), int(np.ceil(y1))
    if ix1 <= 0 or iy1 <= 0 or ix0 >= sw or iy0 >= sh:
        return Image.new("RGB", (SIZE, SIZE), (255, 255, 255)), True
    rx0, ry0 = max(ix0, 0), max(iy0, 0)
    rx1, ry1 = min(ix1, sw), min(iy1, sh)
    rw, rh = rx1 - rx0, ry1 - ry0
    if rw < 2 or rh < 2:
        return Image.new("RGB", (SIZE, SIZE), (255, 255, 255)), True
    level = 0
    for lv, ds in enumerate(slide.level_downsamples):
        if rw / ds >= SIZE:
            level = lv
    ds = float(slide.level_downsamples[level])
    lw, lh = max(int(round(rw / ds)), 1), max(int(round(rh / ds)), 1)
    patch = slide.read_region((rx0, ry0), level, (lw, lh)).convert("RGB")
    canvas = Image.new("RGB", (ix1 - ix0, iy1 - iy0), (255, 255, 255))
    canvas.paste(patch.resize((rw, rh), Image.BILINEAR), (rx0 - ix0, ry0 - iy0))
    tile = canvas.resize((SIZE, SIZE), Image.BILINEAR)
    arr = np.asarray(tile)
    empty = float((arr.min(axis=2) >= WHITE).mean()) >= 0.95
    return tile, empty


def tile_one(path: Path):
    patient = path.name[:12]
    dest = OUT / "tiles" / patient
    mask_path = OUT / "masks" / f"{patient}.npy"
    meta_path = OUT / "meta" / f"{patient}.json"
    if mask_path.exists() and meta_path.exists() and dest.is_dir():
        n = len(list(dest.glob("*.jpg")))
        if n == ROWS * COLS:
            print(f"skip {patient} {n} tiles", flush=True)
            return
    dest.mkdir(parents=True, exist_ok=True)
    slide = openslide.OpenSlide(str(path))
    sw, sh = slide.level_dimensions[0]
    x0, y0, x1, y1 = tissue_bbox(slide)
    x0, y0, x1, y1 = pad_to_grid(x0, y0, x1, y1)
    cell_w = (x1 - x0) / COLS
    cell_h = (y1 - y0) / ROWS
    mpp = float(slide.properties.get("openslide.mpp-x", "nan"))
    mask = np.zeros((ROWS, COLS), dtype=np.uint8)
    for r in range(ROWS):
        for c in range(COLS):
            tile, empty = read_cell(
                slide,
                x0 + c * cell_w,
                y0 + r * cell_h,
                x0 + (c + 1) * cell_w,
                y0 + (r + 1) * cell_h,
                sw,
                sh,
            )
            tile.save(dest / f"{r}-{c}-{SIZE}.jpg", quality=90)
            mask[r, c] = 0 if empty else 1
        if (r + 1) % 10 == 0:
            print(f"{patient} row {r + 1}/{ROWS} tissue {int(mask[:r + 1].sum())}", flush=True)
    slide.close()
    (OUT / "masks").mkdir(parents=True, exist_ok=True)
    (OUT / "meta").mkdir(parents=True, exist_ok=True)
    np.save(mask_path, mask)
    meta = {
        "file": path.name,
        "patient_id": patient,
        "level0": [sw, sh],
        "bbox_padded_xyxy": [x0, y0, x1, y1],
        "cell_px": [cell_w, cell_h],
        "cell_um": [cell_w * mpp, cell_h * mpp],
        "mpp": mpp,
        "n_tissue": int(mask.sum()),
        "n_grid": int(mask.size),
        "empty_rule": "min channel >= 230 on at least 95% of the 224 image",
        "grid": [ROWS, COLS],
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"done {patient} tissue {meta['n_tissue']}/{meta['n_grid']} cell_um {meta['cell_um']}", flush=True)


def main():
    slides = sorted(ROOT.glob("*.svs"))
    if len(slides) != 10:
        raise SystemExit(f"expected 10 svs, found {len(slides)}")
    for path in slides:
        tile_one(path)


if __name__ == "__main__":
    main()
