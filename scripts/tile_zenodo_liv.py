"""Tile Zenodo pre-treatment H&E into the HiST 80x64 grid."""
from __future__ import annotations

import os

import pandas as pd
from PIL import Image

from prepare_zenodo_liv import GRID_COL, GRID_ROW, OUT, padding_from_pil

PATCH = 224


def tile_one(label: str, he_path: str, tile_dir: str) -> None:
    os.makedirs(tile_dir, exist_ok=True)
    existing = [f for f in os.listdir(tile_dir) if f.endswith(".jpg")]
    if len(existing) >= GRID_ROW * GRID_COL:
        print(f"{label} tiles exist", flush=True)
        return
    img = Image.open(he_path).convert("RGB")
    padded, _, _ = padding_from_pil(img)
    pw = padded.width // GRID_COL
    ph = padded.height // GRID_ROW
    for i in range(GRID_ROW):
        for j in range(GRID_COL):
            patch = padded.crop((j * pw, i * ph, (j + 1) * pw, (i + 1) * ph))
            patch = patch.resize((PATCH, PATCH))
            patch.save(os.path.join(tile_dir, f"{i}-{j}-{PATCH}.jpg"), quality=90)
    print(f"{label} tiled {GRID_ROW * GRID_COL}", flush=True)


def main():
    man = pd.read_csv(os.path.join(OUT, "manifest.csv"))
    pre = man[man.state == "Pre"]
    for label in pre.label:
        tile_one(
            label,
            os.path.join(OUT, "he", f"{label}.jpg"),
            os.path.join(OUT, "tile", label),
        )


if __name__ == "__main__":
    main()
