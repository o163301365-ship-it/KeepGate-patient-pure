"""Majority compartment label on the same 80x64 grid as the gene maps.

0 empty, 1 Tumor, 2 Adj. liver, 3 Stroma, 4 mixed (no class has half the spots).
"""
from __future__ import annotations

import os

import anndata as ad
import numpy as np
import pandas as pd
from PIL import Image

from prepare_zenodo_liv import GRID_COL, GRID_ROW, OUT, padding_from_pil

DEST = os.path.join(OUT, "compartment")
CODES = {"Tumor": 1, "Adj. liver": 2, "Stroma": 3}


def mask_for(label: str) -> np.ndarray:
    path = os.path.join(OUT, "st", f"{label}.h5ad")
    adata = ad.read_h5ad(path)
    he = Image.open(os.path.join(OUT, "he", f"{label}.jpg"))
    padded, pad_axis, pad_percent = padding_from_pil(he)
    ph = max(padded.height // GRID_ROW, 1)
    pw = max(padded.width // GRID_COL, 1)
    if pad_axis == "height":
        offset_x, offset_y = 0, int(padded.height * pad_percent)
    else:
        offset_x, offset_y = int(padded.width * pad_percent), 0
    xy = adata.obs[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(dtype=np.float64)
    names = adata.obs["HE_Annotation"].astype(str).to_numpy()
    counts = np.zeros((GRID_ROW, GRID_COL, 3), dtype=np.int32)
    col = ((xy[:, 0] + offset_x) // pw).astype(int)
    row = ((xy[:, 1] + offset_y) // ph).astype(int)
    for k in range(len(names)):
        code = CODES.get(names[k])
        if code is None:
            continue
        r, c = int(row[k]), int(col[k])
        if 0 <= r < GRID_ROW and 0 <= c < GRID_COL:
            counts[r, c, code - 1] += 1
    total = counts.sum(axis=2)
    out = np.zeros((GRID_ROW, GRID_COL), dtype=np.int8)
    occupied = total > 0
    maj = counts.argmax(axis=2) + 1
    frac = counts.max(axis=2) / np.maximum(total, 1)
    pure = occupied & (frac >= 0.5)
    out[pure] = maj[pure].astype(np.int8)
    out[occupied & ~pure] = 4
    return out


def main():
    os.makedirs(DEST, exist_ok=True)
    man = pd.read_csv(os.path.join(OUT, "manifest.csv"))
    rows = []
    for label in man["label"].astype(str):
        mask = mask_for(label)
        np.save(os.path.join(DEST, f"{label}.npy"), mask)
        rows.append({
            "label": label,
            "empty": int((mask == 0).sum()),
            "tumor": int((mask == 1).sum()),
            "adj": int((mask == 2).sum()),
            "stroma": int((mask == 3).sum()),
            "mixed": int((mask == 4).sum()),
        })
        print(rows[-1])
    pd.DataFrame(rows).to_csv(os.path.join(DEST, "summary.csv"), index=False)
    print("wrote", DEST)


if __name__ == "__main__":
    main()
