"""Export Zenodo 19123188 regions into the HiST 80x64 contract.

Spot pixels come from spot_summary X/Y, which sit on the released H&E and the
pathologist compartment mask. Visium pxl_row/pxl_col in the position CSV do not.
"""
from __future__ import annotations

import json
import os

import anndata as ad
import numpy as np
import pandas as pd
from PIL import Image
from scipy import sparse

import os, sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from keepgate_paths import ZENODO_GP, GENE_LIST_JSON
BASE = os.environ.get("ZENODO_RAW", str(_P(__file__).resolve().parents[1] / "data" / "zenodo19123188"))
GENE_JSON = str(GENE_LIST_JSON)
OUT = str(ZENODO_GP)
GRID_ROW, GRID_COL = 80, 64


def padding_from_pil(img: Image.Image):
    width, height = img.size
    case = width * 1.25 - height
    if case >= 0:
        padding_height = int(case // 2)
        padded = Image.new("RGB", (width, height + 2 * padding_height), (255, 255, 255))
        padded.paste(img, (0, padding_height))
        pad_axis, pad_percent = "height", padding_height / (height + 2 * padding_height)
    else:
        padding_width = int(-(case / 1.25) // 2)
        padded = Image.new("RGB", (width + 2 * padding_width, height), (255, 255, 255))
        padded.paste(img, (padding_width, 0))
        pad_axis, pad_percent = "width", padding_width / (width + 2 * padding_width)
    return padded, pad_axis, pad_percent


def gene_map(xy, values, geom):
    ph, pw = max(geom["ph"], 1), max(geom["pw"], 1)
    n_genes = values.shape[1]
    acc = np.zeros((GRID_ROW, GRID_COL, n_genes), dtype=np.float64)
    cnt = np.zeros((GRID_ROW, GRID_COL), dtype=np.int32)
    col = ((xy[:, 0] + geom["offset_x"]) // pw).astype(int)
    row = ((xy[:, 1] + geom["offset_y"]) // ph).astype(int)
    ok = (row >= 0) & (row < GRID_ROW) & (col >= 0) & (col < GRID_COL)
    for k in np.where(ok)[0]:
        acc[row[k], col[k]] += values[k]
        cnt[row[k], col[k]] += 1
    cnt_safe = cnt.copy()
    cnt_safe[cnt_safe == 0] = 1
    return (acc / cnt_safe[..., None]).astype(np.float32), int(ok.sum()), int((cnt > 0).sum())


def main():
    meta = pd.read_csv(os.path.join(BASE, "metadata.csv"))
    label_of = dict(zip(meta.region_id, meta.region_label))
    meta_of = meta.set_index("region_id")
    spots = pd.read_parquet(
        os.path.join(BASE, "notebook_and_resources_v2/Supporting_data/spot_summary.pqt")
    )
    spots = spots[spots["HE_Annotation"].astype(str) != "Out-of-bound"].copy()
    spots = spots.drop_duplicates("spot_id")

    with open(GENE_JSON) as f:
        gene_names = list(json.load(f).keys())

    adata = ad.read_h5ad(os.path.join(BASE, "Visium-ST/visium_all.h5ad"), backed="r")
    have = spots["spot_id"].isin(set(adata.obs_names))
    spots = spots.loc[have].copy()
    var = list(adata.var_names)
    gix = [var.index(g) for g in gene_names if g in var]
    used = [var[i] for i in gix]
    print(f"genes in both lists {len(used)}/{len(gene_names)}")
    print(f"inbound spots in h5ad {len(spots)}")

    os.makedirs(os.path.join(OUT, "st"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "he"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "gene_maps"), exist_ok=True)

    rows = []
    taken = adata[spots["spot_id"].tolist(), used].to_memory()
    X = taken.X.toarray() if sparse.issparse(taken.X) else np.asarray(taken.X)
    X = np.log1p(np.asarray(X, dtype=np.float64))
    expr = pd.DataFrame(X, index=taken.obs_names, columns=used)

    for region_id, sub in spots.groupby("region_id", sort=True):
        he_path = os.path.join(BASE, "HE_Release", f"HE-{region_id}.jpg")
        if not os.path.isfile(he_path):
            continue
        label = str(label_of.get(region_id, region_id))
        info = meta_of.loc[region_id]
        xy = sub[["X", "Y"]].to_numpy(dtype=np.float64)
        vals = expr.reindex(sub["spot_id"]).fillna(0.0).to_numpy(dtype=np.float64)
        # missing genes stay zero so the map matches the 2000-gene contract
        full = np.zeros((len(sub), len(gene_names)), dtype=np.float64)
        name_to_j = {g: j for j, g in enumerate(gene_names)}
        for j_used, g in enumerate(used):
            full[:, name_to_j[g]] = vals[:, j_used]

        he = Image.open(he_path)
        padded, pad_axis, pad_percent = padding_from_pil(he)
        ph = padded.height // GRID_ROW
        pw = padded.width // GRID_COL
        if pad_axis == "height":
            offset_x, offset_y = 0, int(padded.height * pad_percent)
        else:
            offset_x, offset_y = int(padded.width * pad_percent), 0
        gmap, n_on_grid, n_cells = gene_map(
            xy, full, {"ph": ph, "pw": pw, "offset_x": offset_x, "offset_y": offset_y}
        )
        np.save(os.path.join(OUT, "gene_maps", f"{label}.npy"), gmap)

        obs = pd.DataFrame({
            "pxl_col_in_fullres": xy[:, 0],
            "pxl_row_in_fullres": xy[:, 1],
            "HE_Annotation": sub["HE_Annotation"].astype(str).to_numpy(),
            "spot_id": sub["spot_id"].astype(str).to_numpy(),
        }, index=sub["spot_id"].astype(str))
        region_ad = ad.AnnData(X=full.astype(np.float32), obs=obs, var=pd.DataFrame(index=gene_names))
        region_ad.write_h5ad(os.path.join(OUT, "st", f"{label}.h5ad"))
        link = os.path.join(OUT, "he", f"{label}.jpg")
        if not os.path.lexists(link):
            os.symlink(he_path, link)

        counts = sub["HE_Annotation"].value_counts()
        rows.append({
            "label": label,
            "region_id": region_id,
            "patient_id": str(info.patient_id),
            "state": str(info.state),
            "response": str(info.response),
            "treatment": str(info.treatment),
            "n_spots": int(len(sub)),
            "n_on_grid": n_on_grid,
            "n_grid_cells": n_cells,
            "n_tumor": int(counts.get("Tumor", 0)),
            "n_adj": int(counts.get("Adj. liver", 0)),
            "n_stroma": int(counts.get("Stroma", 0)),
            "he_wh": f"{he.size[0]}x{he.size[1]}",
        })
        print(f"{label} {info.state} {info.response} spots {len(sub)} grid {n_cells}")

    man = pd.DataFrame(rows).sort_values(["state", "patient_id", "label"])
    man.to_csv(os.path.join(OUT, "manifest.csv"), index=False)
    with open(os.path.join(OUT, "gene_list.json"), "w") as f:
        json.dump(gene_names, f)
    pre = man[man.state == "Pre"]
    print(
        f"exported {len(man)} regions, pre {len(pre)} regions, "
        f"pre patients {pre.patient_id.nunique()}"
    )


if __name__ == "__main__":
    main()
