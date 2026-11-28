#!/usr/bin/env python3
"""Extra readouts on the saved Zenodo patient-LOO predictions. No new training.

Gene sets are locked on the other patients before any test-slide score:
  HVG: top 250 by tissue-cell variance, slides equal within a patient, then patients.
  SVG: top 250 by four-neighbor Moran's I, same aggregation.
SSIM is the local structural-similarity map (window 7), averaged on tissue cells.
Co-expression is the Pearson of the two upper-triangle gene-correlation matrices.
Edge contact (four-neighbor) of tumor and stroma is recorded, then the scored
interface is cells of one class within Euclidean distance 2 of the other.
"""
from __future__ import annotations

import json
import os
import pickle
import warnings

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt
from skimage.metrics import structural_similarity

from score_loo_layout import (
    CT,
    GENES,
    GP,
    MASK,
    MODELS,
    PATIENTS,
    ROOT,
    SEEDS,
    load_model,
    predict,
)

OUT = os.path.join(ROOT, "output/zenodo_patient_pure/extra_metrics.json")
FOUR = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=bool)
TOPN = 250


def tissue_vals(target, mask):
    return target[:, mask != 0]


def moran_matrix(vals, pairs):
    """vals is (genes, cells). pairs lists undirected tissue four-neighbors."""
    n_genes, n_cells = vals.shape
    out = np.full(n_genes, np.nan, dtype=np.float64)
    if n_cells < 8 or len(pairs) == 0:
        return out
    centered = vals - vals.mean(axis=1, keepdims=True)
    den = (centered * centered).sum(axis=1)
    i, j = pairs[:, 0], pairs[:, 1]
    num = (centered[:, i] * centered[:, j]).sum(axis=1) * 2.0
    ok = den > 1e-12
    out[ok] = (n_cells / (2.0 * len(pairs))) * num[ok] / den[ok]
    return out


def neighbor_pairs(mask):
    tissue = mask != 0
    index = -np.ones(mask.shape, dtype=np.int32)
    ys, xs = np.where(tissue)
    index[ys, xs] = np.arange(len(ys))
    pairs = []
    for y, x, i in zip(ys, xs, range(len(ys))):
        for dy, dx in ((0, 1), (1, 0)):
            y2, x2 = y + dy, x + dx
            if 0 <= y2 < mask.shape[0] and 0 <= x2 < mask.shape[1] and index[y2, x2] >= 0:
                pairs.append((i, int(index[y2, x2])))
    if not pairs:
        return np.zeros((0, 2), dtype=np.int32)
    return np.asarray(pairs, dtype=np.int32)


def interface_maps(mask):
    tumor = mask == 1
    stroma = mask == 3
    edge = int((binary_dilation(stroma, structure=FOUR) & tumor).sum()) + int(
        (binary_dilation(tumor, structure=FOUR) & stroma).sum()
    )
    if not tumor.any() or not stroma.any():
        empty = np.zeros(mask.shape, dtype=bool)
        return empty, empty, empty, edge
    tumor_side = tumor & (distance_transform_edt(~stroma) <= 2)
    stroma_side = stroma & (distance_transform_edt(~tumor) <= 2)
    return tumor_side | stroma_side, tumor_side, stroma_side, edge


def mean_pearson(pred, target, sel, gene_idx):
    vals = []
    for i in gene_idx:
        p = pred[i][sel]
        t = target[i][sel]
        if p.std() < 1e-8 or t.std() < 1e-8:
            continue
        vals.append(float(np.corrcoef(p, t)[0, 1]))
    if not vals:
        return None, 0
    return float(np.mean(vals)), len(vals)


def ssim_tissue(pred, target, tissue):
    vals = []
    for i in range(pred.shape[0]):
        a = target[i].astype(np.float64)
        b = pred[i].astype(np.float64)
        data_range = float(max(a.max(), b.max()) - min(a.min(), b.min()))
        if data_range < 1e-8:
            continue
        _, smap = structural_similarity(a, b, data_range=data_range, win_size=7, full=True)
        vals.append(float(smap[tissue].mean()))
    if not vals:
        return None, 0
    return float(np.mean(vals)), len(vals)


def coexpr(pred, target, tissue, gene_idx):
    y = target[gene_idx][:, tissue]
    p = pred[gene_idx][:, tissue]
    keep = (y.std(axis=1) >= 1e-8) & (p.std(axis=1) >= 1e-8)
    y, p = y[keep], p[keep]
    n_genes = int(y.shape[0])
    if n_genes < 8 or y.shape[1] < 8:
        return None, n_genes
    with np.errstate(invalid="ignore"):
        cy = np.corrcoef(y)
        cp = np.corrcoef(p)
    iu = np.triu_indices(n_genes, k=1)
    left, right = cy[iu], cp[iu]
    ok = np.isfinite(left) & np.isfinite(right)
    left, right = left[ok], right[ok]
    if left.size < 8 or left.std() < 1e-8 or right.std() < 1e-8:
        return None, n_genes
    return float(np.corrcoef(left, right)[0, 1]), n_genes


def side_delta(plane, tumor_side, stroma_side):
    if int(tumor_side.sum()) < 3 or int(stroma_side.sum()) < 3:
        return None
    return float(plane[stroma_side].mean() - plane[tumor_side].mean())


def patient_gene_sets(targets, masks):
    slide_var = {}
    slide_moran = {}
    for slides in PATIENTS.values():
        for sid in slides:
            mask = masks[sid]
            vals = tissue_vals(targets[sid], mask)
            slide_var[sid] = vals.var(axis=1)
            slide_moran[sid] = moran_matrix(vals, neighbor_pairs(mask))
    locked = {}
    for patient in PATIENTS:
        var_rows, mor_rows = [], []
        for other, slides in PATIENTS.items():
            if other == patient:
                continue
            var_rows.append(np.mean([slide_var[s] for s in slides], axis=0))
            mor_rows.append(np.nanmean([slide_moran[s] for s in slides], axis=0))
        var = np.mean(var_rows, axis=0)
        mor = np.mean(mor_rows, axis=0)
        var = np.where(np.isfinite(var), var, -np.inf)
        mor = np.where(np.isfinite(mor), mor, -np.inf)
        locked[patient] = {
            "hvg": np.argsort(-var, kind="mergesort")[:TOPN].astype(int).tolist(),
            "svg": np.argsort(-mor, kind="mergesort")[:TOPN].astype(int).tolist(),
        }
    return locked


def score_slide(pred, target, mask, hvg, svg, marker_idx, alb_i, col_i):
    tissue = mask != 0
    interface, tumor_side, stroma_side, n_edge = interface_maps(mask)
    pear_all, n_all = mean_pearson(pred, target, tissue, range(pred.shape[0]))
    pear_hvg, n_hvg = mean_pearson(pred, target, tissue, hvg)
    pear_svg, n_svg = mean_pearson(pred, target, tissue, svg)
    ssim, n_ssim = ssim_tissue(pred, target, tissue)
    co_hvg, n_co_hvg = coexpr(pred, target, tissue, np.asarray(hvg))
    co_mark, n_co_mark = coexpr(pred, target, tissue, np.asarray(marker_idx))
    if int(interface.sum()) >= 8:
        pear_if, n_if = mean_pearson(pred, target, interface, range(pred.shape[0]))
    else:
        pear_if, n_if = None, 0
    return {
        "n_tissue": int(tissue.sum()),
        "n_interface": int(interface.sum()),
        "n_edge": int(n_edge),
        "n_tumor_side": int(tumor_side.sum()),
        "n_stroma_side": int(stroma_side.sum()),
        "pearson_tissue": pear_all,
        "n_genes_tissue": n_all,
        "pearson_hvg": pear_hvg,
        "n_hvg": n_hvg,
        "pearson_svg": pear_svg,
        "n_svg": n_svg,
        "ssim_tissue": ssim,
        "n_ssim": n_ssim,
        "coexpr_hvg": co_hvg,
        "n_coexpr_hvg": n_co_hvg,
        "coexpr_markers": co_mark,
        "n_coexpr_markers": n_co_mark,
        "pearson_interface": pear_if,
        "n_genes_interface": n_if,
        "alb_side_meas": side_delta(target[alb_i], tumor_side, stroma_side),
        "alb_side_pred": side_delta(pred[alb_i], tumor_side, stroma_side),
        "col1a1_side_meas": side_delta(target[col_i], tumor_side, stroma_side),
        "col1a1_side_pred": side_delta(pred[col_i], tumor_side, stroma_side),
    }


def cohort(done, kind, seed, field):
    patients = []
    for patient, slides in PATIENTS.items():
        key = f"{kind}/seed{seed}/patient{patient}"
        if key not in done:
            return None
        vals = []
        for sid in slides:
            value = done[key][sid][field]
            if value is not None:
                vals.append(value)
        if vals:
            patients.append(float(np.mean(vals)))
    if len(patients) != 8:
        return float(np.mean(patients)) if patients else None, len(patients)
    return float(np.mean(patients)), 8


def summarize(done):
    fields = [
        "pearson_tissue",
        "pearson_hvg",
        "pearson_svg",
        "ssim_tissue",
        "coexpr_hvg",
        "coexpr_markers",
        "pearson_interface",
        "alb_side_pred",
        "col1a1_side_pred",
    ]
    print("--- cohort, equal slide then equal patient ---", flush=True)
    for kind in MODELS:
        for seed in SEEDS:
            bits = [f"{kind} seed{seed}"]
            for field in fields:
                got = cohort(done, kind, seed, field)
                if got is None:
                    bits.append(f"{field}=MISSING")
                else:
                    mean, n = got
                    bits.append(f"{field}={mean:.4f}(n={n})")
            print(" ".join(bits), flush=True)


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    genes = json.load(open(os.path.join(GP, "gene_list.json")))
    marker_idx = [genes.index(g) for g in GENES]
    alb_i, col_i = genes.index("ALB"), genes.index("COL1A1")
    with open(os.path.join(CT, "features/features_by_sample.pkl"), "rb") as f:
        ct_all = pickle.load(f)
    with open(os.path.join(GP, "features/features_by_sample.pkl"), "rb") as f:
        gp_all = pickle.load(f)
    targets, masks = {}, {}
    for slides in PATIENTS.values():
        for sid in slides:
            targets[sid] = np.load(os.path.join(GP, "gene_maps", f"{sid}.npy")).transpose(2, 0, 1)
            masks[sid] = np.load(os.path.join(MASK, f"{sid}.npy"))
    for slides in PATIENTS.values():
        for sid in slides:
            interface, tumor_side, stroma_side, n_edge = interface_maps(masks[sid])
            print(
                "boundary",
                sid,
                "tissue", int((masks[sid] != 0).sum()),
                "edge4", n_edge,
                "interface", int(interface.sum()),
                "tumor_side", int(tumor_side.sum()),
                "stroma_side", int(stroma_side.sum()),
                flush=True,
            )
    locked = patient_gene_sets(targets, masks)
    done = {}
    if os.path.exists(OUT):
        done = json.load(open(OUT))
        done.pop("_locked", None)
    device = "cpu"
    print("device", device, flush=True)
    for kind in MODELS:
        for seed in SEEDS:
            for patient, slides in PATIENTS.items():
                key = f"{kind}/seed{seed}/patient{patient}"
                if key in done:
                    print("skip", key, flush=True)
                    continue
                hits = list(
                    __import__("pathlib").Path(
                        ROOT, "output/zenodo_patient_loo", kind, f"seed{seed}", f"patient{patient}"
                    ).glob("**/best_model.pth")
                )
                if len(hits) != 1:
                    raise SystemExit(f"{key} checkpoints {len(hits)}")
                model = load_model(kind, len(genes), str(hits[0]), device, patient=patient, seed=seed)
                rows = {}
                for sid in slides:
                    pred = predict(kind, model, sid, ct_all, gp_all, device)
                    rows[sid] = score_slide(
                        pred,
                        targets[sid],
                        masks[sid],
                        locked[patient]["hvg"],
                        locked[patient]["svg"],
                        marker_idx,
                        alb_i,
                        col_i,
                    )
                done[key] = rows
                del model
                payload = {"_locked": locked, **done}
                with open(OUT, "w") as f:
                    json.dump(payload, f)
                a = rows[slides[0]]
                print(
                    key,
                    "r", None if a["pearson_tissue"] is None else round(a["pearson_tissue"], 3),
                    "hvg", None if a["pearson_hvg"] is None else round(a["pearson_hvg"], 3),
                    "svg", None if a["pearson_svg"] is None else round(a["pearson_svg"], 3),
                    "ssim", None if a["ssim_tissue"] is None else round(a["ssim_tissue"], 3),
                    "if", a["n_interface"],
                    flush=True,
                )
    summarize({k: v for k, v in done.items() if not k.startswith("_")})
    print("wrote", OUT, "n", len(done), flush=True)


if __name__ == "__main__":
    main()
