#!/usr/bin/env python3
"""Tissue and extra readouts for the patient-pure Zenodo run. No new training.

Parents and three gates are scored on the pathologist mask. HVG and SVG are
locked on the other patients. The untrained g=0.5 mix is the average of the
saved HiST-GP and KeepGP maps.
"""
from __future__ import annotations

import json
import os
import pickle
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from score_loo_extra_metrics import (
    coexpr,
    interface_maps,
    mean_pearson,
    patient_gene_sets,
    side_delta,
    ssim_tissue,
)
from score_loo_layout import (
    CT,
    GENES,
    GP,
    MASK,
    PATIENTS,
    SEEDS,
    frac,
    halves,
    load_model,
    predict,
)

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from keepgate_paths import PURE_OUT

PURE = PURE_OUT
OUT = PURE / "readouts.json"
ORDER = ("71", "72", "73", "74", "83", "84", "85", "86")
JOBS = (
    ("hist", "hist", None),
    ("hist_gp", "hist_gp", None),
    ("keep_gp", "keep_gp", None),
    ("slide", "keepgate_slide", "slide"),
    ("block16", "keepgate_block16", "block16"),
    ("spatial", "keepgate_spatial", "spatial"),
)


def ckpt(model_dir: str, seed: int, patient: str) -> str:
    hits = sorted((PURE / model_dir / f"seed{seed}" / f"patient{patient}").glob("**/best_model.pth"))
    if len(hits) != 1:
        raise SystemExit(f"{model_dir} seed {seed} patient {patient}: {len(hits)} checkpoints")
    return str(hits[0])


def load_pure(name, model_dir, level, n_genes, seed, patient, device):
    path = ckpt(model_dir, seed, patient)
    if level is None:
        return load_model(name, n_genes, path, device, patient=patient, seed=seed)
    from hist_gp.model_frozen_gate import FrozenParentGate

    model = FrozenParentGate(
        n_genes=n_genes,
        gp_ckpt=ckpt("hist_gp", seed, patient),
        keep_ckpt=ckpt("keep_gp", seed, patient),
        gate_level=level,
        pair="keep_gp",
    )
    model.load_state_dict(torch.load(path, map_location="cpu"), strict=False)
    model.to(device).eval()
    return model


def gate_stats(model, mask):
    if model is None:
        return None
    last = getattr(getattr(model, "fusion", None), "last_gate", None)
    if last is None:
        return None
    g = last.detach().float().cpu().numpy()
    g = np.squeeze(g)
    if g.ndim == 0 or g.shape == ():
        gmap = np.full(mask.shape, float(g), dtype=np.float64)
    elif g.shape == (1, 1):
        gmap = np.full(mask.shape, float(g.reshape(-1)[0]), dtype=np.float64)
    else:
        gmap = g.reshape(mask.shape).astype(np.float64)
    tissue = mask != 0
    vals = gmap[tissue]
    return {
        "g_mean": float(vals.mean()),
        "g_std": float(vals.std()),
        "g_open_frac": float((vals >= 0.5).mean()),
        "g_nunique": int(np.unique(np.round(vals, 4)).size),
    }


def marker_high(pred, target, mask, gix):
    tissue = mask != 0
    mflat = mask[tissue]
    out = {}
    for gene, i in gix.items():
        y = target[i][tissue]
        p = pred[i][tissue]
        _, y_high = halves(y)
        _, p_high = halves(p)
        measured = frac(mflat, y_high)
        predicted = frac(mflat, p_high)
        out[gene] = {
            "measured_nonstroma": measured["nonstroma"],
            "predicted_nonstroma": predicted["nonstroma"],
            "measured_stroma": measured["Stroma"],
            "predicted_stroma": predicted["Stroma"],
        }
    return out


def fit_compartments(targets, masks, marker_idx):
    fitted = {}
    for patient, slides in PATIENTS.items():
        xs, ys = [], []
        for other, other_slides in PATIENTS.items():
            if other == patient:
                continue
            for sid in other_slides:
                hold = masks[sid] != 0
                xs.append(targets[sid][marker_idx][:, hold].T)
                ys.append(masks[sid][hold])
        x = np.concatenate(xs).astype(np.float64)
        y = np.concatenate(ys).astype(np.int16)
        scaler = StandardScaler().fit(x)
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", solver="lbfgs")
        clf.fit(scaler.transform(x), y)
        fitted[patient] = (scaler, clf)
    return fitted


def compartment(pred, mask, marker_idx, scaler, clf):
    hold = mask != 0
    x = pred[marker_idx][:, hold].T.astype(np.float64)
    y = mask[hold].astype(np.int16)
    pred_y = clf.predict(scaler.transform(x))
    return {
        "acc": float((pred_y == y).mean()),
        "pred_stroma_frac": float((pred_y == 3).mean()),
        "true_stroma_frac": float((y == 3).mean()),
    }


def score_one(pred, target, mask, hvg, svg, marker_idx, alb_i, col_i, model, scaler_clf):
    tissue = mask != 0
    row = {
        "pearson_tissue": mean_pearson(pred, target, tissue, range(pred.shape[0]))[0],
        "pearson_hvg": mean_pearson(pred, target, tissue, hvg)[0],
        "pearson_svg": mean_pearson(pred, target, tissue, svg)[0],
        "ssim_tissue": ssim_tissue(pred, target, tissue)[0],
        "coexpr_hvg": coexpr(pred, target, tissue, np.asarray(hvg))[0],
        "coexpr_markers": coexpr(pred, target, tissue, np.asarray(marker_idx))[0],
        "mse_tissue": float(((pred[:, tissue] - target[:, tissue]) ** 2).mean()),
    }
    interface, tumor_side, stroma_side, n_edge = interface_maps(mask)
    row["n_edge"] = int(n_edge)
    row["n_interface"] = int(interface.sum())
    if int(interface.sum()) >= 8:
        row["pearson_interface"] = mean_pearson(pred, target, interface, range(pred.shape[0]))[0]
    else:
        row["pearson_interface"] = None
    row["alb_side_pred"] = side_delta(pred[alb_i], tumor_side, stroma_side)
    row["col1a1_side_pred"] = side_delta(pred[col_i], tumor_side, stroma_side)
    row["alb_side_meas"] = side_delta(target[alb_i], tumor_side, stroma_side)
    row["col1a1_side_meas"] = side_delta(target[col_i], tumor_side, stroma_side)
    highs = marker_high(pred, target, mask, {"ALB": alb_i, "COL1A1": col_i})
    row["alb_pred_nonstroma"] = highs["ALB"]["predicted_nonstroma"]
    row["alb_meas_nonstroma"] = highs["ALB"]["measured_nonstroma"]
    row["col_pred_stroma"] = highs["COL1A1"]["predicted_stroma"]
    row["col_meas_stroma"] = highs["COL1A1"]["measured_stroma"]
    if scaler_clf is not None:
        row.update(compartment(pred, mask, np.asarray(marker_idx), *scaler_clf))
    stats = gate_stats(model, mask)
    if stats:
        row.update(stats)
    return row


def cohort(done, name, seed, field):
    patients = []
    for patient, slides in PATIENTS.items():
        key = f"{name}/seed{seed}/patient{patient}"
        if key not in done:
            return None
        vals = [done[key][sid][field] for sid in slides if done[key][sid].get(field) is not None]
        if vals:
            patients.append(float(np.mean(vals)))
    if not patients:
        return None
    return float(np.mean(patients)), len(patients)


def summarize(done):
    fields = (
        "pearson_tissue", "pearson_hvg", "pearson_svg", "ssim_tissue",
        "coexpr_hvg", "coexpr_markers", "pearson_interface", "acc",
        "pred_stroma_frac", "mse_tissue", "g_mean", "g_std", "g_open_frac",
    )
    names = ("hist", "hist_gp", "keep_gp", "halfmix", "slide", "block16", "spatial")
    print("--- cohort ---", flush=True)
    for name in names:
        for seed in SEEDS:
            bits = [f"{name} seed{seed}"]
            missing = False
            for field in fields:
                got = cohort(done, name, seed, field)
                if got is None:
                    if field == "pearson_tissue":
                        missing = True
                    continue
                mean, n = got
                bits.append(f"{field}={mean:.4f}(n={n})")
            if not missing:
                print(" ".join(bits), flush=True)


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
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
    locked = patient_gene_sets(targets, masks)
    fitted = fit_compartments(targets, masks, np.asarray(marker_idx))
    done = {}
    if OUT.exists():
        done = json.load(open(OUT))
        done.pop("_locked", None)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, flush=True)
    parent_pred = {}
    for name, model_dir, level in JOBS:
        kind = name if level is None else "keep_gp"
        for seed in SEEDS:
            for patient, slides in PATIENTS.items():
                key = f"{name}/seed{seed}/patient{patient}"
                if key in done:
                    print("skip", key, flush=True)
                    continue
                model = load_pure(kind if level is None else "keepgate", model_dir, level, len(genes), seed, patient, device)
                # load_pure uses name for non-gates. Fix call below if kind mapping is wrong.
                rows = {}
                for sid in slides:
                    pred = predict("hist" if name == "hist" else "hist_gp" if name == "hist_gp" else "keep_gp", model, sid, ct_all, gp_all, device)
                    rows[sid] = score_one(
                        pred, targets[sid], masks[sid], locked[patient]["hvg"], locked[patient]["svg"],
                        marker_idx, alb_i, col_i, model, fitted[patient],
                    )
                    if name in ("hist_gp", "keep_gp"):
                        parent_pred[(name, seed, patient, sid)] = pred
                if name == "keep_gp" and ("hist_gp", seed, patient, slides[0]) in parent_pred:
                    mix_key = f"halfmix/seed{seed}/patient{patient}"
                    mix_rows = {}
                    for sid in slides:
                        a = parent_pred.pop(("hist_gp", seed, patient, sid))
                        b = parent_pred.pop(("keep_gp", seed, patient, sid))
                        mix_rows[sid] = score_one(
                            0.5 * (a + b), targets[sid], masks[sid], locked[patient]["hvg"], locked[patient]["svg"],
                            marker_idx, alb_i, col_i, None, fitted[patient],
                        )
                    done[mix_key] = mix_rows
                done[key] = rows
                del model
                if device == "cuda":
                    torch.cuda.empty_cache()
                with open(OUT, "w") as f:
                    json.dump(done, f)
                a = rows[slides[0]]
                print(key, "r", None if a["pearson_tissue"] is None else round(a["pearson_tissue"], 3), "acc", a.get("acc"), flush=True)
    summarize(done)
    print("wrote", OUT, "n", len(done), flush=True)


if __name__ == "__main__":
    main()
