#!/usr/bin/env python3
"""Score held-out Zenodo pretreatment slides from the patient-LOO weights.

No new training. For each of HiST, HiST-GP and KeepGP, seeds 42/43/44,
and each held-out patient, compute tissue Pearson, prediction-ranked
high-half overlap, and the compartment fraction of that high half.
Genes are the list locked before the high-low experiment.
"""
from __future__ import annotations

import json
import os
import pickle
import sys

import numpy as np
import torch

from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from keepgate_paths import KEEPGATE_ROOT as _KR, HIST_SRC, pythonpath_prefix
ROOT = str(_KR)
sys.path[:0] = [ROOT, str(HIST_SRC)]

from PredictionModule.model import CMUNet  # noqa: E402
from hist_gp.model_frozen_gate import FrozenParentGate  # noqa: E402
from hist_gp.model_gp_fusion import HiSTGPFusion  # noqa: E402

GENES = [
    "ALB", "FGB", "FGG", "HP", "FGA", "TF",
    "COL1A1", "COL3A1", "COL1A2", "BGN", "TAGLN", "ACTA2", "GPC3",
]
COMP = {1: "Tumor", 2: "Adj", 3: "Stroma"}
PATIENTS = {
    "71": ["71_2", "71_3"],
    "72": ["72_2", "72_3"],
    "73": ["73_2", "73_3"],
    "74": ["74_2", "74_3"],
    "83": ["83_2"],
    "84": ["84_1", "84_2"],
    "85": ["85_2"],
    "86": ["86_2", "86_3"],
}
MODELS = ("hist", "hist_gp", "keep_gp", "keepgate")
SEEDS = (42, 43, 44)
from keepgate_paths import ZENODO_GP, ZENODO_CT, PURE_OUT
GP = str(ZENODO_GP)
CT = str(ZENODO_CT)
MASK = os.path.join(GP, "compartment")
OUT = os.path.join(str(PURE_OUT), "layout_scores.json")


def halves(values):
    order = np.argsort(values, kind="mergesort")
    half = len(order) // 2
    return order[:half], order[-half:]


def pearson(a, b):
    a = np.asarray(a, np.float64).ravel()
    b = np.asarray(b, np.float64).ravel()
    if a.size < 8 or a.std() < 1e-8 or b.std() < 1e-8:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def frac(mask_flat, index):
    taken = mask_flat[index]
    n = max(len(taken), 1)
    out = {name: float((taken == code).mean()) for code, name in COMP.items()}
    out["nonstroma"] = float((taken != 3).mean())
    return out


def base_frac(mask_flat):
    n = max(len(mask_flat), 1)
    out = {name: float((mask_flat == code).sum() / n) for code, name in COMP.items()}
    out["nonstroma"] = float((mask_flat != 3).sum() / n)
    return out


def load_model(kind, n_genes, path, device, patient=None, seed=None):
    if kind == "hist":
        model = CMUNet(img_ch=768, output_ch=n_genes, l=7, k=7)
        model.load_state_dict(torch.load(path, map_location="cpu"))
    elif kind == "hist_gp":
        model = CMUNet(img_ch=1536, output_ch=n_genes, l=7, k=7)
        model.load_state_dict(torch.load(path, map_location="cpu"))
    elif kind == "keep_gp":
        model = HiSTGPFusion(n_genes=n_genes, fusion_mode="keep_gp", ct_proj_dim=256)
        model.load_state_dict(torch.load(path, map_location="cpu"))
    elif kind == "keepgate":
        base = __import__("pathlib").Path(str(PURE_OUT))
        gp = next((base / "hist_gp" / f"seed{seed}" / f"patient{patient}").glob("**/best_model.pth"))
        keep = next((base / "keep_gp" / f"seed{seed}" / f"patient{patient}").glob("**/best_model.pth"))
        model = FrozenParentGate(
            n_genes=n_genes, gp_ckpt=str(gp), keep_ckpt=str(keep), gate_level="slide", pair="keep_gp"
        )
        model.load_state_dict(torch.load(path, map_location="cpu"), strict=False)
    else:
        raise SystemExit(kind)
    model.to(device).eval()
    return model


def predict(kind, model, sid, ct_all, gp_all, device):
    if kind == "hist":
        x = ct_all[sid].view(80, 64, 768).permute(2, 0, 1).unsqueeze(0).to(device)
        return model(x)[0].detach().cpu().numpy()
    if kind == "hist_gp":
        x = gp_all[sid].view(80, 64, 1536).permute(2, 0, 1).unsqueeze(0).to(device)
        return model(x)[0].detach().cpu().numpy()
    ct = ct_all[sid].view(80, 64, 768).permute(2, 0, 1).unsqueeze(0).to(device)
    gp = gp_all[sid].view(80, 64, 1536).permute(2, 0, 1).unsqueeze(0).to(device)
    return model(ct, gp)[0].detach().cpu().numpy()


def score_slide(pred, target, mask, gix):
    tissue = mask != 0
    mflat = mask[tissue]
    base = base_frac(mflat)
    genes = {}
    for g, i in gix.items():
        y = target[i][tissue]
        p = pred[i][tissue]
        y_low, y_high = halves(y)
        _, p_high = halves(p)
        inter = len(set(y_high.tolist()) & set(p_high.tolist()))
        genes[g] = {
            "pearson_tissue": pearson(y, p),
            "high_overlap": inter / max(len(y_high), 1),
            "measured_high": frac(mflat, y_high),
            "predicted_high": frac(mflat, p_high),
            "n_adj": int((mflat == 2).sum()),
            "n_tumor": int((mflat == 1).sum()),
            "n_stroma": int((mflat == 3).sum()),
        }
    return {"n_tissue": int(tissue.sum()), "base": base, "genes": genes}


def main():
    genes = json.load(open(os.path.join(GP, "gene_list.json")))
    gix = {g: genes.index(g) for g in GENES}
    with open(os.path.join(CT, "features/features_by_sample.pkl"), "rb") as f:
        ct_all = pickle.load(f)
    with open(os.path.join(GP, "features/features_by_sample.pkl"), "rb") as f:
        gp_all = pickle.load(f)
    targets = {}
    masks = {}
    for slides in PATIENTS.values():
        for sid in slides:
            targets[sid] = np.load(os.path.join(GP, "gene_maps", f"{sid}.npy")).transpose(2, 0, 1)
            masks[sid] = np.load(os.path.join(MASK, f"{sid}.npy"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    done = {}
    if os.path.exists(OUT):
        done = json.load(open(OUT))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    for kind in MODELS:
        for seed in SEEDS:
            for patient, slides in PATIENTS.items():
                key = f"{kind}/seed{seed}/patient{patient}"
                if key in done:
                    print("skip", key, flush=True)
                    continue
                hits = list(
                    __import__("pathlib").Path(str(PURE_OUT), kind, f"seed{seed}", f"patient{patient}").glob("**/best_model.pth")
                )
                if len(hits) != 1:
                    raise SystemExit(f"{key} checkpoints {len(hits)}")
                model = load_model(kind, len(genes), str(hits[0]), device, patient=patient, seed=seed)
                slide_rows = {}
                with torch.no_grad():
                    for sid in slides:
                        pred = predict(kind, model, sid, ct_all, gp_all, device)
                        slide_rows[sid] = score_slide(pred, targets[sid], masks[sid], gix)
                done[key] = slide_rows
                del model
                if device == "cuda":
                    torch.cuda.empty_cache()
                with open(OUT, "w") as f:
                    json.dump(done, f)
                alb = slide_rows[slides[0]]["genes"]["ALB"]
                col = slide_rows[slides[0]]["genes"]["COL1A1"]
                print(
                    key,
                    "ALB ov", round(alb["high_overlap"], 3),
                    "nonst", round(alb["predicted_high"]["nonstroma"], 3),
                    "COL ov", round(col["high_overlap"], 3),
                    "st", round(col["predicted_high"]["Stroma"], 3),
                    flush=True,
                )
    print("wrote", OUT, "n", len(done))


if __name__ == "__main__":
    main()
