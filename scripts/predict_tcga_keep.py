#!/usr/bin/env python3
"""KeepGP, g=0.5, and the three gates on the TCGA pilot.

Seed 42, mean of the eight Zenodo patient folds. Not a selected best model.
Slide means use non-empty cells. Whole-grid means keep the empty cells.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from keepgate_paths import KEEPGATE_ROOT as ROOT, HIST_SRC, PURE_OUT as PURE, TCGA_WORK as WORK, GENE_LIST_JSON
sys.path[:0] = [str(ROOT), str(HIST_SRC)]

from hist_gp.model_frozen_gate import FrozenParentGate  # noqa: E402
from hist_gp.model_gp_fusion import HiSTGPFusion  # noqa: E402

GENES = json.loads(GENE_LIST_JSON.read_text())
FOLDS = ["71", "72", "73", "74", "83", "84", "85", "86"]
LEVELS = ("slide", "block16", "spatial")


def ckpt(kind, fold):
    hits = list((PURE / kind / "seed42" / f"patient{fold}").glob("**/best_model.pth"))
    if len(hits) != 1:
        raise SystemExit(f"{kind} patient {fold} checkpoints {len(hits)}")
    return hits[0]


def pack(patient, device):
    ct = torch.load(WORK / "features" / f"{patient}_ct.pt", map_location="cpu")
    gp = torch.load(WORK / "features" / f"{patient}_gp.pt", map_location="cpu")
    ct = ct.view(80, 64, 768).permute(2, 0, 1).unsqueeze(0).to(device)
    gp = gp.view(80, 64, 1536).permute(2, 0, 1).unsqueeze(0).to(device)
    return ct, gp


def save_mean(name, acc, patients, masks):
    out_dir = WORK / f"pred_{name}_seed42"
    out_dir.mkdir(parents=True, exist_ok=True)
    for patient in patients:
        pred = (acc[patient] / len(FOLDS)).astype(np.float32)
        tissue = masks[patient].astype(bool)
        slide = pred[:, tissue].mean(axis=1) if tissue.any() else np.full(pred.shape[0], np.nan)
        whole = pred.mean(axis=(1, 2))
        np.save(out_dir / f"{patient}_map.npy", pred)
        np.save(out_dir / f"{patient}_slide_mean.npy", slide.astype(np.float32))
        np.save(out_dir / f"{patient}_whole_mean.npy", whole.astype(np.float32))
        print(
            name, patient,
            "ALB", round(float(slide[GENES.index("ALB")]), 3),
            "COL1A1", round(float(slide[GENES.index("COL1A1")]), 3),
            flush=True,
        )
    (out_dir / "README_WEIGHTS.txt").write_text(
        f"{name}, seed 42, mean of eight Zenodo patient folds "
        "(71, 72, 73, 74, 83, 84, 85, 86). Not a selected best model. "
        "Values are log1p. slide_mean uses non-empty cells. "
        "whole_mean uses every cell in the 80x64 grid.\n"
    )


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    from keepgate_paths import TCGA_ROOT
    patients = sorted(p.name[:12] for p in TCGA_ROOT.glob("*.svs"))
    masks = {p: np.load(WORK / "masks" / f"{p}.npy") for p in patients}
    acc = {p: np.zeros((len(GENES), 80, 64), np.float64) for p in patients}
    with torch.no_grad():
        for fold in FOLDS:
            model = HiSTGPFusion(n_genes=len(GENES), fusion_mode="keep_gp", ct_proj_dim=256)
            model.load_state_dict(torch.load(ckpt("keep_gp", fold), map_location="cpu"))
            model.to(device).eval()
            for patient in patients:
                ct, gp = pack(patient, device)
                pred = model(ct, gp)[0].detach().cpu().numpy()
                acc[patient] += pred
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
            print("keep fold", fold, flush=True)
    save_mean("keep_gp", acc, patients, masks)

    hist_dir = WORK / "pred_hist_gp_seed42"
    keep_dir = WORK / "pred_keep_gp_seed42"
    half_dir = WORK / "pred_halfmix_seed42"
    half_dir.mkdir(parents=True, exist_ok=True)
    for patient in patients:
        pred = 0.5 * (
            np.load(hist_dir / f"{patient}_map.npy") + np.load(keep_dir / f"{patient}_map.npy")
        )
        tissue = masks[patient].astype(bool)
        np.save(half_dir / f"{patient}_map.npy", pred.astype(np.float32))
        np.save(half_dir / f"{patient}_slide_mean.npy", pred[:, tissue].mean(axis=1).astype(np.float32))
        np.save(half_dir / f"{patient}_whole_mean.npy", pred.mean(axis=(1, 2)).astype(np.float32))
    print("halfmix done", flush=True)

    for level in LEVELS:
        acc = {p: np.zeros((len(GENES), 80, 64), np.float64) for p in patients}
        gacc = {p: np.zeros((80, 64), np.float64) for p in patients}
        with torch.no_grad():
            for fold in FOLDS:
                model = FrozenParentGate(
                    n_genes=len(GENES),
                    gp_ckpt=str(ckpt("hist_gp", fold)),
                    keep_ckpt=str(ckpt("keep_gp", fold)),
                    gate_level=level,
                    pair="keep_gp",
                )
                model.load_state_dict(torch.load(ckpt(f"keepgate_{level}", fold), map_location="cpu"), strict=False)
                model.to(device).eval()
                for patient in patients:
                    ct, gp = pack(patient, device)
                    pred = model(ct, gp)[0].detach().cpu().numpy()
                    g = model.fusion.last_gate.detach().cpu().numpy()
                    acc[patient] += pred
                    gacc[patient] += np.broadcast_to(g.reshape(g.shape[-2:]), (80, 64))
                del model
                if device == "cuda":
                    torch.cuda.empty_cache()
                print(level, "fold", fold, flush=True)
        save_mean(f"keepgate_{level}", acc, patients, masks)
        gdir = WORK / f"pred_keepgate_{level}_seed42"
        for patient in patients:
            g = (gacc[patient] / len(FOLDS)).astype(np.float32)
            tissue = masks[patient].astype(bool)
            np.save(gdir / f"{patient}_g.npy", g)
            print(level, patient, "g_tissue", round(float(g[tissue].mean()), 3), flush=True)


if __name__ == "__main__":
    main()
