#!/usr/bin/env python3
"""Virtual expression on the TCGA pilot from existing HiST-GP weights.

Uses seed 42 and all eight Zenodo patient folds. Each fold was trained
with one Zenodo patient held out. The saved map is the mean of those
eight forwards. This is not a selected best model. Seeds 43 and 44 are
not included. Empty cells stay in the grid the decoder sees, and are
left out of the slide average.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from keepgate_paths import KEEPGATE_ROOT as ROOT, HIST_SRC, PURE_OUT, TCGA_WORK as WORK, GENE_LIST_JSON
sys.path[:0] = [str(ROOT), str(HIST_SRC)]

from PredictionModule.model import CMUNet  # noqa: E402

CKPT = PURE_OUT / "hist_gp" / "seed42"
GENES = json.loads(GENE_LIST_JSON.read_text())
FOLDS = ["71", "72", "73", "74", "83", "84", "85", "86"]


def one_ckpt(patient):
    hits = list((CKPT / f"patient{patient}").glob("**/best_model.pth"))
    if len(hits) != 1:
        raise SystemExit(f"patient {patient} checkpoints {len(hits)}")
    return hits[0]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    patients = sorted(p.name for p in (WORK / "tiles").iterdir() if p.is_dir())
    out_dir = WORK / "pred_hist_gp_seed42"
    out_dir.mkdir(parents=True, exist_ok=True)
    models = []
    for fold in FOLDS:
        model = CMUNet(img_ch=1536, output_ch=len(GENES), l=7, k=7)
        model.load_state_dict(torch.load(one_ckpt(fold), map_location="cpu"))
        models.append(model.to(device).eval())
    with torch.no_grad():
        for patient in patients:
            feat_path = WORK / "features" / f"{patient}_gp.pt"
            if not feat_path.exists():
                raise SystemExit(f"missing {feat_path}")
            mask = np.load(WORK / "masks" / f"{patient}.npy")
            x = torch.load(feat_path, map_location="cpu")
            x = x.view(80, 64, 1536).permute(2, 0, 1).unsqueeze(0).to(device)
            preds = [model(x)[0].detach().cpu().numpy() for model in models]
            pred = np.mean(preds, axis=0)
            tissue = mask.astype(bool)
            slide = pred[:, tissue].mean(axis=1) if tissue.any() else np.full(len(GENES), np.nan)
            np.save(out_dir / f"{patient}_map.npy", pred.astype(np.float32))
            np.save(out_dir / f"{patient}_slide_mean.npy", slide.astype(np.float32))
            meta = json.loads((WORK / "meta" / f"{patient}.json").read_text())
            print(
                patient,
                "tissue", int(tissue.sum()),
                "ALB", round(float(slide[GENES.index("ALB")]), 3),
                "COL1A1", round(float(slide[GENES.index("COL1A1")]), 3),
                "GPC3", round(float(slide[GENES.index("GPC3")]), 3),
                "cell_um", [round(v, 1) for v in meta["cell_um"]],
                flush=True,
            )
    (out_dir / "README_WEIGHTS.txt").write_text(
        "HiST-GP seed 42, mean of eight Zenodo patient folds "
        "(held-out patients 71, 72, 73, 74, 83, 84, 85, 86). "
        "Not a selected best model. Seeds 43 and 44 were not run. "
        "Values are log1p, the training scale. "
        "Slide mean uses non-empty cells only.\n"
    )
    print("wrote", out_dir, flush=True)


if __name__ == "__main__":
    main()
