#!/usr/bin/env python3
"""KeepGate on the patient-pure parents.

The validation patient is the same whole patient used for the parents.
Slide, 16x16 block, and per-cell gates share those frozen parents.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.optim import lr_scheduler

import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from keepgate_paths import PURE_OUT as OUT, ZENODO_GP, ZENODO_CT
from hist_gp.model_frozen_gate import FrozenParentGate
from run_zenodo_patient_pure import ORDER, PATIENTS, SLIDES, split_of
from train_eval import GRID_CELLS, metrics_from_cor_df
from train_eval_frozen_gate import _pearson_map
from train_eval_fusion import eval_holdout_pearson_fusion, eval_slide_fusion, load_dual_features
from util.seed import seed_torch


def parent_ckpt(model: str, seed: int, patient: str) -> str:
    pat = os.path.join(str(OUT), model, f"seed{seed}", f"patient{patient}")
    hits = sorted(glob.glob(os.path.join(pat, "**", "best_model.pth"), recursive=True))
    if len(hits) != 1:
        raise FileNotFoundError(f"{model} seed {seed} patient {patient}: {hits}")
    return hits[0]


def one_loader(sample_list, ct, gp, gene_dir, n_genes, sid):
    from hist_gp.gene_dataset_fusion import GeneDatasetFusion

    i = sample_list.index(sid)
    ds = GeneDatasetFusion([sid], [ct[i]], [gp[i]], gene_dir, n_genes)
    return torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)


def train_patient(sample_list, ct, gp, genes, gene_dir, patient, seed, epochs, level, out_dir):
    fold_json = os.path.join(out_dir, "best_results.json")
    if os.path.isfile(fold_json):
        print(f"[skip] {level} seed {seed} patient {patient}")
        return json.load(open(fold_json))

    spec = split_of(patient)
    test_ids = spec["test_slides"]
    val_ids = spec["val_slides"]
    fit_ids = spec["train_slides"]
    os.makedirs(out_dir, exist_ok=True)
    print(
        f"{level} seed {seed} patient {patient} train {len(fit_ids)} "
        f"val {spec['val_patient']} {val_ids} test {test_ids}"
    )

    seed_torch(seed)
    from hist_gp.gene_dataset_fusion import GeneDatasetFusion

    train_idx = [sample_list.index(s) for s in fit_ids]
    train_ds = GeneDatasetFusion(
        [sample_list[i] for i in train_idx],
        [ct[i] for i in train_idx],
        [gp[i] for i in train_idx],
        gene_dir,
        len(genes),
    )
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=0)
    ckpt_loaders = {
        sid: one_loader(sample_list, ct, gp, gene_dir, len(genes), sid) for sid in val_ids
    }
    model = FrozenParentGate(
        n_genes=len(genes),
        gp_ckpt=parent_ckpt("hist_gp", seed, patient),
        keep_ckpt=parent_ckpt("keep_gp", seed, patient),
        gate_level=level,
        pair="keep_gp",
    ).cuda()
    opt = torch.optim.Adam(list(model.gate_parameters()), lr=1e-3, weight_decay=1e-4)
    sched = lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    crit = nn.MSELoss().cuda()
    best = float("-inf")
    best_path = os.path.join(out_dir, "best_model.pth")
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        losses = []
        for (ct_b, gp_b), target, _ in train_loader:
            ct_b, gp_b, target = ct_b.cuda(), gp_b.cuda(), target.cuda()
            out = model(ct_b, gp_b)
            loss = crit(out, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        sched.step()
        ep = epoch + 1
        pear = None
        if ep % 5 == 0 or ep == epochs:
            pear = eval_holdout_pearson_fusion(model, ckpt_loaders, val_ids, genes)
            if pear == pear and pear > best:
                best = pear
                torch.save(
                    {
                        k: v
                        for k, v in model.state_dict().items()
                        if k.startswith(("ct_proj", "gp_gate_proj", "gate_head"))
                    },
                    best_path,
                )
        print(
            f"  epoch {ep}/{epochs} loss {np.mean(losses):.4f}"
            + (f" ckpt_pearson {pear:.4f}" if pear is not None else "")
            + f" ({(time.time() - t0) / 60:.1f} min)"
        )
    gate_sd = torch.load(best_path, map_location="cuda")
    model.load_state_dict(gate_sd, strict=False)

    slides = {}
    cor_dir = os.path.join(out_dir, "correlations")
    for sid in test_ids:
        loader = one_loader(sample_list, ct, gp, gene_dir, len(genes), sid)
        cor_df, gate_stats = eval_slide_fusion(genes, sid, loader, model, cor_dir)
        row = metrics_from_cor_df(cor_df, GRID_CELLS, len(genes))
        if gate_stats:
            row.update(gate_stats)
        model.eval()
        with torch.no_grad():
            for (ct_b, gp_b), target, _ in loader:
                ct_b, gp_b = ct_b.cuda(), gp_b.cuda()
                _ = model(ct_b, gp_b)
                row["pearson_hist_gp"] = _pearson_map(model.last_y0, target)
                row["pearson_keep_gp"] = _pearson_map(model.last_y1, target)
                row["pearson_oracle"] = max(row["pearson_hist_gp"], row["pearson_keep_gp"])
                row["gate_mean"] = float(model.fusion.last_gate.mean())
        slides[sid] = row
        print(f"  {sid} gate {row['pearson_mean']:.4f} oracle {row['pearson_oracle']:.4f} g {row['gate_mean']:.3f}")

    patient_pear = float(np.mean([slides[s]["pearson_mean"] for s in test_ids]))
    results = {
        "patient": patient,
        "pearson_mean": patient_pear,
        "val_patient": spec["val_patient"],
        "val_slides": val_ids,
        "checkpoint_pearson": best,
        "test_ids": test_ids,
        "slides": slides,
        "_meta": {
            "method": "FrozenParentGate",
            "gate_level": level,
            "protocol": "patient-pure LOO; val patient fully removed from training; parents frozen",
            "seed": seed,
            "epochs": epochs,
        },
    }
    with open(fold_json, "w") as f:
        json.dump(results, f, indent=2)
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--level", choices=["slide", "spatial", "block16"], required=True)
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()
    gp_root = str(ZENODO_GP)
    ct_root = str(ZENODO_CT)
    gene_json = os.path.join(gp_root, "gene_list.json")
    if not os.path.isfile(gene_json):
        from keepgate_paths import GENE_LIST_JSON
        gene_json = str(GENE_LIST_JSON)
    with open(gene_json) as f:
        genes = json.load(f)
    sample_list, ct, gp = load_dual_features(ct_root, gp_root, SLIDES)
    if sample_list != SLIDES:
        raise SystemExit(f"feature list {sample_list} != {SLIDES}")
    gene_dir = os.path.join(gp_root, "gene_maps")
    per = {}
    for patient in ORDER:
        out = os.path.join(str(OUT), f"keepgate_{args.level}", f"seed{args.seed}", f"patient{patient}")
        per[patient] = train_patient(
            sample_list, ct, gp, genes, gene_dir, patient, args.seed, args.epochs, args.level, out
        )
    vals = [per[p]["pearson_mean"] for p in ORDER]
    summary = {
        "seed": args.seed,
        "level": args.level,
        "pearson_mean": float(np.mean(vals)),
        "per_patient": {p: per[p]["pearson_mean"] for p in ORDER},
    }
    dest = os.path.join(str(OUT), f"keepgate_{args.level}", f"seed{args.seed}_summary.json")
    with open(dest, "w") as f:
        json.dump(summary, f, indent=2)
    print("SEED", args.seed, args.level, "mean", round(summary["pearson_mean"], 4), [round(v, 4) for v in vals])


if __name__ == "__main__":
    main()
