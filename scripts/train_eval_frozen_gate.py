#!/usr/bin/env python3
"""LOO: learn a gate over frozen HiST-GP + KeepGP fold checkpoints.

This is the selection the dualmix-from-scratch gate could not do:
each parent is the already-trained LOO model, and g only chooses between them.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import lr_scheduler
from tqdm import tqdm

_ROOT = os.path.dirname(os.path.abspath(__file__))
_HIST_SRC = os.path.join(_ROOT, "..", "HiST-main", "HiST-main", "src")
sys.path.insert(0, _HIST_SRC)
sys.path.insert(0, _ROOT)

from hist_gp.gene_dataset_fusion import GeneDatasetFusion  # noqa: E402
from hist_gp.model_frozen_gate import FrozenParentGate  # noqa: E402
from train_eval import (  # noqa: E402
    GRID_CELLS,
    HEST14,
    _cleanup_last_ckpt,
    _write_loo_summary,
    metrics_from_cor_df,
    pick_inner_val,
)
from train_eval_fusion import (  # noqa: E402
    collect_preds_gt_fusion,
    eval_holdout_pearson_fusion,
    eval_slide_fusion,
    load_dual_features,
    pooled_cor_metrics,
)
from util.seed import seed_torch  # noqa: E402


def _ckpt(loo_dir: str, slide: str) -> str:
    p = os.path.join(loo_dir, slide, "best_model.pth")
    if not os.path.isfile(p):
        raise FileNotFoundError(p)
    return p


def _pearson_map(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Mean per-gene Pearson on one (C,H,W) or (1,C,H,W) map."""
    if pred.dim() == 4:
        pred = pred[0]
        target = target[0]
    vals = []
    p = pred.detach().cpu().numpy()
    t = target.detach().cpu().numpy()
    for i in range(p.shape[0]):
        pi, ti = p[i].reshape(-1), t[i].reshape(-1)
        if np.std(pi) < 1e-12 or np.std(ti) < 1e-12:
            continue
        vals.append(float(np.corrcoef(pi, ti)[0, 1]))
    return float(np.mean(vals)) if vals else float("nan")


def run_fold(
    sample_list,
    ct_features,
    gp_features,
    gene_list,
    gene_dir,
    train_ids,
    val_id,
    gp_ckpt,
    keep_ckpt,
    out_dir,
    epochs,
    batch_size,
    seed,
    eval_every,
    gate_level,
    inner_val_id=None,
    pair="keep_gp",
    hist_ckpt=None,
    concat_ckpt=None,
):
    seed_torch(seed)
    fit_ids = [s for s in train_ids if s != inner_val_id] if inner_val_id else list(train_ids)
    train_idx = [sample_list.index(s) for s in fit_ids]
    val_i = sample_list.index(val_id)
    train_ds = GeneDatasetFusion(
        [sample_list[i] for i in train_idx],
        [ct_features[i] for i in train_idx],
        [gp_features[i] for i in train_idx],
        gene_dir,
        len(gene_list),
    )
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0
    )
    val_ds = GeneDatasetFusion(
        [sample_list[val_i]],
        [ct_features[val_i]],
        [gp_features[val_i]],
        gene_dir,
        len(gene_list),
    )
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)
    val_loaders = {val_id: val_loader}
    save_ids = [val_id]
    if inner_val_id:
        ii = sample_list.index(inner_val_id)
        inner_ds = GeneDatasetFusion(
            [sample_list[ii]],
            [ct_features[ii]],
            [gp_features[ii]],
            gene_dir,
            len(gene_list),
        )
        val_loaders[inner_val_id] = torch.utils.data.DataLoader(
            inner_ds, batch_size=1, shuffle=False, num_workers=0
        )
        save_ids = [inner_val_id]

    model = FrozenParentGate(
        n_genes=len(gene_list),
        gp_ckpt=gp_ckpt,
        keep_ckpt=keep_ckpt,
        hist_ckpt=hist_ckpt,
        concat_ckpt=concat_ckpt,
        gate_level=gate_level,
        pair=pair,
    ).cuda()
    opt = torch.optim.Adam(list(model.gate_parameters()), lr=1e-3, weight_decay=1e-4)
    sched = lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    crit = nn.MSELoss().cuda()

    os.makedirs(out_dir, exist_ok=True)
    best_pearson = float("-inf")
    best_path = os.path.join(out_dir, "best_model.pth")
    log = {
        "epoch": [],
        "loss": [],
        "gate": [],
        "val_pearson_mean": [],
    }
    t0 = time.time()
    epoch_eval_fn = lambda m, _ep: eval_holdout_pearson_fusion(m, val_loaders, save_ids, gene_list)

    print(
        f"Frozen gate mix: pair={pair} | fold={val_id} "
        f"level={gate_level} (parents frozen)"
        + (f" | inner_val={inner_val_id}" if inner_val_id else "")
    )
    with tqdm(total=epochs, desc="FrozenGate", bar_format="{l_bar}{bar} [ time left: {remaining} ]") as pbar:
        for epoch in range(epochs):
            model.train()
            losses, gates = [], []
            for (ct, gp), target, _ in train_loader:
                ct, gp, target = ct.cuda(), gp.cuda(), target.cuda()
                out = model(ct, gp)
                loss = crit(out, target)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss.detach()))
                g = model.fusion.gate_tensor
                gates.append(float(g.detach().mean()) if g is not None else 0.0)
            sched.step()
            ep_no = epoch + 1
            train_loss = float(np.mean(losses))
            train_g = float(np.mean(gates)) if gates else 0.0
            log["epoch"].append(ep_no)
            log["loss"].append(train_loss)
            log["gate"].append(train_g)

            if ep_no % eval_every == 0 or ep_no == epochs:
                pearson = epoch_eval_fn(model, ep_no)
                log["val_pearson_mean"].append(pearson)
                print("val_pearson_mean %.4f" % pearson)
                if pearson == pearson and pearson > best_pearson:
                    best_pearson = pearson
                    torch.save(
                        {k: v for k, v in model.state_dict().items() if k.startswith(("ct_proj", "gp_gate_proj", "gate_head"))},
                        best_path,
                    )
                    print("=> saved best_model.pth (%.4f)" % pearson)
            else:
                log["val_pearson_mean"].append(float("nan"))
            pd.DataFrame(log).to_csv(os.path.join(out_dir, "train_log.csv"), index=False)
            pbar.update(1)
            print(
                "Epoch [%d/%d] loss %.4f gate %.4f (%.1f min)"
                % (ep_no, epochs, train_loss, train_g, (time.time() - t0) / 60)
            )

    if os.path.isfile(best_path):
        gate_sd = torch.load(best_path, map_location="cuda")
        model.load_state_dict(gate_sd, strict=False)
        print("Loaded best gate: val pearson %.4f" % best_pearson)

    cor_dir = os.path.join(out_dir, "correlations")
    cor_df, gate_stats = eval_slide_fusion(gene_list, val_id, val_loader, model, cor_dir)
    row = metrics_from_cor_df(cor_df, GRID_CELLS, len(gene_list))
    if gate_stats:
        row.update(gate_stats)

    model.eval()
    with torch.no_grad():
        for (ct, gp), target, _ in val_loader:
            ct, gp, target = ct.cuda(), gp.cuda(), target
            _ = model(ct, gp)
            row["pearson_parent0"] = _pearson_map(model.last_y0, target)
            row["pearson_parent1"] = _pearson_map(model.last_y1, target)
            row["pearson_oracle"] = max(row["pearson_parent0"], row["pearson_parent1"])
            g = float(model.fusion.last_gate.mean())
            hard = model.last_y1 if g >= 0.5 else model.last_y0
            row["pearson_hard"] = _pearson_map(hard, target)
            if pair == "hist_concat":
                row["pearson_hist"] = row["pearson_parent0"]
                row["pearson_concat"] = row["pearson_parent1"]
                row["oracle_winner"] = "concat_proj" if row["pearson_parent1"] >= row["pearson_parent0"] else "hist"
            else:
                row["pearson_hist_gp"] = row["pearson_parent0"]
                row["pearson_keep_gp"] = row["pearson_parent1"]
                row["oracle_winner"] = "keep_gp" if row["pearson_parent1"] >= row["pearson_parent0"] else "hist_gp"

    results = {
        val_id: row,
        "all": row,
        "_meta": {
            "method": "FrozenParentGate",
            "seed": seed,
            "gate_level": gate_level,
            "pair": pair,
            "gate_mix": (
                "y=g*concat_proj_frozen+(1-g)*HiST_frozen"
                if pair == "hist_concat"
                else "y=g*KeepGP_frozen+(1-g)*HiSTGP_frozen"
            ),
            "gp_ckpt": os.path.abspath(gp_ckpt) if gp_ckpt else None,
            "keep_ckpt": os.path.abspath(keep_ckpt) if keep_ckpt else None,
            "hist_ckpt": os.path.abspath(hist_ckpt) if hist_ckpt else None,
            "concat_ckpt": os.path.abspath(concat_ckpt) if concat_ckpt else None,
            "train_ids": fit_ids,
            "val_ids": [val_id],
            "save_val_ids": save_ids,
            "checkpoint": "best gate by save_val Pearson",
        },
    }
    with open(os.path.join(out_dir, "best_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({k: v for k, v in results.items() if not k.startswith("_")}, indent=2))
    return results


def run_loo(
    sample_list,
    ct_features,
    gp_features,
    gene_list,
    gene_dir,
    gp_loo_dir,
    keep_loo_dir,
    out_dir,
    epochs,
    batch_size,
    seed,
    eval_every,
    gate_level,
    inner_val=False,
    pair="keep_gp",
    hist_loo_dir=None,
    concat_loo_dir=None,
):
    os.makedirs(out_dir, exist_ok=True)
    per_sample = {}
    method = "FrozenParentGate"
    protocol = (
        "LOO frozen gate: 12 train / 1 inner-val save_best / 1 test"
        if inner_val
        else "LOO 13 train / 1 test, save_best by val Pearson"
    )
    print(f"{method} LOO: {len(sample_list)} folds, {epochs} epochs, seed={seed} level={gate_level}")
    for val_id in sample_list:
        fold_dir = os.path.join(out_dir, val_id)
        fold_json = os.path.join(fold_dir, "best_results.json")
        if os.path.isfile(fold_json):
            fold = json.load(open(fold_json))
            per_sample[val_id] = fold[val_id]
            print(f"[skip] {val_id} pearson={per_sample[val_id]['pearson_mean']:.4f}")
            _write_loo_summary(
                out_dir, sample_list, per_sample, gene_list, epochs, eval_every, seed, method, protocol
            )
            continue
        train_pool = [s for s in sample_list if s != val_id]
        inner_id = pick_inner_val(train_pool) if inner_val else None
        print(
            f"\n===== LOO fold {val_id} | train {len(train_pool) if not inner_val else len(train_pool)-1}"
            + (f" | inner_val {inner_id}" if inner_id else "")
            + " ====="
        )
        fold = run_fold(
            sample_list,
            ct_features,
            gp_features,
            gene_list,
            gene_dir,
            train_pool,
            val_id,
            _ckpt(gp_loo_dir, val_id) if pair == "keep_gp" else None,
            _ckpt(keep_loo_dir, val_id) if pair == "keep_gp" else None,
            fold_dir,
            epochs,
            batch_size,
            seed,
            eval_every,
            gate_level,
            inner_val_id=inner_id,
            pair=pair,
            hist_ckpt=_ckpt(hist_loo_dir, val_id) if pair == "hist_concat" else None,
            concat_ckpt=_ckpt(concat_loo_dir, val_id) if pair == "hist_concat" else None,
        )
        per_sample[val_id] = fold[val_id]
        _cleanup_last_ckpt(fold_dir, epochs)
        results, _ = _write_loo_summary(
            out_dir, sample_list, per_sample, gene_list, epochs, eval_every, seed, method, protocol
        )
        print(
            f"[{len(per_sample)}/{len(sample_list)}] {val_id}={per_sample[val_id]['pearson_mean']:.4f} "
            f"p0={per_sample[val_id].get('pearson_parent0', float('nan')):.4f} "
            f"p1={per_sample[val_id].get('pearson_parent1', float('nan')):.4f} "
            f"oracle={per_sample[val_id].get('pearson_oracle', float('nan')):.4f} "
            f"g={per_sample[val_id].get('gate_mean', float('nan')):.3f} "
            f"running_mean={results['all']['pearson_mean']:.4f}"
        )
    results, out_json = _write_loo_summary(
        out_dir, sample_list, per_sample, gene_list, epochs, eval_every, seed, method, protocol
    )
    print("Saved:", out_json)
    return results


def main():
    ap = argparse.ArgumentParser(description="Frozen HiST-GP + KeepGP gate LOO")
    ap.add_argument("--ct-root", default=os.path.join(_ROOT, "..", "HiST-main", "HiST-main", "output", "hest_hist"))
    ap.add_argument("--gp-root", default=os.path.join(_ROOT, "output", "hest_hist_gp"))
    ap.add_argument("--pair", choices=["keep_gp", "hist_concat"], default="keep_gp")
    ap.add_argument("--gp-loo-dir", default=os.path.join(_ROOT, "output", "hist_gp_runs", "loo_seed42"))
    ap.add_argument("--keep-loo-dir", default=os.path.join(_ROOT, "output", "hist_gp_fusion_keep_gp_runs", "loo_seed42"))
    ap.add_argument(
        "--hist-loo-dir",
        default=os.path.join(_ROOT, "..", "HiST-main", "HiST-main", "output", "hest_hist_runs", "loo_pearson_seed42"),
    )
    ap.add_argument(
        "--concat-loo-dir",
        default=os.path.join(_ROOT, "output", "hist_gp_fusion_runs", "loo_seed42"),
    )
    ap.add_argument("--out-dir", default=os.path.join(_ROOT, "output", "frozen_parent_gate_runs", "loo_slide_seed42"))
    ap.add_argument("--sample-list", default=None)
    ap.add_argument("--gate-level", choices=["slide", "spatial"], default="slide")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument(
        "--loo-inner-val",
        action="store_true",
        help="save_best on one training slide; evaluate the LOO test slide once",
    )
    args = ap.parse_args()

    gene_dir = os.path.join(args.gp_root, "gene_maps")
    with open(os.path.join(args.gp_root, "gene_list.json")) as f:
        gene_list = json.load(f)
    if args.sample_list:
        with open(args.sample_list) as f:
            sample_ids = [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    else:
        sample_ids = list(HEST14)
    sample_list, ct_feat, gp_feat = load_dual_features(args.ct_root, args.gp_root, sample_ids)
    mix = (
        "y=g*concat_proj_frozen+(1-g)*HiST_frozen"
        if args.pair == "hist_concat"
        else "y=g*KeepGP_frozen+(1-g)*HiSTGP_frozen"
    )
    print(f"FrozenParentGate: {len(sample_list)} samples | pair={args.pair} | mix={mix}")
    run_loo(
        sample_list,
        ct_feat,
        gp_feat,
        gene_list,
        gene_dir,
        args.gp_loo_dir,
        args.keep_loo_dir,
        args.out_dir,
        args.epochs,
        args.batch_size,
        args.seed,
        args.eval_every,
        args.gate_level,
        inner_val=args.loo_inner_val,
        pair=args.pair,
        hist_loo_dir=args.hist_loo_dir,
        concat_loo_dir=args.concat_loo_dir,
    )


if __name__ == "__main__":
    main()
