#!/usr/bin/env python3
"""
HiST-GP 训练/评估: GigaPath (1536-d) 网格特征 + HiST CMUNet → 2000 基因图

与 HiST baseline (CTransPath 768-d) 相同 holdout: NCBI832, NCBI833
目标: pooled Pearson ≥ 0.50 (baseline ≈ 0.464)

前置: python prepare_hist_gp.py
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from tqdm import tqdm

_ROOT = os.path.dirname(os.path.abspath(__file__))
_HIST_SRC = os.path.join(_ROOT, "..", "HiST-main", "HiST-main", "src")
sys.path.insert(0, _HIST_SRC)
sys.path.insert(0, _ROOT)

from hist_gp import FEAT_DIM  # noqa: E402
from hist_gp.gene_dataset import GeneDatasetNpy  # noqa: E402
from PredictionModule.metrics import calculate_correlations  # noqa: E402
from PredictionModule.solver import GeneSolver  # noqa: E402
from util.seed import seed_torch  # noqa: E402

HEST14 = [
    "NCBI642", "NCBI643", "NCBI672", "NCBI673", "NCBI674", "NCBI675",
    "NCBI826", "NCBI827", "NCBI828", "NCBI829", "NCBI830", "NCBI831", "NCBI832", "NCBI833",
]
GRID_CELLS = 80 * 64
MIN_TILES = GRID_CELLS


def load_feature_dict(data_root: str, sample_list: list) -> tuple:
    dict_path = os.path.join(data_root, "features", "features_by_sample.pkl")
    legacy_path = os.path.join(data_root, "features", "all_sample_features.pkl")
    gene_dir = os.path.join(data_root, "gene_maps")
    tile_root = os.path.join(data_root, "tile")

    def _ready(sid: str) -> bool:
        tdir = os.path.join(tile_root, sid)
        return (
            os.path.isfile(os.path.join(gene_dir, f"{sid}.npy"))
            and os.path.isdir(tdir)
            and len([f for f in os.listdir(tdir) if f.lower().endswith((".jpg", ".jpeg"))]) >= MIN_TILES
        )

    if os.path.isfile(dict_path):
        with open(dict_path, "rb") as f:
            raw = pickle.load(f)
        if isinstance(raw, dict):
            ready = [s for s in sample_list if s in raw and _ready(s)]
            return ready, [raw[s] for s in ready]

    if os.path.isfile(legacy_path):
        with open(legacy_path, "rb") as f:
            raw = pickle.load(f)
        list_path = os.path.join(data_root, "sample_list.json")
        if isinstance(raw, list) and os.path.isfile(list_path):
            ids = json.load(open(list_path))
            if len(ids) == len(raw):
                d = {ids[i]: raw[i] for i in range(len(ids))}
                ready = [s for s in sample_list if s in d and _ready(s)]
                return ready, [d[s] for s in ready]
        raise RuntimeError(f"特征文件 {legacy_path} 与样本列表不匹配，请重新 prepare_hist_gp.py")

    raise FileNotFoundError(
        f"未找到 GigaPath 特征。请先运行:\n  python prepare_hist_gp.py\n  期望: {dict_path}"
    )


def _safe_mean(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.mean(x)) if len(x) else float("nan")


def _safe_std(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.std(x)) if len(x) else float("nan")


def metrics_from_cor_df(cor_df: pd.DataFrame, n_cells: int, n_genes: int) -> dict:
    p = cor_df["Pearson_Correlation"].astype(float).values
    s = cor_df["Spearman_Correlation"].astype(float).values
    return {
        "pearson_mean": _safe_mean(p),
        "pearson_std": _safe_std(p),
        "spearman_mean": _safe_mean(s),
        "spearman_std": _safe_std(s),
        "n_spots": n_cells,
        "n_genes_eval": n_genes,
    }


def collect_preds_gt(gene_list, val_loader, model):
    device = next(model.parameters()).device
    model.eval()
    preds_all, gts_all = [], []
    with torch.no_grad():
        for img, target, _ in val_loader:
            img = img.to(device)
            out = model(img)
            preds_all.append(out.cpu())
            gts_all.append(target.cpu())
    return torch.cat(preds_all, dim=0), torch.cat(gts_all, dim=0)


def pooled_cor_metrics(gene_list, pred_tensor, gt_tensor, n_cells: int) -> dict:
    pearsons, spearmans = [], []
    for n in range(len(gene_list)):
        p = pred_tensor[:, n, :, :].reshape(-1).numpy()
        t = gt_tensor[:, n, :, :].reshape(-1).numpy()
        if np.std(p) < 1e-12 or np.std(t) < 1e-12:
            pearsons.append(np.nan)
            spearmans.append(np.nan)
            continue
        pearsons.append(float(pearsonr(p, t)[0]))
        spearmans.append(float(spearmanr(p, t)[0]))
    pearsons = np.asarray(pearsons, dtype=float)
    spearmans = np.asarray(spearmans, dtype=float)
    return {
        "pearson_mean": _safe_mean(pearsons),
        "pearson_std": _safe_std(pearsons),
        "spearman_mean": _safe_mean(spearmans),
        "spearman_std": _safe_std(spearmans),
        "n_spots": n_cells,
        "n_genes_eval": len(gene_list),
    }


def eval_holdout_pearson(model, val_loaders, val_ids, gene_list):
    pred_list, gt_list = [], []
    for vid in val_ids:
        p, t = collect_preds_gt(gene_list, val_loaders[vid], model)
        pred_list.append(p)
        gt_list.append(t)
    pred_cat = torch.cat(pred_list, dim=0)
    gt_cat = torch.cat(gt_list, dim=0)
    return pooled_cor_metrics(gene_list, pred_cat, gt_cat, GRID_CELLS * len(val_ids))["pearson_mean"]


def _cleanup_last_ckpt(run_dir: str, epochs: int) -> None:
    last_p = os.path.join(run_dir, f"{epochs}_model.pth")
    if os.path.isfile(last_p):
        os.remove(last_p)


def pick_inner_val(train_ids):
    """Deterministic inner validation slide: lexicographically last of the LOO train pool."""
    if not train_ids:
        raise ValueError("empty train_ids")
    return sorted(train_ids)[-1]


def run_holdout(
    sample_list,
    all_features,
    gene_list,
    gene_dir,
    train_ids,
    val_ids,
    out_dir,
    epochs,
    batch_size,
    seed,
    eval_every=5,
    run_dir=None,
    save_val_ids=None,
):
    seed_torch(seed)
    if save_val_ids is None:
        save_val_ids = list(val_ids)
    train_idx = [sample_list.index(s) for s in train_ids]
    report_ids = list(dict.fromkeys(list(val_ids) + list(save_val_ids)))
    val_idx = [sample_list.index(s) for s in report_ids]

    train_ds = GeneDatasetNpy(
        [sample_list[i] for i in train_idx],
        [all_features[i] for i in train_idx],
        gene_dir,
        len(gene_list),
    )
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)

    solver = GeneSolver(
        seed=seed, img_ch=FEAT_DIM, epochs=epochs, verbose=True, save_best_by_val=True
    )
    if run_dir is None:
        run_dir = os.path.join(out_dir, datetime.now().strftime("%Y%m%d%H%M"))
    os.makedirs(run_dir, exist_ok=True)

    val_loaders = {}
    for vi in val_idx:
        vds = GeneDatasetNpy(
            [sample_list[vi]],
            [all_features[vi]],
            gene_dir,
            len(gene_list),
        )
        val_loaders[sample_list[vi]] = torch.utils.data.DataLoader(vds, batch_size=1, shuffle=False, num_workers=0)

    epoch_eval_fn = lambda m, _ep: eval_holdout_pearson(m, val_loaders, save_val_ids, gene_list)
    model = solver._fit_all(
        train_loader,
        gene_list,
        run_dir,
        epoch_eval_fn=epoch_eval_fn,
        eval_every=eval_every,
    )

    results = {}
    cor_dir = os.path.join(run_dir, "correlations")
    pred_list, gt_list = [], []
    for vid in val_ids:
        vloader = val_loaders[vid]
        cor_df = calculate_correlations(gene_list, vid, vloader, model, cor_dir)
        results[vid] = metrics_from_cor_df(cor_df, GRID_CELLS, len(gene_list))
        p, t = collect_preds_gt(gene_list, vloader, model)
        pred_list.append(p)
        gt_list.append(t)

    pred_cat = torch.cat(pred_list, dim=0)
    gt_cat = torch.cat(gt_list, dim=0)
    results["all"] = pooled_cor_metrics(gene_list, pred_cat, gt_cat, GRID_CELLS * len(val_ids))

    for n in [200, 500, 1000, 2000]:
        if n <= len(gene_list):
            sub_genes = gene_list[:n]
            results[f"all_{n}"] = pooled_cor_metrics(
                sub_genes, pred_cat[:, :n], gt_cat[:, :n], GRID_CELLS * len(val_ids)
            )

    meta = {
        "method": "HiST-GP",
        "encoder": "GigaPath-vit_giant_patch14_dinov2",
        "feat_dim": FEAT_DIM,
        "decoder": "HiST-CMUNet",
        "train_ids": train_ids,
        "val_ids": val_ids,
        "save_val_ids": save_val_ids,
        "checkpoint": "best_model.pth by save_val Pearson",
    }
    results["_meta"] = meta

    out_json = os.path.join(run_dir, "best_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({k: v for k, v in results.items() if not k.startswith("_")}, indent=2))
    print("Saved:", out_json)
    return results


def _write_loo_summary(
    run_dir, sample_list, per_sample, gene_list, epochs, eval_every, seed, method, protocol=None
):
    pearson_means = [per_sample[s]["pearson_mean"] for s in sample_list if s in per_sample]
    results = {
        "all": {
            "pearson_mean": _safe_mean(pearson_means),
            "pearson_std": _safe_std(pearson_means),
            "n_spots": GRID_CELLS * len(per_sample),
            "n_genes_eval": len(gene_list),
            "n_folds_done": len(per_sample),
            "n_folds_total": len(sample_list),
            "aggregation": "mean of per-slide Pearson (equal slide weight)",
        },
        **per_sample,
        "_meta": {
            "method": method,
            "protocol": protocol
            or "LOO 13 train / 1 test, save_best by val Pearson",
            "epochs": epochs,
            "eval_every": eval_every,
            "seed": seed,
            "sample_list": sample_list,
            "done": [s for s in sample_list if s in per_sample],
        },
    }
    out_json = os.path.join(run_dir, "best_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    return results, out_json


def run_loo(
    sample_list,
    all_features,
    gene_list,
    gene_dir,
    out_dir,
    epochs,
    batch_size,
    seed,
    eval_every=5,
    inner_val=False,
):
    os.makedirs(out_dir, exist_ok=True)
    per_sample = {}
    protocol = (
        "LOO 12 train / 1 inner-val save_best / 1 test (test unused for checkpoint)"
        if inner_val
        else "LOO 13 train / 1 test, save_best by val Pearson"
    )
    print(f"HiST-GP LOO: {len(sample_list)} folds, {epochs} epochs, seed={seed}")
    print("Folds:", sample_list)
    if inner_val:
        print("save_best: inner validation slide, not the LOO test slide")
    for val_id in sample_list:
        fold_dir = os.path.join(out_dir, val_id)
        fold_json = os.path.join(fold_dir, "best_results.json")
        if os.path.isfile(fold_json):
            fold = json.load(open(fold_json))
            per_sample[val_id] = fold[val_id]
            print(f"[skip] {val_id} pearson={per_sample[val_id]['pearson_mean']:.4f}")
            _write_loo_summary(
                out_dir, sample_list, per_sample, gene_list, epochs, eval_every, seed, "HiST-GP", protocol
            )
            continue
        train_pool = [s for s in sample_list if s != val_id]
        save_val_ids = None
        train_ids = train_pool
        if inner_val:
            inner = pick_inner_val(train_pool)
            train_ids = [s for s in train_pool if s != inner]
            save_val_ids = [inner]
            print(f"\n===== LOO fold {val_id} | train {len(train_ids)} | inner_val {inner} =====")
        else:
            print(f"\n===== LOO fold {val_id} | train {len(train_ids)} =====")
        fold = run_holdout(
            sample_list,
            all_features,
            gene_list,
            gene_dir,
            train_ids,
            [val_id],
            out_dir,
            epochs,
            batch_size,
            seed,
            eval_every=eval_every,
            run_dir=fold_dir,
            save_val_ids=save_val_ids,
        )
        per_sample[val_id] = fold[val_id]
        _cleanup_last_ckpt(fold_dir, epochs)
        results, out_json = _write_loo_summary(
            out_dir, sample_list, per_sample, gene_list, epochs, eval_every, seed, "HiST-GP", protocol
        )
        print(
            f"[{len(per_sample)}/{len(sample_list)}] {val_id}={per_sample[val_id]['pearson_mean']:.4f} "
            f"running_mean={results['all']['pearson_mean']:.4f}"
        )

    results, out_json = _write_loo_summary(
        out_dir, sample_list, per_sample, gene_list, epochs, eval_every, seed, "HiST-GP", protocol
    )
    print(json.dumps({k: v for k, v in results.items() if not k.startswith("_")}, indent=2))
    print("Saved:", out_json)
    return results


def main():
    ap = argparse.ArgumentParser(description="HiST-GP train/eval (GigaPath + HiST CMUNet)")
    ap.add_argument("--data-root", default=os.path.join(_ROOT, "output", "hest_hist_gp"))
    ap.add_argument("--mode", choices=["holdout", "loo"], default="holdout")
    ap.add_argument("--val-file", default="")
    ap.add_argument("--out-dir", default=os.path.join(_ROOT, "output", "hist_gp_runs"))
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument(
        "--loo-inner-val",
        action="store_true",
        help="LOO: save_best on one training slide, evaluate the left-out test slide once",
    )
    ap.add_argument("--samples", nargs="*", default=None)
    ap.add_argument("--sample-list", default=None)
    ap.add_argument(
        "--save-val-file",
        default=None,
        help="slides used only to pick the epoch; removed from training and from the reported test",
    )
    args = ap.parse_args()

    if args.sample_list:
        with open(args.sample_list) as f:
            sample_ids = [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    elif args.samples:
        sample_ids = list(args.samples)
    elif os.path.isfile(os.path.join(args.data_root, "sample_list.json")):
        with open(os.path.join(args.data_root, "sample_list.json")) as f:
            sample_ids = json.load(f)
    else:
        sample_ids = list(HEST14)

    gene_dir = os.path.join(args.data_root, "gene_maps")
    gene_list_path = os.path.join(args.data_root, "gene_list.json")
    if not os.path.isfile(gene_list_path):
        raise FileNotFoundError(f"Run prepare_hist_gp.py first. Missing {gene_list_path}")
    with open(gene_list_path) as f:
        gene_list = json.load(f)

    sample_list, all_features = load_feature_dict(args.data_root, sample_ids)
    if len(sample_list) < 3:
        raise RuntimeError(f"仅 {len(sample_list)} 个样本有 GigaPath 特征，请先 prepare_hist_gp.py")
    print(f"HiST-GP: {len(sample_list)} samples, feat_dim={FEAT_DIM}")

    if args.mode == "loo":
        run_loo(
            sample_list,
            all_features,
            gene_list,
            gene_dir,
            args.out_dir,
            args.epochs,
            args.batch_size,
            args.seed,
            eval_every=args.eval_every,
            inner_val=args.loo_inner_val,
        )
        return

    with open(args.val_file) as f:
        val_ids = [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    val_ids = [v for v in val_ids if v in sample_list]
    save_val_ids = None
    if args.save_val_file:
        with open(args.save_val_file) as f:
            save_val_ids = [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
        missing = [s for s in save_val_ids if s not in sample_list]
        if missing:
            raise SystemExit(f"save-val slides missing from sample list: {missing}")
    held_out = set(val_ids) | set(save_val_ids or [])
    train_ids = [s for s in sample_list if s not in held_out]
    print("Train:", train_ids)
    print("Checkpoint:", save_val_ids or val_ids)
    print("Val (test):", val_ids)

    run_holdout(
        sample_list,
        all_features,
        gene_list,
        gene_dir,
        train_ids,
        val_ids,
        args.out_dir,
        args.epochs,
        args.batch_size,
        args.seed,
        eval_every=args.eval_every,
        save_val_ids=save_val_ids,
    )


if __name__ == "__main__":
    main()
