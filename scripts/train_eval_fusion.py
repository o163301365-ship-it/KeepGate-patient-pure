#!/usr/bin/env python3
"""
HiST-GP-Fusion: CTransPath + GigaPath → CMUNet

默认 concat_proj（GP 1536→256 + CT 768）；
keep_gp：GP 1536 恒等 + CT 768→ct_proj_dim；
keep_gp_gate：g·CMUNet_1792(CT⊕GP) + (1-g)·CMUNet_1536(GP)，g=0 即单 GP 解码器；
可选旧 gate（压维混合）。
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

_ROOT = os.path.dirname(os.path.abspath(__file__))
_HIST_SRC = os.path.join(_ROOT, "..", "HiST-main", "HiST-main", "src")
_DEFAULT_CT_FEAT = os.path.join(_ROOT, "..", "HiST-main", "HiST-main", "output", "hest_hist")
_DEFAULT_GP_FEAT = os.path.join(_ROOT, "output", "hest_hist_gp")

sys.path.insert(0, _HIST_SRC)
sys.path.insert(0, _ROOT)

from hist_gp.gene_dataset_fusion import GeneDatasetFusion  # noqa: E402
from hist_gp.gene_dataset_fusion_spot import GeneDatasetFusionSpot, collate_fusion_spot  # noqa: E402
from hist_gp.spot_supervision import build_spot_caches  # noqa: E402
from hist_gp.svg_gene_weights import build_gene_weight_vector, save_svg_meta  # noqa: E402
from hist_gp.model_gp_fusion import fusion_in_ch  # noqa: E402
from hist_gp.solver_fusion import GeneSolverFusion  # noqa: E402
from PredictionModule.metrics import calculate_correlations  # noqa: E402
from util.seed import seed_torch  # noqa: E402

from train_eval import (  # noqa: E402
    GRID_CELLS,
    HEST14,
    _cleanup_last_ckpt,
    _safe_mean,
    _safe_std,
    _write_loo_summary,
    metrics_from_cor_df,
    pick_inner_val,
    pooled_cor_metrics,
)

GRID_ROW, GRID_COL = 80, 64
MIN_TILES = GRID_CELLS
REGION_SCORES = {
    "Hepatocyte": ["ALB", "HP", "FGB", "FGA", "FGG", "ARG1", "ASS1", "CYP2E1"],
    "Tumor": ["GPC3", "GLUL", "SPINK1"],
    "Stroma": ["COL1A1", "COL1A2", "ACTA2", "TAGLN", "BGN", "COL3A1"],
    "T cell": ["CD3D", "CD3E", "CD8A", "GZMA", "PRF1", "NKG7"],
    "Myeloid": ["CD68", "CD163", "TREM2", "C1QA", "MRC1", "LYZ"],
}


def load_dual_features(ct_root: str, gp_root: str, sample_ids: list) -> tuple:
    """加载成对的 CTransPath / GigaPath 特征。"""
    ct_path = os.path.join(ct_root, "features", "features_by_sample.pkl")
    gp_path = os.path.join(gp_root, "features", "features_by_sample.pkl")
    gene_dir_gp = os.path.join(gp_root, "gene_maps")
    tile_root = os.path.join(gp_root, "tile")

    with open(ct_path, "rb") as f:
        ct_dict = pickle.load(f)
    with open(gp_path, "rb") as f:
        gp_dict = pickle.load(f)

    def _ready(sid: str) -> bool:
        tdir = os.path.join(tile_root, sid)
        return (
            sid in ct_dict
            and sid in gp_dict
            and os.path.isfile(os.path.join(gene_dir_gp, f"{sid}.npy"))
            and os.path.isdir(tdir)
            and len([f for f in os.listdir(tdir) if f.lower().endswith((".jpg", ".jpeg"))]) >= MIN_TILES
        )

    ready = [s for s in sample_ids if _ready(s)]
    if not ready:
        raise RuntimeError("无完整双分支特征，请确认 hest_hist 与 hest_hist_gp 均已 prepare")
    return ready, [ct_dict[s] for s in ready], [gp_dict[s] for s in ready]


def collect_preds_gt_fusion(gene_list, val_loader, model):
    device = next(model.parameters()).device
    model.eval()
    preds_all, gts_all = [], []
    with torch.no_grad():
        for (ct, gp), target, _ in val_loader:
            ct, gp = ct.to(device), gp.to(device)
            out = model(ct, gp)
            preds_all.append(out.cpu())
            gts_all.append(target.cpu())
    return torch.cat(preds_all, dim=0), torch.cat(gts_all, dim=0)


def _gate_stats_from_model(model) -> dict | None:
    g = getattr(getattr(model, "fusion", None), "last_gate", None)
    if g is None:
        return None
    x = g.detach().float().cpu().numpy().reshape(-1)
    return {
        "gate_mean": float(x.mean()),
        "gate_std": float(x.std()),
        "gate_min": float(x.min()),
        "gate_max": float(x.max()),
        "frac_closed_lt_0.1": float((x < 0.1).mean()),
        "frac_open_gt_0.9": float((x > 0.9).mean()),
    }


def eval_holdout_pearson_fusion(model, val_loaders, val_ids, gene_list):
    pred_list, gt_list = [], []
    for vid in val_ids:
        p, t = collect_preds_gt_fusion(gene_list, val_loaders[vid], model)
        pred_list.append(p)
        gt_list.append(t)
    pred_cat = torch.cat(pred_list, dim=0)
    gt_cat = torch.cat(gt_list, dim=0)
    return pooled_cor_metrics(gene_list, pred_cat, gt_cat, GRID_CELLS * len(val_ids))["pearson_mean"]


def eval_slide_fusion(gene_list, val_id, val_loader, model, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    device = next(model.parameters()).device
    model.eval()
    rows = []
    gate_stats = None
    with torch.no_grad():
        for (ct, gp), target, meta in val_loader:
            ct, gp = ct.to(device), gp.to(device)
            pred = model(ct, gp).cpu()
            target = target.cpu()
            gate_stats = _gate_stats_from_model(model)
            last_gate = getattr(getattr(model, "fusion", None), "last_gate", None)
            if last_gate is not None:
                np.save(os.path.join(out_dir, f"{val_id}_gate_map.npy"), last_gate.cpu().numpy())
            for n, gene in enumerate(gene_list):
                p = pred[0, n].reshape(-1).numpy()
                t = target[0, n].reshape(-1).numpy()
                if np.std(p) < 1e-12 or np.std(t) < 1e-12:
                    pearson, spearman = np.nan, np.nan
                else:
                    pearson = float(pearsonr(p, t)[0])
                    spearman = float(spearmanr(p, t)[0])
                rows.append(
                    {
                        "Gene": gene,
                        "Pearson_Correlation": pearson,
                        "Spearman_Correlation": spearman,
                    }
                )
    cor_df = pd.DataFrame(rows)
    cor_df.to_csv(os.path.join(out_dir, f"{val_id}_correlations.csv"), index=False)
    return cor_df, gate_stats


def run_holdout_fusion(
    sample_list,
    ct_features,
    gp_features,
    gene_list,
    gene_dir,
    train_ids,
    val_ids,
    out_dir,
    epochs,
    batch_size,
    seed,
    eval_every,
    fusion_mode,
    gp_proj_dim,
    ct_proj_dim=256,
    gate_level="slide",
    gate_sparsity=0.0,
    gene_weights=None,
    init_checkpoint=None,
    svg_meta=None,
    spot_loss_weight=0.0,
    spot_cache_dir=None,
    max_spots=4096,
    hest_root=None,
    run_dir=None,
    save_val_ids=None,
    region_loss_weight=0.0,
    region_groups=None,
    mask_dir=None,
    hl_weight=0.0,
    comp_weight=0.0,
    contrast_gene_idx=None,
):
    seed_torch(seed)
    if save_val_ids is None:
        save_val_ids = list(val_ids)
    train_idx = [sample_list.index(s) for s in train_ids]
    report_ids = list(dict.fromkeys(list(val_ids) + list(save_val_ids)))
    val_idx = [sample_list.index(s) for s in report_ids]

    if spot_loss_weight > 0:
        if not spot_cache_dir or not hest_root:
            raise ValueError("spot_loss_weight>0 requires --spot-cache-dir and --hest-root")
        build_spot_caches(train_ids, hest_root, gene_list, spot_cache_dir)
        train_ds = GeneDatasetFusionSpot(
            [sample_list[i] for i in train_idx],
            [ct_features[i] for i in train_idx],
            [gp_features[i] for i in train_idx],
            gene_dir,
            len(gene_list),
            spot_cache_dir,
            max_spots=max_spots,
        )
        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, num_workers=0,
            collate_fn=collate_fusion_spot,
        )
    else:
        train_ds = GeneDatasetFusion(
            [sample_list[i] for i in train_idx],
            [ct_features[i] for i in train_idx],
            [gp_features[i] for i in train_idx],
            gene_dir,
            len(gene_list),
            mask_dir=mask_dir if (hl_weight > 0 or comp_weight > 0) else None,
        )
        train_loader = torch.utils.data.DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, num_workers=0
        )

    solver = GeneSolverFusion(
        fusion_mode=fusion_mode,
        gp_proj_dim=gp_proj_dim,
        ct_proj_dim=ct_proj_dim,
        gate_level=gate_level,
        gate_sparsity=gate_sparsity,
        seed=seed,
        epochs=epochs,
        verbose=True,
        save_best_by_val=True,
        gene_weights=gene_weights,
        init_checkpoint=init_checkpoint,
        spot_loss_weight=spot_loss_weight,
        region_loss_weight=region_loss_weight,
        region_groups=region_groups,
        hl_weight=hl_weight,
        comp_weight=comp_weight,
        contrast_gene_idx=contrast_gene_idx,
    )
    if run_dir is None:
        run_dir = os.path.join(out_dir, datetime.now().strftime("%Y%m%d%H%M"))
    os.makedirs(run_dir, exist_ok=True)
    if gene_weights is not None and svg_meta is not None:
        save_svg_meta(
            os.path.join(run_dir, "svg_weight_meta.json"),
            gene_list,
            svg_meta.get("svg_genes_requested", []),
            svg_meta.get("svg_weight", 4.0),
            svg_meta.get("svg_genes_applied", []),
        )

    val_loaders = {}
    for vi in val_idx:
        vds = GeneDatasetFusion(
            [sample_list[vi]],
            [ct_features[vi]],
            [gp_features[vi]],
            gene_dir,
            len(gene_list),
        )
        val_loaders[sample_list[vi]] = torch.utils.data.DataLoader(
            vds, batch_size=1, shuffle=False, num_workers=0
        )

    epoch_eval_fn = lambda m, _ep: eval_holdout_pearson_fusion(m, val_loaders, save_val_ids, gene_list)
    model = solver._fit_all(
        train_loader, gene_list, run_dir, epoch_eval_fn=epoch_eval_fn, eval_every=eval_every
    )

    results = {}
    cor_dir = os.path.join(run_dir, "correlations")
    pred_list, gt_list = [], []
    for vid in val_ids:
        vloader = val_loaders[vid]
        cor_df, gate_stats = eval_slide_fusion(gene_list, vid, vloader, model, cor_dir)
        results[vid] = metrics_from_cor_df(cor_df, GRID_CELLS, len(gene_list))
        if gate_stats:
            results[vid].update(gate_stats)
        p, t = collect_preds_gt_fusion(gene_list, vloader, model)
        pred_list.append(p)
        gt_list.append(t)

    pred_cat = torch.cat(pred_list, dim=0)
    gt_cat = torch.cat(gt_list, dim=0)
    results["all"] = pooled_cor_metrics(gene_list, pred_cat, gt_cat, GRID_CELLS * len(val_ids))
    for n in [200, 500, 1000, 2000]:
        if n <= len(gene_list):
            results[f"all_{n}"] = pooled_cor_metrics(
                gene_list[:n], pred_cat[:, :n], gt_cat[:, :n], GRID_CELLS * len(val_ids)
            )

    out_ch = fusion_in_ch(fusion_mode, gp_proj_dim=gp_proj_dim, ct_proj_dim=ct_proj_dim)
    results["_meta"] = {
        "method": "HiST-GP-Fusion",
        "seed": seed,
        "ctranspath_dim": 768,
        "gigapath_dim": 1536,
        "fusion": fusion_mode,
        "gp_proj_dim": gp_proj_dim,
        "ct_proj_dim": ct_proj_dim,
        "gate_level": gate_level if fusion_mode == "keep_gp_gate" else None,
        "gate_sparsity": gate_sparsity if fusion_mode == "keep_gp_gate" else 0.0,
        "cmunet_in_ch": "mix:1792+1536" if fusion_mode == "keep_gp_gate" else out_ch,
        "gate_mix": "y=g*CMUNet1792(CT+GP)+(1-g)*CMUNet1536(GP)" if fusion_mode == "keep_gp_gate" else None,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "save_val_ids": save_val_ids,
        "svg_weighted": gene_weights is not None,
        "init_checkpoint": init_checkpoint,
        "spot_loss_weight": spot_loss_weight,
        "spot_cache_dir": spot_cache_dir,
        "max_spots": max_spots,
        "hl_weight": hl_weight,
        "comp_weight": comp_weight,
        "contrast_gene_idx": list(contrast_gene_idx or []),
        "mask_dir": mask_dir,
        "checkpoint": "best epoch on save_val_ids; reported metrics are val_ids",
    }

    out_json = os.path.join(run_dir, "best_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({k: v for k, v in results.items() if not k.startswith("_")}, indent=2))
    print("Saved:", out_json)
    return results


def run_loo_fusion(
    sample_list,
    ct_features,
    gp_features,
    gene_list,
    gene_dir,
    out_dir,
    epochs,
    batch_size,
    seed,
    eval_every,
    fusion_mode,
    gp_proj_dim,
    ct_proj_dim=256,
    gate_level="slide",
    gate_sparsity=0.0,
    inner_val=False,
    region_loss_weight=0.0,
    region_groups=None,
):
    os.makedirs(out_dir, exist_ok=True)
    per_sample = {}
    method = f"HiST-GP-Fusion-{fusion_mode}"
    protocol = (
        "LOO 12 train / 1 inner-val save_best / 1 test (test unused for checkpoint)"
        if inner_val
        else "LOO 13 train / 1 test, save_best by val Pearson"
    )
    print(f"{method} LOO: {len(sample_list)} folds, {epochs} epochs, seed={seed}")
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
                out_dir, sample_list, per_sample, gene_list, epochs, eval_every, seed, method, protocol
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
        fold = run_holdout_fusion(
            sample_list,
            ct_features,
            gp_features,
            gene_list,
            gene_dir,
            train_ids,
            [val_id],
            out_dir,
            epochs,
            batch_size,
            seed,
            eval_every,
            fusion_mode,
            gp_proj_dim,
            ct_proj_dim=ct_proj_dim,
            gate_level=gate_level,
            gate_sparsity=gate_sparsity,
            run_dir=fold_dir,
            save_val_ids=save_val_ids,
            region_loss_weight=region_loss_weight,
            region_groups=region_groups,
        )
        per_sample[val_id] = fold[val_id]
        _cleanup_last_ckpt(fold_dir, epochs)
        results, _ = _write_loo_summary(
            out_dir, sample_list, per_sample, gene_list, epochs, eval_every, seed, method, protocol
        )
        print(
            f"[{len(per_sample)}/{len(sample_list)}] {val_id}={per_sample[val_id]['pearson_mean']:.4f} "
            f"running_mean={results['all']['pearson_mean']:.4f}"
        )

    results, out_json = _write_loo_summary(
        out_dir, sample_list, per_sample, gene_list, epochs, eval_every, seed, method, protocol
    )
    print(json.dumps({k: v for k, v in results.items() if not k.startswith("_")}, indent=2))
    print("Saved:", out_json)
    return results


def main():
    ap = argparse.ArgumentParser(description="HiST-GP-Fusion (CTransPath + GigaPath)")
    ap.add_argument("--ct-root", default=_DEFAULT_CT_FEAT)
    ap.add_argument("--gp-root", default=_DEFAULT_GP_FEAT)
    ap.add_argument("--val-file", default="")
    ap.add_argument("--out-dir", default=os.path.join(_ROOT, "output", "hist_gp_fusion_runs"))
    ap.add_argument("--mode", choices=["holdout", "loo"], default="holdout")
    ap.add_argument(
        "--fusion-mode",
        choices=["concat_proj", "concat_full", "keep_gp", "keep_gp_gate", "gate", "keep_gp_noise", "gp_widen"],
        default="concat_proj",
    )
    ap.add_argument("--gp-proj-dim", type=int, default=256)
    ap.add_argument(
        "--ct-proj-dim",
        type=int,
        default=256,
        help="keep_gp / keep_gp_gate: CTransPath 768→this dim",
    )
    ap.add_argument(
        "--gate-level",
        choices=["slide", "spatial"],
        default="slide",
        help="keep_gp_gate: one g per WSI (slide) or per grid cell (spatial)",
    )
    ap.add_argument(
        "--gate-sparsity",
        type=float,
        default=0.0,
        help="L1 on g; 0 lets the gate open/close from Pearson only",
    )
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument(
        "--loo-inner-val",
        action="store_true",
        help="LOO: save_best on one training slide, evaluate the left-out test slide once",
    )
    ap.add_argument("--sample-list", default=None)
    ap.add_argument("--svg-weight", type=float, default=0.0, help=">0 启用 SVG 加权 MSE（如 4.0）")
    ap.add_argument("--svg-genes", default=None, help="逗号分隔 SVG 基因名，默认内置 HCC marker 列表")
    ap.add_argument(
        "--init-checkpoint",
        default=None,
        help="从已有 checkpoint 微调（如 baseline best_model.pth）",
    )
    ap.add_argument("--hest-root", default="")
    ap.add_argument(
        "--spot-loss-weight",
        type=float,
        default=0.0,
        help=">0 启用 spot 双线性监督 loss（grid 预测在 spot 位 vs obs spot）",
    )
    ap.add_argument(
        "--spot-cache-dir",
        default=os.path.join(_ROOT, "output", "hest_spot_supervision"),
    )
    ap.add_argument("--max-spots", type=int, default=4096, help="每 slide 训练时最多采样 spot 数")
    ap.add_argument(
        "--region-loss-weight",
        type=float,
        default=0.0,
        help=">0 时用五个固定指标的片子均值区分肿瘤/癌旁/正常，标签不进入预测",
    )
    ap.add_argument("--mask-dir", default=None, help="80x64 compartment masks, one npy per slide")
    ap.add_argument("--hl-weight", type=float, default=0.0, help="within-slide high-low shortfall weight")
    ap.add_argument("--comp-weight", type=float, default=0.0, help="pure-compartment mean MSE weight")
    ap.add_argument(
        "--contrast-genes",
        default="ALB,FGB,TF,COL1A1",
        help="genes whose measured high-low gap is penalized",
    )
    ap.add_argument(
        "--save-val-file",
        default=None,
        help="slides used only to pick the epoch; removed from training and from the reported test",
    )
    args = ap.parse_args()

    gene_dir = os.path.join(args.gp_root, "gene_maps")
    gene_list_path = os.path.join(args.gp_root, "gene_list.json")
    with open(gene_list_path) as f:
        gene_list = json.load(f)

    if args.sample_list:
        with open(args.sample_list) as f:
            sample_ids = [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith("#")]
    else:
        sample_ids = list(HEST14)

    sample_list, ct_feat, gp_feat = load_dual_features(args.ct_root, args.gp_root, sample_ids)
    in_ch = fusion_in_ch(args.fusion_mode, args.gp_proj_dim, args.ct_proj_dim)
    mix = "  mix=g*CMUNet1792(CT+GP)+(1-g)*CMUNet1536(GP)" if args.fusion_mode == "keep_gp_gate" else ""
    print(f"HiST-GP-Fusion: {len(sample_list)} samples | mode={args.fusion_mode} in_ch={in_ch}{mix}")

    region_groups = None
    if args.region_loss_weight > 0:
        missing = [g for mem in REGION_SCORES.values() for g in mem if g not in gene_list]
        if missing:
            raise SystemExit(f"region scores missing genes: {missing}")
        region_groups = [[gene_list.index(g) for g in mem] for mem in REGION_SCORES.values()]
        print(f"Region loss weight {args.region_loss_weight} on {list(REGION_SCORES)}")

    if args.mode == "loo":
        run_loo_fusion(
            sample_list,
            ct_feat,
            gp_feat,
            gene_list,
            gene_dir,
            args.out_dir,
            args.epochs,
            args.batch_size,
            args.seed,
            args.eval_every,
            args.fusion_mode,
            args.gp_proj_dim,
            ct_proj_dim=args.ct_proj_dim,
            gate_level=args.gate_level,
            gate_sparsity=args.gate_sparsity,
            inner_val=args.loo_inner_val,
            region_loss_weight=args.region_loss_weight,
            region_groups=region_groups,
        )
        return

    with open(args.val_file) as f:
        val_ids = [ln.strip() for ln in f if ln.strip()]
    val_ids = [v for v in val_ids if v in sample_list]
    save_val_ids = None
    if args.save_val_file:
        with open(args.save_val_file) as f:
            save_val_ids = [ln.strip() for ln in f if ln.strip()]
        missing = [s for s in save_val_ids if s not in sample_list]
        if missing:
            raise SystemExit(f"save-val slides missing from sample list: {missing}")
    held_out = set(val_ids) | set(save_val_ids or [])
    train_ids = [s for s in sample_list if s not in held_out]
    print("Train:", train_ids)
    print("Checkpoint:", save_val_ids or val_ids)
    print("Test:", val_ids)

    contrast_gene_idx = None
    if args.hl_weight > 0 or args.comp_weight > 0:
        if not args.mask_dir:
            raise SystemExit("high-low or compartment loss requires --mask-dir")
        names = [g.strip() for g in args.contrast_genes.split(",") if g.strip()]
        missing = [g for g in names if g not in gene_list]
        if missing:
            raise SystemExit(f"contrast genes missing: {missing}")
        contrast_gene_idx = [gene_list.index(g) for g in names]
        print(
            "Contrast genes %s hl %.3f comp %.3f"
            % (names, args.hl_weight, args.comp_weight)
        )

    gene_weights = None
    svg_meta = None
    if args.svg_weight > 0:
        req = (
            [g.strip() for g in args.svg_genes.split(",") if g.strip()]
            if args.svg_genes
            else None
        )
        gene_weights, svg_hit = build_gene_weight_vector(
            gene_list, svg_genes=req, svg_weight=args.svg_weight,
        )
        svg_meta = {
            "svg_genes_requested": req or "DEFAULT_SVG_GENES",
            "svg_weight": args.svg_weight,
            "svg_genes_applied": svg_hit,
        }
        print("SVG weight %.1f on %d genes: %s" % (args.svg_weight, len(svg_hit), svg_hit))

    run_holdout_fusion(
        sample_list,
        ct_feat,
        gp_feat,
        gene_list,
        gene_dir,
        train_ids,
        val_ids,
        args.out_dir,
        args.epochs,
        args.batch_size,
        args.seed,
        args.eval_every,
        args.fusion_mode,
        args.gp_proj_dim,
        ct_proj_dim=args.ct_proj_dim,
        gate_level=args.gate_level,
        gate_sparsity=args.gate_sparsity,
        gene_weights=gene_weights,
        init_checkpoint=args.init_checkpoint,
        svg_meta=svg_meta,
        spot_loss_weight=args.spot_loss_weight,
        spot_cache_dir=args.spot_cache_dir,
        max_spots=args.max_spots,
        hest_root=args.hest_root,
        region_loss_weight=args.region_loss_weight,
        region_groups=region_groups,
        mask_dir=args.mask_dir,
        hl_weight=args.hl_weight,
        comp_weight=args.comp_weight,
        contrast_gene_idx=contrast_gene_idx,
        save_val_ids=save_val_ids,
    )


if __name__ == "__main__":
    main()
