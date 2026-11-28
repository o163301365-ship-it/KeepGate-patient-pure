#!/usr/bin/env python3
"""HiST-style pseudo-bulk: slide-average predicted expression vs bulk RNA-seq.

Reads prediction maps under TCGA_WORK/pred_*_seed42 and GDC STAR files under
TCGA_ROOT/tcga_lihc_pilot_rnaseq (or TCGA_RNA_DIR). Writes rnaseq_all_models.csv.
RNA is the patient's 01A bulk profile, not sequencing of the 01Z diagnostic slide.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from keepgate_paths import GENE_LIST_JSON, TCGA_ROOT, TCGA_WORK


MODELS = (
    "hist_gp",
    "keep_gp",
    "halfmix",
    "keepgate_slide",
    "keepgate_block16",
    "keepgate_spatial",
)


def load_rna(path: Path, symbols: list[str]) -> np.ndarray:
    """Return log1p(TPM) for the 2000-gene list; missing genes are NaN."""
    by_symbol: dict[str, tuple[float, float]] = {}
    with path.open() as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            gid = row.get("gene_id", "")
            if gid.startswith("N_"):
                continue
            sym = row.get("gene_name") or row.get("gene_symbol")
            if not sym:
                continue
            try:
                counts = float(row.get("unstranded", "nan"))
                tpm = float(row.get("tpm_unstranded", "nan"))
            except ValueError:
                continue
            prev = by_symbol.get(sym)
            if prev is None or counts > prev[0]:
                by_symbol[sym] = (counts, tpm)
    out = np.full(len(symbols), np.nan, dtype=np.float64)
    for i, g in enumerate(symbols):
        if g in by_symbol:
            out[i] = np.log1p(by_symbol[g][1])
    return out


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 8:
        return float("nan")
    x, y = a[m], b[m]
    if x.std() < 1e-12 or y.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 8:
        return float("nan")
    x = a[m].argsort().argsort().astype(np.float64)
    y = b[m].argsort().argsort().astype(np.float64)
    return pearson(x, y)


def slide_mean(pred: np.ndarray, mask: np.ndarray | None, tissue_only: bool) -> np.ndarray:
    # pred: (G, H, W)
    if not tissue_only or mask is None:
        return pred.reshape(pred.shape[0], -1).mean(axis=1)
    hold = mask != 0
    if hold.sum() == 0:
        return pred.reshape(pred.shape[0], -1).mean(axis=1)
    return pred[:, hold].mean(axis=1)


def main() -> None:
    genes = json.loads(GENE_LIST_JSON.read_text())
    rna_dir = Path(
        __import__("os").environ.get(
            "TCGA_RNA_DIR", str(TCGA_ROOT / "tcga_lihc_pilot_rnaseq")
        )
    )
    patients = sorted(p.name for p in (TCGA_WORK / "tiles").iterdir() if p.is_dir())
    rna = {}
    for patient in patients:
        hits = list(rna_dir.glob(f"{patient}*.rna_seq.augmented_star_gene_counts.tsv"))
        if not hits:
            hits = list(rna_dir.glob(f"*{patient}*.tsv"))
        if len(hits) != 1:
            raise SystemExit(f"{patient}: RNA files {hits}")
        rna[patient] = load_rna(hits[0], genes)

    other_mean = {
        p: np.nanmean([rna[q] for q in patients if q != p], axis=0) for p in patients
    }

    rows = []
    for model in MODELS:
        pred_dir = TCGA_WORK / f"pred_{model}_seed42"
        for patient in patients:
            map_path = pred_dir / f"{patient}_map.npy"
            if not map_path.is_file():
                raise SystemExit(f"missing {map_path}")
            pred = np.load(map_path)
            mask_path = TCGA_WORK / "masks" / f"{patient}.npy"
            mask = np.load(mask_path) if mask_path.is_file() else None
            whole = slide_mean(pred, mask, tissue_only=False)
            tissue = slide_mean(pred, mask, tissue_only=True)
            y = rna[patient]
            rows.append(
                {
                    "model": model,
                    "patient": patient,
                    "pearson_tissue": pearson(tissue, y),
                    "spearman_tissue": spearman(tissue, y),
                    "pearson_whole": pearson(whole, y),
                    "spearman_whole": spearman(whole, y),
                    "pearson_tissue_other9": pearson(tissue, other_mean[patient]),
                }
            )

    out = TCGA_WORK / "pred_hist_gp_seed42" / "rnaseq_all_models.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
