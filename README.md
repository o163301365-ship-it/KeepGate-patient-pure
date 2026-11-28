# KeepGate-patient-pure

Code and gene list for the manuscript  
**病人级留出下的融合粒度：特征拼接与切片、区域、逐格门**.

This package reproduces:

1. **Zenodo 8-patient patient-pure holdout** (validation patient’s slides never enter training)
2. **Three gate levels** on frozen parents: slide / \(16\times 16\) block / per-cell, plus untrained \(g=0.5\)
3. **TCGA-LIHC 10-slide** HiST-style pseudo-bulk (slide-average prediction vs bulk RNA-seq)

It does **not** reimplement CMRCNet or STPath. Decoder is HiST’s CMUNet.

## Supplement files (also in this repo)

| File | Role |
| --- | --- |
| `supplement/TableS1_global_markers2000.csv` | 2000 gene symbols, 1-based index, **same order** as `configs/global_markers2000.json` |
| `supplement/TableS1_global_markers2000.txt` | one symbol per line |
| `configs/global_markers2000.json` | JSON list used by training/scoring |
| `configs/protocol_patient_pure.json` | per-fold train / val / test slides |
| `configs/patients.json` | patient → slide IDs |

HVG / SVG top-250 are **not** static tables: they are locked **outside the held-out patient** inside `scripts/score_loo_extra_metrics.py` (`patient_gene_sets`: tissue-cell variance and four-neighbor Moran’s \(I\)).

## Dependencies

- Python 3.10+ with PyTorch, NumPy, scikit-learn, OpenSlide, Pillow, pandas, torchvision  
- Conda env used in the paper: `HiST` for training / CTransPath; `STpath` for GigaPath extract (timm + OpenSlide)  
- **HiST** checkout providing `PredictionModule`, `FeatureExtraction`, `util`, and `hest_hist_train_eval.py`  
  Set `HIST_ROOT` to that tree (default: `../HiST-main/HiST-main`).  
- Pretrained weights (download yourself; not redistributed here):
  - CTransPath: `$HIST_ROOT/resource/ctranspath.pth`
  - GigaPath: set `GIGAPATH_WEIGHTS` to `pytorch_model.bin`

## Data (not in git)

| Env var | Content |
| --- | --- |
| `ZENODO_RAW` | Zenodo 19123188 raw bundle |
| `ZENODO_GP` | prepared GigaPath features + `gene_maps/` + tiles (default `data/zenodo_liv`) |
| `ZENODO_CT` | CTransPath features (default `data/zenodo_liv_ct`) |
| `PURE_OUT` | patient-pure checkpoints (default `output/zenodo_patient_pure`) |
| `TCGA_ROOT` | 10 diagnostic SVS + RNA folder |
| `TCGA_WORK` | tiles / features / predictions |

Zenodo DOI: [10.5281/zenodo.19123188](https://doi.org/10.5281/zenodo.19123188).  
TCGA-LIHC diagnostic slides and STAR counts: GDC.  
GSA HRA000437 (appendix only): readers must apply for access themselves; do not reuse another group’s request ID.

Copy `env.example.sh` → `env.sh`, edit paths, then `source env.sh`.

## Reproduce paper tables

```bash
source env.sh
export PYTHONPATH="$KEEPGATE_ROOT:$HIST_ROOT/src:$PYTHONPATH"

# 1) Prepare Zenodo grids / expression maps / features (once)
python scripts/prepare_zenodo_liv.py
python scripts/tile_zenodo_liv.py
python scripts/extract_zenodo_gp.py          # STpath env
python scripts/extract_zenodo_ct.py          # HiST env
# optional compartment masks for biological readouts
python scripts/build_zenodo_compartment_masks.py

# 2) Patient-pure parents (hist / hist_gp / keep_gp) + three gates
#    checkpoint = pooled full-grid Pearson on the validation patient
export KEEPGATE_GPUS=0,1
python scripts/run_zenodo_patient_pure.py

# 3) Tissue / HVG / SVG / SSIM / coexpression / boundary / compartment
python scripts/score_pure_readouts.py
# → $PURE_OUT/readouts.json  (Table tissue Pearson)

# 4) TCGA 10-slide pilot (seed 42, mean of eight Zenodo folds)
python scripts/tile_tcga_pilot.py
python scripts/extract_tcga_gp.py
python scripts/extract_tcga_ct.py
python scripts/predict_tcga_histgp.py
python scripts/predict_tcga_keep.py
python scripts/score_tcga_rnaseq.py
# → $TCGA_WORK/pred_hist_gp_seed42/rnaseq_all_models.csv
```

### Protocol rules (do not change if you want the paper numbers)

- Test = all slides of one patient; val = lexicographic last of the other seven; **all** val slides leave training.  
- Seeds 42, 43, 44. Aggregate slide → patient → cohort.  
- Primary endpoint: per-gene Pearson on pathologist tissue cells (codes 1/2/3), then equal-weight genes / slides / patients.  
- Checkpoint metric is **full-grid** Pearson; primary endpoint does **not** select the epoch.  
- Gene list is the fixed ST-Net cluster-marker CSV order; **not** reselected on these 8 patients.

## Layout

```
KeepGate-patient-pure/
  README.md
  LICENSE
  keepgate_paths.py
  env.example.sh
  configs/                 # gene list + splits
  supplement/              # TableS1 CSV/TXT
  hist_gp/                 # KeepGP + FrozenParentGate
  scripts/                 # train / score / TCGA
  docs/                    # data notes
  examples/                # TCGA pilot manifest
```

## Citation

If you use this code, cite the manuscript and HiST (Li et al., *Adv Sci*), GigaPath, CTransPath / ST-Net gene list as appropriate.  
`hist_gp` builds on HiST’s CMUNet; respect HiST’s license when redistributing combined systems.

## License

MIT for scripts and configs authored for this manuscript.  
Third-party model weights and HiST source remain under their own licenses.
