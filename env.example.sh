#!/usr/bin/env bash
# Copy to env.sh and edit. Then: source env.sh

export KEEPGATE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export HIST_ROOT="${HIST_ROOT:-$KEEPGATE_ROOT/../HiST-main/HiST-main}"

# Prepared feature roots (create or symlink to your local data)
export ZENODO_GP="${ZENODO_GP:-$KEEPGATE_ROOT/data/zenodo_liv}"
export ZENODO_CT="${ZENODO_CT:-$KEEPGATE_ROOT/data/zenodo_liv_ct}"
export PURE_OUT="${PURE_OUT:-$KEEPGATE_ROOT/output/zenodo_patient_pure}"
export TCGA_ROOT="${TCGA_ROOT:-$KEEPGATE_ROOT/data/tcga_lihc_pilot}"
export TCGA_WORK="${TCGA_WORK:-$TCGA_ROOT/work}"
export GENE_LIST_JSON="$KEEPGATE_ROOT/configs/global_markers2000.json"

# Interpreters / weights
export KEEPGATE_PYTHON="${KEEPGATE_PYTHON:-python}"
export GIGAPATH_WEIGHTS="${GIGAPATH_WEIGHTS:-$KEEPGATE_ROOT/weights/gigapath/pytorch_model.bin}"
export KEEPGATE_GPUS="${KEEPGATE_GPUS:-0}"
# export R_HOME=...   # if HiST eval needs R

export PYTHONPATH="$KEEPGATE_ROOT:$HIST_ROOT/src:${PYTHONPATH:-}"

echo "KEEPGATE_ROOT=$KEEPGATE_ROOT"
echo "HIST_ROOT=$HIST_ROOT"
echo "ZENODO_GP=$ZENODO_GP"
echo "PURE_OUT=$PURE_OUT"
echo "TCGA_ROOT=$TCGA_ROOT"
