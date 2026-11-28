"""Path configuration for the public KeepGate-patient-pure package.

Override with environment variables; do not hard-code lab absolute paths
in new code. Existing scripts import these names after PYTHONPATH includes
this repository root.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent

# Where this package lives (scripts, hist_gp, configs).
KEEPGATE_ROOT = Path(os.environ.get("KEEPGATE_ROOT", REPO_ROOT)).resolve()

# Upstream HiST checkout that provides PredictionModule / util / hest_hist_train_eval.py
HIST_ROOT = Path(
    os.environ.get(
        "HIST_ROOT",
        str(KEEPGATE_ROOT.parent / "HiST-main" / "HiST-main"),
    )
).resolve()

# Prepared Zenodo features / gene maps / masks (machine-local data, not in git).
ZENODO_GP = Path(os.environ.get("ZENODO_GP", str(KEEPGATE_ROOT / "data" / "zenodo_liv"))).resolve()
ZENODO_CT = Path(os.environ.get("ZENODO_CT", str(KEEPGATE_ROOT / "data" / "zenodo_liv_ct"))).resolve()

# Training outputs for the patient-pure protocol.
PURE_OUT = Path(
    os.environ.get("PURE_OUT", str(KEEPGATE_ROOT / "output" / "zenodo_patient_pure"))
).resolve()

# TCGA pilot working directory (tiles, features, predictions, RNA tables).
TCGA_ROOT = Path(os.environ.get("TCGA_ROOT", str(KEEPGATE_ROOT / "data" / "tcga_lihc_pilot"))).resolve()
TCGA_WORK = Path(os.environ.get("TCGA_WORK", str(TCGA_ROOT / "work"))).resolve()

# Python interpreter for training jobs (HiST env recommended).
PYTHON_BIN = os.environ.get(
    "KEEPGATE_PYTHON",
    os.environ.get("HIST_PYTHON", "python"),
)

# Optional R_HOME for HiST evaluation helpers.
R_HOME = os.environ.get("R_HOME", "")

GENE_LIST_JSON = Path(
    os.environ.get(
        "GENE_LIST_JSON",
        str(KEEPGATE_ROOT / "configs" / "global_markers2000.json"),
    )
).resolve()

HIST_TRAIN_EVAL = HIST_ROOT / "hest_hist_train_eval.py"
HIST_SRC = HIST_ROOT / "src"


def pythonpath_prefix() -> str:
    parts = [str(KEEPGATE_ROOT), str(HIST_SRC)]
    return os.pathsep.join(parts)
