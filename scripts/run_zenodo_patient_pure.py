#!/usr/bin/env python3
"""Patient-pure Zenodo LOO. Does not write into zenodo_patient_loo.

Each fold holds out one test patient. The validation patient is the
lexicographic last of the other seven, and every slide of that patient is
removed from training. The checkpoint is the pooled full-grid Pearson on
those validation slides. Reported test slides are the held-out patient.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from keepgate_paths import (
    KEEPGATE_ROOT as ROOT,
    HIST_TRAIN_EVAL as HIST,
    PYTHON_BIN as PY,
    ZENODO_GP as GP,
    ZENODO_CT as CT,
    PURE_OUT as OUT,
    pythonpath_prefix,
    R_HOME,
)
PRE = GP / "pre_slides.txt"
SPLIT = OUT / "splits"
GPUS = tuple(os.environ.get("KEEPGATE_GPUS", "0").split(","))

PATIENTS = {
    "71": ["71_2", "71_3"],
    "72": ["72_2", "72_3"],
    "73": ["73_2", "73_3"],
    "74": ["74_2", "74_3"],
    "83": ["83_2"],
    "84": ["84_1", "84_2"],
    "85": ["85_2"],
    "86": ["86_2", "86_3"],
}
ORDER = ("71", "72", "73", "74", "83", "84", "85", "86")
SLIDES = [s for pid in ORDER for s in PATIENTS[pid]]
SEEDS = (42, 43, 44)
MODELS = ("hist", "hist_gp", "keep_gp")
LEVELS = ("slide", "spatial", "block16")


def val_patient(patient: str) -> str:
    others = sorted(p for p in ORDER if p != patient)
    return others[-1]


def split_of(patient: str) -> dict:
    val_id = val_patient(patient)
    test = list(PATIENTS[patient])
    val = list(PATIENTS[val_id])
    held = set(test) | set(val)
    train = [s for s in SLIDES if s not in held]
    return {
        "test_patient": patient,
        "test_slides": test,
        "val_patient": val_id,
        "val_slides": val,
        "train_slides": train,
    }


def write_split(patient: str) -> tuple[Path, Path]:
    spec = split_of(patient)
    SPLIT.mkdir(parents=True, exist_ok=True)
    test_path = SPLIT / f"test_{patient}.txt"
    ckpt_path = SPLIT / f"ckpt_{patient}.txt"
    test_path.write_text("\n".join(spec["test_slides"]) + "\n")
    ckpt_path.write_text("\n".join(spec["val_slides"]) + "\n")
    return test_path, ckpt_path


def parent_cmd(model: str, seed: int, patient: str) -> tuple[list[str], Path]:
    test_path, ckpt_path = write_split(patient)
    out = OUT / model / f"seed{seed}" / f"patient{patient}"
    out.mkdir(parents=True, exist_ok=True)
    common = [
        "--epochs", "150", "--eval-every", "5", "--batch-size", "2", "--seed", str(seed),
        "--mode", "holdout",
        "--sample-list", str(PRE),
        "--val-file", str(test_path),
        "--save-val-file", str(ckpt_path),
        "--out-dir", str(out),
    ]
    if model == "hist":
        cmd = [str(PY), "-u", str(HIST), "--data-root", str(CT)] + common
    elif model == "hist_gp":
        cmd = [str(PY), "-u", str(ROOT / "scripts" / "train_eval.py"), "--data-root", str(GP)] + common
    elif model == "keep_gp":
        cmd = [
            PY, "-u", str(ROOT / "train_eval_fusion.py"),
            "--fusion-mode", "keep_gp", "--ct-proj-dim", "256",
            "--ct-root", str(CT), "--gp-root", str(GP),
        ] + common
    else:
        raise SystemExit(model)
    return cmd, out


def done(out: Path) -> bool:
    return any(out.glob("**/best_results.json"))


def env(gpu: str) -> dict:
    out = os.environ.copy()
    out["CUDA_VISIBLE_DEVICES"] = str(gpu)
    out["PYTHONPATH"] = pythonpath_prefix() + (os.pathsep + out["PYTHONPATH"] if out.get("PYTHONPATH") else "")
    if R_HOME:
        out["R_HOME"] = R_HOME
    return out


def run(cmd: list[str], log: Path, gpu: str) -> int:
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        proc = subprocess.run(cmd, cwd=str(ROOT / "scripts"), env=env(gpu), stdout=f, stderr=subprocess.STDOUT)
    return proc.returncode


def gpu_pool() -> queue.Queue:
    gpus: queue.Queue[str] = queue.Queue()
    for gpu in GPUS:
        gpus.put(gpu)
    return gpus


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {p: split_of(p) for p in ORDER}
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    for patient, spec in protocol.items():
        print(
            f"patient {patient} test {spec['test_slides']} "
            f"val {spec['val_patient']} {spec['val_slides']} train {len(spec['train_slides'])}",
            flush=True,
        )
    tasks = []
    for seed in SEEDS:
        for patient in ORDER:
            for model in MODELS:
                cmd, out = parent_cmd(model, seed, patient)
                if done(out):
                    print("skip", model, seed, patient, flush=True)
                    continue
                tasks.append((model, seed, patient, cmd))
    print(f"{len(tasks)} parent jobs on gpus {GPUS}", flush=True)
    gpus = gpu_pool()

    def run_parent(task):
        model, seed, patient, cmd = task
        gpu = gpus.get()
        try:
            print(f"start {model} seed {seed} patient {patient} gpu {gpu}", flush=True)
            code = run(cmd, OUT / "logs" / f"{model}_seed{seed}_patient{patient}.log", gpu)
            print(f"end {model} seed {seed} patient {patient} code {code}", flush=True)
            return (model, seed, patient, code)
        finally:
            gpus.put(gpu)

    with ThreadPoolExecutor(max_workers=len(GPUS)) as pool:
        failures = [item for item in pool.map(run_parent, tasks) if item[-1] != 0]
    if failures:
        print("parent failures", failures, flush=True)
        raise SystemExit(1)

    gate_tasks = []
    for level in LEVELS:
        for seed in SEEDS:
            out_root = OUT / f"keepgate_{level}" / f"seed{seed}"
            if all((out_root / f"patient{p}" / "best_results.json").is_file() for p in ORDER):
                print("skip gate", level, seed, flush=True)
                continue
            cmd = [
                PY, "-u", str(ROOT / "scripts" / "run_zenodo_patient_pure_gate.py"),
                "--seed", str(seed), "--level", level, "--epochs", "40",
            ]
            gate_tasks.append((level, seed, cmd))
    print(f"{len(gate_tasks)} gate jobs on gpus {GPUS}", flush=True)

    def run_gate(task):
        level, seed, cmd = task
        gpu = gpus.get()
        try:
            print(f"start gate {level} seed {seed} gpu {gpu}", flush=True)
            code = run(cmd, OUT / "logs" / f"keepgate_{level}_seed{seed}.log", gpu)
            print(f"end gate {level} seed {seed} code {code}", flush=True)
            return (level, seed, code)
        finally:
            gpus.put(gpu)

    with ThreadPoolExecutor(max_workers=len(GPUS)) as pool:
        gate_failures = [item for item in pool.map(run_gate, gate_tasks) if item[-1] != 0]
    if gate_failures:
        print("gate failures", gate_failures, flush=True)
        raise SystemExit(1)
    print("patient-pure run finished", flush=True)


if __name__ == "__main__":
    main()
