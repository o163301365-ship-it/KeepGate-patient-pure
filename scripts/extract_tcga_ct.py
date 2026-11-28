#!/usr/bin/env python3
"""CTransPath features for the TCGA pilot 80x64 tiles. HiST env."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from keepgate_paths import HIST_ROOT as HIST, TCGA_ROOT as ROOT
sys.path.insert(0, str(HIST / "src"))
from FeatureExtraction.model import ctranspath  # noqa: E402

WEIGHTS = HIST / "resource" / "ctranspath.pth"
TILES = ROOT / "work" / "tiles"
DEST = ROOT / "work" / "features"


class Tiles(Dataset):
    def __init__(self, paths, tfm):
        self.paths = paths
        self.tfm = tfm

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tfm(Image.open(self.paths[i]).convert("RGB"))


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, flush=True)
    model = ctranspath()
    model.head = nn.Identity()
    state = torch.load(WEIGHTS, map_location="cpu")
    model.load_state_dict(state["model"], strict=True)
    model = model.to(device).eval()
    tfm = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    DEST.mkdir(parents=True, exist_ok=True)
    patients = sorted(p.name[:12] for p in ROOT.glob("*.svs"))
    for patient in patients:
        out = DEST / f"{patient}_ct.pt"
        if out.exists():
            print("skip", patient, flush=True)
            continue
        sample_dir = TILES / patient
        names = [f"{r}-{c}-224.jpg" for r in range(80) for c in range(64)]
        missing = [n for n in names if not (sample_dir / n).exists()]
        if missing:
            raise SystemExit(f"{patient} missing {len(missing)} tiles")
        loader = DataLoader(
            Tiles([sample_dir / n for n in names], tfm),
            batch_size=64,
            shuffle=False,
            num_workers=4,
            pin_memory=device == "cuda",
        )
        parts = []
        n = 0
        with torch.no_grad():
            for batch in loader:
                feat = model(batch.to(device))
                parts.append(feat.cpu())
                n += feat.shape[0]
                if n % 1024 == 0 or n == 80 * 64:
                    print(f"{patient} {n}/{80 * 64}", flush=True)
        feat = torch.cat(parts, dim=0)
        if tuple(feat.shape) != (5120, 768):
            raise SystemExit(f"{patient} feature shape {tuple(feat.shape)}")
        torch.save(feat, out)
        print(patient, "wrote", out, flush=True)


if __name__ == "__main__":
    main()
