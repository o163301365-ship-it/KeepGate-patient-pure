#!/usr/bin/env python3
"""GigaPath features for the TCGA pilot 80x64 tiles. STpath env."""
from __future__ import annotations

import time
from pathlib import Path

import torch
import timm
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import os, sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from keepgate_paths import TCGA_ROOT as ROOT
WEIGHTS = os.environ.get(
    "GIGAPATH_WEIGHTS",
    str(Path(__file__).resolve().parents[1] / "weights" / "gigapath" / "pytorch_model.bin"),
)
TILES = ROOT / "work" / "tiles"
META = ROOT / "work" / "meta"
DEST = ROOT / "work" / "features"


class Tiles(Dataset):
    def __init__(self, paths, tfm):
        self.paths = paths
        self.tfm = tfm

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tfm(Image.open(self.paths[i]).convert("RGB"))


def load_model(device):
    model = timm.create_model(
        "vit_giant_patch14_dinov2",
        img_size=224,
        in_chans=3,
        patch_size=16,
        embed_dim=1536,
        depth=40,
        num_heads=24,
        init_values=1e-5,
        mlp_ratio=5.33334,
        num_classes=0,
        pretrained=False,
        dynamic_img_size=True,
    )
    state = torch.load(WEIGHTS, map_location="cpu")
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", device, flush=True)
    model = load_model(device)
    tfm = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    DEST.mkdir(parents=True, exist_ok=True)
    patients = sorted(p.name[:12] for p in ROOT.glob("*.svs"))
    pending = set(patients)
    while pending:
        ready = [p for p in sorted(pending) if (META / f"{p}.json").exists()]
        if not ready:
            print("waiting for tiles", sorted(pending)[0], flush=True)
            time.sleep(30)
            continue
        patient = ready[0]
        pending.remove(patient)
        out = DEST / f"{patient}_gp.pt"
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
            batch_size=8,
            shuffle=False,
            num_workers=4,
            pin_memory=device == "cuda",
        )
        parts = []
        n = 0
        with torch.no_grad():
            for batch in loader:
                feat = model(batch.to(device))
                if feat.ndim == 3:
                    feat = feat[:, 0]
                parts.append(feat.cpu())
                n += feat.shape[0]
                if n % 1024 == 0 or n == 80 * 64:
                    print(f"{patient} {n}/{80 * 64}", flush=True)
        torch.save(torch.cat(parts, dim=0), out)
        print(patient, "wrote", out, flush=True)


if __name__ == "__main__":
    main()
