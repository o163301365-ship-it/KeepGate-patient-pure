"""GigaPath tile features for Zenodo pre-treatment regions.

Run with the STpath env. HiST timm cannot build this ViT-giant.
"""
from __future__ import annotations

import os
import pickle
import sys

import pandas as pd
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

import os, sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))
from keepgate_paths import ZENODO_GP
WEIGHTS = os.environ.get(
    "GIGAPATH_WEIGHTS",
    str(_P(__file__).resolve().parents[1] / "weights" / "gigapath" / "pytorch_model.bin"),
)
OUT = str(ZENODO_GP)
TILE = os.path.join(OUT, "tile")
DEST = os.path.join(OUT, "features", "gp_pre.pkl")


class Tiles(Dataset):
    def __init__(self, paths, tfm):
        self.paths = paths
        self.tfm = tfm

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tfm(Image.open(self.paths[i]).convert("RGB"))


def main():
    state = sys.argv[1] if len(sys.argv) > 1 else "Pre"
    man = pd.read_csv(os.path.join(OUT, "manifest.csv"))
    ids = man.loc[man.state == state, "label"].astype(str).tolist()
    dest = os.path.join(OUT, "features", f"gp_{state.lower()}.pkl")
    print(f"GigaPath state={state} n={len(ids)} -> {dest}", flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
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
    model = model.to(device).eval()
    tfm = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    feats = {}
    for sid in ids:
        sample_dir = os.path.join(TILE, sid)
        names = [f for f in os.listdir(sample_dir) if f.lower().endswith((".jpg", ".jpeg"))]
        names.sort(key=lambda x: (int(x.split("-")[0]), int(x.split("-")[1])))
        if len(names) != 80 * 64:
            raise RuntimeError(f"{sid} has {len(names)} tiles, expected {80 * 64}")
        paths = [os.path.join(sample_dir, f) for f in names]
        loader = DataLoader(
            Tiles(paths, tfm),
            batch_size=64,
            shuffle=False,
            num_workers=8,
            pin_memory=True,
        )
        parts = []
        n = 0
        with torch.no_grad():
            for batch in loader:
                out = model(batch.to(device))
                if out.ndim == 3:
                    out = out[:, 0]
                parts.append(out.cpu())
                n += out.shape[0]
                if n % 1024 == 0 or n == len(paths):
                    print(f"{sid} {n}/{len(paths)}", flush=True)
        feats[sid] = torch.cat(parts, dim=0)
        print(sid, tuple(feats[sid].shape), flush=True)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "wb") as f:
        pickle.dump(feats, f)
    print("wrote", dest, flush=True)


if __name__ == "__main__":
    main()
