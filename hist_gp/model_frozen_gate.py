"""Mix two frozen LOO parents with a learned gate.

keep_gp (default):
  y = g·KeepGP(ct, gp) + (1-g)·HiST-GP(gp)
  g=0 is the already-trained HiST-GP fold checkpoint.

hist_concat:
  y = g·concat_proj(ct, gp) + (1-g)·HiST(ct)
  g=0 is the already-trained HiST fold checkpoint.
"""
from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from PredictionModule.model import CMUNet
from hist_gp.model_gp_fusion import CT_DIM, GP_DIM, HiSTGPFusion


class FrozenParentGate(nn.Module):
    def __init__(
        self,
        n_genes: int,
        gp_ckpt: str | None = None,
        keep_ckpt: str | None = None,
        hist_ckpt: str | None = None,
        concat_ckpt: str | None = None,
        ct_proj_dim: int = 256,
        gate_level: str = "slide",
        pair: str = "keep_gp",
    ):
        super().__init__()
        if gate_level not in ("slide", "spatial", "block16"):
            raise ValueError(f"Unknown gate_level: {gate_level}")
        if pair not in ("keep_gp", "hist_concat"):
            raise ValueError(f"Unknown pair: {pair}")
        self.gate_level = gate_level
        self.pair = pair
        self.fusion = SimpleNamespace(last_gate=None, gate_tensor=None)
        self.decoder_gp = None
        self.keep = None
        self.decoder_hist = None
        self.concat = None

        if pair == "keep_gp":
            self.decoder_gp = CMUNet(img_ch=GP_DIM, output_ch=n_genes, l=7, k=7)
            self.decoder_gp.load_state_dict(torch.load(gp_ckpt, map_location="cpu"))
            self.keep = HiSTGPFusion(
                n_genes=n_genes,
                fusion_mode="keep_gp",
                ct_proj_dim=ct_proj_dim,
            )
            self.keep.load_state_dict(torch.load(keep_ckpt, map_location="cpu"))
            parents = (self.decoder_gp, self.keep)
        else:
            self.decoder_hist = CMUNet(img_ch=CT_DIM, output_ch=n_genes, l=7, k=7)
            self.decoder_hist.load_state_dict(torch.load(hist_ckpt, map_location="cpu"))
            self.concat = HiSTGPFusion(
                n_genes=n_genes,
                fusion_mode="concat_proj",
                gp_proj_dim=256,
            )
            self.concat.load_state_dict(torch.load(concat_ckpt, map_location="cpu"))
            parents = (self.decoder_hist, self.concat)
        for m in parents:
            for p in m.parameters():
                p.requires_grad = False
            m.eval()

        self.ct_proj = nn.Sequential(
            nn.Conv2d(CT_DIM, ct_proj_dim, kernel_size=1, bias=True),
            nn.GELU(),
        )
        self.gp_gate_proj = nn.Sequential(
            nn.Conv2d(GP_DIM, ct_proj_dim, kernel_size=1, bias=True),
            nn.GELU(),
        )
        if gate_level in ("spatial", "block16"):
            self.gate_head = nn.Conv2d(ct_proj_dim * 2, 1, kernel_size=1)
        else:
            self.gate_head = nn.Linear(ct_proj_dim * 2, 1)
        nn.init.zeros_(self.gate_head.bias)

    def train(self, mode: bool = True):
        super().train(mode)
        for m in (self.decoder_gp, self.keep, self.decoder_hist, self.concat):
            if m is not None:
                m.eval()
        return self

    def gate_parameters(self):
        for m in (self.ct_proj, self.gp_gate_proj, self.gate_head):
            yield from m.parameters()

    def forward(self, ct: torch.Tensor, gp: torch.Tensor) -> torch.Tensor:
        ct_p = self.ct_proj(ct)
        gp_g = self.gp_gate_proj(gp)
        if self.gate_level == "slide":
            pooled = torch.cat([ct_p, gp_g], dim=1).mean(dim=(2, 3))
            logits = self.gate_head(pooled).view(-1, 1, 1, 1)
        else:
            logits = self.gate_head(torch.cat([ct_p, gp_g], dim=1))
            if self.gate_level == "block16":
                height, width = logits.shape[-2:]
                if height % 16 or width % 16:
                    raise RuntimeError(f"block16 needs multiples of 16, got {height}x{width}")
                logits = F.avg_pool2d(logits, kernel_size=16, stride=16)
                logits = F.interpolate(logits, size=(height, width), mode="nearest")
        g = torch.sigmoid(logits)
        self.fusion.gate_tensor = g
        self.fusion.last_gate = g.detach()
        with torch.no_grad():
            if self.pair == "keep_gp":
                y0 = self.decoder_gp(gp)
                y1 = self.keep(ct, gp)
            else:
                y0 = self.decoder_hist(ct)
                y1 = self.concat(ct, gp)
        self.last_y_gp = y0
        self.last_y_keep = y1
        self.last_y0 = y0
        self.last_y1 = y1
        return g * y1 + (1.0 - g) * y0
