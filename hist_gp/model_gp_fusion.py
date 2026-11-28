"""HiST-GP-Fusion: CTransPath (768) + GigaPath (1536) → fuse → HiST CMUNet."""
from __future__ import annotations

import torch
import torch.nn as nn

from PredictionModule.model import CMUNet

CT_DIM = 768
GP_DIM = 1536


def fusion_in_ch(
    mode: str,
    gp_proj_dim: int = 256,
    ct_proj_dim: int = 256,
    ct_dim: int = CT_DIM,
    gp_dim: int = GP_DIM,
) -> int:
    if mode == "concat_proj":
        return ct_dim + gp_proj_dim
    if mode == "concat_full":
        return ct_dim + gp_dim
    if mode in ("keep_gp", "keep_gp_gate", "keep_gp_noise", "gp_widen"):
        return gp_dim + ct_proj_dim
    if mode == "gate":
        return gp_proj_dim
    raise ValueError(f"Unknown fusion mode: {mode}")


class FeatureFusion(nn.Module):
    """
    concat_proj:   CTrans 768 + proj(GigaPath 1536→gp_proj_dim) → CMUNet
    concat_full:   CTrans 768 + GigaPath 1536, no projection → CMUNet (2304)
    keep_gp:       proj(CTrans 768→ct_proj_dim) + GigaPath 1536 identity → CMUNet
    keep_gp_noise: same 1792 CMUNet as KeepGP, but CT is replaced by N(0,1) each forward
    gp_widen:      1×1 GP 1536→1792, no CT; width-matched single-path control
    keep_gp_gate:  ungated concat [proj(CT), GP] → CMUNet_1792; GP → CMUNet_1536;
                   mix y = g·y_fuse + (1-g)·y_gp (g=0 is native 1536 HiST-GP)
    gate:          both → gp_proj_dim, sigmoid blend (legacy; compresses GP)
    """

    def __init__(
        self,
        mode: str = "concat_proj",
        gp_proj_dim: int = 256,
        ct_proj_dim: int = 256,
        ct_dim: int = CT_DIM,
        gp_dim: int = GP_DIM,
        gate_level: str = "slide",
    ):
        super().__init__()
        self.mode = mode
        self.gp_dim = gp_dim
        self.ct_dim = ct_dim
        self.gate_level = gate_level
        self.gate_tensor = None
        self.last_gate = None
        if mode == "concat_proj":
            self.gp_proj = nn.Sequential(
                nn.Conv2d(gp_dim, gp_proj_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(gp_proj_dim),
                nn.GELU(),
            )
            self.out_ch = ct_dim + gp_proj_dim
        elif mode == "concat_full":
            self.out_ch = ct_dim + gp_dim
        elif mode in ("keep_gp", "keep_gp_noise"):
            self.ct_proj = nn.Sequential(
                nn.Conv2d(ct_dim, ct_proj_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(ct_proj_dim),
                nn.GELU(),
            )
            self.out_ch = gp_dim + ct_proj_dim
        elif mode == "gp_widen":
            self.gp_widen = nn.Sequential(
                nn.Conv2d(gp_dim, gp_dim + ct_proj_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(gp_dim + ct_proj_dim),
                nn.GELU(),
            )
            self.out_ch = gp_dim + ct_proj_dim
        elif mode == "keep_gp_gate":
            self.ct_proj = nn.Sequential(
                nn.Conv2d(ct_dim, ct_proj_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(ct_proj_dim),
                nn.GELU(),
            )
            self.gp_gate_proj = nn.Sequential(
                nn.Conv2d(gp_dim, ct_proj_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(ct_proj_dim),
                nn.GELU(),
            )
            if gate_level not in ("slide", "spatial"):
                raise ValueError(f"Unknown gate_level: {gate_level}")
            if gate_level == "spatial":
                self.gate_head = nn.Conv2d(ct_proj_dim * 2, 1, kernel_size=1)
            else:
                self.gate_head = nn.Linear(ct_proj_dim * 2, 1)
            nn.init.zeros_(self.gate_head.bias)
            self.out_ch = gp_dim + ct_proj_dim
        elif mode == "gate":
            self.gp_proj = nn.Sequential(
                nn.Conv2d(gp_dim, gp_proj_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(gp_proj_dim),
                nn.GELU(),
            )
            self.ct_proj = nn.Sequential(
                nn.Conv2d(ct_dim, gp_proj_dim, kernel_size=1, bias=False),
                nn.BatchNorm2d(gp_proj_dim),
                nn.GELU(),
            )
            self.gate = nn.Sequential(
                nn.Conv2d(gp_proj_dim * 2, gp_proj_dim, kernel_size=1),
                nn.Sigmoid(),
            )
            self.out_ch = gp_proj_dim
        else:
            raise ValueError(f"Unknown fusion mode: {mode}")

    def forward(self, ct: torch.Tensor, gp: torch.Tensor) -> torch.Tensor:
        self.gate_tensor = None
        self.last_gate = None
        if self.mode == "concat_proj":
            return torch.cat([ct, self.gp_proj(gp)], dim=1)
        if self.mode == "concat_full":
            return torch.cat([ct, gp], dim=1)
        if self.mode == "keep_gp":
            return torch.cat([self.ct_proj(ct), gp], dim=1)
        if self.mode == "keep_gp_noise":
            return torch.cat([self.ct_proj(torch.randn_like(ct)), gp], dim=1)
        if self.mode == "gp_widen":
            return self.gp_widen(gp)
        if self.mode == "keep_gp_gate":
            ct_p = self.ct_proj(ct)
            gp_g = self.gp_gate_proj(gp)
            if self.gate_level == "spatial":
                logits = self.gate_head(torch.cat([ct_p, gp_g], dim=1))
            else:
                pooled = torch.cat([ct_p, gp_g], dim=1).mean(dim=(2, 3))
                logits = self.gate_head(pooled).view(-1, 1, 1, 1)
            g = torch.sigmoid(logits)
            self.gate_tensor = g
            self.last_gate = g.detach()
            return torch.cat([ct_p, gp], dim=1)
        gp_p = self.gp_proj(gp)
        ct_p = self.ct_proj(ct)
        g = self.gate(torch.cat([ct_p, gp_p], dim=1))
        return g * gp_p + (1.0 - g) * ct_p


class HiSTGPFusion(nn.Module):
    def __init__(
        self,
        n_genes: int = 2000,
        fusion_mode: str = "concat_proj",
        gp_proj_dim: int = 256,
        ct_proj_dim: int = 256,
        gate_level: str = "slide",
        cmu_depth: int = 7,
        cmu_kernel: int = 7,
    ):
        super().__init__()
        self.fusion = FeatureFusion(
            mode=fusion_mode,
            gp_proj_dim=gp_proj_dim,
            ct_proj_dim=ct_proj_dim,
            gate_level=gate_level,
        )
        self.fusion_mode = fusion_mode
        if fusion_mode == "keep_gp_gate":
            # Two native-width decoders: g=0 is HiST-GP (1536), g=1 is KeepGP (1792).
            self.decoder_gp = CMUNet(
                img_ch=GP_DIM,
                output_ch=n_genes,
                l=cmu_depth,
                k=cmu_kernel,
            )
            self.decoder_fuse = CMUNet(
                img_ch=self.fusion.out_ch,
                output_ch=n_genes,
                l=cmu_depth,
                k=cmu_kernel,
            )
        else:
            self.decoder = CMUNet(
                img_ch=self.fusion.out_ch,
                output_ch=n_genes,
                l=cmu_depth,
                k=cmu_kernel,
            )

    def forward(self, ct: torch.Tensor, gp: torch.Tensor) -> torch.Tensor:
        x = self.fusion(ct, gp)
        if self.fusion_mode == "keep_gp_gate":
            g = self.fusion.gate_tensor
            y_fuse = self.decoder_fuse(x)
            y_gp = self.decoder_gp(gp)
            return g * y_fuse + (1.0 - g) * y_gp
        return self.decoder(x)

    def forward_packed(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, CT_DIM+GP_DIM, H, W) — for GeneSolver._train compatibility if needed."""
        ct, gp = x[:, :CT_DIM], x[:, CT_DIM:]
        return self.forward(ct, gp)
