"""GeneDataset with fused CTransPath + GigaPath grid features per cell."""
import os

import numpy as np
import torch

GRID_ROW, GRID_COL = 80, 64
CT_DIM = 768
GP_DIM = 1536


class GeneDatasetFusion(torch.utils.data.Dataset):
    def __init__(self, img_ids, ct_tensors, gp_tensors, gene_dir, num_genes, mask_dir=None):
        if len(img_ids) != len(ct_tensors) or len(img_ids) != len(gp_tensors):
            raise ValueError("img_ids, ct_tensors, gp_tensors length mismatch")
        self.img_ids = img_ids
        self.ct_tensors = ct_tensors
        self.gp_tensors = gp_tensors
        self.gene_dir = gene_dir
        self.num_genes = num_genes
        self.mask_dir = mask_dir

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        ct = self.ct_tensors[idx]
        gp = self.gp_tensors[idx]
        n_cells = GRID_ROW * GRID_COL
        if ct.numel() != n_cells * CT_DIM:
            raise ValueError(f"{self.img_ids[idx]} CTransPath {ct.shape}")
        if gp.numel() != n_cells * GP_DIM:
            raise ValueError(f"{self.img_ids[idx]} GigaPath {gp.shape}")

        ct = ct.view(GRID_ROW, GRID_COL, CT_DIM)
        gp = gp.view(GRID_ROW, GRID_COL, GP_DIM)
        # model expects separate branches; pack in dict via stacked tensor (CT_DIM+GP_DIM) optional
        # Here return tuple (ct_map, gp_map) as two tensors CHW
        ct = ct.permute(2, 0, 1).contiguous()
        gp = gp.permute(2, 0, 1).contiguous()

        path = os.path.join(self.gene_dir, f"{self.img_ids[idx]}.npy")
        gene_matrix = np.load(path).astype("float32")
        if gene_matrix.shape[:2] != (GRID_ROW, GRID_COL):
            raise ValueError(f"{path} shape {gene_matrix.shape}")
        gene_matrix = gene_matrix.transpose(2, 0, 1)
        meta = {"img_id": self.img_ids[idx]}
        if self.mask_dir:
            mpath = os.path.join(self.mask_dir, f"{self.img_ids[idx]}.npy")
            mask = np.load(mpath)
            if mask.shape != (GRID_ROW, GRID_COL):
                raise ValueError(f"{mpath} shape {mask.shape}")
            meta["mask"] = mask.astype(np.int64)
        return (ct, gp), gene_matrix, meta
