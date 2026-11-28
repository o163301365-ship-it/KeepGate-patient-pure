"""GeneDataset for GigaPath features (1536-d per grid cell)."""
import os

import numpy as np
import torch

from hist_gp import FEAT_DIM

GRID_ROW, GRID_COL = 80, 64


class GeneDatasetNpy(torch.utils.data.Dataset):
    def __init__(self, img_ids, tensor_lists, gene_dir, num_genes):
        self.img_ids = img_ids
        self.tensor_lists = tensor_lists
        self.gene_dir = gene_dir
        self.num_genes = num_genes

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img = self.tensor_lists[idx]
        n_cells = GRID_ROW * GRID_COL
        if img.numel() != n_cells * FEAT_DIM:
            raise ValueError(
                f"{self.img_ids[idx]}: feature size {img.numel()}, "
                f"expected {n_cells}*{FEAT_DIM}={n_cells * FEAT_DIM}"
            )
        img = img.view(GRID_ROW, GRID_COL, FEAT_DIM).permute(2, 0, 1)

        img_id = self.img_ids[idx]
        path = os.path.join(self.gene_dir, f"{img_id}.npy")
        gene_matrix = np.load(path).astype("float32")
        if gene_matrix.shape[:2] != (GRID_ROW, GRID_COL):
            raise ValueError(f"{path} shape {gene_matrix.shape}, expect ({GRID_ROW},{GRID_COL},G)")
        gene_matrix = gene_matrix.transpose(2, 0, 1)
        return img, gene_matrix, {"img_id": img_id}
