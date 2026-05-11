from __future__ import annotations

import torch
from torch.utils.data import TensorDataset, Subset


def split_dataset(
        x_stft: torch.Tensor,
        x_iq:   torch.Tensor,
        y:      torch.Tensor,
        train_ratio: float = 0.8,
        seed:        int   = 42,
):
    """Stratified train/val split. Returns (train_subset, val_subset)."""
    if not (0 < train_ratio < 1):
        raise ValueError("train_ratio must be between 0 and 1.")

    generator = torch.Generator().manual_seed(seed)
    train_indices, val_indices = [], []

    for c in torch.unique(y):
        idx  = torch.where(y == c)[0]
        perm = idx[torch.randperm(len(idx), generator=generator)]
        cut  = int(train_ratio * len(idx))
        train_indices.append(perm[:cut])
        val_indices.append(perm[cut:])

    dataset = TensorDataset(x_stft, x_iq, y)
    return (
        Subset(dataset, torch.cat(train_indices)),
        Subset(dataset, torch.cat(val_indices)),
    )


def split_unknown(
        x_stft: torch.Tensor,
        x_iq:   torch.Tensor,
        y:      torch.Tensor,
        train_ratio: float = 0.50,
        val_ratio:   float = 0.125,
        seed:        int   = 42,
):
    """Random train/val/test split for unknown-class data."""
    generator = torch.Generator().manual_seed(seed)
    indices   = torch.randperm(len(y), generator=generator)

    train_end = int(train_ratio  * len(y))
    val_end   = train_end + int(val_ratio * len(y))

    dataset = TensorDataset(x_stft, x_iq, y)
    return (
        Subset(dataset, indices[:train_end]),
        Subset(dataset, indices[train_end:val_end]),
        Subset(dataset, indices[val_end:]),
    )