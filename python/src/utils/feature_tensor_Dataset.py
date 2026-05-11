from __future__ import annotations

from typing import Tuple

import torch
from torch.utils.data import Dataset


class FeatureTensorDataset(Dataset[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """
    Dual-branch dataset.

    x_stft : (N, 2, F, T)  — log-mag + phase-diff spectrogram
    x_iq   : (N, 2, L)     — real, imag
    y      : (N,)
    """

    def __init__(
            self,
            x_stft: torch.Tensor,
            x_iq:   torch.Tensor,
            y:      torch.Tensor,
    ) -> None:

        if not all(isinstance(t, torch.Tensor) for t in [x_stft, x_iq, y]):
            raise TypeError("FeatureTensorDataset: all inputs must be torch.Tensors")

        if x_stft.ndim != 4:
            raise ValueError(
                f"FeatureTensorDataset: x_stft must be 4D (N, 2, F, T); got {tuple(x_stft.shape)}")
        if x_stft.shape[1] != 2:
            raise ValueError(
                f"FeatureTensorDataset: x_stft channel dim must be 2; got {x_stft.shape[1]}")

        if x_iq.ndim != 3:
            raise ValueError(
                f"FeatureTensorDataset: x_iq must be 3D (N, 2, L); got {tuple(x_iq.shape)}")
        if x_iq.shape[1] != 2:
            raise ValueError(
                f"FeatureTensorDataset: x_iq channel dim must be 2 (real, imag); got {x_iq.shape[1]}")

        if y.ndim != 1:
            raise ValueError(
                f"FeatureTensorDataset: y must be 1D (N,); got {tuple(y.shape)}")

        if not (x_stft.shape[0] == x_iq.shape[0] == y.shape[0]):
            raise ValueError(
                f"FeatureTensorDataset: batch sizes must match. "
                f"Got STFT={x_stft.shape[0]}, IQ={x_iq.shape[0]}, y={y.shape[0]}")

        self.X_stft = x_stft.float()
        self.X_iq   = x_iq.float()
        self.y      = y.long()

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.X_stft[idx], self.X_iq[idx], self.y[idx]