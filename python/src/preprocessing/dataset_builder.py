from __future__ import annotations

import numpy as np
import torch

from .stft import compute_stft
from ..dataio.dataset_artifact import DatasetArtifact


def build_feature_tensor(
        artifact: DatasetArtifact,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Convert a DatasetArtifact to model-ready dual tensors.

    STFT output : x_stft  (Ns, 2, F, T)   — log-mag + phase-diff
    IQ output   : x_iq    (Ns, 2, N)       — real, imag  (complex plane only)
    Labels      : y        (Ns,)
    """

    win_length = 128
    hop_length = 32
    N_fft      = 1024

    x_raw = artifact.X   # (N, Ns)  complex
    y     = artifact.y.reshape(-1)

    N  = x_raw.shape[0]
    Ns = x_raw.shape[1]

    # IQ: real + imag only — magnitude is redundant given the complex stem
    x_iq = np.empty((Ns, 2, N), dtype=np.float32)
    x_iq[:, 0, :] = np.real(x_raw).T
    x_iq[:, 1, :] = np.imag(x_raw).T

    stft_frames = []
    for i in range(Ns):
        s = compute_stft(x_raw[:, i], win_length, hop_length, N_fft)
        if not np.isfinite(s).all():
            raise ValueError(f"DatasetBuilder: STFT contains NaN or Inf at sample {i}")
        stft_frames.append(s)

    x_stft = np.stack(stft_frames, axis=0)   # (Ns, 2, F, T)
    assert x_stft.shape[1] == 2, "DatasetBuilder: expected 2-channel STFT"

    x_stft_tensor = torch.from_numpy(np.ascontiguousarray(x_stft.astype(np.float32)))
    x_iq_tensor   = torch.from_numpy(np.ascontiguousarray(x_iq.astype(np.float32)))
    y_tensor      = torch.from_numpy(y.astype(np.int64))

    return x_stft_tensor, x_iq_tensor, y_tensor