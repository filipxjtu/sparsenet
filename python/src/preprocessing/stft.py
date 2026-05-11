from __future__ import annotations

import numpy as np


def compute_stft(
        x:          np.ndarray,
        win_length: int = 128,
        hop_length: int = 32,
        n_fft:      int = 1024,
) -> np.ndarray:
    """
    Short-time Fourier transform → 2-channel spectrogram.

    Returns
    -------
    s : ndarray, shape (2, F, T)
        Channel 0 — log-magnitude  : log1p(|S|)
        Channel 1 — phase difference: Δφ wrapped to (−π, π]
    """
    if x.ndim != 1:
        raise ValueError("compute_stft: expects a 1-D signal.")
    if n_fft < win_length:
        raise ValueError(f"n_fft ({n_fft}) must be >= win_length ({win_length}).")

    window = np.hanning(win_length)
    frames = [
        np.fft.fftshift(np.fft.fft(x[t:t + win_length] * window, n=n_fft))
        for t in range(0, len(x) - win_length + 1, hop_length)
    ]

    if not frames:
        raise ValueError("compute_stft: zero frames — check signal length vs win_length.")

    s       = np.stack(frames, axis=1)                          # (F, T) complex
    log_mag = np.log1p(np.abs(s))                               # (F, T)
    phase   = np.angle(s)                                       # (F, T)
    d_phi   = np.mod(np.diff(phase, axis=1, prepend=phase[:, :1]) + np.pi, 2 * np.pi) - np.pi

    return np.stack([log_mag, d_phi], axis=0).astype(np.float32)  # (2, F, T)