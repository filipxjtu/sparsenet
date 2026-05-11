from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass(slots=True)
class HParams:

    # ── optimisation ──────────────────────────────────────────
    lr:           float = 1e-3
    weight_decay: float = 1e-4
    epochs:       int   = 30
    batch_size:   int   = 32

    # ── loss weights ──────────────────────────────────────────
    lambda_supcon: float = 0.1   # CE + λ_s · SupCon + λ_sae · SAE
    lambda_sae:    float = 0.1   # weight on total SAE loss (recon + λ_l1·sparsity)

    # ── SAE / Codebook ────────────────────────────────────────
    # dict_size = num_classes × k_prototypes  (principled, not arbitrary)
    k_prototypes:  int            = 4     # prototype slots per class
    sae_top_k:     Optional[int]  = None  # active atoms per sample; None → dict_size // 5
    sae_lambda_l1: float          = 1e-3  # sparsity weight inside SAE.loss()

    # ── model ─────────────────────────────────────────────────
    num_classes:     int   = 10
    branch_dim:      int   = 128
    fingerprint_dim: int   = 256
    supcon_dim:      int   = 128
    cosine_scale:    float = 16.0
    stochastic_depth: float = 0.10

    # ── device / reproducibility ──────────────────────────────
    device: str            = "auto"
    seed:   Optional[int]  = None