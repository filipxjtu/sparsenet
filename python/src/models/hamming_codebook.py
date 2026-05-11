from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


class HammingCodebook(nn.Module):
    """
    Per-class EMA codebook over binary FusedDRSN survival masks.

    k soft prototypes per class, updated online via nearest-Hamming assignment.
    Binarised at threshold 0.5 for distance queries.

    update()                        — called each training batch
    hamming_distance_all_classes()  — returns (B, C) distances for OSR scoring
    nearest_prototype()             — returns (B, D) closest soft prototype
    convergence_stats()             — diagnostics
    """

    def __init__(
            self,
            num_classes:  int,
            code_dim:     int,
            k:            int   = 4,
            ema_momentum: float = 0.95,
    ):
        super().__init__()
        self.num_classes  = num_classes
        self.code_dim     = code_dim
        self.k            = k
        self.ema_momentum = ema_momentum

        # Soft prototypes: uninitialised slots sit at 0.5 → Hamming distance ≈ 0.5
        self.register_buffer("prototypes_soft",
                             torch.full((num_classes, k, code_dim), 0.5))
        self.register_buffer("initialised",
                             torch.zeros(num_classes, k, dtype=torch.bool))
        self.register_buffer("update_counts",
                             torch.zeros(num_classes, k, dtype=torch.long))

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _binary(self) -> torch.Tensor:
        return (self.prototypes_soft >= 0.5).to(self.prototypes_soft.dtype)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def update(self, masks: torch.Tensor, labels: torch.Tensor,
               momentum: float | None = None) -> None:
        """
        masks  : (B, D)  float binary {0., 1.}
        labels : (B,)    int class ids  (-1 = ignore)
        """
        m = momentum if momentum is not None else self.ema_momentum

        for c in labels.unique():
            cid = int(c.item())
            if cid < 0:
                continue

            cm = masks[labels == c]
            if cm.numel() == 0:
                continue

            # Cold-start: fill uninitialised slots first
            for kid in range(self.k):
                if self.initialised[cid, kid]:
                    continue
                if cm.shape[0] == 0:
                    break
                self.prototypes_soft[cid, kid] = cm[0]
                self.initialised[cid, kid]     = True
                self.update_counts[cid, kid]   = 1
                cm = cm[1:]

            if cm.shape[0] == 0:
                continue

            # Nearest-Hamming assignment
            bp    = (self.prototypes_soft[cid] >= 0.5).to(cm.dtype)  # (k, D)
            hdist = (cm.unsqueeze(1) - bp.unsqueeze(0)).abs().mean(dim=-1)  # (B', k)
            nearest = hdist.argmin(dim=1)

            for kid in range(self.k):
                sel = cm[nearest == kid]
                if sel.shape[0] == 0:
                    continue
                self.prototypes_soft[cid, kid] = (
                    m * self.prototypes_soft[cid, kid]
                    + (1.0 - m) * sel.float().mean(dim=0)
                )
                self.update_counts[cid, kid] += sel.shape[0]

    # ------------------------------------------------------------------
    @torch.no_grad()
    def hamming_distance_all_classes(self, masks: torch.Tensor) -> torch.Tensor:
        """
        Returns (B, C) normalised Hamming distance to nearest prototype per class.
        Uses the identity  |a-b| = a + b - 2ab  for binary tensors.
        """
        bp  = self._binary()          # (C, k, D)
        mb  = masks.float()           # (B, D)
        D   = mb.size(1)

        term_a = mb.mean(dim=1, keepdim=True).unsqueeze(2)          # (B, 1, 1)
        term_b = bp.mean(dim=-1).unsqueeze(0)                        # (1, C, k)
        cross  = torch.einsum("bd,ckd->bck", mb, bp) / D            # (B, C, k)

        hdist  = (term_a + term_b - 2.0 * cross).clamp(0.0, 1.0)   # (B, C, k)
        return hdist.min(dim=-1).values                               # (B, C)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def nearest_prototype(self, masks: torch.Tensor) -> torch.Tensor:
        """
        For each mask return the soft prototype closest in Hamming distance.
        Returns (B, D) — used as the SAE reconstruction target so the SAE
        learns to project onto prototype space rather than noisy inputs.
        """
        B, D    = masks.size()
        C, k, _ = self.prototypes_soft.shape
        mb      = masks.float()

        bp      = self._binary()                                          # (C, k, D)
        term_a  = mb.mean(dim=1, keepdim=True).unsqueeze(2)              # (B, 1, 1)
        term_b  = bp.mean(dim=-1).unsqueeze(0)                           # (1, C, k)
        cross   = torch.einsum("bd,ckd->bck", mb, bp) / D               # (B, C, k)
        hdist   = (term_a + term_b - 2.0 * cross).clamp(0.0, 1.0)      # (B, C, k)

        flat_dist = hdist.view(B, C * k)                                  # (B, C*k)
        flat_soft = self.prototypes_soft.view(C * k, D)                   # (C*k, D)
        return flat_soft[flat_dist.argmin(dim=1)]                         # (B, D)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def convergence_stats(self) -> Dict[str, torch.Tensor]:
        bp   = self._binary()                                         # (C, k, D)
        diff = (bp.unsqueeze(2) - bp.unsqueeze(1)).abs().mean(dim=-1)# (C, k, k)
        eye  = torch.eye(self.k, device=bp.device).unsqueeze(0)
        denom = max(1, self.k * (self.k - 1))
        spread = ((diff) * (1.0 - eye)).sum(dim=(1, 2)) / denom      # (C,)
        return {
            "spread_per_class":   spread,
            "firing_rate":        bp.mean(dim=-1).mean(dim=-1),       # (C,)
            "pct_initialised":    self.initialised.float().mean(),
            "mean_updates":       self.update_counts.float().mean(),
        }