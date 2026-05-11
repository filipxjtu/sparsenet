from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseAutoencoder(nn.Module):
    """
    Sparse autoencoder over binary FusedDRSN survival masks.

    Encoder : mask m (B, D)  →  pre-activation a (B, M)
                               →  sparse code z via TopK
    Decoder : z (B, M)       →  reconstruction m̂ (B, D)

    Loss (call .loss()):
        recon_loss  = MSE(m̂, m)            reconstruction fidelity
        sparsity    = mean(|z|)            L1 on post-TopK activations
        total       = recon_loss + λ * sparsity

    OSR score at inference: recon_loss per sample — knowns reconstruct
    cleanly; unknowns fire unfamiliar atom combinations → high error.

    Parameters
    ----------
    input_dim   : D — fingerprint_dim of FusedDRSN (e.g. 256)
    dict_size   : M — number of learned atoms (e.g. 512, should be > D)
    top_k       : K — how many atoms fire per sample (e.g. 32)
    lambda_l1   : weighting on the L1 sparsity term
    """

    def __init__(
            self,
            input_dim:  int   = 256,
            dict_size:  int   = 512,
            top_k:      int   = 32,
            lambda_l1:  float = 1e-3,
    ):
        super().__init__()
        self.input_dim  = input_dim
        self.dict_size  = dict_size
        self.top_k      = top_k
        self.lambda_l1  = lambda_l1

        self.encoder = nn.Linear(input_dim, dict_size, bias=True)
        self.decoder = nn.Linear(dict_size, input_dim, bias=True)

    # ------------------------------------------------------------------
    def _encode(self, m: torch.Tensor) -> torch.Tensor:
        """TopK sparse activation: only the k largest values survive."""
        a = F.relu(self.encoder(m))                          # (B, M)
        if self.top_k >= self.dict_size:
            return a
        topk_vals, topk_idx = a.topk(self.top_k, dim=1)
        z = torch.zeros_like(a)
        z.scatter_(1, topk_idx, topk_vals)
        return z                                             # (B, M)  sparse

    # ------------------------------------------------------------------
    def forward(self, m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns (z, m_hat).
        z     : sparse latent code  (B, M)
        m_hat : reconstruction      (B, D)  — sigmoid so output ∈ (0,1)
        """
        z     = self._encode(m)
        m_hat = torch.sigmoid(self.decoder(z))
        return z, m_hat

    # ------------------------------------------------------------------
    def loss(
            self,
            m: torch.Tensor,
            reduction: str = "mean",
    ) -> tuple[torch.Tensor, dict]:
        """
        Compute total SAE loss + diagnostics dict.

        Returns
        -------
        total_loss : scalar
        info       : {"recon": float, "sparsity": float, "total": float}
        """
        z, m_hat = self.forward(m)

        recon    = F.mse_loss(m_hat, m.float(), reduction=reduction)
        sparsity = z.abs().mean()
        total    = recon + self.lambda_l1 * sparsity

        return total, {
            "recon":    recon.item(),
            "sparsity": sparsity.item(),
            "total":    total.item(),
        }

    # ------------------------------------------------------------------
    @torch.no_grad()
    def reconstruction_error(self, m: torch.Tensor) -> torch.Tensor:
        """
        Per-sample MSE reconstruction error — used as the OSR score.
        Returns (B,) float tensor.  Higher = more likely unknown.
        """
        _, m_hat = self.forward(m)
        return F.mse_loss(m_hat, m.float(), reduction="none").mean(dim=1)