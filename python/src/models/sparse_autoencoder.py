from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseAutoencoder(nn.Module):
    """
    Sparse autoencoder over binary FusedDRSN survival masks.

    Dictionary size is principled: num_classes × k_prototypes atoms, one per
    prototype slot.  This aligns the SAE's learned atoms with the HammingCodebook
    prototypes so that sparse codes become class-prototype indicators.

    Encoder : mask m (B, D)  →  pre-activation a (B, M)
                               →  sparse code z via TopK
    Decoder : z (B, M)       →  reconstruction m̂ (B, D)

    Loss (call .loss()):
        target      = codebook.nearest_prototype(m)   if codebook is given
                    = m                               otherwise (fallback)
        recon_loss  = MSE(m̂, target)     reconstruction toward clean prototype
        sparsity    = mean(|z|)           L1 on post-TopK activations
        total       = recon_loss + λ * sparsity

    OSR score at inference: per-sample MSE between mask and its reconstruction.
    Known masks reconstruct cleanly (SAE trained on their prototypes);
    unknown masks fire unfamiliar atom combinations → high error.

    Parameters
    ----------
    input_dim    : D  — fingerprint_dim of FusedDRSN (e.g. 256)
    num_classes  : C  — number of known classes
    k_prototypes : k  — prototypes per class; dict_size = C × k
    top_k        : K  — atoms active per sample; None → dict_size // 5
    lambda_l1    : weighting on the L1 sparsity term
    """

    def __init__(
            self,
            input_dim:    int   = 256,
            num_classes:  int   = 10,
            k_prototypes: int   = 4,
            top_k:        int | None = None,
            lambda_l1:    float = 1e-3,
    ):
        super().__init__()
        self.input_dim    = input_dim
        self.dict_size    = num_classes * k_prototypes
        self.top_k        = top_k if top_k is not None else max(1, self.dict_size // 5)
        self.lambda_l1    = lambda_l1

        self.encoder = nn.Linear(input_dim, self.dict_size, bias=True)
        self.decoder = nn.Linear(self.dict_size, input_dim, bias=True)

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
            m:          torch.Tensor,
            codebook=None,
            reduction:  str = "mean",
    ) -> tuple[torch.Tensor, dict]:
        """
        Compute total SAE loss + diagnostics dict.

        When codebook is provided the reconstruction target is the nearest
        prototype (clean) rather than the raw (possibly noisy) input mask.
        This forces SAE atoms to align with prototype space.

        Returns
        -------
        total_loss : scalar
        info       : {"recon": float, "sparsity": float, "total": float}
        """
        z, m_hat = self.forward(m)

        target = codebook.nearest_prototype(m) if codebook is not None else m
        recon    = F.mse_loss(m_hat, target.float(), reduction=reduction)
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