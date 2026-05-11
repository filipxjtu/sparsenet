from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader


def train_one_epoch(
        model:            nn.Module,
        loader:           DataLoader,
        optimizer:        torch.optim.Optimizer,
        criterion_ce:     nn.Module,
        criterion_supcon: nn.Module,
        sae:              nn.Module,
        device:           torch.device,
        lambda_supcon:    float = 0.1,
        lambda_sae:       float = 0.1,
) -> tuple[float, float, float, float]:
    """
    Unified single-phase training loop: CE + SupCon + SAE reconstruction.

    One forward pass per batch via return_mask=True + return_supcon=True.
    The SAE loss flows back through the mask into FusedDRSN, reinforcing
    structured sparse codes alongside the classifier signal.

    Returns
    -------
    (mean_total, mean_ce, mean_supcon, mean_sae)  — all per-sample averages
    """
    model.train()
    sae.train()

    t_total = t_ce = t_supcon = t_sae = 0.0
    n = 0

    for x_stft, x_iq, y in loader:
        x_stft = x_stft.to(device)
        x_iq   = x_iq.to(device)
        y      = y.to(device)

        optimizer.zero_grad()

        # Single forward: get logits, supcon projection, fingerprint, mask
        logits, z, fp, mask = model(
            x_stft, x_iq,
            labels=y,
            return_mask=True,
            return_supcon=True,
        )

        ce_loss     = criterion_ce(logits, y)
        supcon_loss = criterion_supcon(z, y)
        sae_loss, _ = sae.loss(mask)

        loss = ce_loss + lambda_supcon * supcon_loss + lambda_sae * sae_loss
        loss.backward()
        optimizer.step()

        bs       = y.size(0)
        t_total  += loss.item()        * bs
        t_ce     += ce_loss.item()     * bs
        t_supcon += supcon_loss.item() * bs
        t_sae    += sae_loss.item()    * bs
        n        += bs

    if n == 0:
        raise RuntimeError("train_one_epoch: empty DataLoader.")

    return t_total / n, t_ce / n, t_supcon / n, t_sae / n


@torch.no_grad()
def evaluate(
        model:        nn.Module,
        loader:       DataLoader,
        criterion_ce: nn.Module,
        device:       torch.device,
) -> tuple[float, float]:
    """CE loss + accuracy on a validation or test loader."""
    model.eval()

    t_loss = 0.0
    correct = total = 0

    for x_stft, x_iq, y in loader:
        x_stft = x_stft.to(device)
        x_iq   = x_iq.to(device)
        y      = y.to(device)

        logits = model(x_stft, x_iq)
        loss   = criterion_ce(logits, y)

        bs      = y.size(0)
        t_loss += loss.item() * bs
        correct += (logits.argmax(1) == y).sum().item()
        total   += bs

    if total == 0:
        raise RuntimeError("evaluate: empty DataLoader.")

    return t_loss / total, correct / total