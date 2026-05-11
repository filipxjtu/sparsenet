from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Shared primitives
# =============================================================================

def _cubic_threshold(x: torch.Tensor, tau: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    threshold = tau * ref.detach()
    inside    = torch.abs(x) < threshold
    safe_thr  = threshold.clamp(min=1e-4)
    y_inside  = (x ** 3) / (3.0 * safe_thr ** 2)
    y_outside = x - torch.sign(x) * (2.0 / 3.0) * threshold
    return torch.where(inside, y_inside, y_outside)


def _drop_path(x: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    if p <= 0.0 or not training:
        return x
    keep  = 1.0 - p
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    return x * x.new_empty(shape).bernoulli_(keep) / keep


# =============================================================================
# Residual conv stage — 1D (IQ encoder)
# =============================================================================

class _ResStage1D(nn.Module):
    """Single-conv residual stage with 1×1 shortcut when dims change."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3,
                 stride: int = 1, drop_path: float = 0.0):
        super().__init__()
        self.dp  = drop_path
        self.conv = nn.Conv1d(in_ch, out_ch, kernel, stride=stride,
                              padding=kernel // 2, bias=False)
        self.bn   = nn.BatchNorm1d(out_ch)
        self.skip = (nn.Sequential(
                         nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
                         nn.BatchNorm1d(out_ch))
                     if stride != 1 or in_ch != out_ch else nn.Identity())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = _drop_path(self.bn(self.conv(x)), self.dp, self.training)
        return F.relu(out + self.skip(x), inplace=True)


# =============================================================================
# Residual DRSN — 1D (IQ encoder branch output)
# =============================================================================

class _DRSN1D(nn.Module):
    """Depthwise-sep residual cubic-threshold block."""

    def __init__(self, ch: int, reduction: int = 4, drop_path: float = 0.0):
        super().__init__()
        self.dp        = drop_path
        self.transform = nn.Sequential(
            nn.Conv1d(ch, ch, 3, padding=1, groups=ch, bias=False),   # depthwise
            nn.Conv1d(ch, ch, 1, bias=False),                          # pointwise
            nn.BatchNorm1d(ch),
        )
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1), nn.Flatten(1),
            nn.Linear(ch, max(ch // reduction, 4), bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(max(ch // reduction, 4), ch, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.transform(x)
        tau = self.gate(out).unsqueeze(-1)
        ref = torch.abs(out).mean(dim=-1, keepdim=True)
        out = _drop_path(_cubic_threshold(out, tau, ref), self.dp, self.training)
        return x + out


# =============================================================================
# Residual DRSN — 2D (STFT encoder branch output)
# =============================================================================

class _DRSN2D(nn.Module):
    """2-D analogue of _DRSN1D."""

    def __init__(self, ch: int, reduction: int = 4, drop_path: float = 0.0):
        super().__init__()
        self.dp        = drop_path
        self.transform = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False),
            nn.Conv2d(ch, ch, 1, bias=False),
            nn.BatchNorm2d(ch),
        )
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(1),
            nn.Linear(ch, max(ch // reduction, 4), bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(max(ch // reduction, 4), ch, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.transform(x)
        tau = self.gate(out).view(x.size(0), x.size(1), 1, 1)
        ref = torch.abs(out).mean(dim=(2, 3), keepdim=True)
        out = _drop_path(_cubic_threshold(out, tau, ref), self.dp, self.training)
        return x + out


# =============================================================================
# FusedDRSN — produces the sparse activation fingerprint + binary mask
# =============================================================================

class FusedDRSN(nn.Module):
    """
    Vector-valued residual cubic-threshold on the fused fingerprint.

    forward(x)                  → refined fp  (B, D)
    forward(x, return_mask=True) → (refined fp, binary mask m ∈ {0,1}^D)

    The mask encodes WHICH channels survive shrinkage — the identity of the
    firing pattern, independent of activation magnitude.  This is the sparse
    activation fingerprint used by the Hamming codebook and the SAE.
    """

    def __init__(self, dim: int, reduction: int = 4, drop_path: float = 0.0):
        super().__init__()
        self.dp        = drop_path
        self.transform = nn.Sequential(
            nn.Linear(dim, dim, bias=False),
            nn.BatchNorm1d(dim),
        )
        self.gate = nn.Sequential(
            nn.Linear(dim, max(dim // reduction, 4), bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(max(dim // reduction, 4), dim, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, return_mask: bool = False):
        out = self.transform(x)
        tau = self.gate(out)
        ref = torch.abs(out).mean(dim=1, keepdim=True)

        if return_mask:
            mask = (torch.abs(out) >= (tau * ref).detach()).to(out.dtype)
        else:
            mask = None

        out = _drop_path(_cubic_threshold(out, tau, ref), self.dp, self.training)
        fp  = x + out

        return (fp, mask) if return_mask else fp


# =============================================================================
# Residual conv stage — 2D (STFT encoder)
# =============================================================================

class _ResStage2D(nn.Module):
    """Depthwise-sep 2-D residual stage."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1,
                 drop_path: float = 0.0):
        super().__init__()
        self.dp  = drop_path
        self.dw  = nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1,
                             groups=in_ch, bias=False)
        self.pw  = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn  = nn.BatchNorm2d(out_ch)
        self.skip = (nn.Sequential(
                         nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                         nn.BatchNorm2d(out_ch))
                     if stride != 1 or in_ch != out_ch else nn.Identity())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = _drop_path(self.bn(self.pw(self.dw(x))), self.dp, self.training)
        return F.relu(out + self.skip(x), inplace=True)


# =============================================================================
# Cosine classifier (NormFace)
# =============================================================================

class CosineClassifier(nn.Module):
    def __init__(self, in_features: int, num_classes: int,
                 scale: float = 16.0, margin: float = 0.0):
        super().__init__()
        self.num_classes = num_classes
        self.margin      = margin
        self.weight      = nn.Parameter(torch.empty(num_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.register_buffer("log_scale",
                             torch.log(torch.tensor(float(scale))))

    @property
    def scale(self) -> torch.Tensor:
        return self.log_scale.exp()

    def forward(self, fp: torch.Tensor,
                labels: torch.Tensor | None = None) -> torch.Tensor:
        cos = F.normalize(fp, p=2, dim=1) @ F.normalize(self.weight, p=2, dim=1).t()
        if self.margin > 0.0 and labels is not None and self.training:
            cos = cos - F.one_hot(labels, self.num_classes).to(cos.dtype) * self.margin
        return self.scale * cos


# =============================================================================
# IQ encoder
# =============================================================================

class IQEncoder(nn.Module):
    """
    1-D encoder for complex IQ waveforms.

    Input : x_iq  (B, 2, L)   — real, imag
    Output: feature vector     (B, branch_dim)

    Architecture
    ------------
    Stem  : large-kernel conv that sees both I and Q jointly from the first
            layer — the 2-channel input already encodes the complex plane.
    Stage 2–3: residual conv stages doubling channels, halving time.
    DRSN  : noise-adaptive shrinkage at the deepest stage only.
    Pool  : global average → (B, branch_dim).
    """

    def __init__(self, branch_dim: int = 128, drop_path: float = 0.0):
        super().__init__()
        # Stem: 2-ch → 32-ch, kernel=7, stride=4
        self.stem = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=7, stride=4, padding=3, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )
        self.stage2 = _ResStage1D(32, 64,         kernel=5, stride=4,
                                  drop_path=drop_path * 0.5)
        self.stage3 = _ResStage1D(64, branch_dim, kernel=3, stride=2,
                                  drop_path=drop_path * 0.75)
        self.drsn   = _DRSN1D(branch_dim, drop_path=drop_path)
        self.pool   = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.drsn(x)
        return torch.flatten(self.pool(x), 1)   # (B, branch_dim)


# =============================================================================
# STFT encoder
# =============================================================================

class STFTEncoder(nn.Module):
    """
    2-D encoder for the STFT spectrogram.

    Input : x_stft  (B, 2, F, T)  — log-mag, phase-diff
    Output: feature vector          (B, branch_dim)

    Architecture
    ------------
    Stem  : 2-ch → 32-ch 2-D conv.
    Stage 2–3: depthwise-sep 2-D residual stages.
    DRSN  : 2-D noise-adaptive shrinkage at deepest stage.
    Pool  : global average → (B, branch_dim).

    Deliberately single-stream (no coord/trajectory split) — a single
    depthwise-sep stack is sufficient and cheaper.
    """

    def __init__(self, branch_dim: int = 128, drop_path: float = 0.0):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.stage2 = _ResStage2D(32, 64,         stride=2,
                                   drop_path=drop_path * 0.5)
        self.stage3 = _ResStage2D(64, branch_dim, stride=2,
                                   drop_path=drop_path * 0.75)
        self.drsn   = _DRSN2D(branch_dim, drop_path=drop_path)
        self.pool   = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.drsn(x)
        return torch.flatten(self.pool(x), 1)   # (B, branch_dim)


# =============================================================================
# SparseNet — main model
# =============================================================================

class SparseNet(nn.Module):
    """
    Dual-branch sparse-activation classifier + OSR backbone.

    Inputs  : x_stft (B, 2, F, T),  x_iq (B, 2, L)
    Outputs : logits (B, C)
              optionally: supcon projection z (B, supcon_dim)

    The FusedDRSN at the fingerprint stage produces:
      - refined fp   → cosine classifier
      - binary mask m → Hamming codebook + SAE (OSR)

    forward()                  → logits
    forward(return_mask=True)  → (logits, fp, mask)   ← used by trainer & SAE
    extract_fingerprint()      → (fp, mask)            ← used by diagnostics
    """

    def __init__(
            self,
            num_classes:      int   = 10,
            branch_dim:       int   = 128,
            fingerprint_dim:  int   = 256,
            supcon_dim:       int   = 128,
            cosine_scale:     float = 16.0,
            cosine_margin:    float = 0.0,
            stochastic_depth: float = 0.10,
    ):
        super().__init__()
        self.branch_dim      = branch_dim
        self.fingerprint_dim = fingerprint_dim

        sd = stochastic_depth   # shorthand

        self.iq_encoder   = IQEncoder(branch_dim,   drop_path=sd)
        self.stft_encoder = STFTEncoder(branch_dim, drop_path=sd)

        # Concat + project: [f_iq ‖ f_stft] → fingerprint_dim
        self.fusion = nn.Sequential(
            nn.Linear(branch_dim * 2, fingerprint_dim, bias=False),
            nn.BatchNorm1d(fingerprint_dim),
            nn.ReLU(inplace=True),
        )

        # Sparse-activation fingerprint layer — THE contract point
        self.fused_drsn = FusedDRSN(fingerprint_dim,
                                     reduction=4, drop_path=sd)

        # SupCon projection head (used during training only)
        self.supcon_head = nn.Sequential(
            nn.Linear(fingerprint_dim, fingerprint_dim, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(fingerprint_dim, supcon_dim, bias=False),
        )

        self.drop = nn.Dropout(0.3)
        self.classifier = CosineClassifier(fingerprint_dim, num_classes,
                                           scale=cosine_scale,
                                           margin=cosine_margin)

    # ------------------------------------------------------------------
    def _encode(self, x_stft: torch.Tensor,
                x_iq: torch.Tensor) -> torch.Tensor:
        f_iq   = self.iq_encoder(x_iq)
        f_stft = self.stft_encoder(x_stft)
        return self.fusion(torch.cat([f_iq, f_stft], dim=1))

    # ------------------------------------------------------------------
    def forward(
            self,
            x_stft:           torch.Tensor,
            x_iq:             torch.Tensor,
            labels:           torch.Tensor | None = None,
            return_mask:      bool = False,
            return_supcon:    bool = False,
    ):
        """
        Parameter
        ----------
        return_mask    : also return (fp, mask) — needed by the trainer for
                         SAE loss and Hamming codebook update.
        return_supcon  : also return L2-normalised SupCon projection z.

        Returns (all optional fields appended in order):
            logits                             always
            z          (B, supcon_dim)         if return_supcon
            fp         (B, fingerprint_dim)    if return_mask
            mask       (B, fingerprint_dim)    if return_mask
        """
        fused = self._encode(x_stft, x_iq)

        if return_mask:
            fp, mask = self.fused_drsn(fused, return_mask=True)
        else:
            fp   = self.fused_drsn(fused)
            mask = None

        logits = self.classifier(self.drop(fp), labels=labels)

        out = [logits]
        if return_supcon:
            out.append(F.normalize(self.supcon_head(fp), p=2, dim=1))
        if return_mask:
            out.extend([fp, mask])

        return out[0] if len(out) == 1 else tuple(out)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def extract_fingerprint(
            self,
            x_stft: torch.Tensor,
            x_iq:   torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (fp, mask) — used by diagnostics and codebook fill."""
        fused = self._encode(x_stft, x_iq)
        return self.fused_drsn(fused, return_mask=True)

    @torch.no_grad()
    def extract_embedding(
            self,
            x_stft: torch.Tensor,
            x_iq:   torch.Tensor,
    ) -> torch.Tensor:
        """Returns fp only — used by t-SNE / confusion diagnostics."""
        fp, _ = self.extract_fingerprint(x_stft, x_iq)
        return fp