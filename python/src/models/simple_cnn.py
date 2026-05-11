from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """
    Lightweight dual-branch baseline.

    Inputs : x_stft (B, 2, F, T),  x_iq (B, 2, L)
    Output : logits (B, num_classes)
    """

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()

        self.stft_branch = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        self.iq_branch = nn.Sequential(
            nn.Conv1d(2, 16, 5, padding=2), nn.ReLU(inplace=True),
            nn.MaxPool1d(4),
            nn.Conv1d(16, 32, 5, padding=2), nn.ReLU(inplace=True),
            nn.MaxPool1d(4),
            nn.Conv1d(32, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )

        # 64 (STFT) + 64 (IQ) = 128
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def _features(self, x_stft: torch.Tensor,
                  x_iq: torch.Tensor) -> torch.Tensor:
        z_stft = torch.flatten(self.stft_branch(x_stft), 1)
        z_iq   = torch.flatten(self.iq_branch(x_iq),     1)
        return torch.cat([z_stft, z_iq], dim=1)

    def forward(self, x_stft: torch.Tensor, x_iq: torch.Tensor,
                **_) -> torch.Tensor:
        return self.classifier(self._features(x_stft, x_iq))

    def extract_embedding(self, x_stft: torch.Tensor,
                          x_iq: torch.Tensor) -> torch.Tensor:
        return self._features(x_stft, x_iq)