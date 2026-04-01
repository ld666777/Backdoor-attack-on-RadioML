from __future__ import annotations

import torch
from torch import nn


class CNN1DClassifier(nn.Module):
    """Lightweight 1D CNN for CPU-friendly RadioML experiments."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.AdaptiveAvgPool1d(1),
        )
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(32, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        z = self.feature_extractor(x)
        return z.flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.extract_features(x)
        z = self.dropout(z)
        return self.fc(z)
