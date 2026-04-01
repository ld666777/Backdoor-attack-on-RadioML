from __future__ import annotations

import torch
from torch import nn


class TemporalBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.relu1 = nn.ReLU(inplace=True)
        self.drop1 = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.relu2 = nn.ReLU(inplace=True)
        self.drop2 = nn.Dropout(dropout)
        self.downsample = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def _trim(self, x: torch.Tensor, trim: int) -> torch.Tensor:
        return x[:, :, :-trim] if trim > 0 else x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        trim = self.conv1.padding[0]
        out = self.drop1(self.relu1(self._trim(self.conv1(x), trim)))
        trim = self.conv2.padding[0]
        out = self.drop2(self.relu2(self._trim(self.conv2(out), trim)))
        return torch.relu(out + self.downsample(x))


class TCNClassifier(nn.Module):
    def __init__(self, num_classes: int, channels=(32, 64, 64), kernel_size: int = 5, dropout: float = 0.15):
        super().__init__()
        layers = []
        in_channels = 2
        for i, out_channels in enumerate(channels):
            layers.append(TemporalBlock(in_channels, out_channels, kernel_size=kernel_size, dilation=2 ** i, dropout=dropout))
            in_channels = out_channels
        self.network = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(in_channels, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.network(x)
        x = self.pool(x)
        return x.flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.extract_features(x)
        z = self.dropout(z)
        return self.fc(z)