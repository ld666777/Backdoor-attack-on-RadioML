from __future__ import annotations

import torch
from torch import nn


class CLDNNClassifier(nn.Module):
    def __init__(self, num_classes: int, lstm_hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=7, padding=3),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
        )
        self.lstm = nn.LSTM(input_size=64, hidden_size=lstm_hidden, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(lstm_hidden, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.fc = nn.Linear(64, num_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = x.transpose(1, 2)
        _, (h_n, _) = self.lstm(x)
        feat = h_n[-1]
        feat = self.head(feat)
        return feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.extract_features(x)
        return self.fc(z)