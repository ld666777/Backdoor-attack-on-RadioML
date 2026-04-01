from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader

from badnets_rml.train import evaluate_model



def fine_tune_suspicious_model(
    model: nn.Module,
    clean_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 5,
    lr: float = 3e-4,
    freeze_feature_extractor: bool = False,
):
    if freeze_feature_extractor and hasattr(model, "feature_extractor"):
        for param in model.feature_extractor.parameters():
            param.requires_grad = False

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.to(device)

    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    best_val_acc = -1.0

    for _ in range(epochs):
        model.train()
        for batch in clean_loader:
            x, y = batch[:2]
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
        val_acc = float(evaluate_model(model, val_loader, device)["accuracy"])
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model
