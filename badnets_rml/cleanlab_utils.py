from __future__ import annotations

from argparse import Namespace
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset

from badnets_rml.models import build_model
from badnets_rml.train import train_model


@torch.no_grad()
def predict_proba(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    probs = []
    for batch in loader:
        x, y = batch[:2]
        x = x.to(device)
        logits = model(x)
        p = torch.softmax(logits, dim=1)
        probs.append(p.cpu().numpy())
    return np.concatenate(probs, axis=0)


def extract_labels_from_dataset(dataset) -> np.ndarray:
    labels = []
    for i in range(len(dataset)):
        item = dataset[i]
        labels.append(int(item[1]))
    return np.asarray(labels, dtype=np.int64)


def build_loader_from_subset(dataset, indices, batch_size: int, shuffle: bool, num_workers: int):
    subset = Subset(dataset, indices)
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )


def estimate_oof_pred_probs(
    train_dataset,
    model_name: str,
    num_classes: int,
    device: torch.device,
    batch_size: int = 256,
    num_workers: int = 0,
    epochs: int = 5,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    early_stop_patience: int = 3,
    n_splits: int = 5,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    为 cleanlab 生成 out-of-fold predicted probabilities.
    返回:
        labels: shape (N,)
        pred_probs: shape (N, K)
    """
    labels = extract_labels_from_dataset(train_dataset)
    pred_probs = np.zeros((len(train_dataset), num_classes), dtype=np.float32)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(len(labels)), labels), start=1):
        print(f"[cleanlab] OOF fold {fold}/{n_splits}")

        model = build_model(model_name, num_classes=num_classes)

        train_loader = build_loader_from_subset(
            train_dataset, tr_idx, batch_size=batch_size, shuffle=True, num_workers=num_workers
        )
        val_loader = build_loader_from_subset(
            train_dataset, va_idx, batch_size=batch_size, shuffle=False, num_workers=num_workers
        )

        model, _ = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            early_stop_patience=early_stop_patience,
        )

        fold_probs = predict_proba(model, val_loader, device)
        pred_probs[va_idx] = fold_probs

    return labels, pred_probs