from __future__ import annotations

from copy import deepcopy
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: Optional[nn.Module] = None,
) -> Dict[str, np.ndarray | float]:
    model.eval()
    total = 0
    correct = 0
    running_loss = 0.0

    all_logits: List[np.ndarray] = []
    all_preds: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_snrs: List[np.ndarray] = []

    for batch in loader:
        if len(batch) == 3:
            x, y, snr = batch
            snr_np = snr.numpy()
        else:
            x, y = batch
            snr_np = None

        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        preds = logits.argmax(dim=1)

        batch_size = y.size(0)
        total += batch_size
        correct += (preds == y).sum().item()

        if criterion is not None:
            loss = criterion(logits, y)
            running_loss += loss.item() * batch_size

        all_logits.append(logits.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_labels.append(y.cpu().numpy())

        if snr_np is not None:
            all_snrs.append(snr_np)

    logits_np = np.concatenate(all_logits, axis=0) if all_logits else np.empty((0, 0))
    preds_np = np.concatenate(all_preds, axis=0) if all_preds else np.empty((0,), dtype=np.int64)
    labels_np = np.concatenate(all_labels, axis=0) if all_labels else np.empty((0,), dtype=np.int64)
    snrs_np = np.concatenate(all_snrs, axis=0) if all_snrs else None

    cm = confusion_matrix(labels_np, preds_np) if len(labels_np) > 0 else np.empty((0, 0), dtype=np.int64)
    avg_loss = running_loss / max(total, 1) if criterion is not None else float("nan")

    return {
        "loss": avg_loss,
        "accuracy": (correct / max(total, 1)),
        "logits": logits_np,
        "preds": preds_np,
        "labels": labels_np,
        "snr": snrs_np,
        "confusion_matrix": cm,
    }


@torch.no_grad()
def extract_features(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    feats = []
    labels = []
    for batch in loader:
        x, y = batch[:2]
        x = x.to(device)
        z = model.extract_features(x)
        feats.append(z.cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(feats, axis=0), np.concatenate(labels, axis=0)


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int = 15,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    early_stop_patience: int = 5,
) -> Tuple[nn.Module, Dict[str, List[float]]]:
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.to(device)

    best_state = deepcopy(model.state_dict())
    best_val_acc = -1.0
    bad_epochs = 0

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    for epoch in range(epochs):
        model.train()
        total = 0
        correct = 0
        running_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}", leave=False)
        for batch in pbar:
            x, y = batch[:2]
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            batch_size = y.size(0)
            total += batch_size
            running_loss += loss.item() * batch_size
            correct += (logits.argmax(dim=1) == y).sum().item()

            pbar.set_postfix(
                train_loss=f"{running_loss / max(total, 1):.4f}",
                train_acc=f"{correct / max(total, 1):.4f}",
            )

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        val_metrics = evaluate_model(model, val_loader, device, criterion=criterion)
        val_loss = float(val_metrics["loss"])
        val_acc = float(val_metrics["accuracy"])

        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["train_acc"].append(float(train_acc))
        history["val_acc"].append(float(val_acc))

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"train_acc={train_acc:.4f} | val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= early_stop_patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    model.load_state_dict(best_state)
    return model, history