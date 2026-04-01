from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np


def plot_signal_pair(
    clean_sample: np.ndarray,
    poisoned_sample: np.ndarray,
    save_path: str,
    title: str = "Signal Trigger Example",
):
    clean_sample = np.asarray(clean_sample)
    poisoned_sample = np.asarray(poisoned_sample)
    t = np.arange(clean_sample.shape[1])

    fig, axes = plt.subplots(2, 2, figsize=(12, 6))
    axes[0, 0].plot(t, clean_sample[0])
    axes[0, 0].set_title("Clean I")

    axes[0, 1].plot(t, poisoned_sample[0])
    axes[0, 1].set_title("Triggered I")

    axes[1, 0].plot(t, clean_sample[1])
    axes[1, 0].set_title("Clean Q")

    axes[1, 1].plot(t, poisoned_sample[1])
    axes[1, 1].set_title("Triggered Q")

    for ax in axes.flat:
        ax.set_xlabel("Time index")
        ax.grid(True, alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_constellation_pair(
    clean_sample: np.ndarray,
    poisoned_sample: np.ndarray,
    save_path: str,
):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].scatter(clean_sample[0], clean_sample[1], s=16, alpha=0.8)
    axes[0].set_title("Clean Constellation")

    axes[1].scatter(poisoned_sample[0], poisoned_sample[1], s=16, alpha=0.8)
    axes[1].set_title("Triggered Constellation")

    for ax in axes:
        ax.set_xlabel("I")
        ax.set_ylabel("Q")
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_curves(metric_dict: Dict[str, float], save_path: str, ylabel: str, title: str):
    if not metric_dict:
        return

    xs = [int(k) for k in metric_dict.keys()]
    ys = [metric_dict[str(k)] for k in xs]

    plt.figure(figsize=(8, 4))
    plt.plot(xs, ys, marker="o")
    plt.xlabel("SNR (dB)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(cm, class_names, save_path, title, normalize=True):
    if cm.size == 0:
        return

    cm = np.asarray(cm, dtype=np.float64)

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        cm_show = cm / row_sums
    else:
        cm_show = cm

    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(
        cm_show,
        interpolation="nearest",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0 if normalize else None,
    )
    fig.colorbar(im, ax=ax)

    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)

    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    ax.set_title(title)

    thresh = 0.5 if normalize else (cm_show.max() / 2.0 if cm_show.size > 0 else 0.0)
    for i in range(cm_show.shape[0]):
        for j in range(cm_show.shape[1]):
            txt = f"{cm_show[i, j]:.2f}" if normalize else f"{int(cm_show[i, j])}"
            ax.text(
                j,
                i,
                txt,
                ha="center",
                va="center",
                color="white" if cm_show[i, j] > thresh else "black",
            )

    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_training_history(history: Dict[str, List[float]], save_path: str):
    if not history:
        return

    train_loss = history.get("train_loss", [])
    val_loss = history.get("val_loss", [])
    train_acc = history.get("train_acc", [])
    val_acc = history.get("val_acc", [])

    max_len = max(len(train_loss), len(val_loss), len(train_acc), len(val_acc), 0)
    if max_len == 0:
        return

    epochs = list(range(1, max_len + 1))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Loss
    if len(train_loss) > 0:
        axes[0].plot(range(1, len(train_loss) + 1), train_loss, marker="o", label="Train Loss")
    if len(val_loss) > 0:
        axes[0].plot(range(1, len(val_loss) + 1), val_loss, marker="s", label="Val Loss")

    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    if len(train_acc) > 0:
        axes[1].plot(range(1, len(train_acc) + 1), train_acc, marker="o", label="Train Acc")
    if len(val_acc) > 0:
        axes[1].plot(range(1, len(val_acc) + 1), val_acc, marker="s", label="Val Acc")

    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)