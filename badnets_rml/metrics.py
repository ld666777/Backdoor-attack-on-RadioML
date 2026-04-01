from __future__ import annotations

from typing import Dict, Optional

import numpy as np



def accuracy_by_snr(preds: np.ndarray, labels: np.ndarray, snr: Optional[np.ndarray]) -> Dict[str, float]:
    if snr is None:
        return {}
    metrics = {}
    for s in sorted(np.unique(snr)):
        idx = snr == s
        if idx.sum() == 0:
            continue
        metrics[str(int(s))] = float((preds[idx] == labels[idx]).mean())
    return metrics



def attack_success_rate(preds: np.ndarray, target_labels: np.ndarray) -> float:
    if len(preds) == 0:
        return 0.0
    return float((preds == target_labels).mean())



def asr_by_snr(preds: np.ndarray, target_labels: np.ndarray, snr: Optional[np.ndarray]) -> Dict[str, float]:
    if snr is None:
        return {}
    metrics = {}
    for s in sorted(np.unique(snr)):
        idx = snr == s
        if idx.sum() == 0:
            continue
        metrics[str(int(s))] = float((preds[idx] == target_labels[idx]).mean())
    return metrics
