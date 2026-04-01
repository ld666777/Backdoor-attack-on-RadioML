from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np


@dataclass
class SpectralSignatureResult:
    keep_indices: np.ndarray
    remove_indices: np.ndarray
    scores: np.ndarray



def spectral_signature_filter(
    features: np.ndarray,
    labels: np.ndarray,
    remove_rate: float = 0.05,
    suspect_class: Optional[int] = None,
) -> SpectralSignatureResult:
    """
    Basic spectral signature defense.
    For each class, compute top singular direction of centered features and remove
    the top-scoring outliers projected onto that direction.
    """
    n = len(labels)
    scores = np.zeros(n, dtype=np.float32)
    remove_mask = np.zeros(n, dtype=bool)

    classes = [suspect_class] if suspect_class is not None else sorted(np.unique(labels).tolist())
    for c in classes:
        idx = np.where(labels == c)[0]
        if len(idx) < 4:
            continue
        feat_c = features[idx]
        feat_centered = feat_c - feat_c.mean(axis=0, keepdims=True)
        try:
            _, _, vt = np.linalg.svd(feat_centered, full_matrices=False)
            top_vec = vt[0]
        except np.linalg.LinAlgError:
            continue
        proj = feat_centered @ top_vec
        score_c = np.square(proj)
        scores[idx] = score_c.astype(np.float32)

        k = int(round(len(idx) * remove_rate))
        if k <= 0:
            continue
        worst_local = np.argsort(score_c)[-k:]
        remove_mask[idx[worst_local]] = True

    keep_indices = np.where(~remove_mask)[0]
    remove_indices = np.where(remove_mask)[0]
    return SpectralSignatureResult(keep_indices=keep_indices, remove_indices=remove_indices, scores=scores)
