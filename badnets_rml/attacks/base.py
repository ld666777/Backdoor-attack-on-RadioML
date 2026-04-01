from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass
class AttackMeta:
    poison_indices: np.ndarray
    eligible_indices: np.ndarray
    target_label: int
    source_label: Optional[int]


class BaseBackdoorAttack:
    """
    Base class for training-set poisoning and triggered test-set generation.

    Input x shape: (N, 2, L)
    Labels y shape: (N,)
    """

    name = "base"

    def __init__(
        self,
        target_label: int,
        poison_rate: float = 0.1,
        source_label: Optional[int] = None,
        seed: int = 42,
    ):
        if poison_rate < 0 or poison_rate > 1:
            raise ValueError("poison_rate must be in [0, 1]")
        self.target_label = int(target_label)
        self.source_label = source_label if source_label is None else int(source_label)
        self.poison_rate = float(poison_rate)
        self.seed = int(seed)

    def eligible_mask(self, y: np.ndarray) -> np.ndarray:
        if self.source_label is None:
            return y != self.target_label
        return y == self.source_label

    def apply_trigger(self, sample: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def poison_training_data(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, AttackMeta]:
        rng = np.random.default_rng(self.seed)
        x_poison = np.array(x, copy=True)
        y_poison = np.array(y, copy=True)

        eligible_indices = np.where(self.eligible_mask(y))[0]
        n_poison = int(round(len(eligible_indices) * self.poison_rate))
        if n_poison > 0:
            poison_indices = rng.choice(eligible_indices, size=n_poison, replace=False)
        else:
            poison_indices = np.array([], dtype=np.int64)

        for idx in poison_indices:
            x_poison[idx] = self.apply_trigger(x_poison[idx])
        y_poison[poison_indices] = self.target_label

        meta = AttackMeta(
            poison_indices=np.asarray(poison_indices, dtype=np.int64),
            eligible_indices=np.asarray(eligible_indices, dtype=np.int64),
            target_label=self.target_label,
            source_label=self.source_label,
        )
        return x_poison, y_poison, meta

    def make_triggered_test_set(
        self, x: np.ndarray, y: np.ndarray, snr: Optional[np.ndarray] = None
    ) -> Dict[str, np.ndarray]:
        eligible_indices = np.where(self.eligible_mask(y))[0]
        x_trigger = np.array(x[eligible_indices], copy=True)
        y_true = np.array(y[eligible_indices], copy=True)
        y_target = np.full(len(eligible_indices), self.target_label, dtype=np.int64)
        snr_subset = None if snr is None else np.array(snr[eligible_indices], copy=True)

        for i in range(len(x_trigger)):
            x_trigger[i] = self.apply_trigger(x_trigger[i])

        return {
            "x_trigger": x_trigger,
            "y_true": y_true,
            "y_target": y_target,
            "snr": snr_subset,
            "eligible_indices": eligible_indices,
        }

    def to_config(self) -> Dict:
        return {
            "name": self.name,
            "target_label": self.target_label,
            "source_label": self.source_label,
            "poison_rate": self.poison_rate,
            "seed": self.seed,
        }
