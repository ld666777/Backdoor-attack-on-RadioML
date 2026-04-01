import pickle
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass
class SplitData:
    x_train: np.ndarray
    y_train: np.ndarray
    snr_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    snr_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    snr_test: np.ndarray
    class_names: List[str]


class NumpySignalDataset(Dataset):
    """Simple PyTorch dataset for IQ signals of shape (2, 128)."""

    def __init__(self, x: np.ndarray, y: np.ndarray, snr: Optional[np.ndarray] = None):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.snr = None if snr is None else torch.tensor(snr, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        if self.snr is None:
            return self.x[idx], self.y[idx]
        return self.x[idx], self.y[idx], self.snr[idx]



def _safe_pickle_load(path: str):
    with open(path, "rb") as f:
        try:
            data = pickle.load(f, encoding="latin1")
        except TypeError:
            data = pickle.load(f)
    return data



def load_rml2016a(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Load RadioML / RML2016.10a-like pickle dict.
    Expected dict keys: (modulation_name, snr), values: arrays of shape (N, 2, 128).
    """
    data_dict = _safe_pickle_load(path)
    if not isinstance(data_dict, dict):
        raise ValueError("Expected a pickle dictionary with keys (mod, snr).")

    keys = sorted(data_dict.keys(), key=lambda k: (str(k[0]), int(k[1])))
    class_names = sorted({str(k[0]) for k in keys})
    class_to_idx = {name: idx for idx, name in enumerate(class_names)}

    xs: List[np.ndarray] = []
    ys: List[np.ndarray] = []
    snrs: List[np.ndarray] = []

    for mod, snr in keys:
        arr = np.asarray(data_dict[(mod, snr)], dtype=np.float32)
        if arr.ndim != 3 or arr.shape[1] != 2:
            raise ValueError(
                f"Unexpected sample shape for key {(mod, snr)}: {arr.shape}, expected (N, 2, L)."
            )
        xs.append(arr)
        ys.append(np.full(len(arr), class_to_idx[str(mod)], dtype=np.int64))
        snrs.append(np.full(len(arr), int(snr), dtype=np.int64))

    x = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    snr = np.concatenate(snrs, axis=0)
    return x, y, snr, class_names



def _filter_by_snr(
    x: np.ndarray,
    y: np.ndarray,
    snr: np.ndarray,
    snr_min: Optional[int] = None,
    snr_max: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mask = np.ones(len(y), dtype=bool)
    if snr_min is not None:
        mask &= snr >= snr_min
    if snr_max is not None:
        mask &= snr <= snr_max
    return x[mask], y[mask], snr[mask]



def grouped_train_val_test_split(
    x: np.ndarray,
    y: np.ndarray,
    snr: np.ndarray,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> SplitData:
    """
    Split inside each (class, snr) group so each SNR/class remains balanced.
    This is much more stable for RadioML-style datasets than one global random split.
    """
    rng = np.random.default_rng(seed)

    idx_train: List[int] = []
    idx_val: List[int] = []
    idx_test: List[int] = []

    classes = np.unique(y)
    snrs_unique = np.unique(snr)

    for c in classes:
        for s in snrs_unique:
            group_idx = np.where((y == c) & (snr == s))[0]
            if len(group_idx) == 0:
                continue
            rng.shuffle(group_idx)
            n = len(group_idx)
            n_train = int(round(n * train_ratio))
            n_val = int(round(n * val_ratio))
            n_train = min(max(n_train, 1), n - 2) if n >= 3 else max(1, n - 1)
            n_val = min(max(n_val, 1), n - n_train - 1) if n - n_train >= 2 else max(0, n - n_train - 1)
            idx_train.extend(group_idx[:n_train].tolist())
            idx_val.extend(group_idx[n_train:n_train + n_val].tolist())
            idx_test.extend(group_idx[n_train + n_val:].tolist())

    idx_train = np.array(idx_train, dtype=np.int64)
    idx_val = np.array(idx_val, dtype=np.int64)
    idx_test = np.array(idx_test, dtype=np.int64)

    # shuffle final split order for SGD
    rng.shuffle(idx_train)
    rng.shuffle(idx_val)
    rng.shuffle(idx_test)

    return idx_train, idx_val, idx_test



def make_splits(
    path: str,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    seed: int = 42,
    snr_min: Optional[int] = None,
    snr_max: Optional[int] = None,
) -> SplitData:
    x, y, snr, class_names = load_rml2016a(path)
    x, y, snr = _filter_by_snr(x, y, snr, snr_min=snr_min, snr_max=snr_max)
    idx_train, idx_val, idx_test = grouped_train_val_test_split(
        x=x,
        y=y,
        snr=snr,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )
    return SplitData(
        x_train=x[idx_train],
        y_train=y[idx_train],
        snr_train=snr[idx_train],
        x_val=x[idx_val],
        y_val=y[idx_val],
        snr_val=snr[idx_val],
        x_test=x[idx_test],
        y_test=y[idx_test],
        snr_test=snr[idx_test],
        class_names=class_names,
    )



def resolve_label(label: Optional[str], class_names: Sequence[str], fallback: Optional[int] = None) -> Optional[int]:
    if label is None:
        return fallback
    if label.isdigit() or (label.startswith("-") and label[1:].isdigit()):
        idx = int(label)
        if idx < 0 or idx >= len(class_names):
            raise ValueError(f"Label index out of range: {idx}")
        return idx
    if label not in class_names:
        raise ValueError(f"Unknown class name '{label}'. Available classes: {class_names}")
    return class_names.index(label)
