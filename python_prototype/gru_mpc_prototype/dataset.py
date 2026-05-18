"""Sliding-window sequences for GRU (many-to-one prediction)."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class SequenceDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        """
        X: (N, T, F) float32
        y: (N,) float32 targets at end of window
        """
        assert X.ndim == 3
        assert len(X) == len(y)
        self.X = torch.from_numpy(X.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.float32)).unsqueeze(1)

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


class DualSequenceDataset(Dataset):
    """Pasangan jendela online / offline sejajar (indeks sama) + target."""

    def __init__(self, X_online: np.ndarray, X_offline: np.ndarray, y: np.ndarray):
        assert X_online.shape[0] == X_offline.shape[0] == len(y)
        assert X_online.shape[:2] == X_offline.shape[:2]
        self.Xo = torch.from_numpy(X_online.astype(np.float32))
        self.Xf = torch.from_numpy(X_offline.astype(np.float32))
        self.y = torch.from_numpy(y.astype(np.float32)).unsqueeze(1)

    def __len__(self) -> int:
        return self.y.shape[0]

    def __getitem__(self, idx: int):
        return self.Xo[idx], self.Xf[idx], self.y[idx]


def build_sequences(
    feats: np.ndarray,
    target: np.ndarray,
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    feats: (N, F)
    target: (N,) aligned with rows
    Returns X (N-seq_len+1, seq_len, F), y same length (target at last timestep).
    """
    n, f = feats.shape
    if n <= seq_len:
        raise ValueError(f"Need more rows than seq_len: n={n}, seq_len={seq_len}")
    xs: list[np.ndarray] = []
    ys: list[float] = []
    for t in range(seq_len - 1, n):
        xs.append(feats[t - seq_len + 1 : t + 1])
        ys.append(float(target[t]))
    return np.stack(xs, axis=0), np.array(ys, dtype=np.float32)
