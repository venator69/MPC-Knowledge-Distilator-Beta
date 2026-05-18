"""Training / validation loops, latency microbench, model IO."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .model import DriftGRU


def train_one_epoch(
    model: DriftGRU,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    device: torch.device,
    max_grad_norm: float = 1.0,
):
    model.train()
    loss_fn = nn.MSELoss()
    total = 0.0
    n = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        pred, _, _ = model(xb)
        loss = loss_fn(pred, yb)
        opt.zero_grad()
        loss.backward()
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        opt.step()
        total += float(loss.item()) * len(xb)
        n += len(xb)
    return total / max(n, 1)


def train_one_epoch_distill(
    student: DriftGRU,
    teacher: DriftGRU,
    loader: DataLoader,
    opt: torch.optim.Optimizer,
    device: torch.device,
    beta: float,
    max_grad_norm: float = 1.0,
) -> float:
    """Student belajar dari target y dan prediksi teacher (frozen)."""
    student.train()
    teacher.eval()
    loss_fn = nn.MSELoss()
    total = 0.0
    n = 0
    for xo, xf, yb in loader:
        xo = xo.to(device)
        xf = xf.to(device)
        yb = yb.to(device)
        with torch.no_grad():
            t_pred, _, _ = teacher(xf)
        s_pred, _, _ = student(xo)
        loss = (1.0 - beta) * loss_fn(s_pred, yb) + beta * loss_fn(s_pred, t_pred)
        opt.zero_grad()
        loss.backward()
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(student.parameters(), max_grad_norm)
        opt.step()
        total += float(loss.item()) * len(xo)
        n += len(xo)
    return total / max(n, 1)


@torch.no_grad()
def evaluate(model: DriftGRU, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    loss_fn = nn.MSELoss(reduction="sum")
    total = 0.0
    n = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        pred, _, _ = model(xb)
        total += float(loss_fn(pred, yb).item())
        n += len(xb)
    return total / max(n, 1)


@torch.no_grad()
def predict_dataset(model: DriftGRU, X: np.ndarray, device: torch.device, batch_size: int = 256):
    model.eval()
    preds: list[np.ndarray] = []
    risks: list[np.ndarray] = []
    hids: list[np.ndarray] = []
    ds = torch.utils.data.TensorDataset(torch.from_numpy(X.astype(np.float32)))
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False)
    for (xb,) in dl:
        xb = xb.to(device)
        pe, rk, hh = model(xb)
        preds.append(pe.cpu().numpy())
        risks.append(rk.cpu().numpy())
        hids.append(hh.cpu().numpy())
    return (
        np.concatenate(preds, axis=0).reshape(-1),
        np.concatenate(risks, axis=0).reshape(-1),
        np.concatenate(hids, axis=0),
    )


def measure_latency_ms(model: DriftGRU, x_single: torch.Tensor, device: torch.device, repeats: int = 50):
    """Single-sequence inference latency (CPU-friendly microbench)."""
    model.eval()
    x_single = x_single.to(device)
    # warmup
    for _ in range(10):
        _ = model(x_single.unsqueeze(0))
    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = model(x_single.unsqueeze(0))
    dt = (time.perf_counter() - t0) / repeats * 1000.0
    return dt


def save_model(path: Path, model: DriftGRU, meta: dict):
    payload = {"state_dict": model.state_dict(), "meta": meta}
    torch.save(payload, path)


def load_model(path: Path, model: DriftGRU) -> dict:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu")
    model.load_state_dict(payload["state_dict"])
    return payload.get("meta", {})
