"""Hyperparameters and paths (CPU-first, lightweight)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class TrainConfig:
    csv_path: Path = Path("concat.csv")
    seq_len: int = 8  # 5–10
    hidden_size: int = 24  # 16–32
    gru_layers: int = 1
    batch_size: int = 64
    epochs: int = 100
    lr: float = 1e-3
    train_frac: float = 0.8
    rolling_window: int = 10
    target_col: str | None = "trajectory_error"  # if missing, auto-derived
    # "offline" = state dengan drift_* (training); "online" = state deployment tanpa drift_prev
    state_mode: str = "offline"
    weight_decay: float = 1e-3  # L2 / AdamW weight decay — antioverfitting
    dropout: float = 0.25
    use_input_batchnorm: bool = True
    max_grad_norm: float = 1.0  # gradient clipping
    mpc_horizon: int = 5
    mpc_q: float = 1.0  # tracking weight on trajectory error term
    mpc_r: float = 1e-2  # control regularization
    mpc_u_max: float = 0.15  # bound on each control component (simulation scale)
    seed: int = 42
    model_out: Path = Path("gru_mpc_model.pt")
    # Hybrid: train teacher (offline state) lalu student (online) + distilasi; inferensi = student.
    teacher_model_out: Path = Path("gru_mpc_model_offline_teacher.pt")
    distill_beta: float = 0.45  # bobot MSE(student, teacher); (1-beta) ke target y
    epochs_student: int | None = None  # None = sama dengan epochs
