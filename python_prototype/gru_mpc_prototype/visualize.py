"""Plots for trajectory error and 3D path correction."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_error_series(
    t_idx: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_corr: np.ndarray,
    out_path: Path,
) -> None:
    plt.figure(figsize=(10, 4))
    plt.plot(t_idx, y_true, label="ground truth trajectory error", linewidth=1.2)
    plt.plot(t_idx, y_pred, label="predicted trajectory error", linewidth=1.0, alpha=0.85)
    plt.plot(t_idx, y_corr, label="corrected trajectory error (sim)", linewidth=1.0, alpha=0.85)
    plt.legend()
    plt.xlabel("time index (validation subset)")
    plt.ylabel("error")
    plt.title("Trajectory error: GT vs GRU vs MPC-style corrected")
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()


def plot_training_loss(
    epochs: np.ndarray,
    train_mse: np.ndarray,
    val_mse: np.ndarray | None,
    out_path: Path,
) -> None:
    """Kurva MSE training (dan validasi jika ada) per epoch."""
    plt.figure(figsize=(8, 4.5))
    plt.plot(epochs, train_mse, marker="o", markersize=3, label="train MSE", linewidth=1.2)
    if val_mse is not None:
        plt.plot(epochs, val_mse, marker="s", markersize=3, label="val MSE", linewidth=1.2, alpha=0.9)
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title("Training loss (per epoch)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()


def plot_correction_loss_per_frame(
    frame_idx: np.ndarray,
    y_true: np.ndarray,
    e_corr: np.ndarray,
    correction_loss: np.ndarray,
    out_path: Path,
    percentile_cap: float = 98.0,
    title: str = "Ground truth vs koreksi & loss koreksi (uji)",
) -> None:
    """
    Bandingkan ground truth error dengan error setelah koreksi; loss koreksi di sumbu kanan.

    Outlier besar tidak digambar penuh: nilai di atas persentil `percentile_cap` (per-seri)
    di-mask NaN sehingga spike ekstrem hilang; sumbu-Y mengikuti rentang mayoritas.
    """
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    e_corr = np.asarray(e_corr, dtype=np.float64).ravel()
    correction_loss = np.asarray(correction_loss, dtype=np.float64).ravel()

    cap_err = float(np.percentile(np.fmax(y_true, e_corr), percentile_cap))
    if not np.isfinite(cap_err) or cap_err <= 0:
        cap_err = float(np.max(np.fmax(y_true, e_corr))) + 1e-9

    cap_loss = float(np.percentile(correction_loss, percentile_cap))
    if not np.isfinite(cap_loss) or cap_loss <= 0:
        cap_loss = float(np.max(correction_loss)) + 1e-9

    yt = y_true.copy()
    ec = e_corr.copy()
    cl = correction_loss.copy()
    n_clip_err_gt = int(np.sum(y_true > cap_err))
    n_clip_err_ec = int(np.sum(e_corr > cap_err))
    n_clip_loss = int(np.sum(correction_loss > cap_loss))
    yt[y_true > cap_err] = np.nan
    ec[e_corr > cap_err] = np.nan
    cl[correction_loss > cap_loss] = np.nan

    fig, ax1 = plt.subplots(figsize=(11, 4.5))
    ax1.plot(frame_idx, yt, color="black", linewidth=1.05, label="ground truth error")
    ax1.plot(frame_idx, ec, color="tab:orange", linewidth=1.0, alpha=0.9, label="setelah koreksi")
    ax1.set_xlabel("Indeks frame (urutan test)")
    ax1.set_ylabel("Besaran error (sama dengan target)")
    ax1.set_ylim(0.0, cap_err * 1.05)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(
        frame_idx,
        cl,
        color="tab:blue",
        linewidth=0.95,
        alpha=0.85,
        label="loss koreksi (MSE sisa)",
    )
    ax2.set_ylabel("Loss koreksi (MSE)")
    ax2.set_ylim(0.0, cap_loss * 1.05)

    lines = ax1.get_lines() + ax2.get_lines()
    labs = [ln.get_label() for ln in lines]
    ax1.legend(lines, labs, loc="upper right", fontsize=8)

    note = (
        f"Outlier disembunyikan: >p{percentile_cap:.0f} "
        f"(GT: {n_clip_err_gt}, koreksi: {n_clip_err_ec}, MSE: {n_clip_loss} titik di-mask)"
    )
    plt.title(f"{title}\n{note}", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()


def plot_latency_per_frame(
    frame_idx: np.ndarray,
    latency_ms: np.ndarray,
    out_path: Path,
    title: str = "Latensi per frame (dataset uji)",
) -> None:
    """Waktu pipeline inferensi + koreksi (ms) per indeks frame pada test set."""
    plt.figure(figsize=(10, 4))
    plt.plot(frame_idx, latency_ms, color="tab:green", linewidth=0.9, label="latensi (ms)")
    if len(latency_ms) > 0:
        med = float(np.median(latency_ms))
        plt.axhline(med, color="crimson", linestyle="--", linewidth=1.0, label=f"median = {med:.3f} ms")
    plt.xlabel("Indeks frame (urutan test)")
    plt.ylabel("Waktu (ms)")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()


def plot_path3d(traj: np.ndarray, traj_ref: np.ndarray, traj_corr: np.ndarray, out_path: Path) -> None:
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], label="predicted / raw cum path", linewidth=1.0)
    ax.plot(traj_ref[:, 0], traj_ref[:, 1], traj_ref[:, 2], label="stable reference", linewidth=1.0)
    ax.plot(traj_corr[:, 0], traj_corr[:, 1], traj_corr[:, 2], label="MPC-style corrected", linewidth=1.0)
    ax.set_xlabel("X cum")
    ax.set_ylabel("Y cum")
    ax.set_zlabel("Z cum")
    ax.legend()
    plt.title("3D cumulative trajectory (simulation)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close()
