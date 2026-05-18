"""
Lightweight MPC-style trajectory correction (simulation).

We optimize ONLY trajectory-error-related terms (no auxiliary SLAM losses):
  J ≈ sum_k q * err_hat[k]^2 + r * ||u_k||^2
with err_hat coming from the learned GRU scalar forecast along the horizon,
and u_k in R^6 = [Δx, Δy, Δz, v_fut_x, v_fut_y, v_fut_z].

Closed-form ridge step (tiny problem, CPU friendly):
  u* ≈ -(r I + q g g^T)^{-1} (q g e0)
where g maps control to predicted error sensitivity (here: simple constant template).

T_predicted / T_reference:
- For visualization we use cumulative 3D trajectory from (dx,dy,dz).
- T_reference: exponentially smoothed version (stable desired path).
- T_predicted: uncorrected cumulative path; corrected applies integrated u translation.
"""

from __future__ import annotations

import numpy as np


def cumulative_trajectory(dx: np.ndarray, dy: np.ndarray, dz: np.ndarray) -> np.ndarray:
    p = np.zeros((len(dx), 3), dtype=np.float64)
    p[:, 0] = np.cumsum(dx)
    p[:, 1] = np.cumsum(dy)
    p[:, 2] = np.cumsum(dz)
    return p


def stable_reference_trajectory(traj: np.ndarray, alpha: float = 0.08) -> np.ndarray:
    """Exponential smoothing as a simple 'stable' reference in the same frame."""
    out = np.zeros_like(traj)
    out[0] = traj[0]
    for t in range(1, len(traj)):
        out[t] = (1 - alpha) * out[t - 1] + alpha * traj[t]
    return out


def mpc_style_control(
    pred_error: float,
    hidden: np.ndarray,
    q: float,
    r: float,
    u_max: float,
) -> np.ndarray:
    """
    Map scalar predicted error + latent vector to u in R^6.
    g in R^6 aligns first 3 dims with hidden[:3] (tanh bounded), last 3 with hidden[3:6] if H>=6 else repeat.
    """
    h = hidden.astype(np.float64).ravel()
    h3 = np.tanh(h[:3]) if h.size >= 3 else np.tanh(h)
    if h.size >= 6:
        h3b = np.tanh(h[3:6])
    else:
        h3b = np.tanh(h[-3:])
    g = np.concatenate([h3, h3b])
    g = g / (np.linalg.norm(g) + 1e-6)
    # Ridge closed form for scalar coupling: u = - (q e0 / (r + q ||g||^2)) * g, with ||g||=1
    u = -(q * pred_error / (r + q)) * g
    u = np.clip(u, -u_max, u_max)
    return u


def apply_translation_correction(traj: np.ndarray, u_trans: np.ndarray) -> np.ndarray:
    """Apply constant incremental correction offset for the remainder (single-step MPC apply)."""
    out = traj.copy()
    out += u_trans.reshape(1, 3)
    return out
