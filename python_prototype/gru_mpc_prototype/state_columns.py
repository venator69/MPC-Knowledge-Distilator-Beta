"""
Definisi vektor state observabel untuk SLAM (online vs offline training).

Online: tanpa drift_prev / drift_rolling_mean (tidak tersedia di deployment tanpa GT).
Offline: menyertakan drift_rolling_mean, drift_prev; tanpa flag_ok (sesuai spesifikasi).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

StateMode = Literal["online", "offline"]

# Urutan tetap — harus konsisten dengan ekspor ONNX / C++.
ONLINE_STATE_COLUMNS: list[str] = [
    "reproj_error_lag1",
    "reproj_error_rolling_mean",
    "inlier_ratio_lag1",
    "inlier_ratio_trend",
    "map_inliers_rolling_mean",
    "velocity_acceleration",
    "velocity_change_lag1",
    "feature_spread_trend",
    "feature_grid_coverage_lag1",
    "desc_std",
    "mean_desc_dist",
    "flag_ok",
]

OFFLINE_STATE_COLUMNS: list[str] = [
    "drift_rolling_mean",
    "drift_prev",
    "reproj_error_lag1",
    "reproj_error_rolling_mean",
    "inlier_ratio_lag1",
    "inlier_ratio_trend",
    "map_inliers_rolling_mean",
    "velocity_acceleration",
    "velocity_change_lag1",
    "feature_spread_trend",
    "feature_grid_coverage_lag1",
    "desc_std",
    "mean_desc_dist",
]


def state_columns_for_mode(mode: StateMode) -> list[str]:
    return list(ONLINE_STATE_COLUMNS if mode == "online" else OFFLINE_STATE_COLUMNS)


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _ensure_series(df: pd.DataFrame, name: str, series: pd.Series) -> None:
    if name not in df.columns or df[name].isna().all():
        df[name] = series


def ensure_derived_tracking_columns(df: pd.DataFrame, rolling_window: int = 10) -> pd.DataFrame:
    """
    Pastikan kolom turunan yang dipakai state ada (isi dari kolom mentah jika perlu).
    Tidak menghapus kolom lain; hanya menambah / mengisi NaN.
    """
    out = df.copy()
    rw = rolling_window

    if "reproj_error" in out.columns:
        s = _num(out["reproj_error"])
        _ensure_series(out, "reproj_error_lag1", s.shift(1))
        _ensure_series(out, "reproj_error_rolling_mean", s.rolling(rw, min_periods=2).mean())

    if "inlier_ratio" in out.columns:
        s = _num(out["inlier_ratio"])
        _ensure_series(out, "inlier_ratio_lag1", s.shift(1))
        _ensure_series(out, "inlier_ratio_trend", s.diff())

    if "map_inliers" in out.columns:
        s = _num(out["map_inliers"])
        _ensure_series(out, "map_inliers_rolling_mean", s.rolling(rw, min_periods=2).mean())

    if "velocity_change" in out.columns:
        s = _num(out["velocity_change"])
        _ensure_series(out, "velocity_change_lag1", s.shift(1))

    if "velocity_acceleration" in out.columns:
        pass  # biasanya sudah ada sebagai kolom

    if "feature_spread" in out.columns:
        s = _num(out["feature_spread"])
        _ensure_series(out, "feature_spread_trend", s.diff())

    if "feature_grid_coverage" in out.columns:
        s = _num(out["feature_grid_coverage"])
        _ensure_series(out, "feature_grid_coverage_lag1", s.shift(1))

    # drift untuk mode offline (sering sudah ada di CSV logging)
    if "drift_rolling_mean" not in out.columns and "drift_prev" in out.columns:
        dp = _num(out["drift_prev"])
        _ensure_series(out, "drift_rolling_mean", dp.rolling(rw, min_periods=2).mean())

    # isi NaN pada kolom yang baru dibuat
    touch = [
        "reproj_error_lag1",
        "reproj_error_rolling_mean",
        "inlier_ratio_lag1",
        "inlier_ratio_trend",
        "map_inliers_rolling_mean",
        "velocity_change_lag1",
        "feature_spread_trend",
        "feature_grid_coverage_lag1",
        "drift_rolling_mean",
    ]
    for c in touch:
        if c in out.columns:
            out[c] = out[c].ffill().bfill()

    return out


def build_state_matrix(df: pd.DataFrame, mode: StateMode) -> tuple[np.ndarray, list[str], list[str]]:
    """
    Ekstrak matriks fitur (N, F) sesuai urutan state untuk mode yang dipilih.

    Returns:
        X, column_names_used, missing_columns
    """
    cols = state_columns_for_mode(mode)
    missing: list[str] = []
    for c in cols:
        if c not in df.columns:
            missing.append(c)

    if missing:
        print(f"[warn] Kolom state hilang ({len(missing)}): {missing[:8]}{'...' if len(missing) > 8 else ''}")
        print("      Mengisi 0.0 untuk kolom hilang (periksa CSV atau turunkan dari logging).")

    parts: list[pd.Series] = []
    for c in cols:
        if c in df.columns:
            parts.append(_num(df[c]))
        else:
            parts.append(pd.Series(np.zeros(len(df), dtype=np.float64), index=df.index))

    mat = pd.concat(parts, axis=1).astype(np.float32)
    mat = mat.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return mat.to_numpy(), cols, missing
