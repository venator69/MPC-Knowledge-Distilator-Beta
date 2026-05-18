"""
Metrik evaluasi drift sebelum / sesudah koreksi dan performa prediksi GRU.

Metrik mengikuti interpretasi umum regresi / deret waktu (RMSE, MAE, R², korelasi, persentil).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _safe_mean(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return float("nan")
    return float(np.mean(x))


def _safe_std(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return float("nan")
    return float(np.std(x, ddof=0))


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _mae(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size == 0:
        return float("nan")
    return float(np.mean(np.abs(a - b)))


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """R² koefisien determinasi (y_true sebagai referensi)."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    if y_true.size == 0:
        return float("nan")
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    y_mean = float(np.mean(y_true))
    ss_tot = float(np.sum((y_true - y_mean) ** 2))
    if ss_tot < 1e-18:
        return float("nan")
    return 1.0 - ss_res / ss_tot


def _pearsonr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.size < 2:
        return float("nan")
    if float(np.std(x)) < 1e-18 or float(np.std(y)) < 1e-18:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def compute_drift_metrics(
    drift_before: np.ndarray,
    drift_after: np.ndarray,
    drift_pred: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    drift_before: proxy drift / trajectory error sebelum koreksi (ground truth target).
    drift_after: setelah koreksi MPC-style.
    drift_pred: (opsional) prediksi error dari GRU — untuk menilai seberapa baik model menjelaskan drift.
    """
    b = np.asarray(drift_before, dtype=np.float64).ravel()
    a = np.asarray(drift_after, dtype=np.float64).ravel()
    assert b.shape == a.shape

    mean_b = _safe_mean(b)
    mean_a = _safe_mean(a)
    penurunan_mean_pct = float((mean_b - mean_a) / (mean_b + 1e-12) * 100.0) if np.isfinite(mean_b) else float("nan")

    out: dict[str, Any] = {
        "n_frames": int(b.size),
        "drift_sebelum": {
            "mean": _safe_mean(b),
            "median": float(np.median(b)) if b.size else float("nan"),
            "std": _safe_std(b),
            "rmse_terhadap_nol": _rmse(b, np.zeros_like(b)),
            "mae_terhadap_nol": _mae(b, np.zeros_like(b)),
            "p75": float(np.percentile(b, 75)) if b.size else float("nan"),
            "p95": float(np.percentile(b, 95)) if b.size else float("nan"),
            "p99": float(np.percentile(b, 99)) if b.size else float("nan"),
            "max": float(np.max(b)) if b.size else float("nan"),
        },
        "drift_sesudah": {
            "mean": _safe_mean(a),
            "median": float(np.median(a)) if a.size else float("nan"),
            "std": _safe_std(a),
            "rmse_terhadap_nol": _rmse(a, np.zeros_like(a)),
            "mae_terhadap_nol": _mae(a, np.zeros_like(a)),
            "p75": float(np.percentile(a, 75)) if a.size else float("nan"),
            "p95": float(np.percentile(a, 95)) if a.size else float("nan"),
            "p99": float(np.percentile(a, 99)) if a.size else float("nan"),
            "max": float(np.max(a)) if a.size else float("nan"),
        },
        "koreksi": {
            "penurunan_rata_rata_drift_pct": penurunan_mean_pct,
            "frac_frame_lebih_baik": float(np.mean(a <= b)) if b.size else float("nan"),
            "mae_residual_sebelum_minus_sesudah": _mae(b, a),
            "rmse_residual_sebelum_minus_sesudah": _rmse(b, a),
            "mean_mse_sisa": float(np.mean((b - a) ** 2)) if b.size else float("nan"),
        },
    }

    if drift_pred is not None:
        p = np.asarray(drift_pred, dtype=np.float64).ravel()
        if p.shape == b.shape:
            out["prediksi_gru_vs_gt"] = {
                "mae_pred_vs_sebelum": _mae(b, p),
                "rmse_pred_vs_sebelum": _rmse(b, p),
                "r2_pred_vs_sebelum": _r2_score(b, p),
                "korelasi_pearson_pred_sebelum": _pearsonr(b, p),
            }

    return out


def print_drift_metrics_report(m: dict[str, Any]) -> None:
    """Cetak ringkasan ke konsol (Bahasa Indonesia)."""
    sb = m["drift_sebelum"]
    sa = m["drift_sesudah"]
    k = m["koreksi"]
    print("\n=== Evaluasi drift (dataset uji) ===\n")
    print("--- Drift sebelum koreksi (proxy / ground truth) ---")
    print(f"  Rata-rata (mean):     {sb['mean']:.6f}")
    print(f"  Median:               {sb['median']:.6f}")
    print(f"  Std (volatilitas):    {sb['std']:.6f}")
    print(f"  RMSE vs 0:            {sb['rmse_terhadap_nol']:.6f}")
    print(f"  MAE vs 0:             {sb['mae_terhadap_nol']:.6f}")
    print(f"  Persentil p75/p95/p99: {sb['p75']:.6f} / {sb['p95']:.6f} / {sb['p99']:.6f}")
    print(f"  Max:                  {sb['max']:.6f}")

    print("\n--- Drift sesudah koreksi (simulasi MPC) ---")
    print(f"  Rata-rata (mean):     {sa['mean']:.6f}")
    print(f"  Median:               {sa['median']:.6f}")
    print(f"  Std (volatilitas):    {sa['std']:.6f}")
    print(f"  RMSE vs 0:            {sa['rmse_terhadap_nol']:.6f}")
    print(f"  MAE vs 0:             {sa['mae_terhadap_nol']:.6f}")
    print(f"  Persentil p75/p95/p99: {sa['p75']:.6f} / {sa['p95']:.6f} / {sa['p99']:.6f}")
    print(f"  Max:                  {sa['max']:.6f}")

    print("\n--- Dampak koreksi & performa sisa ---")
    print(f"  Penurunan rata-rata drift: {k['penurunan_rata_rata_drift_pct']:.2f} %")
    print(f"  Fraksi frame tak memburuk (sesudah <= sebelum): {k['frac_frame_lebih_baik']*100:.2f} %")
    print(f"  MAE |sebelum - sesudah|:   {k['mae_residual_sebelum_minus_sesudah']:.6f}")
    print(f"  RMSE |sebelum - sesudah|:  {k['rmse_residual_sebelum_minus_sesudah']:.6f}")
    print(f"  Mean MSE sisa per frame:   {k['mean_mse_sisa']:.6f}")

    if "prediksi_gru_vs_gt" in m:
        g = m["prediksi_gru_vs_gt"]
        print("\n--- Performa prediksi GRU vs drift sebenarnya (sebelum koreksi) ---")
        print(f"  MAE(pred, drift GT):     {g['mae_pred_vs_sebelum']:.6f}")
        print(f"  RMSE(pred, drift GT):    {g['rmse_pred_vs_sebelum']:.6f}")
        print(f"  R2 (pred vs drift GT):    {g['r2_pred_vs_sebelum']:.6f}")
        print(f"  Korelasi Pearson:       {g['korelasi_pearson_pred_sebelum']:.6f}")


def save_drift_metrics_json(m: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2, ensure_ascii=False)
