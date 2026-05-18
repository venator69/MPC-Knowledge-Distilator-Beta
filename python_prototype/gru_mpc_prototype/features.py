"""Turunan kolom tracking untuk state SLAM (dipakai oleh state_columns)."""

from __future__ import annotations

from gru_mpc_prototype.state_columns import ensure_derived_tracking_columns

# Re-export agar import lama tetap jalan
__all__ = ["ensure_derived_tracking_columns", "augment_temporal_features"]


def augment_temporal_features(df, rolling_window: int = 10):
    """
    API kompatibel: hanya memastikan kolom turunan untuk state;
    tidak lagi men-generate puluhan fitur tambahan.
    """
    out = ensure_derived_tracking_columns(df, rolling_window=rolling_window)
    return out, []
