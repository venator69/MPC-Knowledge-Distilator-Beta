"""Load concat.csv (or any compatible CSV), inspect columns, resolve trajectory_error target."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load_csv(csv_path: Path) -> pd.DataFrame:
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"CSV not found: {csv_path.resolve()}\n"
            "Place concat.csv here or pass --csv path/to/your.csv\n"
            "Tip: concatenate runs into one table sorted by time / frame."
        )
    df = pd.read_csv(csv_path)
    return df


def print_columns(df: pd.DataFrame) -> None:
    cols = list(df.columns)
    print("\n=== CSV columns ===")
    for c in cols:
        print(f"  - {c}")
    print(f"Total: {len(cols)} columns, {len(df)} rows\n")


def resolve_target_column(df: pd.DataFrame, preferred: str | None) -> str:
    """Use trajectory_error if present; else derive from dx,dy,dz or e_trans."""
    if preferred and preferred in df.columns:
        return preferred
    if "trajectory_error" in df.columns:
        return "trajectory_error"
    if all(c in df.columns for c in ("dx", "dy", "dz")):
        print(
            "[info] Column 'trajectory_error' not found; using "
            "sqrt(dx^2+dy^2+dz^2) as __trajectory_error__ (incremental motion magnitude)."
        )
        d = df[["dx", "dy", "dz"]].astype(float).to_numpy()
        df["__trajectory_error__"] = np.linalg.norm(d, axis=1)
        return "__trajectory_error__"
    if "e_trans" in df.columns:
        print("[info] Column 'trajectory_error' not found; using e_trans as proxy target.")
        df["__trajectory_error__"] = df["e_trans"].astype(float)
        return "__trajectory_error__"
    print_columns(df)
    print(
        "[error] Could not infer trajectory_error. Add a column named 'trajectory_error' "
        "or include dx,dy,dz (or e_trans).",
        file=sys.stderr,
    )
    sys.exit(2)
    return ""  # unreachable
