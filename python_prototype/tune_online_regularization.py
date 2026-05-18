#!/usr/bin/env python3
"""
Tuning hyperparameter regularisasi untuk mode **online** (validasi MSE + penalti overfitting).

Pencarian acak (tanpa dependensi tambahan): dropout, weight_decay, BatchNorm on/off,
max_grad_norm, learning rate.

Skor: val_mse + lambda * max(0, train_mse - val_mse - gap_tol)
      -> memilih performa val terbaik sambil menghukum gap train-val besar.

Contoh:
  python tune_online_regularization.py --csv ..\\MH1.csv --trials 24 --epochs-per-trial 18
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gru_mpc_prototype.config import TrainConfig
from gru_mpc_prototype.data_io import load_csv, resolve_target_column
from gru_mpc_prototype.dataset import SequenceDataset, build_sequences
from gru_mpc_prototype.features import augment_temporal_features
from gru_mpc_prototype.model import DriftGRU
from gru_mpc_prototype.state_columns import build_state_matrix
from gru_mpc_prototype.train_eval import evaluate, train_one_epoch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sample_hparams(rng: random.Random) -> dict:
    """Satu konfigurasi acak dalam rentang yang masuk akal untuk GRU kecil di CPU."""
    return {
        "dropout": rng.uniform(0.12, 0.42),
        "weight_decay": float(10 ** rng.uniform(-4.6, -2.2)),  # ~2.5e-5 .. 6e-3
        "use_input_batchnorm": rng.random() < 0.55,
        "max_grad_norm": rng.choice([0.25, 0.5, 0.75, 1.0, 1.5, 2.5]),
        "lr": float(10 ** rng.uniform(-3.15, -2.55)),  # ~7e-4 .. 2.8e-3
    }


def train_one_trial(
    *,
    train_loader: DataLoader,
    val_loader: DataLoader,
    input_dim: int,
    hidden_size: int,
    gru_layers: int,
    epochs: int,
    h: dict,
    device: torch.device,
    trial_seed: int,
    gap_penalty: float,
    gap_tol: float,
) -> tuple[float, float, float]:
    """Return (final_train_mse, final_val_mse, score)."""
    set_seed(trial_seed)
    model = DriftGRU(
        input_dim=input_dim,
        hidden_size=hidden_size,
        num_layers=gru_layers,
        dropout_p=h["dropout"],
        use_input_batchnorm=h["use_input_batchnorm"],
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=h["lr"], weight_decay=h["weight_decay"])
    tr_last, va_last = 1.0, 1.0
    for _ in range(epochs):
        tr_last = train_one_epoch(
            model, train_loader, opt, device, max_grad_norm=h["max_grad_norm"]
        )
        va_last = evaluate(model, val_loader, device)
    gap = tr_last - va_last
    overfit = max(0.0, gap - gap_tol)
    score = va_last + gap_penalty * overfit
    return tr_last, va_last, score


def main():
    ap = argparse.ArgumentParser(description="Tuning regularisasi mode online")
    ap.add_argument("--csv", type=str, default="concat.csv")
    ap.add_argument("--trials", type=int, default=24)
    ap.add_argument("--epochs-per-trial", type=int, default=18)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gap-penalty", type=float, default=0.35, help="Bobot penalti (train-val gap)")
    ap.add_argument("--gap-tol", type=float, default=0.004, help="Gap di bawah ini tidak dihukum")
    ap.add_argument("--out", type=str, default="outputs/online_reg_best.json")
    args = ap.parse_args()

    cfg = TrainConfig(csv_path=Path(args.csv))
    device = torch.device("cpu")
    rng = random.Random(args.seed)

    df = load_csv(cfg.csv_path)
    target_col = resolve_target_column(df, cfg.target_col)
    df_aug, _ = augment_temporal_features(df, rolling_window=cfg.rolling_window)
    mode = "online"
    X_all, feat_cols, _ = build_state_matrix(df_aug, mode)
    y_all = df_aug[target_col].astype(np.float32).to_numpy()
    X_seq, y_seq = build_sequences(X_all, y_all, cfg.seq_len)
    n = len(y_seq)
    n_train = int(n * cfg.train_frac)
    X_tr, y_tr = X_seq[:n_train], y_seq[:n_train]
    X_va, y_va = X_seq[n_train:], y_seq[n_train:]

    scaler = StandardScaler()
    b, t, f = X_tr.shape
    X_tr_s = scaler.fit_transform(X_tr.reshape(-1, f)).reshape(b, t, f)
    X_va_s = scaler.transform(X_va.reshape(-1, f)).reshape(X_va.shape[0], t, f)

    train_loader = DataLoader(
        SequenceDataset(X_tr_s, y_tr),
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        SequenceDataset(X_va_s, y_va),
        batch_size=cfg.batch_size,
        shuffle=False,
        drop_last=False,
    )

    results: list[dict] = []
    best: dict | None = None
    best_score = float("inf")

    print(
        f"Tuning online: {args.trials} trials, {args.epochs_per_trial} epochs/trial, "
        f"F={f}, hidden={cfg.hidden_size}\n"
    )

    for t in range(args.trials):
        h = sample_hparams(rng)
        tr, va, score = train_one_trial(
            train_loader=train_loader,
            val_loader=val_loader,
            input_dim=f,
            hidden_size=cfg.hidden_size,
            gru_layers=cfg.gru_layers,
            epochs=args.epochs_per_trial,
            h=h,
            device=device,
            trial_seed=args.seed + 1000 + t,
            gap_penalty=args.gap_penalty,
            gap_tol=args.gap_tol,
        )
        gap = tr - va
        overfit = max(0.0, gap - args.gap_tol)
        score2 = va + args.gap_penalty * overfit
        row = {
            "trial": t,
            "dropout": h["dropout"],
            "weight_decay": h["weight_decay"],
            "use_input_batchnorm": h["use_input_batchnorm"],
            "max_grad_norm": h["max_grad_norm"],
            "lr": h["lr"],
            "train_mse": tr,
            "val_mse": va,
            "gap": gap,
            "score": score2,
        }
        results.append(row)
        flag = ""
        if score2 < best_score:
            best_score = score2
            best = {**h, "train_mse": tr, "val_mse": va, "gap": gap, "score": score2, "trial": t}
            flag = "  <-- best"
        print(
            f"trial {t:02d}  val={va:.6f}  train={tr:.6f}  gap={gap:.6f}  "
            f"score={score2:.6f}  do={h['dropout']:.3f} wd={h['weight_decay']:.1e} "
            f"bn={h['use_input_batchnorm']} clip={h['max_grad_norm']}{flag}"
        )

    assert best is not None
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "csv": str(cfg.csv_path.resolve()),
        "mode": "online",
        "feat_cols": feat_cols,
        "seq_len": cfg.seq_len,
        "hidden_size": cfg.hidden_size,
        "trials": args.trials,
        "epochs_per_trial": args.epochs_per_trial,
        "gap_penalty": args.gap_penalty,
        "gap_tol": args.gap_tol,
        "best": best,
        "all_trials": sorted(results, key=lambda r: r["score"]),
    }
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2, ensure_ascii=False)

    print("\n=== Terbaik (menurut skor) ===")
    print(json.dumps(best, indent=2, ensure_ascii=False))
    print(f"\nDisimpan: {out_path.resolve()}")
    print("\nJalankan full training dengan hparam terbaik, contoh:")
    bn_flag = "" if best["use_input_batchnorm"] else "--no-input-bn "
    cmd = (
        f"python run_prototype.py --csv {cfg.csv_path} --mode online "
        f"--epochs 80 --lr {best['lr']:.6f} --dropout {best['dropout']:.6f} "
        f"--weight-decay {best['weight_decay']:.8f} {bn_flag}"
        f"--max-grad-norm {best['max_grad_norm']}"
    )
    print(f"  {cmd}")
    print("Sesuaikan --epochs sesuai kebutuhan.")


if __name__ == "__main__":
    main()
