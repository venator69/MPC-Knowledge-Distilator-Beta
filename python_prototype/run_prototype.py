#!/usr/bin/env python3
"""
GRU + MPC-style trajectory correction prototype.

Run:
  python run_prototype.py --csv concat.csv
  python run_prototype.py --csv ..\\MH1.csv

Theory (concise)
----------------
- **GRU vs LSTM:** One fewer multiplicative gate path and no separate cell state → fewer matmuls
  and memory traffic per timestep → better CPU latency for small hidden sizes (16–32), which
  matches a SLAM sidecar budget before C++/ONNX deployment.
- **Hidden drift dynamics:** SLAM error is not memoryless in the observables: reproj/inliers/
  feature layout evolve with persistent map/IMU coupling. A GRU maintains a compact summary
  h_t of recent instability, acting like a learned temporal filter for drift risk.
- **Why trajectory error is temporal:** Errors integrate along the trajectory through relative
  pose chaining; even when per-frame corrections look small, sequences reveal rising risk
  before a spike—sequence models exploit that structure.
- **Latent state as uncertainty proxy:** h_t is not a calibrated covariance, but a learned
  coordinate that correlates with future degradation (useful when GT is absent at runtime).
- **MPC-style correction here:** We use a tiny ridge-like control law on a 6D action
  ([dxyz] + [future vector]) driven by predicted error and h_t, then simulate reduced error.
  This is a lightweight stand-in for a full receding-horizon QP you would run in C++.
- **Porting path:** Train in PyTorch → export ONNX → run in the C++ `gru_mpc` module with the
  same normalization and window length.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import time

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

# Allow running as script from python_prototype/
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gru_mpc_prototype.config import TrainConfig
from gru_mpc_prototype.data_io import load_csv, print_columns, resolve_target_column
from gru_mpc_prototype.dataset import DualSequenceDataset, SequenceDataset, build_sequences
from gru_mpc_prototype.drift_metrics import (
    compute_drift_metrics,
    print_drift_metrics_report,
    save_drift_metrics_json,
)
from gru_mpc_prototype.features import augment_temporal_features
from gru_mpc_prototype.model import DriftGRU
from gru_mpc_prototype.state_columns import StateMode, build_state_matrix
from gru_mpc_prototype.mpc_sim import (
    apply_translation_correction,
    cumulative_trajectory,
    mpc_style_control,
    stable_reference_trajectory,
)
from gru_mpc_prototype.train_eval import (
    evaluate,
    measure_latency_ms,
    save_model,
    train_one_epoch,
    train_one_epoch_distill,
)
from gru_mpc_prototype.visualize import (
    plot_correction_loss_per_frame,
    plot_latency_per_frame,
    plot_path3d,
    plot_training_loss,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    parser = argparse.ArgumentParser(description="GRU-MPC SLAM drift prototype")
    parser.add_argument("--csv", type=str, default="concat.csv", help="Path to concat.csv (or compatible CSV)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--hidden", type=int, default=None)
    parser.add_argument(
        "--single-mode",
        type=str,
        choices=["offline", "online"],
        default=None,
        help="Jika diisi: hanya satu model (lama). Default: hybrid = teacher offline + student online + distilasi.",
    )
    parser.add_argument(
        "--distill-beta",
        type=float,
        default=None,
        help="Bobot MSE(student, teacher); (1-beta) ke y. Default dari TrainConfig.",
    )
    parser.add_argument(
        "--epochs-student",
        type=int,
        default=None,
        help="Epoch fase student online (default = sama dengan --epochs).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["offline", "online"],
        default=None,
        help="Hanya dipakai bersama --single-mode (alias state untuk satu model).",
    )
    parser.add_argument("--dropout", type=float, default=None, help="Dropout pada hidden sebelum head")
    parser.add_argument("--weight-decay", type=float, default=None, help="AdamW L2 weight decay")
    parser.add_argument("--no-input-bn", action="store_true", help="Matikan BatchNorm pada input")
    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=None,
        help="Gradient clipping (default dari TrainConfig, biasanya 1.0)",
    )
    parser.add_argument("--lr", type=float, default=None, help="Learning rate AdamW (override config)")
    args = parser.parse_args()

    cfg = TrainConfig(csv_path=Path(args.csv))
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.seq_len is not None:
        cfg.seq_len = args.seq_len
    if args.hidden is not None:
        cfg.hidden_size = args.hidden
    if args.mode is not None:
        cfg.state_mode = args.mode
    if args.distill_beta is not None:
        cfg.distill_beta = args.distill_beta
    if args.epochs_student is not None:
        cfg.epochs_student = args.epochs_student
    if args.dropout is not None:
        cfg.dropout = args.dropout
    if args.weight_decay is not None:
        cfg.weight_decay = args.weight_decay
    if args.no_input_bn:
        cfg.use_input_batchnorm = False
    if args.max_grad_norm is not None:
        cfg.max_grad_norm = args.max_grad_norm
    if args.lr is not None:
        cfg.lr = args.lr

    if args.single_mode is not None:
        single_mode: StateMode = args.single_mode  # type: ignore[assignment]
    elif args.mode is not None:
        single_mode = args.mode  # type: ignore[assignment]
    else:
        single_mode = None

    set_seed(cfg.seed)
    device = torch.device("cpu")
    print(f"Device: {device} (lightweight CPU training/inference)")

    df = load_csv(cfg.csv_path)
    print_columns(df)
    target_col = resolve_target_column(df, cfg.target_col)

    df_aug, _ = augment_temporal_features(df, rolling_window=cfg.rolling_window)
    out_dir = Path("outputs")
    out_dir.mkdir(exist_ok=True)

    if single_mode is None:
        # ----- Hybrid: teacher offline -> student online (distilasi); inferensi = student -----
        cols_off = build_state_matrix(df_aug, "offline")[1]
        cols_on = build_state_matrix(df_aug, "online")[1]
        print("\n=== Pipeline hybrid (default) ===")
        print(f"  Fase 1 teacher (offline): {len(cols_off)} fitur -> {cols_off}")
        print(f"  Fase 2 student (online):  {len(cols_on)} fitur -> {cols_on}")
        print(f"  Distill beta={cfg.distill_beta} (MSE ke teacher), (1-beta) ke target.")

        X_off, _, _ = build_state_matrix(df_aug, "offline")
        X_on, _, _ = build_state_matrix(df_aug, "online")
        y_all = df_aug[target_col].astype(np.float32).to_numpy()

        Xseq_off, yseq = build_sequences(X_off, y_all, cfg.seq_len)
        Xseq_on, yseq2 = build_sequences(X_on, y_all, cfg.seq_len)
        if len(yseq) != len(yseq2) or not np.allclose(yseq, yseq2):
            raise RuntimeError("Target sequence mismatch antara offline dan online.")

        n = len(yseq)
        n_train = int(n * cfg.train_frac)
        X_tr_off, X_va_off = Xseq_off[:n_train], Xseq_off[n_train:]
        X_tr_on, X_va_on = Xseq_on[:n_train], Xseq_on[n_train:]
        y_tr, y_va = yseq[:n_train], yseq[n_train:]

        f_off = X_tr_off.shape[2]
        f_on = X_tr_on.shape[2]

        scaler_off = StandardScaler()
        scaler_on = StandardScaler()
        bo, t, _ = X_tr_off.shape
        X_tr_off_s = scaler_off.fit_transform(X_tr_off.reshape(-1, f_off)).reshape(bo, t, f_off)
        X_va_off_s = scaler_off.transform(X_va_off.reshape(-1, f_off)).reshape(X_va_off.shape[0], t, f_off)
        X_tr_on_s = scaler_on.fit_transform(X_tr_on.reshape(-1, f_on)).reshape(bo, t, f_on)
        X_va_on_s = scaler_on.transform(X_va_on.reshape(-1, f_on)).reshape(X_va_on.shape[0], t, f_on)

        train_loader_off = DataLoader(
            SequenceDataset(X_tr_off_s, y_tr),
            batch_size=cfg.batch_size,
            shuffle=True,
            drop_last=False,
        )
        val_loader_off = DataLoader(
            SequenceDataset(X_va_off_s, y_va),
            batch_size=cfg.batch_size,
            shuffle=False,
            drop_last=False,
        )

        teacher = DriftGRU(
            input_dim=f_off,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.gru_layers,
            dropout_p=cfg.dropout,
            use_input_batchnorm=cfg.use_input_batchnorm,
        ).to(device)
        opt_t = torch.optim.AdamW(teacher.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        print(
            f"\nRegularisasi (teacher): dropout={cfg.dropout}, weight_decay={cfg.weight_decay}, "
            f"input_BatchNorm={cfg.use_input_batchnorm}, grad_clip={cfg.max_grad_norm}"
        )
        print("\n=== Fase 1: training teacher (offline) ===")
        hist_t_tr: list[float] = []
        hist_t_va: list[float] = []
        for ep in range(1, cfg.epochs + 1):
            tr = train_one_epoch(teacher, train_loader_off, opt_t, device, max_grad_norm=cfg.max_grad_norm)
            va = evaluate(teacher, val_loader_off, device)
            hist_t_tr.append(tr)
            hist_t_va.append(va)
            print(f"teacher ep {ep:03d}  train_mse={tr:.6f}  val_mse={va:.6f}")

        meta_teacher = {
            "feat_cols": cols_off,
            "state_mode": "offline",
            "role": "teacher",
            "target_col": target_col,
            "seq_len": cfg.seq_len,
            "hidden_size": cfg.hidden_size,
            "csv": str(cfg.csv_path),
            "lr": cfg.lr,
            "dropout": cfg.dropout,
            "weight_decay": cfg.weight_decay,
            "use_input_batchnorm": cfg.use_input_batchnorm,
            "max_grad_norm": cfg.max_grad_norm,
        }
        save_model(cfg.teacher_model_out, teacher, meta_teacher)
        print(f"Saved teacher: {cfg.teacher_model_out.resolve()}")

        ep_axis_t = np.arange(1, cfg.epochs + 1, dtype=int)
        plot_training_loss(
            ep_axis_t,
            np.array(hist_t_tr, dtype=np.float64),
            np.array(hist_t_va, dtype=np.float64),
            out_dir / "training_loss_offline_teacher.png",
        )
        print(f"Saved {out_dir / 'training_loss_offline_teacher.png'}")

        dual_train = DataLoader(
            DualSequenceDataset(X_tr_on_s, X_tr_off_s, y_tr),
            batch_size=cfg.batch_size,
            shuffle=True,
            drop_last=False,
        )
        val_loader_on = DataLoader(
            SequenceDataset(X_va_on_s, y_va),
            batch_size=cfg.batch_size,
            shuffle=False,
            drop_last=False,
        )

        student = DriftGRU(
            input_dim=f_on,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.gru_layers,
            dropout_p=cfg.dropout,
            use_input_batchnorm=cfg.use_input_batchnorm,
        ).to(device)
        opt_s = torch.optim.AdamW(student.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False

        n_ep_stu = cfg.epochs_student if cfg.epochs_student is not None else cfg.epochs
        print(f"\n=== Fase 2: training student (online) + distilasi teacher, epochs={n_ep_stu} ===")
        hist_s_tr: list[float] = []
        hist_s_va: list[float] = []
        for ep in range(1, n_ep_stu + 1):
            tr = train_one_epoch_distill(
                student,
                teacher,
                dual_train,
                opt_s,
                device,
                beta=cfg.distill_beta,
                max_grad_norm=cfg.max_grad_norm,
            )
            va = evaluate(student, val_loader_on, device)
            hist_s_tr.append(tr)
            hist_s_va.append(va)
            print(f"student ep {ep:03d}  train_mse={tr:.6f}  val_mse={va:.6f}")

        ep_axis_s = np.arange(1, n_ep_stu + 1, dtype=int)
        plot_training_loss(
            ep_axis_s,
            np.array(hist_s_tr, dtype=np.float64),
            np.array(hist_s_va, dtype=np.float64),
            out_dir / "training_loss_online_student.png",
        )
        print(f"Saved {out_dir / 'training_loss_online_student.png'}")
        plot_training_loss(
            ep_axis_s,
            np.array(hist_s_tr, dtype=np.float64),
            np.array(hist_s_va, dtype=np.float64),
            out_dir / "training_loss.png",
        )
        print(f"Saved {out_dir / 'training_loss.png'} (fase student / inferensi online)")

        model = student
        X_va_s = X_va_on_s
        feat_cols = cols_on
        pipeline_tag = "hybrid"
        saved_state_mode: StateMode = "online"

    else:
        # ----- Satu model (offline atau online) -----
        mode: StateMode = single_mode  # type: ignore[assignment]
        _, feat_names, _ = build_state_matrix(df_aug, mode)
        print(f"\nState mode (single): {mode} - {len(feat_names)} fitur.")
        print("Kolom:", feat_names)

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

        train_ds = SequenceDataset(X_tr_s, y_tr)
        val_ds = SequenceDataset(X_va_s, y_va)
        train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
        val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, drop_last=False)

        model = DriftGRU(
            input_dim=f,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.gru_layers,
            dropout_p=cfg.dropout,
            use_input_batchnorm=cfg.use_input_batchnorm,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        print(
            f"Regularisasi: dropout={cfg.dropout}, weight_decay={cfg.weight_decay}, "
            f"input_BatchNorm={cfg.use_input_batchnorm}, grad_clip={cfg.max_grad_norm}"
        )

        print("\n=== Training (single-mode) ===")
        train_loss_hist: list[float] = []
        val_loss_hist: list[float] = []
        for ep in range(1, cfg.epochs + 1):
            tr_loss = train_one_epoch(
                model, train_loader, opt, device, max_grad_norm=cfg.max_grad_norm
            )
            va_loss = evaluate(model, val_loader, device)
            train_loss_hist.append(tr_loss)
            val_loss_hist.append(va_loss)
            print(f"epoch {ep:03d}  train_mse={tr_loss:.6f}  val_mse={va_loss:.6f}")

        ep_axis = np.arange(1, cfg.epochs + 1, dtype=int)
        plot_training_loss(
            ep_axis,
            np.array(train_loss_hist, dtype=np.float64),
            np.array(val_loss_hist, dtype=np.float64),
            out_dir / "training_loss.png",
        )
        print(f"Saved {out_dir / 'training_loss.png'}")
        pipeline_tag = "single"
        saved_state_mode = mode

    # ----- Evaluasi & inferensi (model akhir = student online jika hybrid) -----
    y_va_np = y_va.reshape(-1)
    n_va = len(y_va_np)
    pred_va = np.zeros(n_va, dtype=np.float64)
    hid_va = np.zeros((n_va, cfg.hidden_size), dtype=np.float64)
    lat_ms = np.zeros(n_va, dtype=np.float64)
    e_corr = np.zeros_like(y_va_np)
    u_all = []

    model.eval()
    with torch.no_grad():
        xw = torch.from_numpy(X_va_s[:1]).to(device)
        for _ in range(5):
            pe, _, hh = model(xw)
            mpc_style_control(
                float(pe[0, 0].item()),
                hh[0].cpu().numpy(),
                q=cfg.mpc_q,
                r=cfg.mpc_r,
                u_max=cfg.mpc_u_max,
            )

    for i in range(n_va):
        xi = torch.from_numpy(X_va_s[i : i + 1]).to(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            pe, _, hh = model(xi)
        pred_va[i] = float(pe[0, 0].item())
        hid_va[i] = hh[0].cpu().numpy()
        u = mpc_style_control(
            pred_va[i],
            hid_va[i],
            q=cfg.mpc_q,
            r=cfg.mpc_r,
            u_max=cfg.mpc_u_max,
        )
        u_all.append(u)
        shrink = np.linalg.norm(u[:3]) + 0.5 * np.linalg.norm(u[3:])
        e_corr[i] = max(0.0, y_va_np[i] - shrink)
        lat_ms[i] = (time.perf_counter() - t0) * 1000.0
    u_all = np.stack(u_all, axis=0)

    drift_eval = compute_drift_metrics(y_va_np, e_corr, pred_va)
    print_drift_metrics_report(drift_eval)
    save_drift_metrics_json(drift_eval, out_dir / "drift_eval.json")
    print(f"Saved {out_dir / 'drift_eval.json'}")

    # Loss koreksi per frame (test = hold-out): sisa error setelah koreksi vs ground truth
    correction_loss_per_frame = (y_va_np - e_corr) ** 2
    print(
        "\n=== Ringkasan loss koreksi (test) ===\n"
        f"  mean MSE sisa per frame: {float(np.mean(correction_loss_per_frame)):.6f}\n"
        f"  median: {float(np.median(correction_loss_per_frame)):.6f}\n"
        f"  max: {float(np.max(correction_loss_per_frame)):.6f}\n"
    )
    plot_correction_loss_per_frame(
        np.arange(len(correction_loss_per_frame), dtype=int),
        y_va_np,
        e_corr,
        correction_loss_per_frame,
        out_dir / "correction_loss_test_per_frame.png",
        percentile_cap=98.0,
        title="Ground truth vs error setelah koreksi & loss koreksi per frame",
    )
    print(f"Saved {out_dir / 'correction_loss_test_per_frame.png'}")

    print(
        "\n=== Ringkasan latensi per frame (test, GRU+MPC) ===\n"
        f"  mean: {float(np.mean(lat_ms)):.3f} ms\n"
        f"  median: {float(np.median(lat_ms)):.3f} ms\n"
        f"  std: {float(np.std(lat_ms)):.3f} ms\n"
        f"  max: {float(np.max(lat_ms)):.3f} ms\n"
    )
    plot_latency_per_frame(
        np.arange(n_va, dtype=int),
        lat_ms,
        out_dir / "latency_test_per_frame.png",
        title="Latensi per frame — inferensi GRU + koreksi MPC (dataset uji)",
    )
    print(f"Saved {out_dir / 'latency_test_per_frame.png'}")

    # Latency (single window, rata-rata berulang — bandingkan dengan median per frame)
    x_one = torch.from_numpy(X_va_s[0])
    ms = measure_latency_ms(model, x_one, device, repeats=80)
    print(f"\n=== Latency (CPU, rata-rata berulang, satu window) ===\n~{ms:.3f} ms / pass (setelah warmup)\n")

    # Visualization: cumulative path on full dataframe tail aligned to val window
    # sequence i corresponds to original row index: start_row = (n_train + i) + (cfg.seq_len - 1) in full sequence indexing...
    # For sequences built from full X_all starting at t >= seq_len-1:
    # sample i in X_seq maps to time index t_i = i + (cfg.seq_len - 1)
    offset = cfg.seq_len - 1
    val_row_start = n_train + offset
    rows = np.arange(val_row_start, val_row_start + len(y_va_np), dtype=int)
    rows = np.clip(rows, 0, len(df_aug) - 1)

    if all(c in df_aug.columns for c in ("dx", "dy", "dz")):
        dx = df_aug["dx"].astype(float).to_numpy()
        dy = df_aug["dy"].astype(float).to_numpy()
        dz = df_aug["dz"].astype(float).to_numpy()
        traj = cumulative_trajectory(dx, dy, dz)
        traj_val = traj[rows]
        pref = stable_reference_trajectory(traj_val, alpha=0.12)
        # apply last-step MPC translation to entire tail (demo)
        u_last = u_all[-1]
        traj_corr = apply_translation_correction(traj_val, u_last[:3])
        plot_path3d(traj_val, pref, traj_corr, out_dir / "trajectory_paths.png")
        print(f"Saved {out_dir / 'trajectory_paths.png'}")
    else:
        print("[info] dx,dy,dz tidak lengkap; lewati plot path 3D.")

    print("Dataset uji: outputs/correction_loss_test_per_frame.png, outputs/latency_test_per_frame.png")

    meta = {
        "feat_cols": feat_cols,
        "state_mode": saved_state_mode,
        "pipeline": pipeline_tag,
        "teacher_checkpoint": str(cfg.teacher_model_out.resolve()) if pipeline_tag == "hybrid" else None,
        "distill_beta": cfg.distill_beta if pipeline_tag == "hybrid" else None,
        "target_col": target_col,
        "seq_len": cfg.seq_len,
        "hidden_size": cfg.hidden_size,
        "csv": str(cfg.csv_path),
        "lr": cfg.lr,
        "dropout": cfg.dropout,
        "weight_decay": cfg.weight_decay,
        "use_input_batchnorm": cfg.use_input_batchnorm,
        "max_grad_norm": cfg.max_grad_norm,
    }
    save_model(cfg.model_out, model, meta)
    print(f"Saved model to {cfg.model_out.resolve()}")

    # === Inference example (reload scalers from memory in-process) ===
    print("\n=== Inference example (in-process) ===")
    model.eval()
    with torch.no_grad():
        xb = torch.from_numpy(X_va_s[:3]).to(device)
        pe, rk, hh = model(xb)
        print("pred_error:", pe.squeeze().cpu().numpy())
        print("drift_risk:", rk.squeeze().cpu().numpy())
        print("latent h shape:", hh.shape)


if __name__ == "__main__":
    main()
