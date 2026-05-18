#!/usr/bin/env python3
"""Minimal post-hoc inference example using a saved gru_mpc_model.pt."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gru_mpc_prototype.model import DriftGRU
from gru_mpc_prototype.train_eval import load_model


def main():
    ckpt = Path("gru_mpc_model.pt")
    if not ckpt.is_file():
        print("Run run_prototype.py first to create gru_mpc_model.pt")
        sys.exit(1)
    try:
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(ckpt, map_location="cpu")
    meta = payload["meta"]
    feat_cols = meta["feat_cols"]
    seq_len = int(meta["seq_len"])
    hidden = int(meta["hidden_size"])
    input_dim = len(feat_cols)

    dropout = float(meta.get("dropout", 0.25))
    use_bn = bool(meta.get("use_input_batchnorm", True))

    model = DriftGRU(
        input_dim=input_dim,
        hidden_size=hidden,
        num_layers=1,
        dropout_p=dropout,
        use_input_batchnorm=use_bn,
    )
    load_model(ckpt, model)
    model.eval()

    x = torch.zeros(1, seq_len, input_dim)
    with torch.no_grad():
        pe, rk, hh = model(x)
    print("dummy pred_error:", float(pe.item()), "risk:", float(rk.item()), "latent:", hh.shape)


if __name__ == "__main__":
    main()
