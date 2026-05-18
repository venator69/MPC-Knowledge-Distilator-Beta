"""
PyTorch GRU encoder dengan regularisasi:
- BatchNorm1d pada fitur input (per-timestep, stabilkan skala antar-run)
- Dropout pada hidden sebelum kepala regresi
- Weight decay (L2) di optimizer — lihat TrainConfig.weight_decay

GRU internal dropout hanya aktif jika num_layers > 1; di sini dropout utama pasca-GRU.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DriftGRU(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_size: int = 24,
        num_layers: int = 1,
        dropout_p: float = 0.25,
        use_input_batchnorm: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.use_input_batchnorm = use_input_batchnorm
        if use_input_batchnorm:
            self.input_bn = nn.BatchNorm1d(input_dim)
        else:
            self.input_bn = None
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(p=dropout_p)
        self.head_error = nn.Linear(hidden_size, 1)
        self.head_risk = nn.Sequential(nn.Linear(hidden_size, 1), nn.Softplus())

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        x: (B, T, F)
        returns:
          pred_error: (B,1)
          risk: (B,1)
          h_last: (B, H) latent trajectory health / drift memory summary
        """
        if self.input_bn is not None:
            b, t, f = x.shape
            x_flat = x.reshape(b * t, f)
            x_flat = self.input_bn(x_flat)
            x = x_flat.reshape(b, t, f)

        _, h_n = self.gru(x)  # h_n: (layers, B, H)
        h_last = h_n[-1]
        h_last = self.dropout(h_last)
        pred_error = self.head_error(h_last)
        risk = self.head_risk(h_last)
        return pred_error, risk, h_last
