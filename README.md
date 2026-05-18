# MPC_model — prototipe GRU + koreksi gaya MPC untuk drift SLAM

Prototipe ringan (PyTorch, CPU) memprediksi risiko / error trajektori dari jendela observasi temporal, lalu mensimulasikan koreksi gaya MPC pada data CSV logging SLAM.

Kode utama ada di folder **`python_prototype/`**.

## Ringkasan pipeline (default)

Tanpa flag mode khusus, **`run_prototype.py`** memakai pipeline **hybrid**:

1. **Teacher (offline)** — 13 fitur, termasuk `drift_rolling_mean` dan `drift_prev` (proxy dinamika drift saat training / logging kaya).
2. **Student (online)** — 12 fitur deployment, berakhir `flag_ok` (tanpa kolom drift eksplisit).
3. **Distilasi** — loss student ≈ \((1-\beta)\,\mathrm{MSE}(s,y) + \beta\,\mathrm{MSE}(s,\,\mathrm{teacher}(x_{\mathrm{off}}))\) dengan \(\beta\) = `distill_beta` (default di `TrainConfig`).

**Inferensi dan evaluasi** memakai **hanya model student** dengan vektor **online**; artefak utama deployment adalah `python_prototype/gru_mpc_model.pt`.

Checkpoint teacher terpisah: `python_prototype/gru_mpc_model_offline_teacher.pt`.

## Instalasi

```powershell
cd python_prototype
pip install -r requirements.txt
```

Dependensi: `numpy`, `pandas`, `torch` (≥2.0), `matplotlib`, `scikit-learn`.

## Menjalankan training + evaluasi

Dari direktori `python_prototype` (path CSV bisa absolut):

```powershell
cd python_prototype
python run_prototype.py --csv ..\MH1.csv
```

Contoh cepat (1 epoch teacher + 1 epoch student):

```powershell
python run_prototype.py --csv ..\MH1.csv --epochs 1 --epochs-student 1
```

### Satu model saja (tanpa hybrid)

```powershell
python run_prototype.py --csv ..\MH1.csv --single-mode online
python run_prototype.py --csv ..\MH1.csv --single-mode offline
```

**Catatan kompatibilitas:** Jika Anda hanya memberi `--mode online` atau `--mode offline` **tanpa** `--single-mode`, skrip tetap memilih jalur **single-mode** (bukan hybrid). Untuk hybrid, **jangan** set `--mode` / `--single-mode`.

### Argumen CLI utama (`run_prototype.py`)

| Argumen | Keterangan |
|--------|------------|
| `--csv` | Path ke CSV (default `concat.csv` relatif terhadap cwd). |
| `--epochs` | Epoch fase **teacher** (hybrid) atau satu-satunya fase (single). |
| `--epochs-student` | Epoch fase **student** (hybrid); default = sama dengan `--epochs`. |
| `--single-mode` | `online` \| `offline` — nonaktifkan hybrid. |
| `--mode` | Alias state untuk single-mode (legacy). |
| `--distill-beta` | \(\beta\) distilasi ke teacher (hybrid). |
| `--seq-len`, `--hidden` | Panjang jendela dan ukuran hidden GRU. |
| `--dropout`, `--weight-decay`, `--no-input-bn`, `--max-grad-norm`, `--lr` | Regularisasi dan optimizer (AdamW + clipping). |

Hyperparameter default lainnya (`train_frac`, `mpc_*`, `seed`, …) ada di `gru_mpc_prototype/config.py` (`TrainConfig`).

## Vektor state: online vs offline

Urutan kolom **tetap** dan harus konsisten dengan ekspor ONNX / integrasi C++.

**Online (12 dimensi)** — `gru_mpc_prototype/state_columns.py`:

`reproj_error_lag1`, `reproj_error_rolling_mean`, `inlier_ratio_lag1`, `inlier_ratio_trend`, `map_inliers_rolling_mean`, `velocity_acceleration`, `velocity_change_lag1`, `feature_spread_trend`, `feature_grid_coverage_lag1`, `desc_std`, `mean_desc_dist`, `flag_ok`

**Offline (13 dimensi)** — ditambah di depan:

`drift_rolling_mean`, `drift_prev`, lalu kolom yang sama dengan online **tanpa** `flag_ok`.

Kolom turunan (lag, rolling, trend) diisi lewat `ensure_derived_tracking_columns` bila belum ada di CSV.

## Target (`y`)

Default `TrainConfig.target_col` = `trajectory_error`. Jika kolom tidak ada, target diganti otomatis dengan magnitud inkremental \(\sqrt{dx^2+dy^2+dz^2}\) (nama internal `__trajectory_error__`).

## Keluaran (`python_prototype/outputs/`)

| File | Isi |
|------|-----|
| `training_loss.png` | Kurva train/val — **student** (hybrid) atau model tunggal. |
| `training_loss_offline_teacher.png` | Kurva teacher (hanya hybrid). |
| `training_loss_online_student.png` | Duplikat kurva student (hybrid). |
| `drift_eval.json` | Metrik drift sebelum/sesudah koreksi simulasi, prediksi vs GT. |
| `correction_loss_test_per_frame.png` | Loss koreksi per frame (hold-out). |
| `latency_test_per_frame.png` | Latensi inferensi + MPC per frame. |
| `trajectory_paths.png` | Visual 3D jika `dx`,`dy`,`dz` tersedia. |

## Checkpoint PyTorch

`gru_mpc_model.pt` berisi `state_dict` dan `meta`, antara lain:

- `feat_cols`, `seq_len`, `hidden_size`, `state_mode`, `target_col`
- `dropout`, `use_input_batchnorm`, `weight_decay`, `max_grad_norm`, `lr`, `csv`
- **Hybrid:** `pipeline` = `"hybrid"`, `teacher_checkpoint`, `distill_beta`
- **Single:** `pipeline` = `"single"`, `teacher_checkpoint` = `null`

**Catatan:** Normalisasi `StandardScaler` saat training **tidak** diserialisasi di dalam `.pt` pada prototipe ini; untuk inferensi produksi, simpan mean/variance per fitur dengan skema yang sama seperti training, atau gabungkan ke pipeline ekspor.

Contoh muat model minimal:

```powershell
python infer_example.py
```

(Jalankan dari `python_prototype` setelah `gru_mpc_model.pt` ada.)

## Tuning regularisasi (hanya jalur online)

Skrip **`tune_online_regularization.py`** melakukan pencarian acak pada dropout, weight decay, BatchNorm input on/off, max grad norm, dan learning rate; skor memadukan val MSE dengan penalti gap train–val.

```powershell
cd python_prototype
python tune_online_regularization.py --csv ..\MH1.csv --trials 24 --epochs-per-trial 18
```

Hasil terbaik ditulis ke `outputs/online_reg_best.json`. Saran perintah lanjutan di akhir skrip memakai `--mode online` → itu melatih **single-mode online**, bukan hybrid. Untuk menerapkan hyperparameter ke **hybrid**, panggil `run_prototype.py` **tanpa** `--mode` / `--single-mode` dan salin `--lr`, `--dropout`, `--weight-decay`, `--max-grad-norm`, serta `--no-input-bn` jika perlu.

## Arsitektur singkat

- **Model:** `DriftGRU` — GRU kecil, dropout pada hidden, opsional `BatchNorm1d` di input.
- **Training:** AdamW, gradient clipping, data berbentuk jendela `(batch, seq_len, F)`.
- **MPC ringan:** `mpc_sim.py` — kontrol terbatas pada prediksi error + hidden; simulasi penurunan error untuk metrik dan plot.

Detail motivasi (GRU vs LSTM, latensi CPU, jalur ONNX) ada di docstring atas **`run_prototype.py`**.

## Data di repositori

Beberapa CSV contoh (`MH*.csv`, `VC*.csv`, `concat.csv`) berada di root `MPC_model/`. Sesuaikan `--csv` ke file yang ingin dipakai.

---

Jika dimensi state diubah di Python, perbarui juga konstanta dimensi yang setara di modul C++ (bila ada) agar inference deployment konsisten.
