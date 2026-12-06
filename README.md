# THERMA-Net

**A physics-structured thermal neural network for leakage-free, uncertainty-calibrated temperature estimation in permanent magnet synchronous motors (PMSMs).**

This repository contains the code, result tables and figures for the manuscript:

> A. Sukkuea, N. K. Tharu, and P. Akkajit, "THERMA-Net: A Physics-Structured Thermal Neural Network for Leakage-Free, Uncertainty-Calibrated Temperature Estimation in Permanent Magnet Synchronous Motors," submitted to *IEEE Access*, 2026.

![Study design](figures/Fig1_workflow.png)

## What THERMA-Net does

THERMA-Net estimates the permanent-magnet, stator-yoke, stator-tooth and stator-winding temperatures of a PMSM from quantities that are measured in a production drive: currents, voltages, speed, and ambient and coolant temperature. It builds on the thermal neural network (TNN), a lumped-parameter thermal network whose conductances, capacitances and losses are learned, and replaces the TNN's black-box loss network with a **physics-structured loss network**:

- copper loss with temperature-dependent resistance, `i_s^2 (1 + alpha * dT_w)`
- hysteresis iron loss, `f * psi^2`
- eddy-current iron loss, `f^2 * psi^2`
- magnet eddy-current loss, `f^2 * i_s^2`
- a gated residual whose share of the injected heat is penalized and reported

![Architecture](figures/Fig2_architecture.png)

## Main results (Paderborn dataset, 0.125 Hz)

| Model | MSE, canonical hold-out (K²) | MSE, all 69 profiles (K²) | Max. abs. error, 69 profiles (K) | Parameters |
|---|---|---|---|---|
| Ridge (EWMA features) | 9.54 ± 0.28 | 21.52 ± 4.62 | 72.0 | 244 |
| LightGBM (EWMA features) | 9.52 ± 0.51 | 29.81 ± 9.64 | 60.1 | ≈400k nodes |
| MLP (EWMA features) | 13.35 ± 0.51 | 28.20 ± 6.20 | 58.5 | 8,324 |
| GRU | 2.11 ± 0.17 | 4.55 ± 2.04 | 34.3 | 15,556 |
| TNN | 4.34 ± 1.98 | 6.99 ± 2.48 | 16.2 | 918 |
| **THERMA-Net** | **2.68 ± 0.19** | **4.52 ± 2.00** | **12.5** | **935** |

Canonical hold-out: test profiles 60, 62 and 74, mean ± s.d. over three seeds. All 69 profiles: grouped five-fold cross-validation, mean ± s.d. over folds. Across all 69 profiles THERMA-Net is more accurate than the TNN on 54 profiles (Wilcoxon, Holm-adjusted p = 5.9 × 10⁻⁵) and statistically indistinguishable from the GRU (p = 0.41), with a 2.7 times lower worst-case error. A random-row split understates the error of LightGBM by a factor of 19.6. The full tables are in [`results/FULL`](results/FULL).

## Repository layout

```
THERMA-Net/
├── notebooks/THERMA-Net_PMSM_experiments.ipynb   # Colab notebook: every experiment, table and figure
├── src/therma_net_experiments.py                 # the same code as a plain Python script
├── results/FULL/                                 # result tables of the FULL run reported in the paper
│   ├── table_leakage_ladder.csv                  # L0 / L1 / L2 protocols (static models)
│   ├── table_main_L1.csv, table_main_L2.csv      # accuracy, canonical hold-out and grouped CV
│   ├── table_stats_L2.csv, per_profile_mse_L2.csv# Wilcoxon + Holm tests, per-profile errors
│   ├── table_intervals.csv                       # split-conformal 90% intervals
│   ├── table_stress_cost.csv                     # stress tests, parameters, latency
│   ├── table_ablation_L1.csv                     # ablation of THERMA-Net components
│   └── manifest.json                             # configuration and package versions of the run
├── figures/                                      # figures of the paper (700 dpi)
├── requirements.txt
└── LICENSE
```

## Data

The Paderborn University electric motor temperature dataset (185 h at 2 Hz, 69 measurement profiles) is available at <https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature>. The notebook downloads `measures_v2.csv` with `kagglehub`; you can also upload the file to `/content/` in Colab or set the environment variable `PMSM_CSV` to its path. The data are not redistributed here.

## How to run

**Google Colab (recommended).** Open `notebooks/THERMA-Net_PMSM_experiments.ipynb` in Colab, choose a T4 GPU runtime and select *Runtime → Run all*. The notebook mounts Google Drive and caches every finished run there, so a disconnected session resumes where it stopped.

- `MODE = "QUICK"`: one seed, canonical hold-out only, about 45 to 60 minutes.
- `MODE = "FULL"`: three seeds, ablations and grouped five-fold cross-validation over all 69 profiles, as reported in the paper, about 8 to 10 hours.

The small recurrent cells of the TNN and THERMA-Net train on the CPU, which is faster than a GPU for them; the GRU and the static models use the GPU when one is available.

**Locally.**

```bash
pip install -r requirements.txt
export PMSM_CSV=/path/to/measures_v2.csv
python src/therma_net_experiments.py
```

Outputs (tables, figures and a zip archive) are written to `pmsm_results_v3/<MODE>/`, or to the folder given by `PMSM_OUT`.

## Evaluation protocol

| Level | Split unit | Test set |
|---|---|---|
| L0 | random rows (leaky) | 20% of rows of all profiles |
| L1 | profile | canonical profiles 60, 62, 74 |
| L2 | profile group | all 69 profiles, grouped five-fold |

EWMA features are computed causally and restart at each profile, and scalers are fitted on training rows only, so L0 and L1 differ only in the split. Validation and conformal-calibration profiles are disjoint from training and test profiles.

## Citation

If you use this code, please cite the paper above (full reference to be updated on publication).

## License

Released under the MIT License (see `LICENSE`).
