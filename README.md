# aidc-load-forecast

Code and data for AI data center load forecasting experiments.

## Overview

This repository provides the complete reproducible pipeline for forecasting AI data center (AIDC) IT load across four representative cluster scenarios. The work introduces:

- **Periodicity Index (pi)**: A data-driven scalar that quantifies how much diurnal periodicity survives the queueing-theoretic low-pass filtering of the service process.
- **SSPM (Self-Supervised Pre-training with temporal Mixup)**: A backbone-agnostic two-phase training strategy that yields non-negative accuracy gains on all studied clusters.
- **Pi-guided interval calibration**: A post-processing heuristic that adjusts prediction interval width according to each cluster's inherent predictability.

## Datasets

All datasets are derived from publicly available cluster traces. The processed 15-minute resolution CSVs are provided in `data/`:

| File | Source | Target | Pi | Duration |
|------|--------|--------|------|----------|
| `mit_supercloud_15min.csv` | MIT Supercloud | IT power (kW) | 1.85% | 234 days |
| `helios_saturn_15min.csv` | Helios Saturn | Active GPU count | 4.50% | 204 days |
| `alibaba_v2026_spot_15min.csv` | Alibaba Cluster Trace | Active GPU count | 22.31% | 184 days |
| `inference_cluster_15min.csv` | Reconstructed from Azure LLM traces | IT power (kW) | 82.89% | 120 days |
| `azure_lmm_15min.csv` | Azure LLM request traces | Request count | - | Supplementary |
| `mit_supercloud_5min.csv` | MIT Supercloud (5-min) | IT power (kW) | - | Multi-resolution |
| `mit_supercloud_1h.csv` | MIT Supercloud (1-hour) | IT power (kW) | - | Multi-resolution |

### Upstream Raw Data Sources

The processed CSVs above are derived from the following publicly available datasets. If you wish to rebuild the data from scratch, download the raw traces from:

| Dataset | Download Link | Reference |
|---------|--------------|-----------|
| MIT Supercloud | https://dcc.mit.edu/data/ | Gadepally et al., MIT Supercloud Dataset, 2023 |
| Helios (SenseTime) | https://github.com/S-Lab-System-Group/HeliosData | Hu et al., SC 2021 |
| Alibaba Cluster Trace | https://github.com/alibaba/clusterdata | Alibaba Group, cluster-trace-v2026-GenAI |
| Azure LLM Inference Trace | https://github.com/Azure/AzurePublicDataset | Patel et al., ISCA 2024 |

The script `experiments/build_inference_cluster.py` documents how the Inference scenario was reconstructed from the Azure traces.

## Project Structure

```
aidc-load-forecast/
├── data/                    # Input datasets (7 CSVs)
├── common/                  # Shared utilities
│   ├── config.py            # Path constants, plotting defaults
│   ├── utils.py             # Logging, JSON I/O, results_path helper
│   └── plotting.py          # Journal-quality matplotlib style
├── experiments/             # Experiment scripts
│   ├── msra/                # MSRA module (regime identification, expert ensemble)
│   ├── run_baselines.py     # DLinear / PatchTST / iTransformer implementations
│   ├── run_feature_comparison.py   # Table IV/V: 3 models x 3 feature sets x 4 datasets
│   ├── run_traditional_baselines.py # Table IV/V: Persistence, ARIMA, SVR, LightGBM, LSTM, M6
│   ├── run_sspm_all_backbones.py    # Table IV/V: SSPM on all 9 backbones + Fig.5 data
│   ├── run_sspm_ablation.py         # Table VI: Phase 1 / Phase 2 / Combined ablation
│   ├── recompute_pi_calibration.py  # Table VII: Pi-guided interval adjustment
│   ├── regenerate_figures.py        # Figures 1-8 generation
│   ├── train_msra.py         # Training utilities (seed, data loaders)
│   ├── prepare_msra_data.py  # Feature engineering pipeline
│   ├── config_msra.py        # Hyperparameter configuration
│   └── build_inference_cluster.py  # Reference: how inference data was constructed
└── results/                 # Output directory (created by scripts)
    ├── data/                # JSON metrics, npz predictions
    └── figures/             # SVG + PNG figures
```

## Reproduction

### Environment Setup

```bash
# Create conda environment
conda create -n aidc python=3.12 -y
conda activate aidc
pip install -r requirements.txt
```

### Step 1: Baseline Experiments (Tables IV & V)

```bash
cd experiments

# Modern model baselines (DLinear, PatchTST, iTransformer x 3 feature sets x 4 datasets)
python run_feature_comparison.py

# Traditional baselines (Persistence, ARIMA, SVR, LightGBM, LSTM, M6)
python run_traditional_baselines.py
```

### Step 2: SSPM Experiments (Tables IV & V, Fig. 5)

```bash
# SSPM with all 9 backbones on all 4 datasets
python run_sspm_all_backbones.py
```

### Step 3: Ablation Study (Table VI)

```bash
python run_sspm_ablation.py
```

### Step 4: Interval Calibration (Table VII)

```bash
python recompute_pi_calibration.py
```

### Step 5: Generate Figures (Figs. 1-8)

```bash
python regenerate_figures.py
```

All outputs are saved to `results/data/` (JSON metrics, npz predictions) and `results/figures/` (SVG + PNG).

## Key Results

### Point Forecasting (24-hour horizon, R-squared)

| Cluster | Best Baseline | SSPM | Improvement |
|---------|--------------|------|-------------|
| MIT Supercloud (pi=1.85%) | 0.323 | 0.329 | +0.006 |
| Helios Saturn (pi=4.50%) | 0.922 | 0.930 | +0.008 |
| Alibaba PAI (pi=22.31%) | 0.590 | 0.595 | +0.005 |
| Inference (pi=82.89%) | 0.873 | 0.876 | +0.003 |

### Forecasting-Suitability Regimes

- **pi > 50%**: Strong day-ahead suitability (inference-serving clusters)
- **15% < pi < 50%**: Day-ahead viable with intraday correction (mixed platforms)
- **pi < 15%**: Dependent on 4-hour rolling forecasts (training clusters)

## Model Architectures

Three backbone architectures are implemented in `experiments/run_baselines.py`:

- **DLinear**: Decomposition-based linear model
- **PatchTST**: Patch-based Time Series Transformer
- **iTransformer**: Inverted Transformer (channel-independent)

SSPM wraps any backbone with two additional training phases:
1. **Masked self-supervised pre-training**: Randomly masks 30% of input steps and trains the encoder to reconstruct them
2. **Temporal Mixup fine-tuning**: Interpolates training windows with Beta-sampled coefficients for frequency-selective regularization

## Citation

Citation details are available from the associated publication.

## License

This project is released for academic research purposes.
