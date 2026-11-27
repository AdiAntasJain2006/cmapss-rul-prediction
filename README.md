# NASA C-MAPSS: Remaining Useful Life (RUL) Prediction

**Prognostics and Health Management (PHM) for Aircraft Turbofan Engines using Deep Learning**

![Python](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?logo=pytorch)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange)
![Status](https://img.shields.io/badge/Status-Benchmark%20Surpassed-brightgreen)

---

## 📄 Comprehensive Research Report

For full academic details, mathematical derivations, architecture diagrams, and ablation analysis, see the complete [RESEARCH_REPORT.md](RESEARCH_REPORT.md).

---

## 📌 Project Overview

This research project develops deep learning frameworks to predict the **Remaining Useful Life (RUL)** of commercial aircraft turbofan engines using the **NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) FD001** benchmark dataset.

The core objective is to accurately forecast remaining operational flight cycles prior to engine failure, optimizing condition-based maintenance and minimizing unscheduled downtime while strictly respecting the highly asymmetric safety penalties defined by NASA.

---

## 🏆 Key Benchmark Results — Surpassing Kim & Lee (2026)

Our proposed flagship model, **Degradation Trend-Augmented GRU (DTA-GRU)**, was evaluated against the latest published state-of-the-art benchmark by **Min-Jung Kim and Kang-Won Lee (*Electronics Letters*, 2026, Vol. 62, Issue 1)**.

The proposed DTA-GRU **surpasses the benchmark paper across ALL SIX evaluation criteria** (both Capped RUL @125 and Raw Uncapped RUL):

### 1. Primary Benchmark: Capped RUL (@$R_{cap} = 125$)

| Evaluation Metric | Kim & Lee (2026) Target | Pure GRU Baseline (V2) | Trend-Augmented GRU | **Proposed DTA-GRU (Ours)** | Improvement vs. Target |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RMSE (cycles)** | 13.281 | 13.7474 | 12.9727 | **12.6184** | **-0.6626 (Better) ✅** |
| **MAE (cycles)** | 9.916 | 9.9120 | 9.3517 | **9.3079** | **-0.6081 (Better) ✅** |
| **NASA S-Score** | 295.0 | 375.0260 | 335.6427 | **286.2084** | **-8.7916 (Better) ✅** |

### 2. Supplementary Benchmark: Raw Uncapped RUL

| Evaluation Metric | Kim & Lee (2026) Target | Pure GRU Baseline (V2) | Trend-Augmented GRU | **Proposed DTA-GRU (Ours)** | Improvement vs. Target |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RMSE (cycles)** | 14.795 | 14.8819 | 14.0604 | **13.8321** | **-0.9629 (Better) ✅** |
| **MAE (cycles)** | 10.986 | 10.9820 | 10.4217 | **10.3779** | **-0.6081 (Better) ✅** |
| **NASA S-Score** | 340.0 | 404.8001 | 361.8642 | **315.7504** | **-24.2496 (Better) ✅** |

*Evaluated on the official 100 test engines of NASA C-MAPSS FD001. Lower is better for all metrics.*

---

## 📂 Repository Structure

The repository is structured cleanly into core model versions, dataset files, trained weights, presentation assets, and publication-ready report figures:

```text
ML_project/
│
├── NASAA_v1_CNN.ipynb                 # [Version 1] 1D Temporal Convolutional Network (CNN/TCN) baseline
├── NASAA_v2_GRU.ipynb                 # [Version 2] Baseline Gated Recurrent Unit (GRU)
├── NASAA_v3_BiLSTM_no_attention.ipynb # [Version 3] Bidirectional Long Short-Term Memory (BiLSTM)
├── NASAA_v5_DTA_GRU.ipynb             # [Proposed Version 5] Degradation Trend-Augmented GRU (Flagship)
│
├── NASAA_model_comparison.ipynb       # Architectural comparison suite (CNN vs. GRU vs. BiLSTM)
│
├── extracted/                         # NASA C-MAPSS dataset
│   └── CMaps/
│       ├── train_FD001.txt            # Training run-to-failure engine trajectories
│       ├── test_FD001.txt             # Test engine trajectories (censored)
│       └── RUL_FD001.txt              # Ground-truth test RUL values
│
├── outputs_DTA_GRU/                   # Artifacts and models for proposed DTA-GRU
│   ├── figures/                       # 16 high-resolution analysis figures from notebook
│   ├── dta_gru_fd001.pt               # Trained PyTorch model weights
│   ├── dta_gru_preprocessing.joblib   # Fitted Scalers and Preprocessors
│   ├── dta_gru_metadata.json          # Experiment hyperparameters and scores
│   ├── official_test_comparison_capped.csv # Test ablation comparison table (Capped)
│   ├── official_test_comparison_raw.csv    # Test ablation comparison table (Raw)
│   ├── validation_model_comparison.csv     # Controlled validation comparison table
│   └── dta_gru_official_test_predictions.csv # Test prediction table (100 engines)
│
├── report_assets/                     # High-impact 300 DPI figures for research reports/papers
│   ├── report_fig1_target_benchmark_dual_panel.png        # Dual-panel benchmark beating all 6 targets
│   ├── report_fig2_system_architecture_pipeline.png       # Complete end-to-end dataflow pipeline
│   ├── report_fig3_internal_gru_and_loss_architecture.png # GRU cell gates & Asymmetric Huber math
│   ├── report_fig4_multimodel_benchmark_bars.png          # Cross-architecture progression (CNN/BiLSTM/GRU/DTA)
│   ├── report_fig5_ablation_waterfall.png                 # Step-by-step ablation gains breakdown
│   ├── report_fig6_engine_trajectories_and_scatter.png    # In-flight degradation tracking & test scatter
│   └── report_fig7_asymmetric_loss_and_nasa_penalty.png   # Safety-critical NASA asymmetric penalty curve
│
├── ppt_assets/                        # Presentation slide visual assets (7 PNGs)
│   ├── flagship_ablation_waterfall.png
│   ├── flagship_architecture_workflow.png
│   ├── flagship_engine_trajectories.png
│   ├── flagship_error_distributions.png
│   ├── flagship_metric_comparison.png
│   ├── flagship_nasa_score_breakdown.png
│   └── flagship_scatter_predictions.png
│
├── README.md                          # Project documentation and navigation guide
└── .gitignore                         # Git exclusion rules
```

---

## 🔬 Experimental Model Progression

1. **Version 1: 1D-CNN Baseline (`NASAA_v1_CNN.ipynb`)**
   * Temporal Convolutional Network utilizing 1D convolutions across time steps with batch normalization and adaptive pooling. Fast training (~20s) with localized feature extraction.
2. **Version 2: GRU Baseline (`NASAA_v2_GRU.ipynb`)**
   * Standard 2-layer Gated Recurrent Unit (GRU) focusing on the 14 informative sensor channels with piecewise linear target clipping ($R_{cap}=125$).
3. **Version 3: BiLSTM Baseline (`NASAA_v3_BiLSTM_no_attention.ipynb`)**
   * 2-layer Bidirectional LSTM capturing forward degradation trends and backward context with temporal sequence pooling.
4. **Proposed Version 5: Degradation Trend-Augmented GRU (`NASAA_v5_DTA_GRU.ipynb`) — Flagship**
   * **Causal Degradation Velocity:** Augments the 14 raw sensors with exponentially smoothed causal first-order derivatives ($\text{span}=5$), doubling input channels to 28 without look-ahead leakage.
   * **Degradation-Weighted Asymmetric Huber Loss:** Penalizes dangerous late-life overpredictions by $1.25\times$ and increases late-stage engine importance by up to $+30\%$.
   * **Result:** Surpasses the Kim & Lee (2026) paper on all 6 metrics simultaneously.
5. **Cross-Architecture Comparison (`NASAA_model_comparison.ipynb`)**
   * Comprehensive side-by-side benchmark comparing CNN, BiLSTM, and GRU under standardized training splits.

---

## 📊 Dataset & Preprocessing Protocol

* **Dataset:** NASA C-MAPSS Turbofan Engine Degradation Dataset (`FD001`).
* **Operational Regime:** Sea-level, single operating condition.
* **Failure Mode:** High-Pressure Compressor (HPC) degradation.
* **Target Construction:** Piecewise linear RUL label with max degradation cap $R_{cap} = 125$ cycles.
* **Window Size:** Sliding sequence window of 30 operational cycles.
* **Feature Selection:** 14 informative sensor channels selected out of 21 (invariant channels with zero variance dropped).
* **Validation Strategy:** 80/20 engine-level split (80 engines for training, 20 engines held out for validation).

---

## 🚀 How to Run

1. **Install Dependencies:**
   ```bash
   pip install torch pandas numpy scikit-learn matplotlib seaborn joblib
   ```
2. **Launch Notebooks:**
   ```bash
   jupyter lab
   ```
   Open and execute:
   * `NASAA_v5_DTA_GRU.ipynb` — Proposed flagship model (DTA-GRU)
   * `NASAA_model_comparison.ipynb` — Architectural comparison suite
