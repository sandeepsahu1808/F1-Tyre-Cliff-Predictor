# 🏎️ F1 Tyre Cliff Predictor

> End-to-end ML pipeline that predicts the exact lap Formula 1 tyres "fall off the cliff" — using real telemetry data from the FastF1 API (2018–2025).

[![Python](https://img.shields.io/badge/Python-3.12-blue?logo=python)](https://python.org)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.x-orange)](https://lightgbm.readthedocs.io)
[![MLflow](https://img.shields.io/badge/MLflow-tracked-blue?logo=mlflow)](https://mlflow.org)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

---

## 🧠 What is a Tyre Cliff?

A **tyre cliff** occurs when a Formula 1 tyre suddenly and dramatically loses grip — causing lap times to jump 1.5–3 seconds in a matter of laps. Predicting this event before it happens allows race strategists to make proactive pit stop decisions, potentially gaining 5–15 seconds in race time.

---

## 🏗️ Pipeline Architecture

```
FastF1 API (2018-2025)
        │
        ▼
┌───────────────────┐
│  src/data/collect  │  ← Downloads lap + weather data per season
└───────────────────┘
        │
        ▼
┌───────────────────┐
│  src/data/clean    │  ← Outlier removal, type casting, IsAccurate filter
└───────────────────┘
        │
        ▼
┌───────────────────────┐
│  src/features/engineer │  ← 32 features: rolling averages, z-scores, deltas
└───────────────────────┘
        │
        ▼
┌─────────────────────┐
│  src/features/split  │  ← Temporal split: Train 2018-22 | Val 2023 | Test 2024-25
└─────────────────────┘
        │
        ▼
┌──────────────────────────────────┐
│  src/models/train                 │  ← LightGBM + SMOTE + Optuna + MLflow
└──────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────┐
│  src/models/evaluate                 │  ← ROC, Confusion Matrix, SHAP, F1
└─────────────────────────────────────┘
```

---

## 📊 Model Performance (2022 Training Data)

| Metric        | Score  |
|---------------|--------|
| Val ROC-AUC   | 0.9998 |
| Val F1 Score  | 0.7059 |
| Best Threshold| 0.70   |
| Cliff Laps    | 67 / 53,352 (0.13%) |

**SMOTE** was used to oversample the minority class (cliff laps) to 1:1 ratio before training.  
**Optuna** ran 5 trials to find optimal LightGBM hyperparameters.

---

## 🖼️ Evaluation Plots

| SHAP Summary | Feature Importance |
|---|---|
| ![SHAP](models/plots/shap_summary.png) | ![FI](models/plots/feature_importance.png) |

| ROC Curve | Confusion Matrix |
|---|---|
| ![ROC](models/plots/roc_curve.png) | ![CM](models/plots/confusion_matrix.png) |

---

## 🚀 Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/sandeepsahu1808/F1-Tyre-Cliff-Predictor.git
cd F1-Tyre-Cliff-Predictor

# 2. Create a virtual environment
python3 -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download F1 data (takes ~5 mins per season)
python -m src.data.collect --seasons 2022 2023

# 5. Clean and engineer features
python -m src.data.clean
python -m src.features.engineer
python -m src.features.split

# 6. Train the model (5 quick Optuna trials)
python -m src.models.train --trials 5

# 7. Evaluate and generate plots
python -m src.models.evaluate
```

---

## 📁 Project Structure

```
F1-Tyre-Cliff-Predictor/
├── src/
│   ├── config.py            # Central config — all constants live here
│   ├── data/
│   │   ├── collect.py       # FastF1 data downloader
│   │   └── clean.py         # Data cleaning & type casting
│   ├── features/
│   │   ├── engineer.py      # 32-feature engineering pipeline
│   │   └── split.py         # Temporal train/val/test split
│   └── models/
│       ├── train.py         # LightGBM + SMOTE + Optuna + MLflow
│       ├── evaluate.py      # ROC, confusion matrix, SHAP plots
│       └── predict.py       # Production inference module
├── models/plots/            # Generated evaluation visualisations
├── notebooks/               # EDA and feature analysis notebooks
├── tests/                   # Unit test suite
├── requirements.txt
└── README.md
```

---

## 🔑 Key Features (32 total)

| Category | Features |
|---|---|
| Raw telemetry | `tyre_life`, `air_temp`, `track_temp`, `humidity`, `speed_st`, `s1/s2/s3_time_s` |
| Rolling window | `lap_time_delta`, `lap_time_delta3`, `lap_time_zscore`, `tyre_deg_rate` |
| Stint context | `stint_mean_laptime`, `stint_std_laptime`, `stint_relative_lap`, `compound_age_ratio` |
| Encoding | `compound_encoded`, `circuit_type_encoded`, `is_sc_lap`, `is_personal_best` |
| Delta features | `s1_delta`, `s2_delta`, `s3_delta`, `track_temp_delta`, `speed_drop_rate` |

---

## 🛠️ Tech Stack

- **Data**: [FastF1](https://theoehrly.github.io/Fast-F1/) · Pandas · Parquet
- **ML**: LightGBM · Scikit-learn · imbalanced-learn (SMOTE)
- **Tuning**: Optuna
- **Tracking**: MLflow
- **Explainability**: SHAP
- **Visualisation**: Matplotlib

---

*Built by **Sandeep Sahu** | LTCE AI/ML 2026*
