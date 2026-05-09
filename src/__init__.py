"""
F1 Tyre Cliff Predictor
=======================
End-to-end ML pipeline for predicting tyre performance degradation cliffs
in Formula 1 using FastF1 telemetry data.

Pipeline stages:
  src.data.collect  → download lap + weather data from FastF1 API
  src.data.clean    → filter, cast types, remove outliers
  src.features.engineer → compute 32 stint-aware features + cliff label
  src.features.split    → temporal train/val/test split
  src.models.train      → LightGBM + SMOTE + Optuna + MLflow
  src.models.evaluate   → ROC, confusion matrix, SHAP analysis
  src.models.predict    → production inference

Run the full pipeline:
  python -m src.data.collect --seasons 2022 2023
  python -m src.data.clean
  python -m src.features.engineer
  python -m src.features.split
  python -m src.models.train --trials 50
  python -m src.models.evaluate
"""
