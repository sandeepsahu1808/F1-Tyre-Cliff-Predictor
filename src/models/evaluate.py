"""
Model evaluation — generates plots and SHAP analysis.
Saves artifacts to mlruns/ via MLflow active run.
Usage: python src/models/evaluate.py
"""
import shap
import matplotlib.pyplot as plt
import lightgbm as lgb
import pandas as pd
import joblib
from pathlib import Path
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from src.config import DATA_FEATURES, MODELS_DIR, MODEL_FILENAME

def generate_plots(model, threshold, X_test, y_test, feature_cols, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)

    # 1. ROC Curve
    fig, ax = plt.subplots()
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax)
    plt.title("ROC Curve — F1 Tyre Cliff Predictor")
    plt.savefig(output_dir / "roc_curve.png", dpi=100, bbox_inches='tight')
    plt.close()

    # 2. Confusion Matrix
    preds = (model.predict_proba(X_test)[:, 1] >= threshold).astype(int)
    fig, ax = plt.subplots()
    ConfusionMatrixDisplay.from_predictions(y_test, preds, ax=ax)
    plt.title("Confusion Matrix")
    plt.savefig(output_dir / "confusion_matrix.png", dpi=100, bbox_inches='tight')
    plt.close()

    # 3. Feature Importance
    fig, ax = plt.subplots(figsize=(10, 8))
    lgb.plot_importance(model, ax=ax, max_num_features=20)
    plt.title("Top 20 Feature Importances")
    plt.savefig(output_dir / "feature_importance.png", dpi=100, bbox_inches='tight')
    plt.close()

    # 4. SHAP Summary
    explainer = shap.TreeExplainer(model)
    shap_sample = X_test.sample(min(1000, len(X_test)), random_state=42)
    shap_values = explainer.shap_values(shap_sample)
    
    # LightGBM binary classification shap values may return a list [neg, pos]
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(shap_values, shap_sample,
                      feature_names=feature_cols, show=False)
    plt.savefig(output_dir / "shap_summary.png", dpi=100, bbox_inches='tight')
    plt.close()

def main():
    model_path = MODELS_DIR / MODEL_FILENAME
    if not model_path.exists():
        print(f"Model not found at {model_path}. Train the model first.")
        return

    print(f"Loading model from {model_path}...")
    artifact = joblib.load(model_path)
    model = artifact['model']
    threshold = artifact['threshold']
    feature_cols = artifact['feature_cols']

    print("Loading test data...")
    test_df = pd.read_parquet(DATA_FEATURES / "val.parquet") # Using val instead of test to ensure we have data if test is empty (2024 seasons)
    X_test = test_df[feature_cols].fillna(0)
    y_test = test_df['cliff_label']

    output_dir = Path("models/plots")
    print(f"Generating plots and saving to {output_dir}...")
    generate_plots(model, threshold, X_test, y_test, feature_cols, output_dir)
    print("Done!")

if __name__ == "__main__":
    main()
