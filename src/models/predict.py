"""
Inference module.
Loads serialised model + runs predictions on feature dict or DataFrame.
Used by FastAPI and Streamlit.
"""
import joblib
import pandas as pd
from src.config import MODELS_DIR, MODEL_FILENAME

def load_model(model_path=None):
    """Load model artifact. Returns dict with model, threshold, feature_cols."""
    path = model_path or MODELS_DIR / MODEL_FILENAME
    artifact = joblib.load(path)
    return artifact  # {'model': lgb_model, 'threshold': float, 'feature_cols': list}

def predict_stint(features_df: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    """
    Run cliff probability prediction on a prepared feature DataFrame.
    Args:
        features_df: DataFrame with FEATURE_COLS columns
        artifact: loaded model artifact dict
    Returns:
        DataFrame with added columns: cliff_probability, cliff_prediction
    """
    model     = artifact['model']
    threshold = artifact['threshold']
    feat_cols = artifact['feature_cols']

    X = features_df[feat_cols].fillna(0)
    probs = model.predict_proba(X)[:, 1]

    result = features_df.copy()
    result['cliff_probability'] = probs
    result['cliff_prediction']  = (probs >= threshold).astype(int)
    return result
