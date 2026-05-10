"""
Model training pipeline.
LightGBM binary classifier with SMOTE, Optuna tuning, MLflow tracking.
Saves best model to models/lgbm_cliff_v1.pkl
Usage: python src/models/train.py [--experiment-name NAME] [--trials N]
"""
import argparse
import logging
import time
import joblib
import mlflow
import mlflow.lightgbm
import optuna
import lightgbm as lgb
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, average_precision_score
from sklearn.preprocessing import LabelEncoder
from src.config import *

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

def load_data():
    train = pd.read_parquet(DATA_FEATURES / "train.parquet")
    val   = pd.read_parquet(DATA_FEATURES / "val.parquet")
    test  = pd.read_parquet(DATA_FEATURES / "test.parquet")

    X_train = train[FEATURE_COLS].fillna(0)
    y_train = train[TARGET_COL]
    X_val   = val[FEATURE_COLS].fillna(0)
    y_val   = val[TARGET_COL]
    X_test  = test[FEATURE_COLS].fillna(0)
    y_test  = test[TARGET_COL]

    return X_train, y_train, X_val, y_val, X_test, y_test

def apply_smote(X_train, y_train):
    logger.info(f"Before SMOTE: cliff={y_train.sum()} | normal={(y_train==0).sum()}")
    smote = SMOTE(k_neighbors=SMOTE_K_NEIGHBORS, random_state=RANDOM_STATE)
    X_res, y_res = smote.fit_resample(X_train, y_train)
    logger.info(f"After SMOTE:  cliff={y_res.sum()} | normal={(y_res==0).sum()}")
    return X_res, y_res

def tune_threshold(model, X_val, y_val):
    """Find threshold that maximises F1 on validation set."""
    probs = model.predict_proba(X_val)[:, 1]
    best_f1, best_thresh = 0, 0.5
    for thresh in np.arange(0.05, 0.96, 0.01):
        preds = (probs >= thresh).astype(int)
        f1 = f1_score(y_val, preds, zero_division=0)
        if f1 > best_f1:
            best_f1, best_thresh = f1, thresh
    logger.info(f"Best threshold: {best_thresh:.2f} (val F1={best_f1:.4f})")
    return best_thresh

def compute_cliff_mae(model, X_test, test_df, threshold):
    """
    Cliff-MAE: mean absolute error of predicted cliff lap vs actual cliff lap.
    Computed per stint — only for stints that have exactly one cliff lap.
    """
    if len(X_test) == 0:
        return float('nan')
        
    probs = model.predict_proba(X_test)[:, 1]
    test_df = test_df.copy()
    test_df['cliff_prob'] = probs
    test_df['cliff_pred'] = (probs >= threshold).astype(int)

    errors = []
    for _, stint in test_df.groupby(['season', 'race_name', 'driver', 'stint_number']):
        actual_cliff = stint[stint['cliff_label'] == 1]
        pred_cliff   = stint[stint['cliff_pred'] == 1]
        if len(actual_cliff) == 1 and len(pred_cliff) >= 1:
            actual_lap = actual_cliff['lap_number'].values[0]
            pred_lap   = pred_cliff.iloc[0]['lap_number']
            errors.append(abs(actual_lap - pred_lap))

    return np.mean(errors) if errors else float('nan')

def objective(trial, X_train_s, y_train_s, X_val, y_val, scale_weight):
    params = {
        'objective':        'binary',
        'metric':           'binary_logloss',
        'verbosity':        -1,
        'boosting_type':    'gbdt',
        'scale_pos_weight': scale_weight,
        'n_estimators':     trial.suggest_int('n_estimators', 100, 1200),
        'max_depth':        trial.suggest_int('max_depth', 3, 8),
        'learning_rate':    trial.suggest_float('learning_rate', 0.005, 0.3, log=True),
        'num_leaves':       trial.suggest_int('num_leaves', 20, 200),
        'min_child_samples':trial.suggest_int('min_child_samples', 20, 100),
        'subsample':        trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'reg_alpha':        trial.suggest_float('reg_alpha', 0, 10),
        'reg_lambda':       trial.suggest_float('reg_lambda', 0, 10),
        'random_state':     RANDOM_STATE,
    }
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_train_s, y_train_s,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)]
    )
    val_probs = model.predict_proba(X_val)[:, 1]
    # Optimize PR-AUC — better than ROC-AUC for imbalanced data
    return -average_precision_score(y_val, val_probs)

def train(experiment_name=MLFLOW_EXPERIMENT, n_trials=OPTUNA_TRIALS):
    mlflow.set_experiment(experiment_name)

    X_train, y_train, X_val, y_val, X_test, y_test = load_data()
    
    if len(X_train) == 0:
        logger.error("Training data is empty! Did you only collect season 2023?")
        logger.error("Please collect at least one TRAIN season (e.g. 2022) before training.")
        return None, None, None

    # Use scale_pos_weight instead of SMOTE + class_weight combo
    # (double-correction distorts probabilities)
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_weight = neg_count / max(pos_count, 1)
    logger.info(f"Class balance: cliff={pos_count} | normal={neg_count} | scale_pos_weight={scale_weight:.1f}")

    # No SMOTE — scale_pos_weight handles imbalance with better probability calibration

    # Optuna tuning
    logger.info(f"Starting Optuna: {n_trials} trials")
    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(lambda t: objective(t, X_train, y_train, X_val, y_val, scale_weight), n_trials=n_trials)

    best_params = study.best_params
    best_params.update({'objective': 'binary', 'metric': 'binary_logloss',
                        'verbosity': -1, 'scale_pos_weight': scale_weight, 'random_state': RANDOM_STATE})

    # Train final model
    logger.info("Training final model with best params")
    final_model = lgb.LGBMClassifier(**best_params)
    final_model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(100)]
    )

    # Threshold tuning
    threshold = tune_threshold(final_model, X_val, y_val)

    # Val metrics
    val_probs = final_model.predict_proba(X_val)[:, 1]
    val_preds = (val_probs >= threshold).astype(int)
    val_roc   = roc_auc_score(y_val, val_probs)
    val_f1    = f1_score(y_val, val_preds, zero_division=0)
    val_prec  = precision_score(y_val, val_preds, zero_division=0)
    val_rec   = recall_score(y_val, val_preds, zero_division=0)

    # Test metrics
    if len(X_test) > 0:
        test_probs = final_model.predict_proba(X_test)[:, 1]
        test_preds = (test_probs >= threshold).astype(int)
        test_roc   = roc_auc_score(y_test, test_probs)
        test_f1    = f1_score(y_test, test_preds, zero_division=0)
    else:
        test_roc, test_f1 = 0.0, 0.0

    # Cliff MAE
    test_df = pd.read_parquet(DATA_FEATURES / "test.parquet")
    cliff_mae = compute_cliff_mae(final_model, X_test, test_df, threshold)

    # MLflow logging
    with mlflow.start_run() as run:
        mlflow.log_params(best_params)
        mlflow.log_param("threshold", threshold)
        mlflow.log_param("smote_k", SMOTE_K_NEIGHBORS)
        mlflow.log_param("train_seasons", str(TRAIN_SEASONS))
        mlflow.log_param("optuna_trials", n_trials)

        mlflow.log_metric("val_roc_auc", val_roc)
        mlflow.log_metric("val_f1", val_f1)
        mlflow.log_metric("val_precision", val_prec)
        mlflow.log_metric("val_recall", val_rec)
        mlflow.log_metric("test_roc_auc", test_roc)
        mlflow.log_metric("test_f1", test_f1)
        if not np.isnan(cliff_mae):
            mlflow.log_metric("cliff_mae", cliff_mae)

        # Save model
        MODELS_DIR.mkdir(exist_ok=True, parents=True)
        model_path = MODELS_DIR / MODEL_FILENAME
        joblib.dump({'model': final_model, 'threshold': threshold, 'feature_cols': FEATURE_COLS}, model_path)
        mlflow.log_artifact(str(model_path))

        # Register model
        mlflow.lightgbm.log_model(final_model, "model",
                                   registered_model_name=MLFLOW_MODEL_NAME)

        run_id = run.info.run_id

    logger.info(f"Run ID: {run_id}")
    logger.info(f"Val  ROC-AUC: {val_roc:.4f} | F1: {val_f1:.4f}")
    logger.info(f"Test ROC-AUC: {test_roc:.4f} | F1: {test_f1:.4f} | Cliff-MAE: {cliff_mae:.2f} laps")
    logger.info(f"Model saved: {model_path}")

    return final_model, threshold, run_id

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment-name', default=MLFLOW_EXPERIMENT)
    parser.add_argument('--trials', type=int, default=OPTUNA_TRIALS)
    args = parser.parse_args()
    train(args.experiment_name, args.trials)
