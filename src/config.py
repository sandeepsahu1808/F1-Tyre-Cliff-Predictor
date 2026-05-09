"""
Central config — all magic numbers and paths live here.
Import this everywhere instead of hardcoding.
"""
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
DATA_RAW        = ROOT / "data" / "raw"
DATA_PROCESSED  = ROOT / "data" / "processed"
DATA_FEATURES   = ROOT / "data" / "features"
MODELS_DIR      = ROOT / "models"

# Create dirs if missing
for d in [DATA_RAW, DATA_PROCESSED, DATA_FEATURES, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Seasons ────────────────────────────────────────────────
ALL_SEASONS     = list(range(2018, 2026))   # 2018–2025
TRAIN_SEASONS   = list(range(2018, 2023))   # 2018–2022
VAL_SEASONS     = [2023]
TEST_SEASONS    = [2024, 2025]

# ── Tyre / compound ────────────────────────────────────────
COMPOUNDS       = ["SOFT", "MEDIUM", "HARD", "INTER", "WET"]
COMPOUND_ENCODING = {"SOFT": 0, "MEDIUM": 1, "HARD": 2, "INTER": 3, "WET": 4}
COMPOUND_MAX_LIFE = {"SOFT": 25, "MEDIUM": 35, "HARD": 50, "INTER": 30, "WET": 30}

# ── Circuit degradation classification ─────────────────────
HIGH_DEG_CIRCUITS   = ["Bahrain", "Spain", "Hungary", "Abu Dhabi", "Australia"]
MEDIUM_DEG_CIRCUITS = ["Great Britain", "Italy", "Canada", "Austria", "Belgium"]
LOW_DEG_CIRCUITS    = ["Monaco", "Singapore", "Azerbaijan", "Miami", "Las Vegas"]
CIRCUIT_TYPE_ENCODING = {"High": 2, "Medium": 1, "Low": 0}

# ── Feature engineering thresholds ─────────────────────────
CLIFF_DELTA_THRESHOLD   = 1.5   # seconds — sustained pace loss to flag cliff
CLIFF_ABS_THRESHOLD     = 2.0   # seconds above stint median
CLIFF_SPEED_DROP        = 5.0   # km/h below stint average speed
TYRE_LIFE_CAP           = 60    # laps — cap outlier tyre life values
LAP_TIME_OUTLIER_FACTOR = 1.5   # × session median = outlier threshold

# ── SMOTE ──────────────────────────────────────────────────
SMOTE_K_NEIGHBORS = 5
RANDOM_STATE      = 42

# ── Optuna ─────────────────────────────────────────────────
OPTUNA_TRIALS     = 50

# ── Model ──────────────────────────────────────────────────
MODEL_FILENAME    = "lgbm_cliff_v1.pkl"
MLFLOW_EXPERIMENT = "f1_tyre_cliff_predictor"
MLFLOW_MODEL_NAME = "f1_tyre_cliff"

# ── API ────────────────────────────────────────────────────
API_RATE_LIMIT    = "60/minute"

# ── Feature columns (32) ───────────────────────────────────
FEATURE_COLS = [
    # Raw
    "tyre_life", "air_temp", "track_temp", "humidity", "speed_st",
    "s1_time_s", "s2_time_s", "s3_time_s", "is_personal_best",
    # Engineered
    "lap_time_delta", "lap_time_delta3", "lap_time_zscore",
    "tyre_deg_rate", "speed_drop_rate", "stint_relative_lap",
    "temp_load", "compound_encoded", "circuit_type_encoded",
    "is_sc_lap", "pace_loss_from_best", "lap_time_s",
    # Stint context
    "stint_lap_count", "stint_mean_laptime", "stint_std_laptime",
    "s1_delta", "s2_delta", "s3_delta",
    "tyre_life_sq", "lap_time_delta_abs", "speed_st_zscore",
    "track_temp_delta", "compound_age_ratio"
]
TARGET_COL = "cliff_label"
