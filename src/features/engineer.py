"""
Feature engineering pipeline.
Loads cleaned laps, computes 32 features + cliff label per stint.
Output: data/features/feature_store.parquet
Usage: python src/features/engineer.py
"""
import logging
import pandas as pd
from src.config import (
    DATA_PROCESSED, DATA_FEATURES, COMPOUND_ENCODING,
    CIRCUIT_TYPE_ENCODING, COMPOUND_MAX_LIFE, CLIFF_DELTA_THRESHOLD,
    CLIFF_ABS_THRESHOLD, CLIFF_SPEED_DROP, FEATURE_COLS, TARGET_COL
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

def compute_stint_features(group):
    g = group.sort_values('lap_number').copy()

    # Delta features
    g['lap_time_delta']     = g['lap_time_s'].diff()
    g['lap_time_delta3']    = g['lap_time_delta'].rolling(3, min_periods=1).mean()
    g['lap_time_delta_abs'] = g['lap_time_delta'].abs()

    # Normalisation within stint — expanding window (past laps only, no future leakage)
    g['stint_mean_laptime'] = g['lap_time_s'].expanding().mean()
    g['stint_std_laptime']  = g['lap_time_s'].expanding().std().fillna(0).clip(lower=0.001)

    # Degradation rate
    g['tyre_deg_rate'] = g['lap_time_delta'] / g['tyre_life'].clip(lower=1)

    # Speed features
    speed_mean = g['speed_st'].mean()
    speed_std = g['speed_st'].std()
    if pd.isna(speed_std) or speed_std < 0.001:
        speed_std = 0.001
        
    g['speed_st_zscore']  = (g['speed_st'] - speed_mean) / speed_std
    g['speed_drop_rate']  = (g['speed_st'].iloc[0] - g['speed_st']) / g['tyre_life'].clip(lower=1)

    # Compound-normalised tyre age
    max_life = COMPOUND_MAX_LIFE.get(g['compound'].iloc[0], 35)
    g['stint_relative_lap'] = g['tyre_life'] / max_life
    g['compound_age_ratio'] = g['tyre_life'] / max_life  # alias

    # Thermal stress proxy
    g['temp_load'] = g['track_temp'] * g['tyre_life']

    # Pace loss from personal best in stint
    g['pace_loss_from_best'] = g['lap_time_s'] - g['lap_time_s'].min()

    # Sector deltas
    g['s1_delta'] = g['s1_time_s'].diff()
    g['s2_delta'] = g['s2_time_s'].diff()
    g['s3_delta'] = g['s3_time_s'].diff()

    # Non-linear tyre age
    g['tyre_life_sq'] = g['tyre_life'] ** 2

    # Track temp change
    g['track_temp_delta'] = g['track_temp'].diff()

    # Stint lap count (how many laps in this stint so far)
    g['stint_lap_count'] = range(1, len(g) + 1)

    return g

def label_cliff_for_stint(group, driver_baselines):
    """
    Label first lap in stint where tyre cliff occurs.
    Cliff = driver-relative anomaly: lap_time_delta > driver's season
    median + 2*std. This makes cliff relative to each driver's baseline,
    not a fixed threshold — harder to learn, more realistic.
    Only one cliff label per stint (first qualifying lap).
    SC laps excluded from cliff detection.
    """
    g = group.sort_values('lap_number').copy()
    cliff_label = pd.Series(0, index=g.index)

    # Only consider clean green-flag laps
    clean = g[g['is_sc_lap'] == 0]

    if len(clean) < 4:
        group['cliff_label'] = cliff_label
        return group

    # Get driver's season-wide baseline for delta
    season = g['season'].iloc[0]
    driver = g['driver'].iloc[0]
    key = (season, driver)

    if key not in driver_baselines:
        group['cliff_label'] = cliff_label
        return group

    baseline_median, baseline_std = driver_baselines[key]

    # Guard against tiny std (driver with very consistent pace)
    if pd.isna(baseline_std) or baseline_std < 0.1:
        baseline_std = 0.5

    # Cliff = delta anomaly relative to driver's own performance
    cond = clean['lap_time_delta'] > baseline_median + 2 * baseline_std

    candidates = clean[cond]

    if len(candidates) > 0:
        first_cliff_idx = candidates.index[0]
        cliff_label.loc[first_cliff_idx] = 1

    group['cliff_label'] = cliff_label
    return group

def main():
    input_path = DATA_PROCESSED / "laps_all.parquet"
    if not input_path.exists():
        logger.error(f"Input file missing: {input_path}")
        return

    logger.info("Loading cleaned data...")
    df = pd.read_parquet(input_path)

    logger.info("Step 1 — Compound & Circuit Encoding")
    df['compound_encoded'] = df['compound'].map(COMPOUND_ENCODING)
    df['circuit_type_encoded'] = df['circuit_type'].map(CIRCUIT_TYPE_ENCODING)

    logger.info("Step 2 — Safety Car Flag")
    df['is_sc_lap'] = (df['track_status'] != '1').astype(int)

    logger.info("Step 3 — Per-Stint Features")
    df = df.groupby(['season', 'race_name', 'driver', 'stint_number'], group_keys=False)\
           .apply(compute_stint_features)

    logger.info("Step 4 — Compute Driver Baselines")
    # Compute each driver's season-wide baseline for lap_time_delta
    # Only use clean (non-SC) laps for baseline
    clean_laps = df[df['is_sc_lap'] == 0].dropna(subset=['lap_time_delta'])
    baseline_stats = clean_laps.groupby(['season', 'driver'])['lap_time_delta'].agg(['median', 'std'])
    driver_baselines = {idx: (row['median'], row['std']) for idx, row in baseline_stats.iterrows()}
    logger.info(f"Computed baselines for {len(driver_baselines)} driver-season pairs")

    logger.info("Step 5 — Cliff Labelling (driver-relative anomaly)")
    df = df.groupby(['season', 'race_name', 'driver', 'stint_number'], group_keys=False)\
           .apply(lambda g: label_cliff_for_stint(g, driver_baselines))

    logger.info("Step 6 — Final Cleanup")
    KEEP_COLS = ['season', 'race_name', 'driver', 'stint_number', 'lap_number'] \
                + FEATURE_COLS + [TARGET_COL]
    
    # Ensure all columns exist before filtering to prevent KeyError
    for col in KEEP_COLS:
        if col not in df.columns:
            logger.warning(f"Column '{col}' is missing. Filling with NaN.")
            df[col] = pd.NA

    df = df[KEEP_COLS]
    
    initial_rows = len(df)
    df = df.dropna(subset=FEATURE_COLS)
    logger.info(f"Dropped {initial_rows - len(df)} rows due to NaN in delta features")

    logger.info("Step 6 — Save & Report")
    output_path = DATA_FEATURES / "feature_store.parquet"
    df.to_parquet(output_path, index=False)

    cliff_rate = df[TARGET_COL].mean() * 100
    
    print("-" * 50)
    print(f"Feature store saved: {len(df):,} rows")
    print(f"Features: {len(FEATURE_COLS)}")
    print(f"Cliff rate: {cliff_rate:.2f}% of laps labelled as cliff")
    print(f"Class distribution: cliff=1: {df[TARGET_COL].sum():,} | cliff=0: {(df[TARGET_COL]==0).sum():,}")
    print("-" * 50)

if __name__ == "__main__":
    main()
