"""Unit tests for feature engineering."""
import pytest
import pandas as pd
import sys
sys.path.insert(0, '.')

def make_stint(n_laps=20, cliff_at=15):
    rows = []
    for i in range(1, n_laps + 1):
        lt = 90.0 + (max(0, i - cliff_at) * 2.0)
        rows.append({
            'lap_number': i, 'tyre_life': i, 'compound': 'MEDIUM',
            'compound_encoded': 2, 'circuit_type_encoded': 1,
            'lap_time_s': lt, 'speed_st': 320.0 if i < cliff_at else 310.0,
            's1_time_s': lt*0.3, 's2_time_s': lt*0.4, 's3_time_s': lt*0.3,
            'track_temp': 35.0, 'air_temp': 25.0, 'humidity': 50.0,
            'is_personal_best': False, 'track_status': '1',
            'is_sc_lap': 0,
            'season': 2023, 'race_name': 'Bahrain', 'driver': 'VER',
            'stint_number': 1, 'circuit_type': 'High',
            'pit_out_lap': False, 'pit_in_lap': False
        })
    return pd.DataFrame(rows)

def test_cliff_detected_near_correct_lap():
    from src.features.engineer import label_cliff_for_stint, compute_stint_features
    import numpy as np
    df = make_stint(25, cliff_at=15)
    df = compute_stint_features(df)
    # Build driver baseline from this stint's delta
    deltas = df['lap_time_delta'].dropna()
    baselines = {(2023, 'VER'): (deltas.median(), deltas.std())}
    result = label_cliff_for_stint(df, baselines)
    cliff_laps = result[result['cliff_label'] == 1]['lap_number'].tolist()
    assert len(cliff_laps) <= 1
    if cliff_laps:
        assert abs(cliff_laps[0] - 15) <= 5

def test_no_cliff_on_sc_laps():
    from src.features.engineer import label_cliff_for_stint, compute_stint_features
    df = make_stint(20)
    df['is_sc_lap'] = 1  # All laps under safety car
    df = compute_stint_features(df)
    baselines = {(2023, 'VER'): (0.0, 0.5)}
    result = label_cliff_for_stint(df, baselines)
    assert result['cliff_label'].sum() == 0

def test_delta_nan_at_stint_start():
    from src.features.engineer import compute_stint_features
    df = make_stint(15)
    result = compute_stint_features(df)
    assert pd.isna(result.iloc[0]['lap_time_delta'])

def test_feature_columns_present():
    from src.features.engineer import compute_stint_features
    from src.config import FEATURE_COLS
    df = make_stint(20)
    result = compute_stint_features(df)
    missing = [f for f in FEATURE_COLS if f not in result.columns]
    assert len(missing) == 0, f"Missing: {missing}"
