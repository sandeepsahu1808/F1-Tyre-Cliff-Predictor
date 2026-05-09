"""
Tests for the data cleaning pipeline.
"""
import pytest
import pandas as pd
import numpy as np


def test_lap_time_s_column_created():
    """Ensure LapTime is converted to seconds correctly."""
    from src.data.clean import convert_laptime_to_seconds
    dt = pd.to_timedelta("1:32.456")
    result = convert_laptime_to_seconds(dt)
    assert abs(result - 92.456) < 0.001


def test_no_negative_lap_times():
    """After cleaning, no lap time should be negative."""
    # Import guard — skip if processed data not yet available
    pytest.importorskip("pandas")
    from pathlib import Path
    processed = Path("data/processed/laps_all.parquet")
    if not processed.exists():
        pytest.skip("Processed data not yet generated — run collect + clean first.")
    df = pd.read_parquet(processed)
    assert (df["lap_time_s"] > 0).all(), "Negative lap times found after cleaning!"
