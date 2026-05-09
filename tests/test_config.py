"""
Minimal tests to verify the pipeline modules are importable
and config constants are sane.
"""
import pytest
from pathlib import Path


def test_config_imports():
    from src.config import (
        ROOT, DATA_RAW, DATA_PROCESSED, DATA_FEATURES, MODELS_DIR,
        ALL_SEASONS, TRAIN_SEASONS, VAL_SEASONS, TEST_SEASONS,
        FEATURE_COLS, TARGET_COL, COMPOUND_ENCODING,
    )
    assert isinstance(ROOT, Path)
    assert len(ALL_SEASONS) == 8          # 2018-2025
    assert 2022 in TRAIN_SEASONS
    assert 2023 in VAL_SEASONS
    assert len(FEATURE_COLS) == 32
    assert TARGET_COL == "cliff_label"


def test_compound_encoding_complete():
    from src.config import COMPOUND_ENCODING, COMPOUNDS
    for compound in COMPOUNDS:
        assert compound in COMPOUND_ENCODING, f"{compound} missing from COMPOUND_ENCODING"


def test_feature_cols_no_duplicates():
    from src.config import FEATURE_COLS
    assert len(FEATURE_COLS) == len(set(FEATURE_COLS)), "Duplicate feature column names detected!"


def test_train_val_test_no_overlap():
    from src.config import TRAIN_SEASONS, VAL_SEASONS, TEST_SEASONS
    assert not set(TRAIN_SEASONS) & set(VAL_SEASONS), "Train/Val season overlap!"
    assert not set(TRAIN_SEASONS) & set(TEST_SEASONS), "Train/Test season overlap!"
    assert not set(VAL_SEASONS) & set(TEST_SEASONS), "Val/Test season overlap!"
