"""
Temporal train/val/test split.
NEVER shuffle across seasons — temporal integrity is critical.
Train: 2018-2022 | Val: 2023 | Test: 2024-2025
Usage: python src/features/split.py
"""
import logging
import pandas as pd
from src.config import DATA_FEATURES, TRAIN_SEASONS, VAL_SEASONS, TEST_SEASONS

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

def main():
    input_path = DATA_FEATURES / "feature_store.parquet"
    if not input_path.exists():
        logger.error(f"Input file missing: {input_path}")
        return

    logger.info("Loading feature_store.parquet...")
    df = pd.read_parquet(input_path)

    # Split by season
    train = df[df['season'].isin(TRAIN_SEASONS)]
    val   = df[df['season'].isin(VAL_SEASONS)]
    test  = df[df['season'].isin(TEST_SEASONS)]

    # Save
    train.to_parquet(DATA_FEATURES / "train.parquet", index=False)
    val.to_parquet(DATA_FEATURES / "val.parquet",     index=False)
    test.to_parquet(DATA_FEATURES / "test.parquet",   index=False)

    def print_split_stats(name, subset, seasons):
        if len(subset) == 0:
            rate = 0.0
        else:
            rate = subset['cliff_label'].mean() * 100
            
        seasons_str = f"{min(seasons)}-{max(seasons)}" if len(seasons) > 1 else str(seasons[0])
        print(f"{name:<10} {len(subset):<9,} {rate:<5.2f}%        {seasons_str}")

    print("\n" + "-" * 50)
    print("Split      Rows      Cliff Rate   Seasons")
    print("-" * 50)
    print_split_stats("Train", train, TRAIN_SEASONS)
    print_split_stats("Val", val, VAL_SEASONS)
    print_split_stats("Test", test, TEST_SEASONS)
    print("-" * 50)

if __name__ == "__main__":
    main()
