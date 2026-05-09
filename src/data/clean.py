"""
Data cleaning script.
Loads all raw season Parquets, applies filters, saves cleaned data.
Output: data/processed/laps_all.parquet
Usage: python src/data/clean.py
"""
import logging
import pandas as pd
from pathlib import Path
from src.config import (
    DATA_RAW, DATA_PROCESSED, TYRE_LIFE_CAP,
    COMPOUNDS, LAP_TIME_OUTLIER_FACTOR
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

def clean_data():
    raw_files = list(DATA_RAW.glob("laps_*.parquet"))
    if not raw_files:
        logger.warning("No raw parquet files found to clean.")
        return
        
    logger.info(f"Loading {len(raw_files)} raw files...")
    df = pd.concat([pd.read_parquet(f) for f in raw_files], ignore_index=True)
    
    initial_rows = len(df)
    
    # Filter 1: Drop pit_out_lap and pit_in_lap
    cond1 = (df['pit_out_lap'] != True) & (df['pit_in_lap'] != True)
    df_f1 = df[cond1].copy()
    rows_f1 = len(df_f1)
    
    # Filter 2: Drop laps > 1.5x session median
    session_medians = df_f1.groupby(['season', 'race_name'])['lap_time_s'].transform('median')
    cond2 = df_f1['lap_time_s'] <= (LAP_TIME_OUTLIER_FACTOR * session_medians)
    df_f2 = df_f1[cond2].copy()
    rows_f2 = len(df_f2)
    
    # Filter 3: Cap tyre_life > TYRE_LIFE_CAP (60)
    cond3 = df_f2['tyre_life'] <= TYRE_LIFE_CAP
    df_f3 = df_f2[cond3].copy()
    rows_f3 = len(df_f3)
    
    # Filter 4: Keep only standard compounds
    cond4 = df_f3['compound'].isin(COMPOUNDS)
    df_f4 = df_f3[cond4].copy()
    rows_f4 = len(df_f4)
    
    # Weather NaN fill: forward-fill within season/race
    weather_cols = ['air_temp', 'track_temp', 'humidity']
    for col in weather_cols:
        df_f4[col] = df_f4.groupby(['season', 'race_name'])[col].ffill()
        
    # Drop remaining NaN in lap_time_s
    df_final = df_f4.dropna(subset=['lap_time_s']).copy()
    
    # Type casting
    df_final['season'] = df_final['season'].astype('int16')
    df_final['lap_number'] = df_final['lap_number'].fillna(0).astype('int16')
    df_final['tyre_life'] = df_final['tyre_life'].fillna(0).astype('int16')
    df_final['stint_number'] = df_final['stint_number'].fillna(0).astype('int16')
    
    float32_cols = [
        'lap_time_s', 's1_time_s', 's2_time_s', 's3_time_s',
        'speed_st', 'track_temp', 'air_temp', 'humidity'
    ]
    for col in float32_cols:
        df_final[col] = df_final[col].astype('float32')
        
    bool_cols = ['is_personal_best', 'pit_out_lap', 'pit_in_lap']
    for col in bool_cols:
        df_final[col] = df_final[col].astype('bool')
        
    # Save to processed
    output_path = DATA_PROCESSED / "laps_all.parquet"
    df_final.to_parquet(output_path, index=False)
    
    # Final row count
    final_rows = len(df_final)
    
    # Print cleaning report
    report = f"""
Raw rows:       {initial_rows:,}
After pit filter:    {rows_f1:,}  (removed: {initial_rows - rows_f1:,})
After time filter:   {rows_f2:,}  (removed: {rows_f1 - rows_f2:,})
After tyre cap:      {rows_f3:,}  (removed: {rows_f2 - rows_f3:,})
After compound filter: {rows_f4:,} (removed: {rows_f3 - rows_f4:,})
Final rows:     {final_rows:,}
Seasons:        {df_final['season'].min()}-{df_final['season'].max()}
Null counts:
{df_final.isnull().sum().to_string()}
    """
    logger.info(report)

if __name__ == "__main__":
    clean_data()
