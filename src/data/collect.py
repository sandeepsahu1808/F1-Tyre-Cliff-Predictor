"""
FastF1 data collection script.
Downloads lap + weather data for all race sessions in specified seasons.
Saves one Parquet file per season to data/raw/laps_{season}.parquet
Usage: python src/data/collect.py --seasons 2023 2024
"""
import argparse
import logging
import pandas as pd
import fastf1
from tqdm import tqdm
from src.config import (
    DATA_RAW, ALL_SEASONS, HIGH_DEG_CIRCUITS,
    MEDIUM_DEG_CIRCUITS, LOW_DEG_CIRCUITS
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger(__name__)

fastf1.Cache.enable_cache(str(DATA_RAW))

def get_circuit_type(event_name: str) -> str:
    if event_name in HIGH_DEG_CIRCUITS:
        return "High"
    elif event_name in LOW_DEG_CIRCUITS:
        return "Low"
    return "Medium"  # Default

def collect_data(seasons: list[int]):
    for season in seasons:
        logger.info(f"Starting collection for season {season}")
        try:
            schedule = fastf1.get_event_schedule(season)
            season_laps_list = []
            
            for _, event in tqdm(schedule.iterrows(), total=len(schedule), desc=f"Season {season}"):
                # We only want race sessions
                if event['EventFormat'] == 'testing':
                    continue
                    
                try:
                    session = fastf1.get_session(season, event['EventName'], 'R')
                    session.load(telemetry=False, weather=True, messages=False)
                    logger.info(f"Loaded session: {season} {event['EventName']}")
                    
                    if session.laps is None or session.laps.empty:
                        logger.warning(f"No laps found for {season} {event['EventName']}")
                        continue
                        
                    # Extract accurate laps only
                    laps = session.laps[session.laps['IsAccurate'] == True].copy()
                    if laps.empty:
                        logger.warning(f"No accurate laps for {season} {event['EventName']}")
                        continue
                        
                    # Merge weather data using merge_asof on LapStartTime
                    weather = session.weather_data
                    if weather is not None and not weather.empty:
                        # Ensure both are sorted by time
                        laps = laps.sort_values('LapStartTime')
                        weather = weather.sort_values('Time')
                        
                        laps = pd.merge_asof(
                            laps, 
                            weather, 
                            left_on='LapStartTime', 
                            right_on='Time', 
                            direction='nearest'
                        )
                    
                    # Add static columns
                    laps['season'] = season
                    laps['race_name'] = event['EventName']
                    laps['circuit_type'] = get_circuit_type(event['EventName'])
                    
                    # Rename columns to snake_case
                    rename_map = {
                        'Sector1Time': 's1_time_s',
                        'Sector2Time': 's2_time_s',
                        'Sector3Time': 's3_time_s',
                        'TyreLife': 'tyre_life',
                        'Compound': 'compound',
                        'AirTemp': 'air_temp',
                        'TrackTemp': 'track_temp',
                        'Humidity': 'humidity',
                        'SpeedST': 'speed_st',
                        'IsPersonalBest': 'is_personal_best',
                        'TrackStatus': 'track_status',
                        'Driver': 'driver',
                        'Team': 'team',
                        'PitOutLap': 'pit_out_lap',
                        'PitInLap': 'pit_in_lap',
                        'LapNumber': 'lap_number',
                        'Stint': 'stint_number'
                    }
                    laps = laps.rename(columns=rename_map)
                    
                    # Convert LapTime timedelta to seconds
                    if 'LapTime' in laps.columns:
                        laps['lap_time_s'] = laps['LapTime'].dt.total_seconds()
                    
                    # Also convert sector times to seconds
                    for col in ['s1_time_s', 's2_time_s', 's3_time_s']:
                        if col in laps.columns and pd.api.types.is_timedelta64_dtype(laps[col]):
                            laps[col] = laps[col].dt.total_seconds()
                            
                    # Keep only required columns
                    keep_cols = [
                        'season', 'race_name', 'circuit_type', 'driver', 'team', 'lap_number', 'stint_number',
                        'tyre_life', 'compound', 'lap_time_s', 's1_time_s', 's2_time_s', 's3_time_s',
                        'speed_st', 'track_temp', 'air_temp', 'humidity', 'is_personal_best',
                        'track_status', 'pit_out_lap', 'pit_in_lap'
                    ]
                    
                    # Add any missing columns with NaNs just in case to prevent KeyError
                    for col in keep_cols:
                        if col not in laps.columns:
                            laps[col] = pd.NA
                            
                    laps = laps[keep_cols]
                    
                    rows_extracted = len(laps)
                    logger.info(f"Extracted {rows_extracted} rows from {season} {event['EventName']}")
                    season_laps_list.append(laps)
                    
                except Exception as e:
                    logger.warning(f"Failed to process event {event['EventName']} for season {season}: {e}")
                    
            if season_laps_list:
                season_df = pd.concat(season_laps_list, ignore_index=True)
                output_path = DATA_RAW / f"laps_{season}.parquet"
                season_df.to_parquet(output_path, index=False)
                logger.info(f"Saved {len(season_df)} rows to {output_path}")
            else:
                logger.warning(f"No laps collected for entire season {season}")
                
        except Exception as e:
            logger.warning(f"Failed to fetch schedule or process season {season}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect FastF1 data.")
    parser.add_argument("--seasons", nargs='+', type=int, default=ALL_SEASONS, help="Seasons to collect")
    args = parser.parse_args()
    collect_data(args.seasons)
