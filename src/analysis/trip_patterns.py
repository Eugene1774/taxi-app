import logging
import duckdb
from pathlib import Path
import pandas as pd
from typing import Optional
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config import setup_logging, PROCESSED_DIR

logger = setup_logging(__name__, log_file="trip_patterns.log")


class TripPatternAnalyzer:
    def __init__(self, parquet_path: Optional[Path] = None):
        if parquet_path is None:
            parquet_path = PROCESSED_DIR / "parquet_partitioned"
        
        self.parquet_path = parquet_path
        self.con = duckdb.connect()
        logger.info(f"TripPatternAnalyzer initialized for path: {parquet_path}")

    def get_hourly_patterns(self) -> pd.DataFrame:
        query = f'''
            SELECT 
                EXTRACT(HOUR FROM tpep_pickup_datetime) AS hour,
                COUNT(*) AS trip_count,
                AVG(fare_amount) AS avg_fare,
                AVG(trip_distance) AS avg_distance,
                AVG(
                    EXTRACT(EPOCH FROM (tpep_dropoff_datetime - tpep_pickup_datetime))
                ) AS avg_duration_seconds
            FROM '{self.parquet_path}'
            GROUP BY EXTRACT(HOUR FROM tpep_pickup_datetime)
            ORDER BY hour
        '''
        logger.info("Calculating hourly patterns")
        return self.con.execute(query).fetchdf()

    def get_daily_patterns(self) -> pd.DataFrame:
        query = f'''
            SELECT 
                EXTRACT(DAYOFWEEK FROM tpep_pickup_datetime) AS day_of_week,
                CASE EXTRACT(DAYOFWEEK FROM tpep_pickup_datetime)
                    WHEN 0 THEN 'Sunday'
                    WHEN 1 THEN 'Monday'
                    WHEN 2 THEN 'Tuesday'
                    WHEN 3 THEN 'Wednesday'
                    WHEN 4 THEN 'Thursday'
                    WHEN 5 THEN 'Friday'
                    WHEN 6 THEN 'Saturday'
                END AS day_name,
                COUNT(*) AS trip_count,
                AVG(fare_amount) AS avg_fare,
                AVG(trip_distance) AS avg_distance,
                AVG(
                    EXTRACT(EPOCH FROM (tpep_dropoff_datetime - tpep_pickup_datetime))
                ) AS avg_duration_seconds
            FROM '{self.parquet_path}'
            GROUP BY EXTRACT(DAYOFWEEK FROM tpep_pickup_datetime)
            ORDER BY day_of_week
        '''
        logger.info("Calculating daily patterns")
        return self.con.execute(query).fetchdf()

    def get_weekly_patterns(self) -> pd.DataFrame:
        query = f'''
            SELECT 
                EXTRACT(WEEK FROM tpep_pickup_datetime) AS week,
                EXTRACT(YEAR FROM tpep_pickup_datetime) AS year,
                COUNT(*) AS trip_count,
                AVG(fare_amount) AS avg_fare,
                AVG(trip_distance) AS avg_distance,
                AVG(
                    EXTRACT(EPOCH FROM (tpep_dropoff_datetime - tpep_pickup_datetime))
                ) AS avg_duration_seconds
            FROM '{self.parquet_path}'
            GROUP BY EXTRACT(YEAR FROM tpep_pickup_datetime), EXTRACT(WEEK FROM tpep_pickup_datetime)
            ORDER BY year, week
        '''
        logger.info("Calculating weekly patterns")
        return self.con.execute(query).fetchdf()

    def get_all_patterns(self) -> dict:
        return {
            "hourly": self.get_hourly_patterns().to_dict(orient="records"),
            "daily": self.get_daily_patterns().to_dict(orient="records"),
            "weekly": self.get_weekly_patterns().to_dict(orient="records")
        }

    def close(self):
        self.con.close()


if __name__ == "__main__":
    analyzer = TripPatternAnalyzer()
    try:
        print("Hourly Patterns:")
        print(analyzer.get_hourly_patterns())
        print("\nDaily Patterns:")
        print(analyzer.get_daily_patterns())
    finally:
        analyzer.close()
