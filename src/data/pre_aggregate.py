import logging
import duckdb
from pathlib import Path
from typing import Optional
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config import setup_logging, PROCESSED_DIR

logger = setup_logging(__name__, log_file="pre_aggregate.log")


class PreAggregator:
    def __init__(self, parquet_path: Optional[Path] = None):
        if parquet_path is None:
            parquet_path = PROCESSED_DIR / "parquet_partitioned"
        
        self.parquet_path = parquet_path
        self.aggregated_dir = PROCESSED_DIR / "aggregated"
        self.aggregated_dir.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect()
        logger.info(f"PreAggregator initialized")

    def create_hourly_aggregates(self):
        logger.info("Creating hourly aggregates...")
        query = f'''
            COPY (
                SELECT 
                    EXTRACT(YEAR FROM tpep_pickup_datetime) AS year,
                    EXTRACT(MONTH FROM tpep_pickup_datetime) AS month,
                    EXTRACT(DAY FROM tpep_pickup_datetime) AS day,
                    EXTRACT(HOUR FROM tpep_pickup_datetime) AS hour,
                    COUNT(*) AS trip_count,
                    AVG(fare_amount) AS avg_fare,
                    AVG(trip_distance) AS avg_distance,
                    AVG(EXTRACT(EPOCH FROM (tpep_dropoff_datetime - tpep_pickup_datetime))) AS avg_duration_seconds,
                    SUM(total_amount) AS total_revenue
                FROM '{self.parquet_path.as_posix()}/**/*.parquet'
                GROUP BY 
                    EXTRACT(YEAR FROM tpep_pickup_datetime),
                    EXTRACT(MONTH FROM tpep_pickup_datetime),
                    EXTRACT(DAY FROM tpep_pickup_datetime),
                    EXTRACT(HOUR FROM tpep_pickup_datetime)
                ORDER BY year, month, day, hour
            ) TO '{self.aggregated_dir.as_posix()}/hourly_aggregates.parquet'
            (FORMAT PARQUET, COMPRESSION 'SNAPPY')
        '''
        self.con.execute(query)
        logger.info("Hourly aggregates created")

    def create_daily_aggregates(self):
        logger.info("Creating daily aggregates...")
        query = f'''
            COPY (
                SELECT 
                    EXTRACT(YEAR FROM tpep_pickup_datetime) AS year,
                    EXTRACT(MONTH FROM tpep_pickup_datetime) AS month,
                    EXTRACT(DAY FROM tpep_pickup_datetime) AS day,
                    EXTRACT(DAYOFWEEK FROM tpep_pickup_datetime) AS day_of_week,
                    COUNT(*) AS trip_count,
                    AVG(fare_amount) AS avg_fare,
                    AVG(trip_distance) AS avg_distance,
                    AVG(EXTRACT(EPOCH FROM (tpep_dropoff_datetime - tpep_pickup_datetime))) AS avg_duration_seconds,
                    SUM(total_amount) AS total_revenue
                FROM '{self.parquet_path.as_posix()}/**/*.parquet'
                GROUP BY 
                    EXTRACT(YEAR FROM tpep_pickup_datetime),
                    EXTRACT(MONTH FROM tpep_pickup_datetime),
                    EXTRACT(DAY FROM tpep_pickup_datetime),
                    EXTRACT(DAYOFWEEK FROM tpep_pickup_datetime)
                ORDER BY year, month, day
            ) TO '{self.aggregated_dir.as_posix()}/daily_aggregates.parquet'
            (FORMAT PARQUET, COMPRESSION 'SNAPPY')
        '''
        self.con.execute(query)
        logger.info("Daily aggregates created")

    def create_zone_aggregates(self):
        logger.info("Creating zone aggregates...")
        query = f'''
            COPY (
                SELECT 
                    ROUND(pickup_latitude, 2) AS pickup_lat_bin,
                    ROUND(pickup_longitude, 2) AS pickup_lng_bin,
                    ROUND(dropoff_latitude, 2) AS dropoff_lat_bin,
                    ROUND(dropoff_longitude, 2) AS dropoff_lng_bin,
                    COUNT(*) AS trip_count,
                    AVG(fare_amount) AS avg_fare,
                    AVG(trip_distance) AS avg_distance,
                    SUM(total_amount) AS total_revenue
                FROM '{self.parquet_path.as_posix()}/**/*.parquet'
                GROUP BY 
                    ROUND(pickup_latitude, 2),
                    ROUND(pickup_longitude, 2),
                    ROUND(dropoff_latitude, 2),
                    ROUND(dropoff_longitude, 2)
                ORDER BY trip_count DESC
            ) TO '{self.aggregated_dir.as_posix()}/zone_aggregates.parquet'
            (FORMAT PARQUET, COMPRESSION 'SNAPPY')
        '''
        self.con.execute(query)
        logger.info("Zone aggregates created")

    def create_pickup_hotspots(self, limit: int = 10000):
        logger.info("Creating pickup hotspots...")
        query = f'''
            COPY (
                SELECT 
                    pickup_latitude,
                    pickup_longitude,
                    COUNT(*) AS trip_count
                FROM '{self.parquet_path.as_posix()}/**/*.parquet'
                GROUP BY pickup_latitude, pickup_longitude
                ORDER BY trip_count DESC
                LIMIT {limit}
            ) TO '{self.aggregated_dir.as_posix()}/pickup_hotspots.parquet'
            (FORMAT PARQUET, COMPRESSION 'SNAPPY')
        '''
        self.con.execute(query)
        logger.info("Pickup hotspots created")

    def create_dropoff_hotspots(self, limit: int = 10000):
        logger.info("Creating dropoff hotspots...")
        query = f'''
            COPY (
                SELECT 
                    dropoff_latitude,
                    dropoff_longitude,
                    COUNT(*) AS trip_count
                FROM '{self.parquet_path.as_posix()}/**/*.parquet'
                GROUP BY dropoff_latitude, dropoff_longitude
                ORDER BY trip_count DESC
                LIMIT {limit}
            ) TO '{self.aggregated_dir.as_posix()}/dropoff_hotspots.parquet'
            (FORMAT PARQUET, COMPRESSION 'SNAPPY')
        '''
        self.con.execute(query)
        logger.info("Dropoff hotspots created")

    def create_all_aggregates(self):
        logger.info("Starting pre-aggregation...")
        self.create_hourly_aggregates()
        self.create_daily_aggregates()
        self.create_zone_aggregates()
        self.create_pickup_hotspots()
        self.create_dropoff_hotspots()
        logger.info("All pre-aggregates created successfully!")

    def close(self):
        self.con.close()


if __name__ == "__main__":
    aggregator = PreAggregator()
    try:
        aggregator.create_all_aggregates()
    finally:
        aggregator.close()
