#!/usr/bin/env python3
"""
NYC Taxi Data ETL Pipeline v2 - City Pulse Module
时空分析模块：H3 网格系统双变量色彩制图
处理 4700 万条记录，通过 DuckDB + H3 实现高性能时空预聚合
优化：避免 pandas 全量加载，使用 DuckDB 直接输出
"""

import sys
import logging
from pathlib import Path
from datetime import datetime

import duckdb

sys.path.insert(0, str(Path(__file__).parent))

from src.config import setup_logging, DATA_DIR, PROCESSED_DIR

logger = setup_logging(__name__, log_file="city_pulse_etl.log")

H3_RESOLUTION_GLOBAL = 7
H3_RESOLUTION_LOCAL = 9

NYC_BOUNDS_H3 = {
    "min_lng": -74.2591,
    "max_lng": -73.7004,
    "min_lat": 40.4774,
    "max_lat": 40.9176
}

MORNING_RUSH_START = 7
MORNING_RUSH_END = 9
NIGHT_RUSH_START = 22
NIGHT_RUSH_END = 2

try:
    import h3
    H3_AVAILABLE = True
    logger.info("H3 library loaded successfully")
except ImportError:
    H3_AVAILABLE = False
    logger.error("H3 library not available. Please install: pip install h3")
    sys.exit(1)


class CityPulseETL:
    def __init__(self, data_dir: Path = DATA_DIR, output_dir: Path = None):
        self.data_dir = data_dir
        self.output_dir = output_dir or (PROCESSED_DIR / "city_pulse")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.pulse_aggregated_dir = PROCESSED_DIR / "city_pulse_aggregated"
        self.pulse_aggregated_dir.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect()
        self._register_h3_functions()
        logger.info(f"CityPulseETL initialized")
        logger.info(f"Output directory: {self.output_dir}")
        logger.info(f"Global H3 Resolution: {H3_RESOLUTION_GLOBAL}")
        logger.info(f"Local H3 Resolution: {H3_RESOLUTION_LOCAL}")

    def _register_h3_functions(self):
        def latlng_to_cell(lat, lng, res):
            try:
                return h3.latlng_to_cell(lat, lng, res)
            except Exception:
                return None

        self.con.create_function(
            "h3_latlng_to_cell", latlng_to_cell,
            parameters=["DOUBLE", "DOUBLE", "INTEGER"],
            return_type="VARCHAR"
        )

        logger.info("H3 functions registered in DuckDB")

    def list_csv_files(self):
        csv_files = sorted(self.data_dir.glob("yellow_tripdata_*.csv"))
        logger.info(f"Found {len(csv_files)} CSV files in {self.data_dir}")
        return csv_files

    def process_all_files(self, overwrite: bool = True):
        csv_files = self.list_csv_files()
        total_records = 0
        cleaned_records = 0

        logger.info("=" * 70)
        logger.info("Starting City Pulse ETL - H3 Spatio-temporal Processing")
        logger.info("=" * 70)

        for csv_file in csv_files:
            logger.info(f"\nProcessing: {csv_file.name}")
            start_time = datetime.now()

            try:
                records = self._process_single_file(csv_file, overwrite)
                total_records += records['total']
                cleaned_records += records['cleaned']
                elapsed = (datetime.now() - start_time).total_seconds()
                logger.info(f"Completed {csv_file.name}: {records['cleaned']:,} records in {elapsed:.1f}s")
            except Exception as e:
                logger.error(f"Error processing {csv_file.name}: {str(e)}", exc_info=True)
                continue

        logger.info("\n" + "=" * 70)
        logger.info(f"ETL Summary: {cleaned_records:,} / {total_records:,} records processed")
        logger.info(f"Output: {self.output_dir}")
        logger.info("=" * 70)

        return self.output_dir

    def _process_single_file(self, csv_file: Path, overwrite: bool) -> dict:
        output_path = self.output_dir / f"trip_month={csv_file.stem.replace('yellow_tripdata_', '')}"
        output_path.mkdir(parents=True, exist_ok=True)
        output_file = output_path / "data.parquet"

        if overwrite and output_file.exists():
            output_file.unlink()

        query = f'''
            COPY (
                WITH raw_data AS (
                    SELECT
                        VendorID,
                        tpep_pickup_datetime,
                        tpep_dropoff_datetime,
                        passenger_count,
                        trip_distance,
                        pickup_longitude,
                        pickup_latitude,
                        dropoff_longitude,
                        dropoff_latitude,
                        RatecodeID,
                        fare_amount,
                        extra,
                        mta_tax,
                        tip_amount,
                        tolls_amount,
                        improvement_surcharge,
                        total_amount,
                        payment_type,
                        EXTRACT(YEAR FROM tpep_pickup_datetime) AS pickup_year,
                        EXTRACT(MONTH FROM tpep_pickup_datetime) AS pickup_month,
                        EXTRACT(HOUR FROM tpep_pickup_datetime) AS pickup_hour,
                        EXTRACT(DAYOFWEEK FROM tpep_pickup_datetime) AS pickup_dayofweek,
                        CASE
                            WHEN pickup_longitude BETWEEN {NYC_BOUNDS_H3['min_lng']} AND {NYC_BOUNDS_H3['max_lng']}
                            AND pickup_latitude BETWEEN {NYC_BOUNDS_H3['min_lat']} AND {NYC_BOUNDS_H3['max_lat']}
                            AND dropoff_longitude BETWEEN {NYC_BOUNDS_H3['min_lng']} AND {NYC_BOUNDS_H3['max_lng']}
                            AND dropoff_latitude BETWEEN {NYC_BOUNDS_H3['min_lat']} AND {NYC_BOUNDS_H3['max_lat']}
                            AND pickup_longitude != 0 AND pickup_latitude != 0
                            AND dropoff_longitude != 0 AND dropoff_latitude != 0
                            AND trip_distance > 0 AND fare_amount >= 0 AND total_amount >= 0
                            THEN 1
                            ELSE 0
                        END AS is_valid
                    FROM read_csv_auto('{csv_file.as_posix()}', header=True)
                ),
                indexed_data AS (
                    SELECT
                        VendorID,
                        tpep_pickup_datetime,
                        tpep_dropoff_datetime,
                        passenger_count,
                        trip_distance,
                        pickup_longitude,
                        pickup_latitude,
                        dropoff_longitude,
                        dropoff_latitude,
                        RatecodeID,
                        fare_amount,
                        extra,
                        mta_tax,
                        tip_amount,
                        tolls_amount,
                        improvement_surcharge,
                        total_amount,
                        payment_type,
                        pickup_year,
                        pickup_month,
                        pickup_hour,
                        pickup_dayofweek,
                        CONCAT(pickup_year, '-', LPAD(pickup_month::VARCHAR, 2, '0')) AS trip_month,
                        h3_latlng_to_cell(pickup_latitude, pickup_longitude, {H3_RESOLUTION_GLOBAL}) AS h3_index_res7,
                        h3_latlng_to_cell(pickup_latitude, pickup_longitude, {H3_RESOLUTION_LOCAL}) AS h3_index_res9,
                        CASE WHEN pickup_hour >= {MORNING_RUSH_START} AND pickup_hour < {MORNING_RUSH_END} THEN 1 ELSE 0 END AS is_morning_rush,
                        CASE WHEN pickup_hour >= {NIGHT_RUSH_START} OR pickup_hour < {NIGHT_RUSH_END} THEN 1 ELSE 0 END AS is_night_rush
                    FROM raw_data
                    WHERE is_valid = 1
                )
                SELECT * FROM indexed_data
            ) TO '{output_file.as_posix()}'
            (FORMAT PARQUET, COMPRESSION SNAPPY)
        '''

        self.con.execute(query)

        result = self.con.execute(f"SELECT COUNT(*) FROM '{output_file.as_posix()}'").fetchone()
        cleaned_count = result[0] if result else 0

        raw_count = self.con.execute(f"""
            SELECT COUNT(*) FROM read_csv_auto('{csv_file.as_posix()}', header=True)
        """).fetchone()[0]

        logger.info(f"  Raw records: {raw_count:,}")
        logger.info(f"  Cleaned records: {cleaned_count:,}")
        logger.info(f"  Output: {output_file}")

        return {
            'total': raw_count,
            'cleaned': cleaned_count,
            'file': csv_file.name
        }

    def create_spatial_aggregates(self):
        logger.info("\n" + "=" * 70)
        logger.info("Creating Spatial Aggregates with Time Windows")
        logger.info("=" * 70)

        self._calculate_rush_hour_counts()
        self._calculate_hourly_distribution()
        self._calculate_monthly_patterns()

        logger.info("All spatial aggregates created successfully!")

    def _calculate_rush_hour_counts(self):
        logger.info("Calculating rush hour counts (Morning 07-09, Night 22-02)...")

        rush_output = self.pulse_aggregated_dir / "rush_hour_counts.parquet"

        query = f'''
            COPY (
                SELECT
                    h3_index_res7,
                    h3_index_res9,
                    trip_month,
                    SUM(CASE WHEN is_morning_rush = 1 THEN 1 ELSE 0 END) AS C_day,
                    SUM(CASE WHEN is_night_rush = 1 THEN 1 ELSE 0 END) AS C_night,
                    COUNT(*) AS total_trips
                FROM '{self.output_dir.as_posix()}/**/*.parquet'
                GROUP BY h3_index_res7, h3_index_res9, trip_month
            ) TO '{rush_output.as_posix()}'
            (FORMAT PARQUET, COMPRESSION SNAPPY)
        '''

        self.con.execute(query)
        logger.info(f"Rush hour counts saved: {rush_output}")

    def _calculate_hourly_distribution(self):
        logger.info("Calculating 24-hour monthly average distribution...")

        hourly_output = self.pulse_aggregated_dir / "hourly_distribution.parquet"

        query = f'''
            COPY (
                WITH hourly_raw AS (
                    SELECT
                        h3_index_res7,
                        h3_index_res9,
                        trip_month,
                        pickup_hour,
                        COUNT(*) AS trip_count
                    FROM '{self.output_dir.as_posix()}/**/*.parquet'
                    GROUP BY h3_index_res7, h3_index_res9, trip_month, pickup_hour
                )
                SELECT
                    h3_index_res7,
                    h3_index_res9,
                    pickup_hour,
                    AVG(trip_count) AS avg_trip_count
                FROM hourly_raw
                GROUP BY h3_index_res7, h3_index_res9, pickup_hour
            ) TO '{hourly_output.as_posix()}'
            (FORMAT PARQUET, COMPRESSION SNAPPY)
        '''

        self.con.execute(query)
        logger.info(f"Hourly distribution saved: {hourly_output}")

    def _calculate_monthly_patterns(self):
        logger.info("Calculating monthly patterns...")

        monthly_output = self.pulse_aggregated_dir / "monthly_patterns.parquet"

        query = f'''
            COPY (
                SELECT
                    h3_index_res7,
                    h3_index_res9,
                    trip_month,
                    pickup_month,
                    COUNT(*) AS trip_count,
                    AVG(fare_amount) AS avg_fare,
                    AVG(trip_distance) AS avg_distance,
                    AVG(total_amount) AS avg_total_amount,
                    SUM(is_morning_rush) AS morning_trips,
                    SUM(is_night_rush) AS night_trips
                FROM '{self.output_dir.as_posix()}/**/*.parquet'
                GROUP BY h3_index_res7, h3_index_res9, trip_month, pickup_month
            ) TO '{monthly_output.as_posix()}'
            (FORMAT PARQUET, COMPRESSION SNAPPY)
        '''

        self.con.execute(query)
        logger.info(f"Monthly patterns saved: {monthly_output}")

    def close(self):
        if self.con:
            self.con.close()
            logger.info("DuckDB connection closed")


def main():
    print("=" * 70)
    print("NYC Taxi City Pulse ETL - Spatio-temporal Analysis Module")
    print("H3 Grid System | Dual Resolution | Time Window Aggregation")
    print("=" * 70)

    try:
        etl = CityPulseETL()

        print("\n[Step 1] ETL Processing: CSV -> H3-indexed Parquet")
        print("-" * 70)
        output_path = etl.process_all_files(overwrite=True)

        print("\n[Step 2] Spatial Aggregation: Rush Hour & Time Distribution")
        print("-" * 70)
        etl.create_spatial_aggregates()

        etl.close()

        print("\n" + "=" * 70)
        print("[SUCCESS] City Pulse ETL completed!")
        print(f"[SUCCESS] Data output: {output_path}")
        print(f"[SUCCESS] Aggregates: {etl.pulse_aggregated_dir}")
        print("=" * 70)
        print("\nNext steps:")
        print("  - City Pulse data is ready for bi-variate choropleth visualization")
        print("  - Start API: python -m src.api.main")
        print("=" * 70)

        return 0

    except Exception as e:
        logger.error(f"City Pulse ETL failed: {str(e)}", exc_info=True)
        print(f"\n[ERROR] {str(e)}")
        print("Check logs/city_pulse_etl.log for details")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)