import logging
import duckdb
from pathlib import Path
from typing import List, Optional
from ..config import DATA_DIR, PROCESSED_DIR, NYC_BOUNDS, TRIP_FILTERS

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

TAXI_SCHEMA = '''
    VendorID INTEGER,
    tpep_pickup_datetime TIMESTAMP,
    tpep_dropoff_datetime TIMESTAMP,
    passenger_count INTEGER,
    trip_distance DOUBLE,
    pickup_longitude DOUBLE,
    pickup_latitude DOUBLE,
    RatecodeID INTEGER,
    store_and_fwd_flag VARCHAR,
    dropoff_longitude DOUBLE,
    dropoff_latitude DOUBLE,
    payment_type INTEGER,
    fare_amount DOUBLE,
    extra DOUBLE,
    mta_tax DOUBLE,
    tip_amount DOUBLE,
    tolls_amount DOUBLE,
    improvement_surcharge DOUBLE,
    total_amount DOUBLE
'''


class DataLoader:
    def __init__(self, data_dir: Path = DATA_DIR, processed_dir: Path = PROCESSED_DIR):
        self.data_dir = data_dir
        self.processed_dir = processed_dir
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect()
        logger.info("DataLoader initialized with DuckDB")

    def list_csv_files(self) -> List[Path]:
        csv_files = sorted(self.data_dir.glob("yellow_tripdata_*.csv"))
        logger.info(f"Found {len(csv_files)} CSV files")
        return csv_files

    def convert_csv_to_parquet(self, csv_file: Path, overwrite: bool = False) -> Optional[Path]:
        try:
            output_path = self.processed_dir / "parquet_partitioned"
            output_path.mkdir(parents=True, exist_ok=True)
            
            logger.info(f"Processing {csv_file.name}")
            
            query = f'''
                COPY (
                    WITH raw_data AS (
                        SELECT 
                            *
                        FROM read_csv_auto(
                            '{csv_file}',
                            header=True,
                            nullstr=['', 'NULL', 'NA']
                        )
                    ),
                    cleaned_data AS (
                        SELECT 
                            *,
                            EXTRACT(YEAR FROM tpep_pickup_datetime) AS pickup_year,
                            EXTRACT(MONTH FROM tpep_pickup_datetime) AS pickup_month
                        FROM raw_data
                        WHERE 
                            pickup_longitude BETWEEN {NYC_BOUNDS['min_lng']} AND {NYC_BOUNDS['max_lng']}
                            AND pickup_latitude BETWEEN {NYC_BOUNDS['min_lat']} AND {NYC_BOUNDS['max_lat']}
                            AND dropoff_longitude BETWEEN {NYC_BOUNDS['min_lng']} AND {NYC_BOUNDS['max_lng']}
                            AND dropoff_latitude BETWEEN {NYC_BOUNDS['min_lat']} AND {NYC_BOUNDS['max_lat']}
                            AND pickup_longitude <> 0
                            AND pickup_latitude <> 0
                            AND dropoff_longitude <> 0
                            AND dropoff_latitude <> 0
                            AND trip_distance >= {TRIP_FILTERS['min_distance']}
                            AND trip_distance <= {TRIP_FILTERS['max_distance']}
                            AND fare_amount >= {TRIP_FILTERS['min_fare']}
                            AND fare_amount <= {TRIP_FILTERS['max_fare']}
                            AND total_amount > 0
                    )
                    SELECT * FROM cleaned_data
                ) 
                TO '{output_path}' 
                (FORMAT PARQUET, PARTITION_BY (pickup_year, pickup_month), OVERWRITE_OR_IGNORE {str(overwrite).upper()}, COMPRESSION 'SNAPPY')
            '''
            
            self.con.execute(query)
            
            try:
                result = self.con.execute(f"SELECT COUNT(*) FROM '{output_path}'").fetchone()
                logger.info(f"Successfully processed {csv_file.name}, total records: {result[0]}")
            except Exception as e:
                logger.info(f"Successfully processed {csv_file.name}")
            
            return output_path
            
        except Exception as e:
            logger.error(f"Error processing {csv_file.name}: {str(e)}")
            raise

    def process_all_files(self, overwrite: bool = False) -> Path:
        csv_files = self.list_csv_files()
        
        if not csv_files:
            raise ValueError("No CSV files found in data directory")
        
        for csv_file in csv_files:
            self.convert_csv_to_parquet(csv_file, overwrite=overwrite)
        
        final_output = self.processed_dir / "parquet_partitioned"
        logger.info(f"All files processed. Output directory: {final_output}")
        
        return final_output

    def get_query_engine(self):
        return DuckDBQueryEngine(self.processed_dir / "parquet_partitioned")


class DuckDBQueryEngine:
    def __init__(self, parquet_path: Path):
        self.parquet_path = parquet_path
        self.con = duckdb.connect()
        logger.info(f"DuckDBQueryEngine initialized for path: {parquet_path}")

    def execute_query(self, query: str):
        try:
            return self.con.execute(query).fetchdf()
        except Exception as e:
            logger.error(f"Query execution error: {str(e)}")
            raise

    def get_overview_stats(self):
        query = f'''
            SELECT 
                COUNT(*) AS total_trips,
                SUM(total_amount) AS total_revenue,
                AVG(trip_distance) AS avg_distance,
                AVG(fare_amount) AS avg_fare,
                MIN(tpep_pickup_datetime) AS min_datetime,
                MAX(tpep_pickup_datetime) AS max_datetime
            FROM '{self.parquet_path}'
        '''
        return self.execute_query(query)

    def get_hourly_patterns(self):
        query = f'''
            SELECT 
                EXTRACT(HOUR FROM tpep_pickup_datetime) AS hour,
                COUNT(*) AS trip_count,
                AVG(total_amount) AS avg_fare
            FROM '{self.parquet_path}'
            GROUP BY EXTRACT(HOUR FROM tpep_pickup_datetime)
            ORDER BY hour
        '''
        return self.execute_query(query)

    def close(self):
        self.con.close()


if __name__ == "__main__":
    loader = DataLoader()
    try:
        loader.process_all_files(overwrite=True)
    except Exception as e:
        logger.error(f"ETL process failed: {str(e)}", exc_info=True)
