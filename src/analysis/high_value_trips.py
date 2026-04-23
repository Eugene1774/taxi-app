import logging
import duckdb
from pathlib import Path
import pandas as pd
from typing import Optional
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config import setup_logging, PROCESSED_DIR

logger = setup_logging(__name__, log_file="high_value_trips.log")


class HighValueTripAnalyzer:
    def __init__(self, parquet_path: Optional[Path] = None):
        if parquet_path is None:
            parquet_path = PROCESSED_DIR / "parquet_partitioned"
        
        self.parquet_path = parquet_path
        self.con = duckdb.connect()
        logger.info(f"HighValueTripAnalyzer initialized for path: {parquet_path}")

    def calculate_value_scores(self) -> pd.DataFrame:
        query = f'''
            SELECT 
                *,
                (total_amount * 0.5) + (tip_amount * 0.3) + (trip_distance * 0.2) AS value_score
            FROM '{self.parquet_path}'
        '''
        logger.info("Calculating value scores for all trips")
        return self.con.execute(query).fetchdf()

    def get_top_5_percent_trips(self, limit: Optional[int] = None) -> pd.DataFrame:
        query = f'''
            WITH scored_trips AS (
                SELECT 
                    *,
                    (total_amount * 0.5) + (tip_amount * 0.3) + (trip_distance * 0.2) AS value_score
                FROM '{self.parquet_path}'
            ),
            percentile_95 AS (
                SELECT PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY value_score) AS score_threshold
                FROM scored_trips
            )
            SELECT 
                st.*
            FROM scored_trips st, percentile_95 p
            WHERE st.value_score >= p.score_threshold
            ORDER BY st.value_score DESC
            {f'LIMIT {limit}' if limit else ''}
        '''
        logger.info("Identifying top 5% high value trips")
        return self.con.execute(query).fetchdf()

    def analyze_geographic_features(self) -> pd.DataFrame:
        query = f'''
            WITH scored_trips AS (
                SELECT 
                    *,
                    (total_amount * 0.5) + (tip_amount * 0.3) + (trip_distance * 0.2) AS value_score
                FROM '{self.parquet_path}'
            ),
            percentile_95 AS (
                SELECT PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY value_score) AS score_threshold
                FROM scored_trips
            ),
            high_value AS (
                SELECT * FROM scored_trips st, percentile_95 p WHERE st.value_score >= p.score_threshold
            )
            SELECT 
                ROUND(pickup_latitude, 2) AS pickup_lat_bin,
                ROUND(pickup_longitude, 2) AS pickup_lng_bin,
                ROUND(dropoff_latitude, 2) AS dropoff_lat_bin,
                ROUND(dropoff_longitude, 2) AS dropoff_lng_bin,
                COUNT(*) AS trip_count,
                AVG(value_score) AS avg_value_score,
                AVG(total_amount) AS avg_total_amount,
                AVG(trip_distance) AS avg_distance
            FROM high_value
            GROUP BY 
                ROUND(pickup_latitude, 2),
                ROUND(pickup_longitude, 2),
                ROUND(dropoff_latitude, 2),
                ROUND(dropoff_longitude, 2)
            ORDER BY trip_count DESC
        '''
        logger.info("Analyzing geographic features of high value trips")
        return self.con.execute(query).fetchdf()

    def get_high_value_summary(self) -> dict:
        top_trips = self.get_top_5_percent_trips()
        geo_analysis = self.analyze_geographic_features()
        
        return {
            "summary": {
                "total_high_value_trips": len(top_trips),
                "avg_value_score": float(top_trips["value_score"].mean()),
                "avg_total_amount": float(top_trips["total_amount"].mean()),
                "avg_tip_amount": float(top_trips["tip_amount"].mean()),
                "avg_distance": float(top_trips["trip_distance"].mean())
            },
            "top_trips": top_trips.head(100).to_dict(orient="records"),
            "geographic_analysis": geo_analysis.head(50).to_dict(orient="records")
        }

    def close(self):
        self.con.close()


if __name__ == "__main__":
    analyzer = HighValueTripAnalyzer()
    try:
        summary = analyzer.get_high_value_summary()
        print(f"Total high value trips: {summary['summary']['total_high_value_trips']}")
        print(f"Average value score: {summary['summary']['avg_value_score']:.2f}")
    finally:
        analyzer.close()
