import logging
import duckdb
from pathlib import Path
import pandas as pd
import numpy as np
from typing import Optional, Tuple
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config import setup_logging, PROCESSED_DIR

logger = setup_logging(__name__, log_file="hotspots.log")

try:
    import h3
    H3_AVAILABLE = True
except ImportError:
    H3_AVAILABLE = False
    logger.warning("H3 library not available, using grid binning instead")


class HotspotAnalyzer:
    def __init__(self, parquet_path: Optional[Path] = None, h3_resolution: int = 8):
        if parquet_path is None:
            parquet_path = PROCESSED_DIR / "parquet_partitioned"
        
        self.parquet_path = parquet_path
        self.h3_resolution = h3_resolution
        self.con = duckdb.connect()
        logger.info(f"HotspotAnalyzer initialized (H3 resolution: {h3_resolution})")

    def _lat_lng_to_h3(self, lat: float, lng: float) -> Optional[str]:
        if H3_AVAILABLE and lat is not None and lng is not None:
            try:
                return h3.geo_to_h3(lat, lng, self.h3_resolution)
            except Exception:
                return None
        return None

    def get_pickup_hotspots(self, limit: int = 100) -> pd.DataFrame:
        query = f'''
            SELECT 
                pickup_latitude,
                pickup_longitude,
                COUNT(*) AS trip_count,
                AVG(fare_amount) AS avg_fare,
                AVG(trip_distance) AS avg_distance
            FROM '{self.parquet_path}'
            GROUP BY pickup_latitude, pickup_longitude
            ORDER BY trip_count DESC
            LIMIT {limit * 10}
        '''
        
        df = self.con.execute(query).fetchdf()
        
        if H3_AVAILABLE:
            df['h3_index'] = df.apply(
                lambda row: self._lat_lng_to_h3(row['pickup_latitude'], row['pickup_longitude']),
                axis=1
            )
            
            hotspots = df.groupby('h3_index').agg({
                'pickup_latitude': 'mean',
                'pickup_longitude': 'mean',
                'trip_count': 'sum',
                'avg_fare': 'mean',
                'avg_distance': 'mean'
            }).reset_index()
        else:
            df['lat_bin'] = np.round(df['pickup_latitude'], 3)
            df['lng_bin'] = np.round(df['pickup_longitude'], 3)
            
            hotspots = df.groupby(['lat_bin', 'lng_bin']).agg({
                'pickup_latitude': 'mean',
                'pickup_longitude': 'mean',
                'trip_count': 'sum',
                'avg_fare': 'mean',
                'avg_distance': 'mean'
            }).reset_index()
        
        hotspots = hotspots.sort_values('trip_count', ascending=False).head(limit)
        logger.info(f"Generated {len(hotspots)} pickup hotspots")
        return hotspots

    def get_dropoff_hotspots(self, limit: int = 100) -> pd.DataFrame:
        query = f'''
            SELECT 
                dropoff_latitude,
                dropoff_longitude,
                COUNT(*) AS trip_count,
                AVG(fare_amount) AS avg_fare,
                AVG(trip_distance) AS avg_distance
            FROM '{self.parquet_path}'
            GROUP BY dropoff_latitude, dropoff_longitude
            ORDER BY trip_count DESC
            LIMIT {limit * 10}
        '''
        
        df = self.con.execute(query).fetchdf()
        
        if H3_AVAILABLE:
            df['h3_index'] = df.apply(
                lambda row: self._lat_lng_to_h3(row['dropoff_latitude'], row['dropoff_longitude']),
                axis=1
            )
            
            hotspots = df.groupby('h3_index').agg({
                'dropoff_latitude': 'mean',
                'dropoff_longitude': 'mean',
                'trip_count': 'sum',
                'avg_fare': 'mean',
                'avg_distance': 'mean'
            }).reset_index()
        else:
            df['lat_bin'] = np.round(df['dropoff_latitude'], 3)
            df['lng_bin'] = np.round(df['dropoff_longitude'], 3)
            
            hotspots = df.groupby(['lat_bin', 'lng_bin']).agg({
                'dropoff_latitude': 'mean',
                'dropoff_longitude': 'mean',
                'trip_count': 'sum',
                'avg_fare': 'mean',
                'avg_distance': 'mean'
            }).reset_index()
        
        hotspots = hotspots.sort_values('trip_count', ascending=False).head(limit)
        logger.info(f"Generated {len(hotspots)} dropoff hotspots")
        return hotspots

    def get_hourly_hotspots(self, hour: int) -> dict:
        pickup_query = f'''
            SELECT 
                pickup_latitude,
                pickup_longitude,
                COUNT(*) AS trip_count
            FROM '{self.parquet_path}'
            WHERE EXTRACT(HOUR FROM tpep_pickup_datetime) = {hour}
            GROUP BY pickup_latitude, pickup_longitude
            ORDER BY trip_count DESC
            LIMIT 500
        '''
        
        dropoff_query = f'''
            SELECT 
                dropoff_latitude,
                dropoff_longitude,
                COUNT(*) AS trip_count
            FROM '{self.parquet_path}'
            WHERE EXTRACT(HOUR FROM tpep_dropoff_datetime) = {hour}
            GROUP BY dropoff_latitude, dropoff_longitude
            ORDER BY trip_count DESC
            LIMIT 500
        '''
        
        pickup_df = self.con.execute(pickup_query).fetchdf()
        dropoff_df = self.con.execute(dropoff_query).fetchdf()
        
        return {
            "hour": hour,
            "pickup_hotspots": pickup_df.head(50).to_dict(orient="records"),
            "dropoff_hotspots": dropoff_df.head(50).to_dict(orient="records")
        }

    def get_all_hotspots(self, limit: int = 100) -> dict:
        return {
            "pickup_hotspots": self.get_pickup_hotspots(limit).to_dict(orient="records"),
            "dropoff_hotspots": self.get_dropoff_hotspots(limit).to_dict(orient="records"),
            "h3_available": H3_AVAILABLE,
            "h3_resolution": self.h3_resolution if H3_AVAILABLE else None
        }

    def close(self):
        self.con.close()


if __name__ == "__main__":
    analyzer = HotspotAnalyzer()
    try:
        hotspots = analyzer.get_all_hotspots(limit=10)
        print("Pickup Hotspots:")
        print(hotspots["pickup_hotspots"])
    finally:
        analyzer.close()
