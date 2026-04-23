import polars as pl
import numpy as np
from pathlib import Path
from .config import PROCESSED_DIR


def add_time_features(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns([
        pl.col("tpep_pickup_datetime").dt.hour().alias("pickup_hour"),
        pl.col("tpep_pickup_datetime").dt.weekday().alias("pickup_dayofweek"),
        pl.col("tpep_pickup_datetime").dt.day().alias("pickup_day"),
        pl.col("tpep_pickup_datetime").dt.month().alias("pickup_month"),
        pl.col("tpep_pickup_datetime").dt.year().alias("pickup_year"),
        (pl.col("tpep_pickup_datetime").dt.weekday() >= 5).alias("is_weekend"),
    ])


def add_spatial_features(df: pl.DataFrame) -> pl.DataFrame:
    lng_bins = np.linspace(-74.2591, -73.7004, 51)
    lat_bins = np.linspace(40.4774, 40.9176, 51)

    return df.with_columns([
        pl.col("pickup_longitude").cut(lng_bins).alias("pickup_lng_bin"),
        pl.col("pickup_latitude").cut(lat_bins).alias("pickup_lat_bin"),
        pl.col("dropoff_longitude").cut(lng_bins).alias("dropoff_lng_bin"),
        pl.col("dropoff_latitude").cut(lat_bins).alias("dropoff_lat_bin"),
    ])


def add_trip_features(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns([
        (pl.col("trip_duration_seconds") / 60).alias("trip_duration_minutes"),
        (pl.col("trip_distance") / (pl.col("trip_duration_seconds") / 3600)).alias("speed_mph"),
        (pl.col("fare_amount") / pl.col("trip_distance")).alias("fare_per_mile"),
        (pl.col("tip_amount") / pl.col("fare_amount")).alias("tip_percentage"),
    ]).filter(
        (pl.col("speed_mph") > 0) & (pl.col("speed_mph") < 100)
    )


def generate_features():
    parquet_files = list(PROCESSED_DIR.rglob("data.parquet"))
    all_dfs = []

    for parquet_file in parquet_files:
        print(f"Processing features for: {parquet_file}")
        df = pl.read_parquet(parquet_file)
        df = add_time_features(df)
        df = add_spatial_features(df)
        df = add_trip_features(df)
        all_dfs.append(df)

        df.write_parquet(parquet_file.parent / "data_with_features.parquet", compression="snappy")

    if all_dfs:
        combined_df = pl.concat(all_dfs)
        combined_df.write_parquet(PROCESSED_DIR / "all_data_with_features.parquet", compression="snappy")
        print(f"Combined data saved with {len(combined_df)} records")


if __name__ == "__main__":
    generate_features()
