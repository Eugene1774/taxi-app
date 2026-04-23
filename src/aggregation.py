import polars as pl
from pathlib import Path
from .config import PROCESSED_DIR, REPORTS_DIR


def aggregate_hourly_demand(df: pl.DataFrame) -> pl.DataFrame:
    return df.group_by([
        "pickup_year", "pickup_month", "pickup_day", "pickup_hour",
        "pickup_lng_bin", "pickup_lat_bin"
    ]).agg([
        pl.count().alias("trip_count"),
        pl.col("passenger_count").sum().alias("total_passengers"),
        pl.col("trip_distance").mean().alias("avg_distance"),
        pl.col("fare_amount").mean().alias("avg_fare"),
        pl.col("total_amount").sum().alias("total_revenue")
    ])


def aggregate_zone_statistics(df: pl.DataFrame) -> pl.DataFrame:
    return df.group_by([
        "pickup_lng_bin", "pickup_lat_bin"
    ]).agg([
        pl.count().alias("total_trips"),
        pl.col("passenger_count").mean().alias("avg_passengers"),
        pl.col("trip_distance").mean().alias("avg_distance"),
        pl.col("trip_duration_minutes").mean().alias("avg_duration"),
        pl.col("fare_amount").mean().alias("avg_fare"),
        pl.col("total_amount").sum().alias("total_revenue"),
        pl.col("pickup_longitude").mean().alias("center_lng"),
        pl.col("pickup_latitude").mean().alias("center_lat")
    ]).sort("total_trips", descending=True)


def aggregate_trip_patterns(df: pl.DataFrame) -> pl.DataFrame:
    return df.group_by([
        "pickup_hour", "pickup_dayofweek"
    ]).agg([
        pl.count().alias("trip_count"),
        pl.col("trip_distance").mean().alias("avg_distance"),
        pl.col("trip_duration_minutes").mean().alias("avg_duration"),
        pl.col("fare_amount").mean().alias("avg_fare"),
        pl.col("total_amount").sum().alias("total_revenue")
    ])


def run_aggregations():
    print("Loading combined data...")
    df = pl.read_parquet(PROCESSED_DIR / "all_data_with_features.parquet")

    print("Aggregating hourly demand...")
    hourly_demand = aggregate_hourly_demand(df)
    hourly_demand.write_parquet(PROCESSED_DIR / "hourly_demand.parquet")

    print("Aggregating zone statistics...")
    zone_stats = aggregate_zone_statistics(df)
    zone_stats.write_parquet(PROCESSED_DIR / "zone_statistics.parquet")

    print("Aggregating trip patterns...")
    trip_patterns = aggregate_trip_patterns(df)
    trip_patterns.write_parquet(PROCESSED_DIR / "trip_patterns.parquet")

    print("Aggregations complete!")


if __name__ == "__main__":
    run_aggregations()
