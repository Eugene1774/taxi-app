import polars as pl
from pathlib import Path
from .config import DATA_DIR, PROCESSED_DIR, NYC_BOUNDS, TRIP_FILTERS


def clean_dataframe(df: pl.DataFrame) -> pl.DataFrame:
    df = df.with_columns([
        pl.col("tpep_pickup_datetime").str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S"),
        pl.col("tpep_dropoff_datetime").str.strptime(pl.Datetime, "%Y-%m-%d %H:%M:%S"),
    ])

    df = df.filter(
        (pl.col("pickup_longitude") >= NYC_BOUNDS["min_lng"]) &
        (pl.col("pickup_longitude") <= NYC_BOUNDS["max_lng"]) &
        (pl.col("pickup_latitude") >= NYC_BOUNDS["min_lat"]) &
        (pl.col("pickup_latitude") <= NYC_BOUNDS["max_lat"]) &
        (pl.col("dropoff_longitude") >= NYC_BOUNDS["min_lng"]) &
        (pl.col("dropoff_longitude") <= NYC_BOUNDS["max_lng"]) &
        (pl.col("dropoff_latitude") >= NYC_BOUNDS["min_lat"]) &
        (pl.col("dropoff_latitude") <= NYC_BOUNDS["max_lat"])
    )

    df = df.with_columns([
        (pl.col("tpep_dropoff_datetime") - pl.col("tpep_pickup_datetime")).dt.total_seconds().alias("trip_duration_seconds")
    ])

    df = df.filter(
        (pl.col("trip_distance") >= TRIP_FILTERS["min_distance"]) &
        (pl.col("trip_distance") <= TRIP_FILTERS["max_distance"]) &
        (pl.col("fare_amount") >= TRIP_FILTERS["min_fare"]) &
        (pl.col("fare_amount") <= TRIP_FILTERS["max_fare"]) &
        (pl.col("trip_duration_seconds") >= TRIP_FILTERS["min_duration"]) &
        (pl.col("trip_duration_seconds") <= TRIP_FILTERS["max_duration"])
    )

    df = df.drop_nulls()

    return df


def process_csv_files():
    csv_files = list(DATA_DIR.glob("yellow_tripdata_*.csv"))

    for csv_file in csv_files:
        print(f"Processing: {csv_file.name}")

        df = pl.read_csv(csv_file)
        df_clean = clean_dataframe(df)

        year = df_clean["tpep_pickup_datetime"].dt.year()[0]
        month = df_clean["tpep_pickup_datetime"].dt.month()[0]

        output_dir = PROCESSED_DIR / f"year={year}" / f"month={month:02d}"
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / "data.parquet"
        df_clean.write_parquet(output_file, compression="snappy")

        print(f"  Cleaned records: {len(df_clean)}")
        print(f"  Saved to: {output_file}")


if __name__ == "__main__":
    process_csv_files()
