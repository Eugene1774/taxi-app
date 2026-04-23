from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse
import polars as pl
from pathlib import Path
from .config import PROCESSED_DIR

app = FastAPI(title="NYC Taxi Analytics API", version="1.0.0")

df_combined = None
zone_stats = None
trip_patterns = None
hourly_demand = None
top_value_trips = None
high_value_zones = None
rfm_analysis = None


def load_data():
    global df_combined, zone_stats, trip_patterns, hourly_demand
    global top_value_trips, high_value_zones, rfm_analysis
    print("Loading data into memory...")
    df_combined = pl.read_parquet(PROCESSED_DIR / "all_data_with_features.parquet")
    zone_stats = pl.read_parquet(PROCESSED_DIR / "zone_statistics.parquet")
    trip_patterns = pl.read_parquet(PROCESSED_DIR / "trip_patterns.parquet")
    hourly_demand = pl.read_parquet(PROCESSED_DIR / "hourly_demand.parquet")

    try:
        top_value_trips = pl.read_parquet(PROCESSED_DIR / "top_value_trips.parquet")
        high_value_zones = pl.read_parquet(PROCESSED_DIR / "high_value_zones.parquet")
        rfm_analysis = pl.read_parquet(PROCESSED_DIR / "rfm_analysis.parquet")
        print("High value analysis data loaded!")
    except:
        print("High value analysis data not found (run high_value_analysis first)")

    print("Data loaded successfully!")


@app.on_event("startup")
async def startup_event():
    load_data()


@app.get("/")
async def root():
    return {
        "message": "NYC Taxi Analytics API",
        "endpoints": {
            "/health": "Health check",
            "/stats/overview": "Overview statistics",
            "/zones/top": "Top zones by trip volume",
            "/patterns/hourly": "Hourly trip patterns",
            "/demand/hourly": "Hourly demand by zone",
            "/highvalue/trips": "Top high value trips",
            "/highvalue/zones": "High value zones",
            "/highvalue/rfm": "RFM user segmentation"
        }
    }


@app.get("/health")
async def health():
    return {"status": "healthy"}


@app.get("/stats/overview")
async def get_overview():
    if df_combined is None:
        return JSONResponse(status_code=503, content={"error": "Data not loaded"})

    total_trips = len(df_combined)
    total_revenue = df_combined["total_amount"].sum()
    avg_distance = df_combined["trip_distance"].mean()
    avg_fare = df_combined["fare_amount"].mean()

    return {
        "total_trips": int(total_trips),
        "total_revenue": float(total_revenue),
        "avg_distance": float(avg_distance),
        "avg_fare": float(avg_fare),
        "date_range": {
            "start": df_combined["tpep_pickup_datetime"].min().isoformat(),
            "end": df_combined["tpep_pickup_datetime"].max().isoformat()
        }
    }


@app.get("/zones/top")
async def get_top_zones(limit: int = Query(10, ge=1, le=100)):
    if zone_stats is None:
        return JSONResponse(status_code=503, content={"error": "Data not loaded"})

    top_zones = zone_stats.head(limit).to_dicts()
    return {"top_zones": top_zones}


@app.get("/patterns/hourly")
async def get_hourly_patterns():
    if trip_patterns is None:
        return JSONResponse(status_code=503, content={"error": "Data not loaded"})

    patterns = trip_patterns.to_dicts()
    return {"hourly_patterns": patterns}


@app.get("/demand/hourly")
async def get_hourly_demand(
    year: int = Query(2016),
    month: int = Query(1, ge=1, le=12),
    day: int = Query(1, ge=1, le=31)
):
    if hourly_demand is None:
        return JSONResponse(status_code=503, content={"error": "Data not loaded"})

    demand = hourly_demand.filter(
        (pl.col("pickup_year") == year) &
        (pl.col("pickup_month") == month) &
        (pl.col("pickup_day") == day)
    ).to_dicts()

    return {"hourly_demand": demand}


@app.get("/highvalue/trips")
async def get_top_value_trips(limit: int = Query(50, ge=1, le=500)):
    if top_value_trips is None:
        return JSONResponse(status_code=503, content={"error": "High value analysis data not loaded"})

    trips = top_value_trips.head(limit).to_dicts()
    return {
        "top_value_trips": trips,
        "summary": {
            "total_available": len(top_value_trips),
            "avg_value_score": float(top_value_trips["overall_value_score"].mean()),
            "avg_amount": float(top_value_trips["total_amount"].mean())
        }
    }


@app.get("/highvalue/zones")
async def get_high_value_zones(limit: int = Query(20, ge=1, le=100)):
    if high_value_zones is None:
        return JSONResponse(status_code=503, content={"error": "High value analysis data not loaded"})

    zones = high_value_zones.head(limit).to_dicts()
    return {"high_value_zones": zones}


@app.get("/highvalue/rfm")
async def get_rfm_analysis(segment: str = Query(None)):
    if rfm_analysis is None:
        return JSONResponse(status_code=503, content={"error": "High value analysis data not loaded"})

    df = rfm_analysis
    if segment:
        df = df.filter(pl.col("user_segment") == segment)

    segment_summary = rfm_analysis.group_by("user_segment").agg([
        pl.count().alias("user_count"),
        pl.col("frequency").mean().alias("avg_frequency"),
        pl.col("monetary").mean().alias("avg_monetary")
    ]).to_dicts()

    return {
        "rfm_users": df.head(100).to_dicts(),
        "segment_summary": segment_summary
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
