from fastapi import FastAPI, Query, HTTPException
from pydantic import BaseModel
from contextlib import asynccontextmanager
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from ..config import setup_logging, API_CONFIG, PROCESSED_DIR
from ..data.data_loader import DuckDBQueryEngine
from ..analysis import (
    TripPatternAnalyzer,
    HighValueTripAnalyzer,
    HotspotAnalyzer,
    TripDurationPredictor
)

logger = setup_logging(__name__, log_file="api.log")
query_engine = None
pattern_analyzer = None
high_value_analyzer = None
hotspot_analyzer = None
duration_predictor = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global query_engine, pattern_analyzer, high_value_analyzer
    global hotspot_analyzer, duration_predictor
    
    logger.info("Starting up API...")
    
    parquet_path = PROCESSED_DIR / "parquet_partitioned"
    if not parquet_path.exists():
        logger.warning(f"Parquet data not found at {parquet_path}")
        logger.warning("Please run ETL first: python -m src.data.data_loader")
    else:
        query_engine = DuckDBQueryEngine(parquet_path)
        pattern_analyzer = TripPatternAnalyzer(parquet_path)
        high_value_analyzer = HighValueTripAnalyzer(parquet_path)
        hotspot_analyzer = HotspotAnalyzer(parquet_path)
        duration_predictor = TripDurationPredictor(parquet_path)
        logger.info("All analyzers initialized successfully")
    
    yield
    
    if query_engine:
        query_engine.close()
    if pattern_analyzer:
        pattern_analyzer.close()
    if high_value_analyzer:
        high_value_analyzer.close()
    if hotspot_analyzer:
        hotspot_analyzer.close()
    if duration_predictor:
        duration_predictor.close()
    logger.info("All resources closed")


app = FastAPI(
    title=API_CONFIG["title"],
    version=API_CONFIG["version"],
    lifespan=lifespan
)


class PredictionRequest(BaseModel):
    pickup_hour: int
    pickup_dayofweek: int
    pickup_lat_bin: float
    pickup_lng_bin: float
    dropoff_lat_bin: float
    dropoff_lng_bin: float
    trip_distance: float


@app.get("/")
async def root():
    return {
        "message": API_CONFIG["title"],
        "version": API_CONFIG["version"],
        "endpoints": {
            "/health": "Health check",
            "/stats/overview": "Overview statistics",
            "/patterns": "Trip patterns (hourly, daily, weekly)",
            "/highvalue": "High value trips analysis",
            "/hotspots": "Pickup/dropoff hotspots",
            "/prediction": "Trip duration prediction",
            "/query": "Custom SQL query",
            "/trips/sample": "Sample trips"
        }
    }


@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "query_engine_available": query_engine is not None,
        "analyzers_available": {
            "patterns": pattern_analyzer is not None,
            "high_value": high_value_analyzer is not None,
            "hotspots": hotspot_analyzer is not None,
            "prediction": duration_predictor is not None
        }
    }


@app.get("/stats/overview")
async def get_overview():
    if query_engine is None:
        raise HTTPException(status_code=503, detail="Query engine not available. Run ETL first.")
    
    try:
        result = query_engine.get_overview_stats()
        if result.empty:
            raise HTTPException(status_code=404, detail="No data found")
        
        row = result.iloc[0]
        return {
            "total_trips": int(row["total_trips"]),
            "total_revenue": float(row["total_revenue"]),
            "avg_distance": float(row["avg_distance"]),
            "avg_fare": float(row["avg_fare"]),
            "date_range": {
                "start": str(row["min_datetime"]),
                "end": str(row["max_datetime"])
            }
        }
    except Exception as e:
        logger.error(f"Error getting overview stats: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.get("/patterns")
async def get_patterns(type: str = Query("all", enum=["all", "hourly", "daily", "weekly"])):
    if pattern_analyzer is None:
        raise HTTPException(status_code=503, detail="Pattern analyzer not available. Run ETL first.")
    
    try:
        if type == "all":
            return pattern_analyzer.get_all_patterns()
        elif type == "hourly":
            return {"hourly_patterns": pattern_analyzer.get_hourly_patterns().to_dict(orient="records")}
        elif type == "daily":
            return {"daily_patterns": pattern_analyzer.get_daily_patterns().to_dict(orient="records")}
        elif type == "weekly":
            return {"weekly_patterns": pattern_analyzer.get_weekly_patterns().to_dict(orient="records")}
    except Exception as e:
        logger.error(f"Error getting patterns: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.get("/highvalue")
async def get_high_value_trips(limit: int = Query(100, ge=1, le=1000)):
    if high_value_analyzer is None:
        raise HTTPException(status_code=503, detail="High value analyzer not available. Run ETL first.")
    
    try:
        return high_value_analyzer.get_high_value_summary()
    except Exception as e:
        logger.error(f"Error getting high value trips: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.get("/highvalue/trips")
async def get_top_trips(limit: int = Query(100, ge=1, le=1000)):
    if high_value_analyzer is None:
        raise HTTPException(status_code=503, detail="High value analyzer not available. Run ETL first.")
    
    try:
        trips = high_value_analyzer.get_top_5_percent_trips(limit=limit)
        return {"high_value_trips": trips.to_dict(orient="records")}
    except Exception as e:
        logger.error(f"Error getting top trips: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.get("/hotspots")
async def get_hotspots(limit: int = Query(100, ge=1, le=500)):
    if hotspot_analyzer is None:
        raise HTTPException(status_code=503, detail="Hotspot analyzer not available. Run ETL first.")
    
    try:
        return hotspot_analyzer.get_all_hotspots(limit=limit)
    except Exception as e:
        logger.error(f"Error getting hotspots: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.get("/hotspots/hourly")
async def get_hourly_hotspots(hour: int = Query(12, ge=0, le=23)):
    if hotspot_analyzer is None:
        raise HTTPException(status_code=503, detail="Hotspot analyzer not available. Run ETL first.")
    
    try:
        return hotspot_analyzer.get_hourly_hotspots(hour=hour)
    except Exception as e:
        logger.error(f"Error getting hourly hotspots: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.post("/prediction/train")
async def train_prediction_model(sample_size: int = Query(100000, ge=1000, le=1000000)):
    if duration_predictor is None:
        raise HTTPException(status_code=503, detail="Duration predictor not available. Run ETL first.")
    
    try:
        metrics = duration_predictor.train_model(sample_size=sample_size)
        duration_predictor.save_model()
        return {"status": "success", "metrics": metrics}
    except Exception as e:
        logger.error(f"Error training prediction model: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.post("/prediction/predict")
async def predict_trip_duration(request: PredictionRequest):
    if duration_predictor is None:
        raise HTTPException(status_code=503, detail="Duration predictor not available. Run ETL first.")
    
    try:
        features = request.dict()
        prediction = duration_predictor.predict(features)
        return prediction
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Model not found. Train model first using /prediction/train")
    except Exception as e:
        logger.error(f"Error predicting trip duration: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.get("/query")
async def execute_custom_query(sql: str = Query(..., description="SQL query to execute")):
    if query_engine is None:
        raise HTTPException(status_code=503, detail="Query engine not available. Run ETL first.")
    
    try:
        if "DROP" in sql.upper() or "DELETE" in sql.upper() or "INSERT" in sql.upper():
            raise HTTPException(status_code=400, detail="Only SELECT queries are allowed")
        
        result = query_engine.execute_query(sql)
        return {
            "columns": list(result.columns),
            "row_count": len(result),
            "data": result.to_dict(orient="records")
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error executing custom query: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Query execution error: {str(e)}")


@app.get("/trips/sample")
async def get_sample_trips(limit: int = Query(100, ge=1, le=10000)):
    if query_engine is None:
        raise HTTPException(status_code=503, detail="Query engine not available. Run ETL first.")
    
    try:
        query = f'''
            SELECT * 
            FROM '{query_engine.parquet_path}'
            LIMIT {limit}
        '''
        result = query_engine.execute_query(query)
        return {
            "sample_trips": result.to_dict(orient="records"),
            "count": len(result)
        }
    except Exception as e:
        logger.error(f"Error getting sample trips: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host=API_CONFIG["host"],
        port=API_CONFIG["port"]
    )
