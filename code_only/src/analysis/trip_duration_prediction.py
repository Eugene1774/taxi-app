import logging
import duckdb
from pathlib import Path
import pandas as pd
import numpy as np
from typing import Optional, Dict, Any
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config import setup_logging, PROCESSED_DIR

logger = setup_logging(__name__, log_file="trip_duration_prediction.log")


class TripDurationPredictor:
    def __init__(self, parquet_path: Optional[Path] = None, model_path: Optional[Path] = None):
        if parquet_path is None:
            parquet_path = PROCESSED_DIR / "parquet_partitioned"
        
        if model_path is None:
            model_path = PROCESSED_DIR / "models"
        
        self.parquet_path = parquet_path
        self.model_path = model_path
        self.model_path.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect()
        
        self.model = None
        self.scaler = None
        self.feature_columns = None
        
        logger.info("TripDurationPredictor initialized")

    def extract_features(self, sample_size: Optional[int] = None) -> pd.DataFrame:
        limit_clause = f"LIMIT {sample_size}" if sample_size else ""
        
        query = f'''
            SELECT 
                EXTRACT(HOUR FROM tpep_pickup_datetime) AS pickup_hour,
                EXTRACT(DAYOFWEEK FROM tpep_pickup_datetime) AS pickup_dayofweek,
                ROUND(pickup_latitude, 2) AS pickup_lat_bin,
                ROUND(pickup_longitude, 2) AS pickup_lng_bin,
                ROUND(dropoff_latitude, 2) AS dropoff_lat_bin,
                ROUND(dropoff_longitude, 2) AS dropoff_lng_bin,
                trip_distance,
                EXTRACT(EPOCH FROM (tpep_dropoff_datetime - tpep_pickup_datetime)) AS trip_duration_seconds
            FROM '{self.parquet_path}'
            WHERE 
                EXTRACT(EPOCH FROM (tpep_dropoff_datetime - tpep_pickup_datetime)) > 0
                AND EXTRACT(EPOCH FROM (tpep_dropoff_datetime - tpep_pickup_datetime)) < 7200
            {limit_clause}
        '''
        
        logger.info(f"Extracting features (sample_size: {sample_size})")
        df = self.con.execute(query).fetchdf()
        
        df['pickup_zone'] = df['pickup_lat_bin'].astype(str) + '_' + df['pickup_lng_bin'].astype(str)
        df['dropoff_zone'] = df['dropoff_lat_bin'].astype(str) + '_' + df['dropoff_lng_bin'].astype(str)
        
        for col in ['pickup_zone', 'dropoff_zone']:
            df[col] = pd.Categorical(df[col]).codes
        
        logger.info(f"Extracted {len(df)} records with features")
        return df

    def train_model(self, sample_size: int = 100000, test_size: float = 0.2) -> Dict[str, Any]:
        logger.info(f"Starting model training with sample size: {sample_size}")
        
        df = self.extract_features(sample_size)
        
        self.feature_columns = [
            'pickup_hour', 'pickup_dayofweek',
            'pickup_zone', 'dropoff_zone',
            'trip_distance'
        ]
        
        X = df[self.feature_columns]
        y = df['trip_duration_seconds']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        self.model = RandomForestRegressor(
            n_estimators=100,
            max_depth=20,
            min_samples_split=10,
            n_jobs=-1,
            random_state=42
        )
        
        logger.info("Training Random Forest model...")
        self.model.fit(X_train_scaled, y_train)
        
        y_pred = self.model.predict(X_test_scaled)
        
        metrics = {
            'mae': mean_absolute_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'r2': r2_score(y_test, y_pred),
            'sample_size': sample_size,
            'train_size': len(X_train),
            'test_size': len(X_test)
        }
        
        logger.info(f"Model training complete. Metrics: {metrics}")
        
        return metrics

    def save_model(self) -> None:
        if self.model is None:
            raise ValueError("No model to save. Train a model first.")
        
        model_file = self.model_path / "trip_duration_model.joblib"
        scaler_file = self.model_path / "scaler.joblib"
        features_file = self.model_path / "feature_columns.joblib"
        
        joblib.dump(self.model, model_file)
        joblib.dump(self.scaler, scaler_file)
        joblib.dump(self.feature_columns, features_file)
        
        logger.info(f"Model saved to {model_file}")

    def load_model(self) -> None:
        model_file = self.model_path / "trip_duration_model.joblib"
        scaler_file = self.model_path / "scaler.joblib"
        features_file = self.model_path / "feature_columns.joblib"
        
        if not all(f.exists() for f in [model_file, scaler_file, features_file]):
            raise FileNotFoundError("Model files not found. Train a model first.")
        
        self.model = joblib.load(model_file)
        self.scaler = joblib.load(scaler_file)
        self.feature_columns = joblib.load(features_file)
        
        logger.info("Model loaded successfully")

    def predict(self, features: Dict[str, Any]) -> Dict[str, Any]:
        if self.model is None:
            try:
                self.load_model()
            except FileNotFoundError:
                raise ValueError("Model not found. Train a model first.")
        
        df = pd.DataFrame([features])
        
        df['pickup_zone'] = (
            df['pickup_lat_bin'].astype(str) + '_' + df['pickup_lng_bin'].astype(str)
        )
        df['dropoff_zone'] = (
            df['dropoff_lat_bin'].astype(str) + '_' + df['dropoff_lng_bin'].astype(str)
        )
        
        for col in self.feature_columns:
            if col not in df.columns:
                df[col] = 0
        
        X = df[self.feature_columns]
        X_scaled = self.scaler.transform(X)
        
        prediction = self.model.predict(X_scaled)[0]
        
        return {
            'predicted_duration_seconds': float(prediction),
            'predicted_duration_minutes': float(prediction / 60),
            'input_features': features
        }

    def batch_predict(self, features_list: list) -> list:
        return [self.predict(features) for features in features_list]

    def close(self):
        self.con.close()


if __name__ == "__main__":
    predictor = TripDurationPredictor()
    try:
        print("Training model (small sample for testing)...")
        metrics = predictor.train_model(sample_size=10000)
        print(f"Training metrics: {metrics}")
        
        predictor.save_model()
        print("Model saved!")
        
        test_features = {
            'pickup_hour': 14,
            'pickup_dayofweek': 3,
            'pickup_lat_bin': 40.75,
            'pickup_lng_bin': -73.99,
            'dropoff_lat_bin': 40.73,
            'dropoff_lng_bin': -73.98,
            'trip_distance': 2.5
        }
        
        prediction = predictor.predict(test_features)
        print(f"Prediction: {prediction}")
        
    finally:
        predictor.close()
