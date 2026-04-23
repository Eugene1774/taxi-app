import logging
from pathlib import Path
from typing import Dict, Any

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "archive (1)"
PROCESSED_DIR = BASE_DIR / "processed"
REPORTS_DIR = BASE_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"

NYC_BOUNDS = {
    "min_lng": -74.2591,
    "max_lng": -73.7004,
    "min_lat": 40.4774,
    "max_lat": 40.9176
}

TRIP_FILTERS = {
    "min_distance": 0.1,
    "max_distance": 100,
    "min_fare": 2.5,
    "max_fare": 500,
    "min_duration": 60,
    "max_duration": 3600 * 4
}

API_CONFIG = {
    "host": "0.0.0.0",
    "port": 8000,
    "title": "NYC Taxi Analytics API",
    "version": "2.0.0"
}

for dir_path in [PROCESSED_DIR, REPORTS_DIR, LOGS_DIR]:
    dir_path.mkdir(exist_ok=True)


def setup_logging(name: str = __name__, log_file: str = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    if logger.handlers:
        return logger
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    if log_file:
        file_handler = logging.FileHandler(LOGS_DIR / log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger
