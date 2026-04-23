#!/usr/bin/env python3
"""
NYC Taxi Data ETL Pipeline v2.0
High-performance version using DuckDB
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.config import setup_logging
from src.data.data_loader import DataLoader
from src.data.pre_aggregate import PreAggregator

logger = setup_logging(__name__, log_file="etl.log")


def main():
    print("=" * 70)
    print("NYC Taxi Data ETL Pipeline - DuckDB Version")
    print("=" * 70)
    
    try:
        loader = DataLoader()
        
        logger.info("Starting CSV to Parquet conversion...")
        print("\nStep 1: Converting CSV files to partitioned Parquet")
        print("-" * 70)
        
        output_path = loader.process_all_files(overwrite=True)
        
        print("\nStep 2: Creating pre-aggregated tables")
        print("-" * 70)
        
        aggregator = PreAggregator(output_path)
        aggregator.create_all_aggregates()
        aggregator.close()
        
        print(f"\n[SUCCESS] ETL completed successfully!")
        print(f"[SUCCESS] Output directory: {output_path}")
        print("\n" + "=" * 70)
        print("Next steps:")
        print("  - Start FastAPI: python -m src.api.main")
        print("  - Start Streamlit: streamlit run app.py")
        print("=" * 70)
        
        return 0
        
    except Exception as e:
        logger.error(f"ETL pipeline failed: {str(e)}", exc_info=True)
        print(f"\n[ERROR] Error: {str(e)}")
        print("See logs/etl.log for details")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
