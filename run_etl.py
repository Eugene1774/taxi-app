#!/usr/bin/env python3
"""
NYC Taxi Data ETL Pipeline
Main entry point for running the complete pipeline
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data_cleaning import process_csv_files
from src.feature_engineering import generate_features
from src.aggregation import run_aggregations
from src.visualization import generate_visualizations
from src.high_value_analysis import run_high_value_analysis


def main():
    print("=" * 60)
    print("NYC Taxi Data ETL Pipeline")
    print("=" * 60)

    steps = [
        ("Step 1: Data Cleaning", process_csv_files),
        ("Step 2: Feature Engineering", generate_features),
        ("Step 3: Aggregation Statistics", run_aggregations),
        ("Step 4: Generate Visualizations", generate_visualizations),
        ("Step 5: High Value Analysis", run_high_value_analysis)
    ]

    for step_name, step_func in steps:
        print(f"\n{step_name}")
        print("-" * 60)
        try:
            step_func()
            print(f"✓ {step_name} completed successfully!")
        except Exception as e:
            print(f"✗ Error in {step_name}: {e}")
            print("Stopping pipeline.")
            return 1

    print("\n" + "=" * 60)
    print("ETL Pipeline completed successfully!")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
