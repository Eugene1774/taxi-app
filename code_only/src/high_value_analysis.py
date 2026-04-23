import polars as pl
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from .config import PROCESSED_DIR, NYC_BOUNDS


class ValueScoreCalculator:
    """用户/行程价值评分计算器"""

    @staticmethod
    def calculate_monetary_score(df: pl.DataFrame) -> pl.DataFrame:
        """
        计算货币价值分
        维度：总金额、小费、小费比例
        """
        return df.with_columns([
            pl.col("total_amount").rank(method="min", descending=True).alias("amount_rank"),
            pl.col("tip_amount").rank(method="min", descending=True).alias("tip_rank"),
            (pl.col("tip_amount") / pl.col("total_amount")).fill_null(0).alias("tip_ratio"),
        ]).with_columns([
            (1 - (pl.col("amount_rank") / pl.len()) * 0.6 +
             1 - (pl.col("tip_rank") / pl.len()) * 0.3 +
             pl.col("tip_ratio") * 0.1).alias("monetary_score")
        ])

    @staticmethod
    def calculate_distance_score(df: pl.DataFrame) -> pl.DataFrame:
        """
        计算距离价值分
        维度：行程距离（长距离通常价值更高）
        """
        return df.with_columns([
            pl.col("trip_distance").rank(method="min", descending=True).alias("distance_rank"),
        ]).with_columns([
            (1 - (pl.col("distance_rank") / pl.len())).alias("distance_score")
        ])

    @staticmethod
    def calculate_location_value(df: pl.DataFrame) -> pl.DataFrame:
        """
        计算位置价值分
        维度：曼哈顿核心区上下车更高价值
        """
        manhattan_center = {"lat": 40.7580, "lng": -73.9855}

        return df.with_columns([
            ((pl.col("pickup_latitude") - manhattan_center["lat"]).pow(2) +
             (pl.col("pickup_longitude") - manhattan_center["lng"]).pow(2)).sqrt().alias("pickup_dist_to_center"),
            ((pl.col("dropoff_latitude") - manhattan_center["lat"]).pow(2) +
             (pl.col("dropoff_longitude") - manhattan_center["lng"]).pow(2)).sqrt().alias("dropoff_dist_to_center"),
        ]).with_columns([
            (1 - pl.col("pickup_dist_to_center") / 0.5).clip(0, 1).alias("pickup_location_score"),
            (1 - pl.col("dropoff_dist_to_center") / 0.5).clip(0, 1).alias("dropoff_location_score"),
        ]).with_columns([
            ((pl.col("pickup_location_score") + pl.col("dropoff_location_score")) / 2).alias("location_score")
        ])

    @staticmethod
    def calculate_overall_value(df: pl.DataFrame) -> pl.DataFrame:
        """
        计算综合价值分
        权重：
        - 货币价值：50%
        - 距离价值：25%
        - 位置价值：25%
        """
        df = ValueScoreCalculator.calculate_monetary_score(df)
        df = ValueScoreCalculator.calculate_distance_score(df)
        df = ValueScoreCalculator.calculate_location_value(df)

        return df.with_columns([
            (pl.col("monetary_score") * 0.5 +
             pl.col("distance_score") * 0.25 +
             pl.col("location_score") * 0.25).alias("overall_value_score")
        ]).with_columns([
            pl.col("overall_value_score").rank(method="min", descending=True).alias("value_rank")
        ])


class RFMAnalyzer:
    """
    RFM模型适配
    注意：由于数据中无用户ID，我们模拟生成用户ID用于演示
    """

    def __init__(self, df: pl.DataFrame):
        self.df = df
        self.df_with_user = self._simulate_user_ids()

    def _simulate_user_ids(self, num_users: int = 10000) -> pl.DataFrame:
        """模拟用户ID用于演示RFM"""
        np.random.seed(42)
        user_ids = np.random.randint(1, num_users + 1, size=len(self.df))
        return self.df.with_columns(pl.Series("user_id", user_ids))

    def calculate_rfm(self) -> pl.DataFrame:
        """
        计算RFM指标
        R - Recency: 最近一次出行距今天数（越小越好）
        F - Frequency: 出行频次（越大越好）
        M - Monetary: 消费金额（越大越好）
        """
        reference_date = self.df_with_user["tpep_pickup_datetime"].max()

        rfm = self.df_with_user.group_by("user_id").agg([
            (reference_date - pl.col("tpep_pickup_datetime").max()).dt.total_days().alias("recency_days"),
            pl.count().alias("frequency"),
            pl.col("total_amount").sum().alias("monetary"),
            pl.col("tip_amount").sum().alias("total_tip"),
            pl.col("trip_distance").sum().alias("total_distance")
        ])

        return rfm

    def assign_rfm_scores(self, rfm: pl.DataFrame) -> pl.DataFrame:
        """
        分配RFM分数 (1-5分，5分最好)
        """
        return rfm.with_columns([
            pl.col("recency_days").qcut(5, labels=[5, 4, 3, 2, 1], allow_duplicates=True).cast(pl.Int64).alias("r_score"),
            pl.col("frequency").qcut(5, labels=[1, 2, 3, 4, 5], allow_duplicates=True).cast(pl.Int64).alias("f_score"),
            pl.col("monetary").qcut(5, labels=[1, 2, 3, 4, 5], allow_duplicates=True).cast(pl.Int64).alias("m_score"),
        ]).with_columns([
            (pl.col("r_score").cast(str) + pl.col("f_score").cast(str) + pl.col("m_score").cast(str)).alias("rfm_segment")
        ])

    def segment_users(self, rfm_scored: pl.DataFrame) -> pl.DataFrame:
        """
        用户分群
        """
        return rfm_scored.with_columns([
            pl.when((pl.col("r_score") >= 4) & (pl.col("f_score") >= 4) & (pl.col("m_score") >= 4))
            .then(pl.lit("冠军用户"))
            .when((pl.col("r_score") >= 4) & (pl.col("f_score") >= 3) & (pl.col("m_score") >= 3))
            .then(pl.lit("忠诚用户"))
            .when((pl.col("r_score") <= 2) & (pl.col("f_score") >= 4) & (pl.col("m_score") >= 4))
            .then(pl.lit("流失高价值用户"))
            .when((pl.col("r_score") >= 4) & (pl.col("f_score") <= 2) & (pl.col("m_score") >= 4))
            .then(pl.lit("新贵用户"))
            .when((pl.col("r_score") >= 4) & (pl.col("f_score") >= 4) & (pl.col("m_score") <= 2))
            .then(pl.lit("高频低消用户"))
            .otherwise(pl.lit("一般用户"))
            .alias("user_segment")
        ])


class HighValueRecommender:
    """高价值用户/行程推荐系统"""

    def __init__(self, df: pl.DataFrame):
        self.df = df
        self.df_scored = None
        self.rfm_analyzer = None

    def run_value_analysis(self) -> pl.DataFrame:
        """运行价值分析"""
        print("Calculating value scores...")
        self.df_scored = ValueScoreCalculator.calculate_overall_value(self.df)
        return self.df_scored

    def run_rfm_analysis(self) -> Tuple[pl.DataFrame, pl.DataFrame]:
        """运行RFM分析"""
        print("Running RFM analysis...")
        self.rfm_analyzer = RFMAnalyzer(self.df)
        rfm = self.rfm_analyzer.calculate_rfm()
        rfm_scored = self.rfm_analyzer.assign_rfm_scores(rfm)
        rfm_segmented = self.rfm_analyzer.segment_users(rfm_scored)
        return rfm, rfm_segmented

    def get_top_value_trips(self, top_n: int = 100) -> pl.DataFrame:
        """获取Top N高价值行程"""
        if self.df_scored is None:
            self.run_value_analysis()

        return self.df_scored.sort("value_rank").head(top_n).select([
            "value_rank", "overall_value_score", "monetary_score", "distance_score", "location_score",
            "tpep_pickup_datetime", "trip_distance", "total_amount", "tip_amount",
            "pickup_latitude", "pickup_longitude", "dropoff_latitude", "dropoff_longitude"
        ])

    def get_high_value_zones(self, top_n: int = 20) -> pl.DataFrame:
        """获取高价值区域"""
        if self.df_scored is None:
            self.run_value_analysis()

        return self.df_scored.group_by([
            "pickup_lng_bin", "pickup_lat_bin"
        ]).agg([
            pl.count().alias("trip_count"),
            pl.col("overall_value_score").mean().alias("avg_value_score"),
            pl.col("total_amount").mean().alias("avg_amount"),
            pl.col("pickup_longitude").mean().alias("center_lng"),
            pl.col("pickup_latitude").mean().alias("center_lat")
        ]).sort("avg_value_score", descending=True).head(top_n)


def run_high_value_analysis():
    """运行完整的高价值分析流程"""
    print("=" * 60)
    print("High Value User/Trip Analysis")
    print("=" * 60)

    print("\nLoading data...")
    df = pl.read_parquet(PROCESSED_DIR / "all_data_with_features.parquet")

    recommender = HighValueRecommender(df)

    print("\n1. Running value score analysis...")
    df_scored = recommender.run_value_analysis()

    print("\n2. Getting top 100 high value trips...")
    top_trips = recommender.get_top_value_trips(100)
    top_trips.write_parquet(PROCESSED_DIR / "top_value_trips.parquet")
    top_trips.write_csv(PROCESSED_DIR / "top_value_trips.csv")

    print("\n3. Getting high value zones...")
    high_value_zones = recommender.get_high_value_zones(20)
    high_value_zones.write_parquet(PROCESSED_DIR / "high_value_zones.parquet")

    print("\n4. Running RFM analysis (with simulated user IDs)...")
    rfm, rfm_segmented = recommender.run_rfm_analysis()
    rfm_segmented.write_parquet(PROCESSED_DIR / "rfm_analysis.parquet")

    print("\nAnalysis complete!")
    print(f"- Top value trips saved to: {PROCESSED_DIR / 'top_value_trips.parquet'}")
    print(f"- High value zones saved to: {PROCESSED_DIR / 'high_value_zones.parquet'}")
    print(f"- RFM analysis saved to: {PROCESSED_DIR / 'rfm_analysis.parquet'}")

    print("\n" + "=" * 60)
    print("Summary Statistics:")
    print("=" * 60)
    print(f"Total trips analyzed: {len(df):,}")
    print(f"Top 100 trips - Avg value score: {top_trips['overall_value_score'].mean():.3f}")
    print(f"Top 100 trips - Avg amount: ${top_trips['total_amount'].mean():.2f}")

    segment_counts = rfm_segmented.group_by("user_segment").agg(pl.count().alias("count"))
    print("\nUser segments:")
    for row in segment_counts.to_dicts():
        print(f"  {row['user_segment']}: {row['count']:,} users")


if __name__ == "__main__":
    run_high_value_analysis()
