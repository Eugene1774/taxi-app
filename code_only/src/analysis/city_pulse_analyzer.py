import logging
import duckdb
from pathlib import Path
import pandas as pd
import numpy as np
from typing import Optional, Tuple, List, Dict
import sys

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.config import setup_logging, PROCESSED_DIR

logger = setup_logging(__name__, log_file="city_pulse.log")

try:
    import h3
    H3_AVAILABLE = True
except ImportError:
    H3_AVAILABLE = False
    logger.warning("H3 library not available, using grid binning instead")

DEFAULT_THRESHOLDS = [100, 500]

COLOR_MATRIX: Dict[int, Dict[int, Tuple[int, int, int]]] = {
    0: {
        0: (233, 231, 225),
        1: (247, 225, 183),
        2: (247, 49, 49)
    },
    1: {
        0: (183, 209, 247),
        1: (183, 183, 183),
        2: (183, 183, 183)
    },
    2: {
        0: (49, 130, 247),
        1: (183, 183, 183),
        2: (140, 49, 247)
    }
}

RANK_LABELS = {
    (0, 0): "静谧区",
    (1, 0): "弱通勤区",
    (2, 0): "纯通勤区",
    (0, 1): "弱娱乐区",
    (1, 1): "混合活跃区",
    (2, 2): "不夜城核心",
    (0, 2): "纯娱乐区"
}


def _compute_rank(count: float, thresholds: List[int]) -> int:
    if count < thresholds[0]:
        return 0
    elif count < thresholds[1]:
        return 1
    else:
        return 2


def get_bivariate_color(
    morning_count: np.ndarray,
    night_count: np.ndarray,
    thresholds: List[int] = None
) -> np.ndarray:
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    thresholds = np.array(thresholds)

    index_m = np.where(morning_count < thresholds[0], 0,
                       np.where(morning_count < thresholds[1], 1, 2))

    index_n = np.where(night_count < thresholds[0], 0,
                       np.where(night_count < thresholds[1], 1, 2))

    colors = np.zeros((len(morning_count), 4), dtype=np.uint8)

    for m_idx in range(3):
        for n_idx in range(3):
            mask = (index_m == m_idx) & (index_n == n_idx)
            if mask.any():
                r, g, b = COLOR_MATRIX[n_idx][m_idx]
                colors[mask] = [r, g, b, 255]

    return colors


def get_bivariate_color_single(
    morning_count: float,
    night_count: float,
    thresholds: List[int] = None
) -> List[int]:
    if thresholds is None:
        thresholds = DEFAULT_THRESHOLDS

    m_rank = _compute_rank(morning_count, thresholds)
    n_rank = _compute_rank(night_count, thresholds)

    r, g, b = COLOR_MATRIX[n_rank][m_rank]
    return [r, g, b, 255]


class CityPulseAnalyzer:
    def __init__(
        self,
        parquet_path: Optional[Path] = None,
        aggregated_path: Optional[Path] = None,
        h3_resolution: int = 9
    ):
        if parquet_path is None:
            parquet_path = PROCESSED_DIR / "city_pulse"

        if aggregated_path is None:
            aggregated_path = PROCESSED_DIR / "city_pulse_aggregated"

        self.parquet_path = parquet_path
        self.aggregated_path = aggregated_path
        self.h3_resolution = h3_resolution
        self.con = duckdb.connect()
        logger.info(f"CityPulseAnalyzer initialized")
        logger.info(f"  Parquet path: {self.parquet_path}")
        logger.info(f"  Aggregated path: {self.aggregated_path}")

    def get_rush_hour_data(self, trip_month: str = None) -> pd.DataFrame:
        query = f'''
            SELECT
                h3_index_res7,
                h3_index_res9,
                trip_month,
                C_day,
                C_night,
                total_trips
            FROM '{self.aggregated_path.as_posix()}/rush_hour_counts.parquet'
        '''

        if trip_month:
            query += f" WHERE trip_month = '{trip_month}'"

        df = self.con.execute(query).fetchdf()
        return df

    def get_hourly_distribution(self, trip_month: str = None) -> pd.DataFrame:
        query = f'''
            SELECT
                h3_index_res7,
                h3_index_res9,
                pickup_hour,
                avg_trip_count
            FROM '{self.aggregated_path.as_posix()}/hourly_distribution.parquet'
        '''

        if trip_month:
            query += f" WHERE trip_month = '{trip_month}'"

        df = self.con.execute(query).fetchdf()
        return df

    def get_monthly_patterns(self, trip_month: str = None) -> pd.DataFrame:
        query = f'''
            SELECT
                h3_index_res7,
                h3_index_res9,
                trip_month,
                trip_count,
                avg_fare,
                avg_distance,
                avg_total_amount,
                morning_trips,
                night_trips
            FROM '{self.aggregated_path.as_posix()}/monthly_patterns.parquet'
        '''

        if trip_month:
            query += f" WHERE trip_month = '{trip_month}'"

        df = self.con.execute(query).fetchdf()
        return df

    def get_trip_data_with_colors(
        self,
        trip_month: str,
        h3_resolution: int = 9,
        thresholds: List[int] = None
    ) -> pd.DataFrame:
        if thresholds is None:
            thresholds = DEFAULT_THRESHOLDS

        rush_df = self.get_rush_hour_data(trip_month)

        rush_df['morning_rank'] = rush_df['C_day'].apply(
            lambda x: _compute_rank(x, thresholds)
        )
        rush_df['night_rank'] = rush_df['C_night'].apply(
            lambda x: _compute_rank(x, thresholds)
        )

        rush_df['hex_color'] = rush_df.apply(
            lambda row: get_bivariate_color_single(
                row['C_day'], row['C_night'], thresholds
            ),
            axis=1
        )

        rush_df['color_label'] = rush_df.apply(
            lambda row: RANK_LABELS.get(
                (row['morning_rank'], row['night_rank']),
                "过渡区"
            ),
            axis=1
        )

        if H3_AVAILABLE:
            rush_df['h3_index'] = rush_df[f'h3_index_res{h3_resolution}']

            rush_df['lat'] = rush_df['h3_index'].apply(
                lambda x: h3.cell_to_latlng(x)[0] if x else None
            )
            rush_df['lng'] = rush_df['h3_index'].apply(
                lambda x: h3.cell_to_latlng(x)[1] if x else None
            )

            rush_df['boundary'] = rush_df['h3_index'].apply(
                lambda x: h3.cell_to_boundary(x) if x else None
            )
        else:
            rush_df['h3_index'] = rush_df[f'h3_index_res{h3_resolution}']
            rush_df['lat'] = None
            rush_df['lng'] = None
            rush_df['boundary'] = None

        return rush_df

    def get_bivariate_stats(self, trip_month: str = None) -> Dict:
        rush_df = self.get_rush_hour_data(trip_month)

        rush_df['morning_rank'] = rush_df['C_day'].apply(
            lambda x: _compute_rank(x, DEFAULT_THRESHOLDS)
        )
        rush_df['night_rank'] = rush_df['C_night'].apply(
            lambda x: _compute_rank(x, DEFAULT_THRESHOLDS)
        )

        stats = {}
        for m_rank in range(3):
            for n_rank in range(3):
                mask = (rush_df['morning_rank'] == m_rank) & (rush_df['night_rank'] == n_rank)
                count = mask.sum()
                label = RANK_LABELS.get((m_rank, n_rank), "过渡区")
                stats[f"M{m_rank}_N{n_rank}"] = {
                    "count": int(count),
                    "label": label,
                    "color": COLOR_MATRIX[n_rank][m_rank]
                }

        stats['total_cells'] = len(rush_df)
        stats['morning_high'] = int((rush_df['morning_rank'] == 2).sum())
        stats['night_high'] = int((rush_df['night_rank'] == 2).sum())
        stats['both_high'] = int(((rush_df['morning_rank'] == 2) & (rush_df['night_rank'] == 2)).sum())

        return stats

    def get_drilldown_hourly(
        self,
        h3_index: str,
        trip_month: str = None
    ) -> pd.DataFrame:
        query = f'''
            SELECT
                pickup_hour,
                avg_trip_count
            FROM '{self.aggregated_path.as_posix()}/hourly_distribution.parquet'
            WHERE h3_index_res9 = '{h3_index}'
        '''

        if trip_month:
            query += f" AND trip_month = '{trip_month}'"

        df = self.con.execute(query).fetchdf()
        return df

    def get_cell_info(self, h3_index: str, trip_month: str = None) -> Dict:
        patterns = self.get_monthly_patterns(trip_month)
        cell_data = patterns[patterns['h3_index_res9'] == h3_index]

        if len(cell_data) == 0:
            return None

        row = cell_data.iloc[0]

        morning_avg = row.get('morning_trips', 0) / 3.0 if row.get('morning_trips', 0) else 0
        night_avg = row.get('night_trips', 0) / 3.0 if row.get('night_trips', 0) else 0

        m_rank = _compute_rank(morning_avg, DEFAULT_THRESHOLDS)
        n_rank = _compute_rank(night_avg, DEFAULT_THRESHOLDS)

        return {
            "h3_index": h3_index,
            "trip_month": row.get('trip_month'),
            "total_trips": int(row.get('trip_count', 0)),
            "avg_fare": float(row.get('avg_fare', 0)),
            "avg_distance": float(row.get('avg_distance', 0)),
            "morning_avg": morning_avg,
            "night_avg": night_avg,
            "morning_rank": m_rank,
            "night_rank": n_rank,
            "color_label": RANK_LABELS.get((m_rank, n_rank), "过渡区"),
            "hex_color": list(COLOR_MATRIX[n_rank][m_rank]) + [255]
        }

    def get_available_months(self) -> List[str]:
        try:
            query = f"SELECT DISTINCT trip_month FROM '{self.aggregated_path.as_posix()}/rush_hour_counts.parquet' ORDER BY trip_month"
            result = self.con.execute(query).fetchdf()
            return result['trip_month'].tolist()
        except Exception as e:
            logger.warning(f"Could not fetch available months: {e}")
            return []

    def close(self):
        if self.con:
            self.con.close()
            logger.info("CityPulseAnalyzer connection closed")


def get_pydeck_color_array(
    morning_counts: np.ndarray,
    night_counts: np.ndarray,
    thresholds: List[int] = None
) -> np.ndarray:
    return get_bivariate_color(morning_counts, night_counts, thresholds)


def interpolate_color(c1: Tuple[int, int, int], c2: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t)
    )


def get_transition_color(m_rank: int, n_rank: int) -> Tuple[int, int, int]:
    if m_rank == n_rank:
        return COLOR_MATRIX[n_rank][m_rank]

    if (m_rank, n_rank) == (1, 0):
        return COLOR_MATRIX[0][1]
    if (m_rank, n_rank) == (0, 1):
        return COLOR_MATRIX[1][0]
    if (m_rank, n_rank) == (2, 1):
        return COLOR_MATRIX[1][2]
    if (m_rank, n_rank) == (1, 2):
        return COLOR_MATRIX[2][1]

    if m_rank > n_rank:
        c1 = COLOR_MATRIX[n_rank][n_rank]
        c2 = COLOR_MATRIX[2][2]
        t = (m_rank - n_rank) / 2.0
        return interpolate_color(c1, c2, t)
    else:
        c1 = COLOR_MATRIX[n_rank][n_rank]
        c2 = COLOR_MATRIX[2][2]
        t = (n_rank - m_rank) / 2.0
        return interpolate_color(c1, c2, t)
