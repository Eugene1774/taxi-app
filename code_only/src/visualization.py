import polars as pl
import plotly.express as px
import plotly.graph_objects as go
from keplergl import KeplerGl
from pathlib import Path
from .config import PROCESSED_DIR, REPORTS_DIR


def create_heatmap(df: pl.DataFrame, title: str = "NYC Taxi Pickup Heatmap"):
    fig = px.density_mapbox(
        df.to_pandas(),
        lat="pickup_latitude",
        lon="pickup_longitude",
        radius=10,
        zoom=10,
        mapbox_style="carto-positron",
        title=title
    )
    return fig


def create_trip_pattern_chart(df: pl.DataFrame):
    df_pd = df.to_pandas()
    fig = px.line(
        df_pd,
        x="pickup_hour",
        y="trip_count",
        color="pickup_dayofweek",
        title="Hourly Trip Patterns by Day of Week",
        labels={"pickup_hour": "Hour of Day", "trip_count": "Number of Trips"}
    )
    return fig


def create_zone_statistics_chart(df: pl.DataFrame, top_n: int = 20):
    df_top = df.head(top_n).to_pandas()
    fig = px.bar(
        df_top,
        x="total_trips",
        y=list(range(len(df_top))),
        orientation="h",
        title=f"Top {top_n} Zones by Trip Volume",
        labels={"x": "Total Trips", "y": "Zone Rank"}
    )
    fig.update_layout(yaxis=dict(autorange="reversed"))
    return fig


def create_kepler_heatmap(df: pl.DataFrame):
    map_config = {
        "version": "v1",
        "config": {
            "visState": {
                "filters": [],
                "layers": [
                    {
                        "id": "heatmap_layer",
                        "type": "heatmap",
                        "config": {
                            "dataId": "taxi_data",
                            "label": "Pickup Heatmap",
                            "color": [255, 153, 31],
                            "columns": {"lat": "pickup_latitude", "lng": "pickup_longitude"},
                            "isVisible": True,
                            "visConfig": {
                                "radius": 10,
                                "opacity": 0.8
                            }
                        }
                    }
                ],
                "mapStyle": {"styleType": "dark"},
                "mapState": {"latitude": 40.75, "longitude": -73.98, "zoom": 11}
            }
        }
    }

    kepler_map = KeplerGl(data={"taxi_data": df.to_pandas()}, config=map_config)
    return kepler_map


def generate_visualizations():
    print("Loading data for visualization...")
    df = pl.read_parquet(PROCESSED_DIR / "all_data_with_features.parquet", n_rows=100000)
    zone_stats = pl.read_parquet(PROCESSED_DIR / "zone_statistics.parquet")
    trip_patterns = pl.read_parquet(PROCESSED_DIR / "trip_patterns.parquet")

    print("Generating heatmap...")
    heatmap_fig = create_heatmap(df.sample(n=50000))
    heatmap_fig.write_html(REPORTS_DIR / "pickup_heatmap.html")

    print("Generating trip patterns chart...")
    pattern_fig = create_trip_pattern_chart(trip_patterns)
    pattern_fig.write_html(REPORTS_DIR / "trip_patterns.html")

    print("Generating zone statistics chart...")
    zone_fig = create_zone_statistics_chart(zone_stats)
    zone_fig.write_html(REPORTS_DIR / "zone_statistics.html")

    print("Generating Kepler.gl map...")
    kepler_map = create_kepler_heatmap(df.sample(n=50000))
    kepler_map.save_to_html(file_name=str(REPORTS_DIR / "kepler_heatmap.html"))

    print(f"Visualizations saved to {REPORTS_DIR}")


if __name__ == "__main__":
    generate_visualizations()
