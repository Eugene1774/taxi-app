import streamlit as st
import duckdb
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
from pathlib import Path
import sys
from datetime import datetime, time

sys.path.insert(0, str(Path(__file__).parent))

from src.config import PROCESSED_DIR
from src.analysis import (
    TripPatternAnalyzer,
    HighValueTripAnalyzer,
    HotspotAnalyzer,
    TripDurationPredictor,
    CityPulseAnalyzer
)

st.set_page_config(
    page_title="NYC Taxi Analytics Dashboard",
    page_icon="🚕",
    layout="wide",
    initial_sidebar_state="expanded"
)

NYC_TAXI_YELLOW = "#F7B731"
DARK_BG = "#262A2D"
LIGHT_TEXT = "#E9E7E1"

st.markdown(f"""
<style>
    .stApp {{
        background-color: {DARK_BG};
    }}
    .stHeader, .stSubheader {{
        color: {LIGHT_TEXT};
    }}
    .stMetric {{
        background-color: #1E2226;
        padding: 15px;
        border-radius: 8px;
        border-left: 4px solid {NYC_TAXI_YELLOW};
    }}
    .stMetric label {{
        color: {LIGHT_TEXT} !important;
    }}
    .stMetric value {{
        color: {NYC_TAXI_YELLOW} !important;
        font-weight: bold;
    }}
    .city-pulse-card {{
        background-color: #1E2226;
        padding: 20px;
        border-radius: 10px;
        border-left: 5px solid {NYC_TAXI_YELLOW};
        margin: 10px 0;
    }}
    div[data-testid="stSidebar"] {{
        background-color: #1A1D21;
    }}
    .sidebar-label {{
        color: {LIGHT_TEXT};
    }}
    .stRadio label, .stSelectbox label, .stSlider label {{
        color: {LIGHT_TEXT} !important;
    }}
    .st-pydeck-chart {{
        border-radius: 10px;
        overflow: hidden;
    }}
    .drilldown-container {{
        background-color: #1E2226;
        padding: 20px;
        border-radius: 10px;
        margin-top: 20px;
        border-top: 3px solid {NYC_TAXI_YELLOW};
    }}
    .status-box {{
        background-color: #1E2226;
        padding: 15px;
        border-radius: 8px;
        border: 1px solid #3A3F44;
        color: {LIGHT_TEXT};
    }}
</style>
""", unsafe_allow_html=True)

st.title("🚕 NYC 纽约出租车数据分析平台")

@st.cache_resource
def get_connections():
    parquet_path = PROCESSED_DIR / "parquet_partitioned"
    aggregated_path = PROCESSED_DIR / "aggregated"
    city_pulse_path = PROCESSED_DIR / "city_pulse"
    city_pulse_agg_path = PROCESSED_DIR / "city_pulse_aggregated"

    con = duckdb.connect()
    pattern_analyzer = None
    high_value_analyzer = None
    hotspot_analyzer = None
    duration_predictor = None
    city_pulse_analyzer = None

    if parquet_path.exists():
        pattern_analyzer = TripPatternAnalyzer(parquet_path)
        high_value_analyzer = HighValueTripAnalyzer(parquet_path)
        hotspot_analyzer = HotspotAnalyzer(parquet_path)
        duration_predictor = TripDurationPredictor(parquet_path)

    if city_pulse_agg_path.exists():
        city_pulse_analyzer = CityPulseAnalyzer(city_pulse_path, city_pulse_agg_path)

    return con, pattern_analyzer, high_value_analyzer, hotspot_analyzer, duration_predictor, city_pulse_analyzer, aggregated_path

con, pattern_analyzer, high_value_analyzer, hotspot_analyzer, duration_predictor, city_pulse_analyzer, aggregated_path = get_connections()

st.sidebar.title("🔍 过滤器")

page = st.sidebar.radio(
    "选择页面",
    ["📊 数据概览", "🗺️ 热点地图", "📈 出行模式", "💎 高价值行程", "⏱️ 行程预测", "🌆 城市脉动 City Pulse"]
)

@st.cache_data
def load_aggregated_data(file_name):
    file_path = aggregated_path / file_name
    if file_path.exists():
        return pd.read_parquet(file_path)
    return None

@st.cache_data
def load_city_pulse_data(trip_month, analyzer_available: bool):
    if not analyzer_available:
        return None
    analyzer = CityPulseAnalyzer()
    try:
        data = analyzer.get_trip_data_with_colors(trip_month)
        analyzer.close()
        return data
    except Exception as e:
        analyzer.close()
        st.error(f"加载数据失败: {e}")
        return None

@st.cache_data
def get_available_months_cached(analyzer_available: bool):
    if not analyzer_available:
        return []
    analyzer = CityPulseAnalyzer()
    months = analyzer.get_available_months()
    analyzer.close()
    return months

if page == "📊 数据概览":
    st.header("📊 数据概览")

    col1, col2, col3, col4 = st.columns(4)

    hourly_data = load_aggregated_data("hourly_aggregates.parquet")
    daily_data = load_aggregated_data("daily_aggregates.parquet")
    pickup_hotspots = load_aggregated_data("pickup_hotspots.parquet")
    dropoff_hotspots = load_aggregated_data("dropoff_hotspots.parquet")

    if hourly_data is not None:
        total_trips = hourly_data['trip_count'].sum()
        total_revenue = hourly_data['total_revenue'].sum()
        avg_fare = hourly_data['avg_fare'].mean()
        avg_distance = hourly_data['avg_distance'].mean()

        with col1:
            st.metric("总行程数", f"{total_trips:,.0f}")
        with col2:
            st.metric("总收入", f"${total_revenue:,.2f}")
        with col3:
            st.metric("平均费用", f"${avg_fare:.2f}")
        with col4:
            st.metric("平均距离", f"{avg_distance:.2f} 英里")

    st.subheader("📈 趋势图")

    if daily_data is not None:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=daily_data['day'],
            y=daily_data['trip_count'],
            mode='lines+markers',
            name='每日行程数',
            line=dict(color=NYC_TAXI_YELLOW, width=2)
        ))
        fig.update_layout(
            title="每日出行趋势",
            xaxis_title="日期",
            yaxis_title="行程数",
            height=400,
            paper_bgcolor=DARK_BG,
            plot_bgcolor=DARK_BG,
            font_color=LIGHT_TEXT
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("💵 费用分布")

        if con and (PROCESSED_DIR / "parquet_partitioned").exists():
            sample_query = f'''
                SELECT fare_amount
                FROM '{PROCESSED_DIR / "parquet_partitioned"}
                LIMIT 100000
            '''
            fare_sample = con.execute(sample_query).fetchdf()

            fig = px.histogram(
                fare_sample,
                x="fare_amount",
                title="费用分布直方图",
                labels={"fare_amount": "费用 ($)"},
                nbins=50,
                color_discrete_sequence=[NYC_TAXI_YELLOW]
            )
            fig.update_layout(height=400, paper_bgcolor=DARK_BG, plot_bgcolor=DARK_BG, font_color=LIGHT_TEXT)
            st.plotly_chart(fig, use_container_width=True)

elif page == "🗺️ 热点地图":
    st.header("🗺️ 热点地图")

    map_type = st.sidebar.radio("选择类型", ["上车点", "下车点"])
    hotspots_df = pickup_hotspots if map_type == "上车点" else dropoff_hotspots

    if hotspots_df is not None:
        st.subheader(f"{map_type}热力图")

        lat_col = "pickup_latitude" if map_type == "上车点" else "dropoff_latitude"
        lng_col = "pickup_longitude" if map_type == "上车点" else "dropoff_longitude"

        display_limit = st.slider("显示热点数量", 100, 5000, 1000)
        hotspots_display = hotspots_df.head(display_limit)

        fig = px.density_mapbox(
            hotspots_display,
            lat=lat_col,
            lon=lng_col,
            z="trip_count",
            radius=10,
            zoom=11,
            center=dict(lat=40.75, lon=-73.98),
            mapbox_style="carto-positron",
            title=f"{map_type}热力图",
            height=600
        )
        fig.update_layout(paper_bgcolor=DARK_BG, font_color=LIGHT_TEXT)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("🔥 热门区域 Top 10")
        top_10 = hotspots_df.head(10)
        st.dataframe(top_10, use_container_width=True)
    else:
        st.warning("请先生成预聚合数据")

elif page == "📈 出行模式":
    st.header("📈 出行模式分析")

    pattern_type = st.sidebar.selectbox("选择模式", ["按小时", "按星期", "按月份"])

    if pattern_analyzer:
        if pattern_type == "按小时":
            hourly_patterns = pattern_analyzer.get_hourly_patterns()

            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=hourly_patterns['hour'],
                y=hourly_patterns['trip_count'],
                name='行程数',
                marker_color=NYC_TAXI_YELLOW
            ))
            fig.update_layout(
                title="每小时出行分布",
                xaxis_title="小时",
                yaxis_title="行程数",
                height=400,
                paper_bgcolor=DARK_BG,
                plot_bgcolor=DARK_BG,
                font_color=LIGHT_TEXT
            )
            st.plotly_chart(fig, use_container_width=True)

            col1, col2 = st.columns(2)
            with col1:
                fig2 = px.line(
                    hourly_patterns, x='hour', y='avg_fare',
                    title='平均费用趋势', markers=True
                )
                fig2.update_layout(paper_bgcolor=DARK_BG, plot_bgcolor=DARK_BG, font_color=LIGHT_TEXT)
                st.plotly_chart(fig2, use_container_width=True)
            with col2:
                fig3 = px.line(
                    hourly_patterns, x='hour', y='avg_distance',
                    title='平均距离趋势', markers=True, color_discrete_sequence=[NYC_TAXI_YELLOW]
                )
                fig3.update_layout(paper_bgcolor=DARK_BG, plot_bgcolor=DARK_BG, font_color=LIGHT_TEXT)
                st.plotly_chart(fig3, use_container_width=True)

        elif pattern_type == "按星期":
            daily_patterns = pattern_analyzer.get_daily_patterns()

            fig = px.bar(
                daily_patterns, x='day_name', y='trip_count',
                title='每周出行分布', color='day_name',
                color_discrete_sequence=[NYC_TAXI_YELLOW]
            )
            fig.update_layout(height=400, paper_bgcolor=DARK_BG, plot_bgcolor=DARK_BG, font_color=LIGHT_TEXT)
            st.plotly_chart(fig, use_container_width=True)

elif page == "💎 高价值行程":
    st.header("💎 高价值行程分析")

    if high_value_analyzer:
        score_threshold = st.sidebar.slider("评分阈值 (前%)", 1, 20, 5)

        summary = high_value_analyzer.get_high_value_summary()

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("高价值行程数", f"{summary['summary']['total_high_value_trips']:,.0f}")
        with col2:
            st.metric("平均评分", f"{summary['summary']['avg_value_score']:.2f}")
        with col3:
            st.metric("平均费用", f"${summary['summary']['avg_total_amount']:.2f}")
        with col4:
            st.metric("平均距离", f"{summary['summary']['avg_distance']:.2f} 英里")

        st.subheader("🏆 Top 高价值行程")
        top_trips = pd.DataFrame(summary['top_trips']).head(20)
        st.dataframe(top_trips, use_container_width=True)

elif page == "⏱️ 行程预测":
    st.header("⏱️ 行程时间预测")

    st.subheader("📝 输入行程信息")

    col1, col2 = st.columns(2)

    with col1:
        pickup_hour = st.slider("上车时间 (小时)", 0, 23, 14)
        pickup_day = st.selectbox("星期", ["周一", "周二", "周三", "周四", "周五", "周六", "周日"])
        pickup_lat = st.number_input("上车纬度", min_value=40.4, max_value=41.0, value=40.75)
        pickup_lng = st.number_input("上车经度", min_value=-74.3, max_value=-73.7, value=-73.99)

    with col2:
        dropoff_lat = st.number_input("下车纬度", min_value=40.4, max_value=41.0, value=40.73)
        dropoff_lng = st.number_input("下车经度", min_value=-74.3, max_value=-73.7, value=-73.98)
        trip_distance = st.number_input("行程距离 (英里)", min_value=0.1, max_value=100.0, value=2.5)

    day_map = {"周一": 1, "周二": 2, "周三": 3, "周四": 4, "周五": 5, "周六": 6, "周日": 0}

    if st.button("🚀 预测行程时间", type="primary"):
        if duration_predictor:
            try:
                features = {
                    'pickup_hour': pickup_hour,
                    'pickup_dayofweek': day_map[pickup_day],
                    'pickup_lat_bin': round(pickup_lat, 2),
                    'pickup_lng_bin': round(pickup_lng, 2),
                    'dropoff_lat_bin': round(dropoff_lat, 2),
                    'dropoff_lng_bin': round(dropoff_lng, 2),
                    'trip_distance': trip_distance
                }

                try:
                    prediction = duration_predictor.predict(features)

                    st.success("预测完成!")

                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("预计时间 (秒)", f"{prediction['predicted_duration_seconds']:.0f}")
                    with col2:
                        st.metric("预计时间 (分钟)", f"{prediction['predicted_duration_minutes']:.1f}")

                except FileNotFoundError:
                    st.warning("模型未找到，请先训练模型")
                    if st.button("训练模型"):
                        with st.spinner("正在训练模型..."):
                            metrics = duration_predictor.train_model(sample_size=100000)
                            duration_predictor.save_model()
                            st.success(f"模型训练完成! R² = {metrics['r2']:.3f}")

            except Exception as e:
                st.error(f"预测出错: {str(e)}")
        else:
            st.error("预测器不可用，请确保数据已加载")

elif page == "🌆 城市脉动 City Pulse":
    st.header("🌆 城市脉动 City Pulse")
    st.markdown(f"<p style='color:{LIGHT_TEXT};'>基于 H3 时空网格的双变量色彩制图分析</p>", unsafe_allow_html=True)

    if city_pulse_analyzer is None:
        st.error("城市脉动数据未找到。请先运行 `python run_etl_v2_pulse.py` 生成数据。")
    else:
        available_months = get_available_months_cached(city_pulse_analyzer is not None)

        if not available_months:
            st.error("没有可用的月份数据。")
        else:
            col1, col2 = st.columns([1, 3])

            with col1:
                selected_month = st.selectbox("选择月份", available_months, index=0)

                # 初始化分辨率
                current_resolution = 7  # 默认全局视图

                # 放大缩小按钮（按要求）
                col1a, col1b = st.columns(2)
                with col1a:
                    if st.button("🔍 放大 (局部)"):
                        current_resolution = 9
                with col1b:
                    if st.button("📐 缩小 (全局)"):
                        current_resolution = 7

                # 显示当前状态
                st.info(f"当前视图: {'局部细节 (Res9)' if current_resolution == 9 else '全局视图 (Res7)'}")

                # 隐藏阈值设置（按要求）
                # threshold_low = st.slider("Low阈值", 0, 200, 100, help="0 <= count < threshold_low = Low")
                # threshold_high = st.slider("High阈值", threshold_low + 100, 1000, 500, help="count >= threshold_high = High")
                thresholds = [100, 500]  # 使用默认阈值

            with st.spinner("正在加载 4700 万条轨迹数据..."):
                pulse_data = load_city_pulse_data(selected_month, city_pulse_analyzer is not None)

            if pulse_data is not None and len(pulse_data) > 0:
                pulse_data['color_rgba'] = pulse_data['hex_color'].apply(lambda x: [x[0], x[1], x[2], 255] if isinstance(x, list) and len(x) >= 3 else [233, 231, 225, 255])

                h3_col = f"h3_index_res{current_resolution}"

                map_data = pulse_data[[h3_col, 'lat', 'lng', 'C_day', 'C_night', 'total_trips', 'color_rgba', 'color_label']].copy()
                map_data = map_data.dropna(subset=['lat', 'lng', h3_col])

                with st.status(f"渲染引擎加载中... (分辨率: {current_resolution})", expanded=True) as status:
                    status.update(label="✅ 地图数据已就绪", state="complete")

                col_label, col_count = st.columns(2)
                with col_label:
                    st.markdown("### 📊 双变量色彩矩阵统计")
                with col_count:
                    st.markdown(f"### 📈 总网格数: {len(map_data):,}")

                bivar_stats = city_pulse_analyzer.get_bivariate_stats(selected_month)

                stats_cols = st.columns(3)
                stat_items = [
                    ("静谧区 (M0,N0)", bivar_stats.get('M0_N0', {})),
                    ("弱通勤区 (M1,N0)", bivar_stats.get('M1_N0', {})),
                    ("纯通勤区 (M2,N0)", bivar_stats.get('M2_N0', {})),
                    ("弱娱乐区 (M0,N1)", bivar_stats.get('M0_N1', {})),
                    ("纯娱乐区 (M0,N2)", bivar_stats.get('M0_N2', {})),
                    ("混合活跃区 (M1,N1)", bivar_stats.get('M1_N1', {})),
                    ("不夜城核心 (M2,N2)", bivar_stats.get('M2_N2', {}))
                ]

                for i, (label, data) in enumerate(stat_items):
                    with stats_cols[i % 3]:
                        color = f"rgb({data.get('color', (0,0,0))[0]}, {data.get('color', (0,0,0))[1]}, {data.get('color', (0,0,0))[2]})"
                        st.markdown(f"""
                        <div class="city-pulse-card">
                            <h4 style="color: {color};">{label}</h4>
                            <p style="color: {LIGHT_TEXT};">网格数: {data.get('count', 0):,}</p>
                            <p style="color: {LIGHT_TEXT};">描述: {data.get('label', 'N/A')}</p>
                        </div>
                        """, unsafe_allow_html=True)

                st.subheader("🗺️ 时空分布地图")

                layer = pdk.Layer(
                    "H3HexagonLayer",
                    map_data,
                    get_h3_index=h3_col,
                    get_fill_color="color_rgba",
                    get_line_color=[255, 255, 255, 100],
                    line_width_min_pixels=1,
                    pickable=True,
                    extruded=False,
                    opacity=0.8
                )

                # 设置默认缩放级别
                default_zoom = 11 if current_resolution == 7 else 13

                view_state = pdk.ViewState(
                    latitude=40.75,
                    longitude=-73.98,
                    zoom=default_zoom,
                    pitch=0,
                    bearing=0
                )

                st.pydeck_chart(pdk.Deck(
                    layers=[layer],
                    initial_view_state=view_state,
                    map_provider="mapbox",
                    map_style="dark",
                    tooltip={
                        "text": "{color_label}\n早高峰: {C_day}\n深夜: {C_night}\n总订单: {total_trips}"
                    }
                ))

                st.markdown(f"""
                <div style="background-color: #1E2226; padding: 15px; border-radius: 8px; margin-top: 10px;">
                    <h4 style="color: {NYC_TAXI_YELLOW};">图例说明</h4>
                    <p style="color: {LIGHT_TEXT};">
                        <span style="color: #F73131;">■ 红色系</span>: 纯通勤区 (早高峰高, 深夜低)<br/>
                        <span style="color: #3182F7;">■ 蓝色系</span>: 纯娱乐区 (早高峰低, 深夜高)<br/>
                        <span style="color: #8C31F7;">■ 紫色</span>: 不夜城核心 (双高)<br/>
                        <span style="color: #E9E7E1;">■ 灰色</span>: 静谧区 (双低)
                    </p>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("---")
                st.markdown("### 🔍 下钻分析 (点击地图查看详情)")

                clicked_h3 = st.text_input(
                    "输入 H3 网格 ID 进行下钻分析",
                    placeholder="例如: 8928308280fffff",
                    help="点击地图中的六边形可获取其 H3 ID"
                )

                if clicked_h3:
                    with st.spinner(f"正在分析网格 {clicked_h3}..."):
                        cell_info = city_pulse_analyzer.get_cell_info(clicked_h3, selected_month)

                        if cell_info:
                            st.markdown(f"""
                            <div class="drilldown-container">
                                <h4 style="color: {NYC_TAXI_YELLOW};">网格详情: {clicked_h3}</h4>
                                <p style="color: {LIGHT_TEXT};">
                                    <strong>活跃类型:</strong> {cell_info['color_label']}<br/>
                                    <strong>总订单:</strong> {cell_info['total_trips']:,}<br/>
                                    <strong>早高峰均量:</strong> {cell_info['morning_avg']:.1f}<br/>
                                    <strong>深夜均量:</strong> {cell_info['night_avg']:.1f}<br/>
                                    <strong>平均费用:</strong> ${cell_info['avg_fare']:.2f}<br/>
                                    <strong>平均距离:</strong> {cell_info['avg_distance']:.2f} 英里
                                </p>
                            </div>
                            """, unsafe_allow_html=True)

                            hourly_data = city_pulse_analyzer.get_drilldown_hourly(clicked_h3, selected_month)

                            if hourly_data is not None and len(hourly_data) > 0:
                                fig = px.bar(
                                    hourly_data,
                                    x='pickup_hour',
                                    y='avg_trip_count',
                                    title=f"24小时月平均订单量分布",
                                    labels={'pickup_hour': '小时', 'avg_trip_count': '平均订单量'},
                                    color_discrete_sequence=[NYC_TAXI_YELLOW]
                                )
                                fig.update_layout(
                                    height=300,
                                    paper_bgcolor=DARK_BG,
                                    plot_bgcolor=DARK_BG,
                                    font_color=LIGHT_TEXT,
                                    showlegend=False
                                )
                                fig.add_vline(x=7, line_dash="dash", line_color="red", annotation_text="早高峰")
                                fig.add_vline(x=9, line_dash="dash", line_color="red")
                                fig.add_vline(x=22, line_dash="dash", line_color="blue", annotation_text="深夜")
                                st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.warning(f"未找到网格 {clicked_h3} 的数据")
            else:
                st.warning("该月份没有可用数据")

st.sidebar.markdown("---")
st.sidebar.info("💡 提示: 确保已运行ETL和预聚合流程 | 新增: 城市脉动 City Pulse")

if st.sidebar.button("运行预聚合"):
    from src.data.pre_aggregate import PreAggregator
    with st.spinner("正在生成预聚合表..."):
        aggregator = PreAggregator()
        try:
            aggregator.create_all_aggregates()
            st.success("预聚合完成!")
            st.rerun()
        finally:
            aggregator.close()

if st.sidebar.button("运行城市脉动 ETL"):
    import subprocess
    with st.spinner("正在运行城市脉动 ETL (处理 4700 万条记录)..."):
        result = subprocess.run(
            [sys.executable, "run_etl_v2_pulse.py"],
            capture_output=True,
            text=True,
            cwd=str(Path(__file__).parent)
        )
        if result.returncode == 0:
            st.success("城市脉动 ETL 完成!")
            st.rerun()
        else:
            st.error(f"ETL 失败: {result.stderr}")