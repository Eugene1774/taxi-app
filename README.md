# NYC Taxi Analytics - Interactive Dashboard

基于纽约黄色出租车数据集的大数据分析平台，使用DuckDB实现高性能OLAP查询，包含交互式Streamlit仪表盘。

## 项目架构

```
TAXI APP/
├── archive (1)/              # 原始CSV数据
├── processed/                # 处理后的数据 (Parquet)
│   ├── aggregated/           # 预聚合表（优化查询）
│   └── models/              # 机器学习模型
├── logs/                     # 日志文件
├── src/
│   ├── config.py            # 配置管理
│   ├── data/
│   │   ├── __init__.py
│   │   ├── data_loader.py   # DuckDB数据加载器
│   │   └── pre_aggregate.py # 预聚合表生成
│   ├── api/
│   │   ├── __init__.py
│   │   └── main.py          # FastAPI接口
│   └── analysis/
│       ├── __init__.py
│       ├── trip_patterns.py          # 乘客出行模式分析
│       ├── high_value_trips.py       # 高价值行程识别
│       ├── hotspots.py               # 热点区域统计
│       └── trip_duration_prediction.py  # 出行时间预测
├── app.py                    # Streamlit仪表盘
├── run_etl_v2.py            # DuckDB版本ETL入口
├── requirements.txt         # 依赖包
└── README.md
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行完整ETL流程 (包含预聚合)

```bash
python run_etl_v2.py
```

这个脚本会：
- 将CSV转换为分区Parquet格式
- 生成预聚合表（优化前端查询性能）

### 3. 启动Streamlit交互式仪表盘

```bash
streamlit run app.py
```

仪表盘将在浏览器中打开: http://localhost:8501

### 4. (可选) 启动FastAPI服务

```bash
python -m src.api.main
```

API文档访问: http://localhost:8000/docs

## Streamlit仪表盘功能

### 📊 数据概览
- 总行程数、总收入、平均费用、平均距离的KPI指标
- 每日出行趋势折线图
- 费用分布直方图

### 🗺️ 热点地图
- 上车点/下车点热力图（Plotly Density Mapbox）
- 可调整显示的热点数量
- Top 10热门区域表格

### 📈 出行模式
- 按小时/星期/月份的出行分布
- 平均费用和平均距离趋势图
- 交互式图表组件

### 💎 高价值行程
- 评分阈值调整（前1%-20%）
- 高价值行程KPI统计
- Top高价值行程列表

### ⏱️ 行程预测
- 表单输入：上车时间、星期、经纬度、距离
- 一键预测行程时间
- 内置模型训练功能

## 四大核心分析能力

### 1. 乘客出行模式分析 (`src/analysis/trip_patterns.py`)
- 按小时、天、周聚合统计
- 计算出行总量、平均运费、行驶时长
- 支持多种时间粒度查询

### 2. 高价值行程识别 (`src/analysis/high_value_trips.py`)
- 评分模型: `Score = (Total_Amount * 0.5) + (Tip_Amount * 0.3) + (Trip_Distance * 0.2)`
- 识别前5%高价值行程
- 分析地理特征分布

### 3. 热点区域统计 (`src/analysis/hotspots.py`)
- 使用H3几何网格聚合（可选）
- 统计Pickup和Dropoff密度
- 支持按小时查询热点

### 4. 出行时间预测 (`src/analysis/trip_duration_prediction.py`)
- 特征: 小时、星期几、区域编码、行程距离
- 使用Random Forest模型
- 模型持久化为.joblib文件
- 提供预测API接口

## 性能优化策略

### 预聚合表 (`src/data/pre_aggregate.py`)
为确保处理4700万条数据时前端查询不超时：

- **hourly_aggregates.parquet**: 按小时聚合
- **daily_aggregates.parquet**: 按天聚合
- **zone_aggregates.parquet**: 按区域聚合
- **pickup_hotspots.parquet**: 上车点热点
- **dropoff_hotspots.parquet**: 下车点热点

### Streamlit缓存机制
- `@st.cache_resource`: 缓存数据库连接
- `@st.cache_data`: 缓存加载的数据
- 预聚合表优先查询，避免扫描全量数据

## API端点

| 端点 | 方法 | 描述 |
|------|------|------|
| `/` | GET | API概览 |
| `/health` | GET | 健康检查 |
| `/stats/overview` | GET | 总体统计 |
| `/patterns` | GET | 出行模式（可选参数: type=[all,hourly,daily,weekly]） |
| `/highvalue` | GET | 高价值行程分析 |
| `/highvalue/trips` | GET | 高价值行程列表 |
| `/hotspots` | GET | 热点区域统计 |
| `/hotspots/hourly` | GET | 按小时的热点区域 |
| `/prediction/train` | POST | 训练预测模型 |
| `/prediction/predict` | POST | 预测行程时间 |
| `/query` | GET | 自定义SQL查询 |
| `/trips/sample` | GET | 示例行程数据 |

## 核心特性

### 高性能数据处理 (DuckDB)
- 直接读取CSV，无需全部加载到内存
- 自动分区存储 (按年/月)
- Snappy压缩，大幅减少存储占用
- 列式存储，优化OLAP查询性能

### 数据清洗规则
- 过滤超出纽约市边界的坐标
- 剔除经纬度为0的无效记录
- 过滤费用为负的异常值
- 限制行程距离和费用在合理范围内

## 技术栈

- **处理引擎**: DuckDB (高性能OLAP)
- **存储格式**: 分区 Parquet (Snappy压缩)
- **前端框架**: Streamlit (交互式仪表盘)
- **可视化**: Plotly, Mapbox
- **API框架**: FastAPI
- **机器学习**: Scikit-learn (Random Forest)
- **空间索引**: H3 (可选)
- **数据处理**: Polars (兼容原系统)

## 目录说明

- **archive (1)/**: 存放原始CSV数据文件
- **processed/**: 处理后的Parquet数据及预聚合表
- **logs/**: 运行日志文件
- **src/**: 源代码目录
- **app.py**: Streamlit仪表盘入口
- **run_etl_v2.py**: ETL流程脚本


