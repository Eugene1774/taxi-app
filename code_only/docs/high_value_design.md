# 高价值用户推荐系统设计文档

## 1. 用户价值评估指标体系

### 1.1 三维度价值评分模型

#### 维度1：货币价值 (Monetary Score) - 权重 50%
| 指标 | 计算方式 | 子权重 | 说明 |
|------|---------|--------|------|
| 总金额排名 | rank(total_amount, desc) | 60% | 消费能力 |
| 小费排名 | rank(tip_amount, desc) | 30% | 消费意愿 |
| 小费比例 | tip_amount / total_amount | 10% | 慷慨程度 |

**计算公式：**
```
monetary_score = (1 - amount_rank/n) * 0.6 + 
                 (1 - tip_rank/n) * 0.3 + 
                 tip_ratio * 0.1
```

#### 维度2：距离价值 (Distance Score) - 权重 25%
| 指标 | 计算方式 | 说明 |
|------|---------|------|
| 行程距离排名 | rank(trip_distance, desc) | 长距离通常价值更高 |

**计算公式：**
```
distance_score = 1 - distance_rank/n
```

#### 维度3：位置价值 (Location Score) - 权重 25%
| 指标 | 计算方式 | 说明 |
|------|---------|------|
| 上车点距市中心距离 | Haversine距离 | 曼哈顿核心区更高价值 |
| 下车点距市中心距离 | Haversine距离 | 曼哈顿核心区更高价值 |

**计算公式：**
```
location_score = [(1 - pickup_dist/0.5) + (1 - dropoff_dist/0.5)] / 2
(曼哈顿中心坐标: 40.7580°N, 73.9855°W)
```

### 1.2 综合价值分

```
overall_value_score = monetary_score * 0.5 + 
                      distance_score * 0.25 + 
                      location_score * 0.25
```

---

## 2. RFM模型在此场景的应用

### 2.1 RFM指标定义

| 指标 | 英文 | 定义 | 方向 |
|------|------|------|------|
| R | Recency | 最近一次出行距今天数 | 越小越好 |
| F | Frequency | 统计周期内出行次数 | 越大越好 |
| M | Monetary | 统计周期内消费总额 | 越大越好 |

### 2.2 RFM评分分配 (1-5分)

```
R评分：按 recency_days 五等分
  5分：最近活跃 (0-7天)
  4分：较活跃 (8-30天)
  3分：一般 (31-90天)
  2分：不活跃 (91-180天)
  1分：流失 (>180天)

F评分：按 frequency 五等分
  5分：高频 (>20次)
  4分：较高频 (10-19次)
  3分：中频 (5-9次)
  2分：较低频 (2-4次)
  1分：低频 (1次)

M评分：按 monetary 五等分
  5分：高消费 (>=$500)
  4分：较高消费 ($200-$499)
  3分：中等消费 ($100-$199)
  2分：较低消费 ($50-$99)
  1分：低消费 (<$50)
```

### 2.3 用户分群矩阵

| 分群 | R | F | M | 运营策略 |
|------|---|---|---|---------|
| 冠军用户 | ≥4 | ≥4 | ≥4 | VIP服务、专属优惠 |
| 忠诚用户 | ≥4 | ≥3 | ≥3 | 积分奖励、保持粘性 |
| 流失高价值用户 | ≤2 | ≥4 | ≥4 | 召回活动、专属福利 |
| 新贵用户 | ≥4 | ≤2 | ≥4 | 引导增加频次 |
| 高频低消用户 | ≥4 | ≥4 | ≤2 | 推荐高价值服务 |
| 一般用户 | - | - | - | 常规运营 |

---

## 3. 推荐算法技术实现方案

### 3.1 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                    数据输入层                                 │
│  原始行程数据 (Parquet分区)                                  │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│                  特征工程层                                   │
│  • 价值评分计算 (ValueScoreCalculator)                        │
│  • RFM指标计算 (RFMAnalyzer)                                  │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│                  分析引擎层                                   │
│  • 高价值行程识别 (Top N)                                     │
│  • 高价值区域聚合 (Zone-based)                                │
│  • 用户分群 (RFM Segmentation)                                │
└──────────────────────┬──────────────────────────────────────┘
                       │
        ┌──────────────┴──────────────┐
        │                             │
┌───────▼─────────┐         ┌─────────▼────────┐
│   批量离线推荐   │         │   实时在线推荐    │
│  (Polars/Dask)  │         │   (FastAPI)       │
└───────┬─────────┘         └─────────┬────────┘
        │                             │
└───────▼─────────────────────────────▼────────┘
│               输出层                             │
│  • 高价值行程列表 (Parquet/CSV)                │
│  • 高价值热力图 (Kepler.gl)                     │
│  • REST API接口 (/highvalue/*)                  │
└─────────────────────────────────────────────────┘
```

### 3.2 核心算法实现

#### 算法1：价值评分排序推荐
```python
# 时间复杂度：O(n log n)
# 空间复杂度：O(n)

def recommend_top_value_trips(df, top_n=100):
    df_scored = calculate_overall_value(df)
    return df_scored.sort("value_rank").head(top_n)
```

#### 算法2：基于区域的协同推荐
```python
# 输入：目标区域坐标
# 输出：相似区域的高价值行程推荐

def recommend_by_zone(target_lng, target_lat, df_scored, top_n=50):
    # 计算与目标区域的距离
    df_with_dist = df_scored.with_columns([
        ((pl.col("pickup_latitude") - target_lat).pow(2) +
         (pl.col("pickup_longitude") - target_lng).pow(2)).sqrt().alias("zone_dist")
    ])

    # 加权排序：距离 + 价值分
    return df_with_dist.sort([
        pl.col("zone_dist"),
        pl.col("value_rank")
    ]).head(top_n)
```

#### 算法3：基于时间的推荐
```python
# 输入：目标小时段
# 输出：该时段的高价值行程推荐

def recommend_by_time(hour, df_scored, top_n=50):
    return df_scored.filter(
        pl.col("pickup_hour") == hour
    ).sort("value_rank").head(top_n)
```

### 3.3 API接口设计

| 端点 | 方法 | 参数 | 说明 |
|------|------|------|------|
| `/highvalue/trips` | GET | limit=50 | Top N高价值行程 |
| `/highvalue/zones` | GET | limit=20 | 高价值区域列表 |
| `/highvalue/rfm` | GET | segment=None | RFM用户分群 |
| `/highvalue/recommend` | GET | lng, lat, hour | 综合推荐 (扩展) |

### 3.4 性能优化策略

1. **预计算缓存**
   - 离线计算价值评分，存储为Parquet
   - 按日期分区，支持增量更新

2. **索引优化**
   - 对 value_rank 建立排序索引
   - 对 pickup_hour, zone_id 建立分区索引

3. **采样策略**
   - 可视化：随机采样5-10万条
   - 统计分析：使用全量数据

---

## 4. 使用示例

### 4.1 运行高价值分析
```bash
python -m src.high_value_analysis
```

### 4.2 API调用示例
```python
import requests

# 获取Top 50高价值行程
response = requests.get("http://localhost:8000/highvalue/trips?limit=50")
print(response.json())

# 获取高价值区域
response = requests.get("http://localhost:8000/highvalue/zones?limit=20")

# 获取RFM分群
response = requests.get("http://localhost:8000/highvalue/rfm")
```

---

## 5. 数据限制说明

⚠️ **重要提示**：
- 当前NYC出租车数据集中**无用户唯一标识**
- 无法追踪同一用户的多次出行
- RFM分析使用**模拟用户ID**仅用于演示
- 实际应用中需要：
  1. 获取用户脱敏ID（如hashed user_id）
  2. 或改为"高价值行程"而非"高价值用户"
  3. 或基于区域/时间模式进行推荐
