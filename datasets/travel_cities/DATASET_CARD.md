# TravelPilot 城市与目的地数据集（travel_cities）

版本：`2.0.0` ｜ 数据抓取日期：`2026-12-23` ｜ 生成时间：`2026-12-23T23:58:56+00:00`

这是独立的城市、目的地与旅游 POI 开放数据集，可直接用于检索实验、旅游数据分析或外部 Agent 挂载。数据集采用 **JSONL（每行一个 JSON 对象，UTF-8）**，方便 `git diff`、流式读取与跨语言加载。

## 1. 规模与覆盖

- **城市/目的地记录总数**：3,230
  - 省级/区域目的地：34（含 31 个大陆省级行政区及规范命名的“中国台湾”“中国香港”“中国澳门”）
  - 地级/地区/自治州/盟目的地：334
  - 县级目的地：2862（含县级市、县、自治县、旗、区、林区、特区，以及台湾省 20 个市县）
- **可作为出发城市的记录数**：3,230（`is_origin_supported=true`）
- **深度排程目的地（`planning_tier="deep"`）**：702（游览类 `poi_kind="sight"` 去重点位 ≥ 6，支持完整每日时间轴排程）
- **基础检索目的地（`planning_tier="basic"`）**：2,528（支持检索、概览与出发地识别；本地与周边候选均不足时不硬凑景点）
- **POI 记录总数（跨品类合计）**：23,943（其中项目精编覆盖层 93 条，Wikidata 公开 POI 23,850 条）
  - 按 `poi_kind` 分流统计（按唯一 POI 记录计，非按城市关联次数）：游览 `sight` 14,221、交通 `transport` 6,310、住宿 `stay` 3,338、餐饮 `food` 74
  - 城市表 `poi_count` **只统计游览类（`sight`）**；`food_poi_count` / `stay_poi_count` / `transport_poi_count` 分别统计该城市关联的餐饮、住宿与交通设施数量（按城市关联计，可能与跨城/上下级共享 POI 重复累计）。酒店、机场和车站绝不进入景点排程池。

## 2. 文件说明

| 文件 | 说明 |
|---|---|
| `cities.jsonl` | 城市主表：`city_id`、`adcode`、规范名 `name`、官方全称 `full_name`、英文标签 `name_en`、别名 `aliases`、层级、GCJ-02 中心坐标、机场、真实气象月份与气候标签、四类点位计数、`poi_count`（仅游览类）、排程层级、`source_refs` |
| `destinations_poi.jsonl` | POI 表：`poi_kind`（`sight`/`food`/`stay`/`transport`）、`profiles`、地址 `address`、文保级别 `heritage_level`、海拔 `elevation_m`、始建年份 `inception_year`、宗教 `religion`、官网 `website`、Commons 分类 `commons_category`、机场代码 `iata`、`city_ids`、标签、分钟数、估算票价、GCJ-02 坐标与来源引用 |
| `city_monthly_climate.jsonl` | 逐月气候表（3,230 行）：每城 12 个月的平均气温 `temp_c`（°C）与平均月降水量 `precip_mm`（mm）、统计时段 `period`（2010–2024）、参考站点 `stations` 与主参考站距离 `primary_distance_km` |
| `city_nearby_spots.json` | 周边跨县串联索引（`{version, radius_km: 45, max_items: 12, cities: {city_id: [{poi_id, distance_km}]}}`），仅引用 `sight` 候选且**不改变 POI 的真实行政归属** |
| `schema.json` | JSON Schema (Draft 2020-12)：`$defs.city`、`$defs.poi`、`$defs.cityMonthlyClimate` 分别约束三个 JSONL 的逐行记录 |
| `build_report.json` | 构建统计、品类分布、气候覆盖、周边索引覆盖、四个数据文件的 SHA-256 指纹与坐标口径 |
| `DATASET_CARD.md` | 本数据卡 |

## 3. 数据来源与许可证

1. **Wikidata（CC0-1.0）**，通过 QLever 公共 SPARQL 端点（`https://qlever.dev/api/wikidata`）获取：
   - 行政区划代码：`wdt:P13971`（GB/T 2260 六位代码）；名称：`rdfs:label`、`skos:altLabel`（中文）及英文标签 `rdfs:label@en`；
   - 坐标：`wdt:P625`（原始为 WGS-84 经纬度，构建时本地转换为 GCJ-02）；行政隶属：`wdt:P131`；
   - POI：在中国地理包围盒内按经过标签核实的直接类型检索（博物馆、公园、寺庙、山岳、湖泊等，不强制要求国家字段），叠加一层子类、知名景点中文标签，以及 P17 限定中国/中国台湾（`Q148`/`Q865`）的垂直品类：酒店/青旅/民宿、餐厅/快餐/咖啡/茶馆、机场/火车站（非地铁）/汽车客运站，以及滑雪场、集市、夜市、购物中心、音乐厅。
   - POI 垂直属性：街道地址（`P6375`）、文化遗产保护状况（`P1435` 中文标签，带文保称号的点位质量分 `+2.0`）、始建年份（`P571`）、海拔（`P2044`）、宗教（`P140`）、官网（`P856`）、Commons 分类（`P373`）、机场 IATA（`P238`）。城市英文标签 `name_en` 来自 `rdfs:label@en`。
   - 每条记录均带有 `source_refs`（含 Wikidata QID 链接、CC0-1.0、抓取日期与使用字段）。
2. **modood/Administrative-divisions-of-China（WTFPL 许可证；上游整理自国家统计局 2023 年统计用区划代码）**：
   - 用于大陆省/地/县三级官方全称与干净的父子编码关系（Wikidata 部分县级实体缺失行政区划代码时补齐），仓库地址 `https://github.com/modood/Administrative-divisions-of-China`。
3. **OpenCC 简繁转换字典（Apache-2.0 许可证，`https://github.com/BYVoid/OpenCC`）**：
   - 使用 `TSCharacters.txt` 与 `TSPhrases.txt` 将 Wikidata 中的繁体中文 POI/标签统一转为简体中文展示（原始标签留存于 POI `original_name` 字段）。
4. **本数据集离线精编目录（CC0 1.0，事实性点位信息）**：
   - 14 个热门目的地的手工整理点位（`match_method="curated_local_catalog"`，`quality_score=100`），含名称、标签、参考游玩时长、估算门票与 GCJ-02 坐标。
5. **Meteostat（CC BY 4.0，署名：Meteostat 及各原始气象数据提供方，如 NOAA、DWD、MET Norway、GHCN 等，`https://meteostat.net`）**：
   - 数据来自 `https://data.meteostat.net/stations.parquet` 与 `https://data.meteostat.net/monthly.parquet`（月度字段 `temp` 月平均气温 °C 与 `prcp` 月降水量 mm，站点观测与 Meteostat 模型填补混合，详见源列 `temp_source`/`prcp_source`）。
   - 本数据集对变化做了明确处理：筛选中国（含 `CN`/`TW`/`HK`/`MO` 站点编码）2010–2024 年、12 个日历月均有 ≥ 3 个非空年份数据的合格气象站，计算各月气候均值；城市取 120km 内最近 3 个合格站做反距离平方加权（IDW），120km 内无合格站时退化为最近单站并标记 `method="nearest_station_fallback_over_120km"` 与 `primary_distance_km`。

## 4. 港澳台命名与地图合规

- 数据集 `country` 字段全部为 `"中国"`；港澳台相关记录的 `region` 字段分别为 `"中国台湾"`、`"中国香港"`、`"中国澳门"`。`name` 采用 `"中国台湾"`、`"中国香港"`、`"中国澳门"` 作为规范检索名，同时保留 `"台湾"`、`"香港"`、`"澳门"` 等常见输入为 `aliases`，确保自然语言输入可命中且展示规范。
- 所有入库坐标统一为 **GCJ-02（火星坐标系）**（字段 `coord_system="GCJ-02"`，并记录原始 `source_coord_system`）。境内点位由 WGS-84 按公开标准偏移公式转换，未抓取任何境外地图瓦片或 Google/OSM 服务。可视化展示时请选用与 GCJ-02 坐标匹配的合规底图。
- 坐标仅用于旅游距离分组、排程与地图展示参考，属于公开景点/行政中心近似位置；不采集个人位置、不标注军事禁区或敏感设施；南海远岛等低纬度无人居住/敏感区域不在 POI 距离筛选范围内主动展示。

## 5. 估算口径与已知限制（Agent 必须如实告知用户）

- **价格、门票、住宿、交通、每日预算带（`daily_budget_band`）均为模型预算估算，不是实时报价。** Wikidata 不直接提供可靠的门票价格，公开 POI 的门票值按类别给出固定参考估计（如公园/湖泊/普通博物馆记为 0，山岳/遗址/寺庙按类别估计），预订前必须核对景区官方渠道。
- **建议游玩分钟数（`visit_minutes`）与室内标记（`indoor`）**按 POI 类别经验规则生成，并非景区官方开放时间或排队时长。
- **最佳出行月份（`best_months`）与气候标签**：来自真实逐月气候均值（2010–2024，Meteostat CC BY 4.0），由热舒适度（月均温偏离 20°C 的幅度与月降水 >120mm 惩罚）综合分选出前 5 个月份作为 `best_months`，并据冬季均温、夏季均温、1 月均温与年降水量生成 `气候标签`（如 `夏季避暑`、`避寒`、`冬季冰雪`、`热带亚热带`、`春秋舒适`）。注意：这是 15 年历史气候均值参考（且为气象站空间插值，未做海拔递减率修正），**不是实时天气预报**；少数参考站距离 >120km 的城市（`method` 标记）代表性较弱，请结合 `primary_distance_km` 告知用户。
- **餐饮、住宿与交通点位**：Wikidata 中住宿/餐饮 POI 覆盖极不均匀（大城市较多、县城稀少，餐厅标签覆盖尤少），因此 `food` POI 仅作为真实存在的餐饮/美食街区推荐参考，不代表当地必吃榜；`ticket_estimate=0` 表示不另计门票（餐饮与住宿另行估算消费）。`transport`（机场/火车站/汽车站）和 `stay`（酒店/青旅/民宿）与游览点位分开标记，筛选景点时请用 `poi_kind="sight"`。
- **周边跨县串联索引（`city_nearby_spots.json`）**：距离为城市 GCJ-02 中心到候选 POI 的**直线距离**（≤45km），非导航行驶里程；跨县引用时请结合点位自身的行政归属字段明确标注所属城市，不要把邻县景点当作本市行政区内景点。
- **POI 行政归属匹配方式**：`match_method="wikidata_p131_chain"` 表示通过 Wikidata 行政隶属链精确解析到区划代码（首选）；少量未挂接行政链的 POI 使用距离阈值内的就近县中心空间匹配（`spatial_nearest_county_20km` / `spatial_nearest_territory_35km`），质量分已做降权处理，且可能有个别跨县界偏差。公开 POI 的解析与过滤统计见 `build_report.json`。
- 部分冷门县级目的地本地 `sight` 点位少于 6 个（`planning_tier="basic"`）；可结合 `city_nearby_spots.json` 扩展周边候选，或将其仅用于基础信息检索。
- Wikidata 数据由全球社区持续编辑，质量存在地域差异；本仓库随附的数据文件版本固定，四个核心数据文件的 SHA-256 记录在 `build_report.json` 中，可用 `scripts/validate_datasets.py` 核对。

## 6. 数据加载示例（Python 标准库）

```python
import json

with open("datasets/travel_cities/cities.jsonl", encoding="utf-8") as f:
    cities = [json.loads(line) for line in f if line.strip()]

with open("datasets/travel_cities/destinations_poi.jsonl", encoding="utf-8") as f:
    pois = [json.loads(line) for line in f if line.strip()]

# 仅筛选游览类点位（排除酒店、餐饮、机场车站）
sights = [p for p in pois if p.get("poi_kind") == "sight"]
```

## 7. 使用建议

- 精确匹配城市时优先用 `name`、`full_name` 或 `aliases`（如“蓉城”→成都、“长安”→西安），注意“吉林市”等重名消歧。
- 用于行程规划或景点推荐时只取 `poi_kind="sight"` 的记录，并把餐饮、住宿、交通枢纽单独展示。
- 对外引用价格、游玩时长与气候结论时，请保留“估算/历史气候均值”提示并附 Meteostat、Wikidata 来源说明。
