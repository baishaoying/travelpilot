# TravelPilot Open Datasets（公开旅游数据集）

面向中文旅游场景整理的开放数据集合集，包含全国城市与 POI、逐月历史气候、重点城市公共交通、公开攻略与官方公告索引，以及 ChinaTravel 规划查询子集。所有数据均为纯文本（JSONL / JSON / CSV），可直接用于检索实验、旅游数据分析或外部 Agent。

## 目录与许可证一览

| 目录 | 内容与规模 | 主要来源与许可证 |
| --- | --- | --- |
| `datasets/travel_cities/` | 3,230 个中国城市/目的地（34 省级、334 地级、2,862 县级），23,943 条分类 POI（游览 / 餐饮 / 住宿 / 交通），2010–2024 逐月历史气候均值与周边 45km 点位索引 | Wikidata（CC0 1.0）、modood 区划（WTFPL）、OpenCC（Apache-2.0）、Meteostat（CC BY 4.0）、离线精编目录（CC0 1.0）。详见 [DATASET_CARD](datasets/travel_cities/DATASET_CARD.md) |
| `datasets/travel_transit/` | 29 个重点城市公共交通线路 2,574 条、停靠站点 66,195 条 | 北京市交通委开放数据（无条件开放）、Wikidata（CC0 1.0）、中文维基百科（CC BY-SA 4.0）。详见 [DATASET_CARD](datasets/travel_transit/DATASET_CARD.md) |
| `datasets/travel_public_notes/` | 公开攻略与资讯索引 1,514 条：维基导游分块 1,473 条、文旅政务公告摘要 14 条、新闻标题元数据 27 条 | 维基导游（CC BY-SA 4.0）、政府公开政务信息（附来源链接）、新闻仅标题/日期/链接元数据（正文未收录，版权归原作者媒体）。详见 [DATASET_CARD](datasets/travel_public_notes/DATASET_CARD.md) |
| `datasets/travel_weather/` | 51 条原创时令旅游与避峰建议（花期、红叶、冰雪、避暑、海鲜节庆等） | 原创整理，[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)。详见 [DATASET_CARD](datasets/travel_weather/DATASET_CARD.md) |
| `open_corpus/ChinaTravel/` | ChinaTravel 旅行规划查询子集：`easy.csv`（300）、`medium.csv`（150）、`human.csv`（154）共 604 条 | [LAMDA-NeSy/ChinaTravel](https://huggingface.co/datasets/LAMDA-NeSy/ChinaTravel)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。详见该目录 README 顶部子集说明 |

## 数据格式与坐标约定

- **JSONL**：每行一个独立 JSON 对象，UTF-8 编码；`build_report.json` 记录文件行数、统计口径与 SHA-256 指纹；`schema.json`（`travel_cities`）提供 JSON Schema 约束。
- **坐标系**：坐标统一为 **GCJ-02**，字段 `coord_system` 标注坐标口径；公共交通数据未公开坐标的站点保留 `null`，不做位置猜测。
- **港澳台命名**：`country` 统一为 `"中国"`，规范名与 `region` 使用 `"中国台湾"`、`"中国香港"`、`"中国澳门"`。
- **分类口径**：`travel_cities` 的 `poi_kind` 分为 `sight`（游览）、`food`（餐饮）、`stay`（住宿）、`transport`（交通）；用于景点推荐时请筛选 `sight`。

## 快速加载（Python 标准库）

```python
import json

with open("datasets/travel_cities/cities.jsonl", encoding="utf-8") as f:
    cities = [json.loads(line) for line in f if line.strip()]

with open("datasets/travel_cities/destinations_poi.jsonl", encoding="utf-8") as f:
    sights = [p for p in map(json.loads, f) if p.get("poi_kind") == "sight"]
```

## 完整性校验

仓库附带零第三方依赖的校验脚本（检查 JSONL 可解析、许可与署名字段完整、行数与文件 SHA-256 一致）：

```bash
python scripts/validate_datasets.py
```

## 许可与使用须知

- **各数据集遵循各自许可证**，本仓库不使用单一许可证覆盖全部数据；汇总说明见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- **CC BY 4.0 内容**（ChinaTravel、Meteostat 气候均值等）再分发时请保留来源与许可链接，并注明是否修改。
- **CC BY-SA 4.0 内容**（`travel_public_notes` 中的维基导游文本、`travel_transit` 中来源为中文维基百科的记录）逐条带有 `attribution_text` 与 `license_url`；这些文本及其改编版的再分发须继续遵循 CC BY-SA 4.0 相同方式共享，该义务**仅及于相应记录本身，不扩展至其他独立数据集文件**。
- **估算与事实边界**：`travel_cities` 中的门票估算、建议游玩时长与气候均值均为参考估计或历史统计，**不是实时报价或实时天气预报**；攻略与公告有时效性，出行前请核对官方最新公告。
