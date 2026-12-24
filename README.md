# TravelPilot（旅途小助手）

## 项目介绍

TravelPilot 是一个面向中文旅游场景的智能旅行规划与旅行信息服务项目，围绕“**能查攻略、能聊需求、能排出可执行行程**”设计，主要面向自由行、周末短途与多目的地串联等出游场景。

项目在设计上围绕四条核心能力展开：

1. **多轮对话与意图分流**：区分产品/政策咨询、订单与售后类任务办理和日常交流，支持多轮槽位收集、流程打断恢复与上下文记忆。
2. **多约束行程规划**：按目的地、天数、预算、兴趣标签与出行日期生成每日时间轴，处理开放时间窗、景点去重、排除项与预算超支提示；支持锁定心仪景点跨重算保留、单点“换一个”以及雨天户外换室内等动态调整。
3. **可追溯的攻略与事实核验**：结合目的地百科属性、社区攻略经验与官方文旅公告，为推荐内容标注来源、许可与信息时效，区分事实核验和网友经验建议。
4. **气象参考与地图联动**：结合实时天气与历史同期气候均值给出穿衣、带伞和排程参考，并在地图上展示点位与线路信息（统一使用 GCJ-02 坐标）。

本公开仓库包含两部分可独立使用的内容：**许可边界清晰的开放旅游数据集**，以及**解耦对话框架、可独立运行的原创行程规划模块 `travel_planning`**（MIT 许可）。

## 原创行程规划模块（travel_planning）

![行程规划模块真实输出演示](docs/images/plan_demo.png)

`travel_planning` 由纯 Python 与开放数据集驱动，不依赖对话状态或外部数据库：

- **多约束离线规划**：解析自然语言中的出发地、目的地、天数、人数、预算、兴趣与节奏，生成每日时间轴、餐饮参考与预算明细（`budget_detail`）。
- **交互式调整**：支持锁定景点跨重算保留、单点“换一个”（`replace_spot_in_plan`），其余未调整点位保持不变。
- **默认离线、零 API Key**：默认 `allow_network=False`，天气使用 Meteostat 2010–2024 历史同期气候均值参考（非实时预报）；公交参考来自仓库内的静态开放线表。
- **不强制调用 LLM**：默认 `demo_mode=True`，不发起外部大模型请求；如需模型补充建议，可通过 `travel_planning.llm_optional.set_llm_hook` 自行注入回调。

### 安装与命令行运行

要求 Python ≥ 3.11，在仓库根目录执行（数据集根目录会自动向上探测，也可用环境变量 `TP_ROOT` 指定仓库根目录）：

```bash
pip install -e .
python -m travel_planning --text "从上海去成都玩3天，2人预算6000元，喜欢美食和历史文化，节奏轻松" --json plan.json
```

`--prev-json plan.json` 可在上一轮方案基础上继续追问修改（例如 `--text "预算改成5000元"`）。

### Python API 示例

```python
from travel_planning import plan_from_text, replace_spot_in_plan

# 首轮规划（离线，不调用外部 LLM）
summary, plan = plan_from_text("从上海去成都玩3天，2人预算6000元，喜欢美食和历史文化，节奏轻松")
print(summary)

# 无隐藏状态的多轮调整：把上一轮完整 plan 传回即可
summary2, plan2 = plan_from_text("预算改成5000元", previous_plan=plan)

# 单点替换：替换第 1 天第一个景点，其余点位保持不动
day1_first = next(i["name"] for i in plan2["days"][0]["items"] if i["type"] == "spot")
plan3 = replace_spot_in_plan(plan2, 1, day1_first, plan2["request"])
```

### 运行单元测试

```bash
pip install -e ".[dev]"
ruff check src tests
python -m unittest discover -s tests -v
```

## 开放数据集

![开放数据集概览](docs/images/datasets_overview.png)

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

- **代码许可**：`src/`、`tests/`、`scripts/` 与 `pyproject.toml` 下的原创代码采用 [MIT License](LICENSE-MIT)（见 [LICENSE-MIT](LICENSE-MIT)）。
- **各数据集遵循各自许可证**（不适用 MIT），汇总说明见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- **CC BY 4.0 内容**（ChinaTravel、Meteostat 气候均值等）再分发时请保留来源与许可链接，并注明是否修改。
- **CC BY-SA 4.0 内容**（维基导游文本、中文维基百科来源的公交记录）逐条带有 `attribution_text` 与 `license_url`；这些文本及其改编版须继续遵循 CC BY-SA 4.0 相同方式共享，该义务仅及于相应记录本身，不扩展至其他独立数据集文件。
- **估算与事实边界**：`travel_cities` 中的门票估算、建议游玩时长与气候均值均为参考估计或历史统计，不是实时报价或实时天气预报；攻略与公告有时效性，出行前请核对官方最新公告。
