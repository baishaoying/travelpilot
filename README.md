# TravelPilot（旅途小助手）

## 项目介绍

TravelPilot 是一个面向中文旅游场景的智能旅行规划与旅行信息服务项目，围绕“**能查攻略、能聊需求、能排出可执行行程**”设计，主要面向自由行、周末短途与多目的地串联等出游场景。

项目在设计上围绕四条核心能力展开：

1. **多轮对话与意图分流**：区分日常交流、知识问答、业务办理与行程规划四类意图，支持 6 条槽位任务流、多轮槽位收集、政策侧问与任务打断恢复。
2. **多约束行程规划**：按目的地、天数、预算、兴趣标签与出行日期生成每日时间轴，处理开放时间窗、景点去重、排除项与预算超支提示；支持锁定心仪景点跨重算保留、单点“换一个”以及雨天户外换室内等动态调整。
3. **可追溯的攻略与事实核验**：结合目的地百科属性、社区攻略经验与官方文旅公告，为推荐内容标注来源、许可与信息时效，区分事实核验和网友经验建议。
4. **气象参考与相对位置示意**：结合实时天气（可选）与历史同期气候均值给出穿衣、带伞和排程参考，并用纯 SVG 相对位置示意图展示点位与每日动线（非地图、无国界与行政边界、免 Key，坐标统一为 GCJ-02）。

本公开仓库包含三部分可独立使用的内容：**许可边界清晰的开放旅游数据集**、**解耦对话框架、可独立运行的原创行程规划模块 `travel_planning`（MIT 许可）**，以及**原创多轮对话与客服模块 `travel_assistant`（MIT 许可）**。

## 网页版快速体验（travel_assistant）

![TravelPilot 网页版三栏界面真实运行演示](docs/images/assistant_web_demo.png)

上图是**离线模式（未接大模型 Key）下的真实网页运行截图**：左侧历史会话栏支持新建/切换/删除与刷新恢复（`?sid=` 直达指定会话）；中间对话栏展示自然语言生成行程（附 CC0 / CC BY-SA 来源与许可证标注）和查单结果卡片（演示订单 `TP2026002`）；右侧行程看板支持出发日期重排、刷新天气、雨天换室内、导出 Markdown / `.ics` 日历，以及免 Key 的点位相对位置示意图。

```bash
pip install -e ".[server]"
python -m travel_assistant --port 18082
```

浏览器打开 `http://127.0.0.1:18082` 即可使用。无需任何配置即可离线体验全部核心功能；如需大模型或联网检索，点击页面右上角 **大模型** / **联网搜索** 开关与「接入设置」按钮即可。

## 原创行程规划模块（travel_planning）

下图是 `travel_planning` 命令行 / Python API 独立规划结果的卡片化展示（规划引擎本身不依赖网页界面）：

![行程规划模块独立规划结果演示](docs/images/plan_demo.png)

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

## 多轮对话与客服模块（travel_assistant，本地可运行）

本仓库还包含独立原创编写的对话客服模块 `src/travel_assistant/`（MIT，纯本地离线规则与 BM25 检索可完整运行，不依赖任何第三方课程代码）：

- **四类意图分流与多轮记忆**：日常交流、知识问答、业务办理（任务流）、行程规划；会话状态持久化在本地 SQLite。
- **流式输出与历史会话栏**：`POST /api/chat/stream`（SSE）支持 OpenAI 兼容接口流式逐字输出（无 LLM 时模板分块流式下发）；页面左侧提供历史会话栏（自动以首条用户消息生成标题，支持点击切换恢复完整气泡与行程看板、删除会话、`localStorage` 记录当前会话刷新不丢，URL 参数 `?sid=<session_id>` 可直达指定会话）。
- **可追溯知识问答**：基于 BM25（中文二字组 + 非重叠概念匹配）检索原创 FAQ 与开放攻略/时令数据（`travel_public_notes`、`travel_weather`），回答附来源链接与许可证标注；查不到时如实说明不编造。
- **客服任务流与下单闭环**：订单查询、退款申请（不可退产品拦截、二次确认）、套餐产品筛选、**套餐预订下单闭环**（本地生成新 `TP` 订单 → 查单 → 退款/开票/改人）、**发票申请**（订单→抬头→企业税号，个人抬头免填，税号脱敏）、**修改出行人**（订单→姓名→身份证/护照号，脱敏展示）。政策咨询类问题（如“可以开发票吗”“姓名填错能改吗”）严格走知识库不会误触任务流。
- **打断与恢复**：任务办理中可插入政策侧问（答完自动回到原任务追问）或开启新行程规划/新业务（原任务自动压栈暂存，回复“继续”恢复）。
- **大模型语义理解兜底（NLU）**：开启大模型开关后，对口语化/低置信表达（如“那笔钱给我退回来吧”）调用 LLM 输出严格 JSON 并安全解析回填槽位，非 JSON 或超时静默回退本地规则；任务中的订单号/确认词输入优先级最高不被劫持。
- **行程天气、雨天换室内与导出**：看板可修改出发日期重排、一键刷新天气、雨天把未锁定户外点位换为同城室内点位（保护锁定景点、无重复、不增加预算上限约束）；支持导出 Markdown（`.md`）行程单和 iCalendar（`.ics`，`TZID=Asia/Shanghai`）日历文件（导出日历需先设置出发日期）。
- **点位相对位置示意图（非地图）**：看板仅用 CC0 开放点位坐标投影绘制纯几何点位散点与每日动线连线，**不加载第三方商业地图底图或 SDK、不内嵌任何地图 API Key、不绘制国界或行政区划边界**，他人可直接免 Key 运行与发布。

本地启动命令见上方「网页版快速体验」一节。三栏界面支持锁定景点与单点“换一个”、改出发日期、雨天换室内、导出 `.md` / `.ics`。页面右上角提供可交互的 **大模型开关**（旁边「接入设置」可配置 Base URL、API Key、模型，内置 DeepSeek / OpenAI / Kimi / 通义 / 本地 Ollama 模板及较新模型快捷预设，并支持一键测试连接）和 **联网搜索开关**（免 Key 实时 Bing 网页检索；开启后行程选择 15 天内日期还会从 Open-Meteo 免 Key 接口拉取实时天气预报，关闭时仅使用本地 Meteostat 历史气候均值），无需手改配置文件即可随时切换；配置持久化在被 git 忽略的 `config/assistant_llm.local.json` 中，接口不回传明文 Key。所有下单、退款、开票与修改出行人均仅写入本地被 git 忽略的 SQLite 演示数据库（默认 `assistant_local.db`）。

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
