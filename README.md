# TravelPilot（旅途小助手）

[![CI](https://github.com/baishaoying/travelpilot/actions/workflows/ci.yml/badge.svg)](https://github.com/baishaoying/travelpilot/actions/workflows/ci.yml)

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

### 一键启动（自动准备环境并打开浏览器）

- **Windows 双击即用**：运行根目录 `start_travelpilot.bat`（纯 ASCII 脚本避免编码问题），或直接运行用 PyInstaller 将 `scripts/launch_app.py` 打包得到的单文件 `TravelPilot.exe`。启动器会自动定位项目目录（支持 exe 放在压缩包解压目录与 `travelpilot-*` 源码文件夹并列）、检查/创建 `.venv`、缺失依赖自动安装（默认源失败自动切换清华镜像重试）、端口被占用自动顺延或复用已运行的本服务，并在 `/api/health` 就绪后自动打开默认浏览器。常用参数：`--no-browser`（不弹浏览器）、`--port`（指定端口）、`--reinstall`（强制重装依赖）、`--project-dir`（手动指定项目路径）。
- **跨平台命令行一键启动**：`python scripts/launch_app.py`（纯 Python 标准库实现，可在 Python ≥3.11 环境直接运行）。
- **仅自动打开浏览器**：`python -m travel_assistant --port 18082 --open-browser`（后台线程轮询健康检查通过后调用 `webbrowser.open`，不阻塞 uvicorn 启动；不加该参数时行为与原先一致）。

将启动器打包为独立 exe 的方式：

```bash
pip install pyinstaller
pyinstaller --onefile --name TravelPilot scripts/launch_app.py
```

## Agent 工程能力：双模执行、MCP Server、Hybrid RAG 与执行轨迹

`travel_assistant` 在保留零 Key 离线状态机的同时，新增了可插拔的 Agent 架构：**原生 Function Calling** 与 **MCP Server 共用同一套 11 个工具注册表**，配合 **Hybrid RAG 混合检索**、**宿主侧写操作二次确认护栏** 与 **逐轮执行轨迹（Trace）** 面板。

![Function Calling 执行轨迹与写护栏真实运行截图](docs/images/agent_trace_demo.png)

上图说明（真实网页运行，未接外部付费 API）：第 1 轮由本地状态机生成成都 3 日行程并渲染右侧看板；后 2 轮开启 **Function Calling Agent** 模式，模型端点指向本地 OpenAI 兼容 Mock 服务（演示无 Key 时的完整 FC 循环，工具执行与数据库读写全部为真实本地代码）。截图可见紫色 `FC Agent` 标签、`query_order` 工具调用参数与毫秒耗时、以及 `apply_refund` 写工具被安全护栏拦截（`guardrail`）冻结参数等待二次确认的执行轨迹折叠面板。

### 1. 双执行模式与写护栏

| 维度 | 确定性状态机（默认，零 Key） | Function Calling 模式（`agent_mode="function_calling"`） |
| --- | --- | --- |
| 决策方式 | `classify_intent` 规则路由 + 可选 LLM JSON NLU 兜底 + 槽位状态机 | OpenAI 兼容接口携带 `tools`（由 Pydantic `model_json_schema()` 生成），模型自主选择工具并多轮调用（上限 4 轮） |
| 可用条件 | 完全离线即可运行 | 开启「大模型」开关并配置 Base URL / Key；兼容 Kimi K3 等模型（请求不携带 `temperature`） |
| 容错 | 纯本地无外部依赖 | 首次请求失败/接口不支持 `tools` 时自动回退状态机；**第 2 轮起的 FC 中途网络失败保留已执行工具结果直接收尾总结**（不重启状态机重复执行）；LLM 网络层带连接池复用、超时拆分、有限退避重试与 60s 熔断（详见第 5 节） |
| 写安全 | 状态机任务内确认 | **宿主代码强制护栏**：写工具的模型 Schema **不含 `confirmed` 字段**（模型即使传 `confirmed=true` 也会被 Pydantic 剔除、绝不放行写库），只有宿主关键字参数 `confirmed=True` 才执行；未确认只冻结参数快照返回 `needs_confirmation` 并持久化在 SQLite；「确认 / 取消」轮**本地执行、0 次 LLM 调用** |
| 并发幂等 | 会话串行锁保护同会话状态 | 每个冻结快照带唯一 `action_id`，确认/取消通过 SQLite `BEGIN IMMEDIATE` 原子消费（CAS）执行：双击「确认」或跨进程并发提交最多只有 1 个请求真正执行写工具，重复请求返回幂等提示，不会被过期内存快照重复写库 |

> **真实模型联调记录（OpenAI 兼容端点实测）**：Function Calling 链路已在通义千问 `qwen3.8-flash`（兼容模式 `/chat/completions` 带 `tools`、流式 `SSE`）上完成端到端验证。针对真实模型暴露的问题做了三项针对性优化：
> 1. **防止模型「口头确认不调工具」**：重写系统提示词（严格区分「咨询退款规则 → `search_knowledge`」与「办理退款 → 立即调写工具」）并把 4 个写工具的 Schema 描述改为「立即发起申请、宿主自动冻结」的明确语义，修复了模型只回「请回复确认」却不调用写工具导致确认轮空转的问题。
> 2. **宿主侧假确认兜底护栏（`_FAKE_CONFIRM_RE`）**：即便更换其他模型，只要模型在没有实际冻结 `pending_action` 的情况下输出「请回复确认」类话术，宿主会拦截并强制纠正一轮要求真正调用写工具；若仍拒不调用，则替换为诚实的引导文案（最多 1 次纠正轮，有界不循环），保证「用户看到确认提示 ⇔ 系统确实存在冻结快照」强一致。
> 3. **FC 流式输出一致性**：非流式 FC 最终答案统一交由 `handle_stream` 平滑分段推送，保证 SSE 增量拼接与最终 `text` 逐字一致，避免整段一次性跳出。

### 2. 统一工具注册表与 MCP Server（11 个工具）

`src/travel_assistant/tools.py` 定义 11 个 Pydantic 参数模型的工具，Function Calling 与 MCP Server 共享同一份 Schema 与 `execute_tool` 实现：

- **行程与规划**：`plan_trip`、`replace_spot`、`rainy_indoor_swap`、`set_plan_date`
- **查询与检索**：`query_order`、`search_products`、`search_knowledge`
- **写工具（受二次确认护栏保护）**：`apply_refund`（额外拦截特价不可退订单）、`create_order`、`apply_invoice`、`change_traveler`

`src/travel_assistant/mcp_server.py` 基于官方 `mcp` 2.x SDK（`MCPServer`），支持 stdio 与 Streamable HTTP，可被 Claude Desktop、Cursor、WorkBuddy 等 MCP 客户端直接挂载：

```bash
pip install -e ".[server]"
python -m travel_assistant.mcp_server                      # 默认 stdio
python -m travel_assistant.mcp_server --http --port 18084  # Streamable HTTP（路径 /mcp）
```

客户端 `mcpServers` 配置示例（已在仓库虚拟环境执行 `pip install -e ".[server]"`；`command` 也可写该虚拟环境 `python` 解释器的绝对路径。未安装包时需把 `PYTHONPATH` 指向仓库的 `src` 绝对路径）：

```json
{
  "mcpServers": {
    "travelpilot": {
      "command": "python",
      "args": ["-m", "travel_assistant.mcp_server"],
      "env": {
        "ASSISTANT_MCP_DB": "mcp_local.db"
      }
    }
  }
}
```

> 注意：MCP 写工具签名里的 `confirmed=true` 是面向受信任宿主程序的显式放行参数（不同于 FC 模式：FC 模型侧 Schema 不含 `confirmed`，模型传参无法自授权）。因此对外挂载 MCP 时请务必使用独立的演示库 `ASSISTANT_MCP_DB`（默认 `mcp_local.db`，与网页版 `assistant_local.db` 隔离），切勿指向含重要数据的库。

### 3. Hybrid RAG 混合检索（BM25 + 本地向量 RRF）

- **召回与融合**：BM25 Top-40 与本地向量余弦 Top-40 通过 **RRF（k=60）** 融合，避免跨尺度分数归一化难题；向量模型为 `BAAI/bge-small-zh-v1.5`（fastembed ONNX 本地推理）。
- **跨通道采信门控**：同时满足两条通道之一才采信——① 向量余弦 ≥ `0.52`；② 强词面命中（相对 BM25 分数 + 关键词/多词组命中）**且** 向量余弦 ≥ `0.40`（防止开放域噪声仅靠字面撞车被误采信）。
- **向量磁盘缓存与冷启动优化**：全库向量矩阵按「模型标识 + 有序语料文本」SHA-256 指纹命名持久化到 `.vector_cache/doc_vecs_<hash>.npy`（临时文件 + `os.replace` 原子写入；改语料自动失效重算，损坏文件自动回退重编码，`TP_VECTOR_DISK_CACHE=0` 可关闭，缓存目录可用 `TP_VECTOR_CACHE_DIR` 指定）。实测全新 Python 进程首次混合检索：无磁盘缓存 **19.6s**（全库编码约 19s）→ 磁盘缓存命中后 **约 2.6s**（矩阵加载本身仅 **约 5ms**，其余约 2.5s 为首次初始化 ONNX 会话以编码当前查询）。缓存后单次混合检索含查询向量编码平均约 **10ms**；模型不可用时自动回退纯 BM25 并在回复中提示。
- **城市先验与门控纯净度**：城市标签加权仅作用于向量候选的**排序**（与 BM25 城市加权方向一致，修正了早期给非目标城市加分的反向偏差），`vector_score` 始终保留纯净余弦分用于 0.52 / 0.40 阈值门控。
- **一键开关与降级**：`pip install -e ".[vector]"` 安装向量依赖；在网页「接入设置」开启 **混合检索**，或设置环境变量 `ASSISTANT_HYBRID_SEARCH=1`。默认离线模型目录为 `.vector_cache/models/bge-small-zh-v1.5`，可用 `TP_EMBED_MODEL_DIR` 指定本地模型目录（不配置时首次会自动下载模型）。

### 4. 离线评测基准（真实可复跑）

评测集位于 `evals/`（**144 条**标注意图样本含政策 vs 动作对抗组、**110 条**检索样本含 **70 条相关问 + 40 条跨领域噪声**），运行 `python scripts/run_eval.py` 生成 [`docs/eval_report.md`](docs/eval_report.md)：

| 基准指标 | 结果（本地真实运行） |
| --- | --- |
| 意图规则路由准确率 / Macro-F1 | **94.4%** / **0.9523**（评测驱动的正则修复前为 66.0% / 0.6851） |
| 政策咨询误判为任务办理率（Policy → Task） | **0.0%（0/40）**（修复前 10.0%） |
| 政策询问 vs 办理动作对抗子集准确率 | **89.5%**（修复前 68.4%） |
| 规则路由单条平均耗时 / P95 | **0.014 ms / 0.023 ms** |
| 检索 Recall@3（n=70）：纯 BM25 → Hybrid RAG | 98.57%（69/70） → **100%（70/70）** |
| 检索 MRR / 采信后正确作答率（n=70）：纯 BM25 → Hybrid RAG | 0.9000 / 91.43% → **0.9786 / 100%** |
| 噪声拒识率（n=40）：纯 BM25 → Hybrid RAG | 70.0%（28/40） → **87.5%（35/40）** |

> 报告如实披露了 8 条意图残余误分类与 5 条噪声误采信明细（含「红烧肉」、词面撞「急救/风险」等边界案例），并列出单次检索实测均值（纯 BM25 6.2ms / Hybrid 10.2ms）；需外部 API Key 的 LLM 对比模式在未配 Key 时自动跳过，不编造分数（配好 Key 后可加 `--include-llm-nlu` 复跑）。

### 5. 稳定性与并发安全设计

- **写事务原子性与唯一约束兜底（跨会话防重复写库）**：退款在单个 `BEGIN IMMEDIATE` 事务内完成「校验订单状态 → 条件 `UPDATE orders ... WHERE status NOT IN ('已退款','退款审核中')`（校验 `rowcount == 1`）→ 插入退款单」，并以 `refunds(order_id)` 部分唯一索引兜底；开票（重复发票检查移入写事务内）与改出行人（`WHERE status='待出行'` 条件更新）同步消除「先查后写」TOCTOU 竞态。即使绕过会话锁、由两个不同会话或外部 MCP 宿主并发传 `confirmed=True`，同一订单也只会退款/开票一次。
- **会话写路径统一加锁与局部合并（防覆盖、防删除复活）**：聊天轮、行程看板接口（`plan/lock`、`plan/replace`）和 `reset` / `DELETE /api/sessions/{id}` 共用同一把每会话 `RLock`。看板类修改（`update_session_plan`）只把新 `plan` **原子合并**进数据库当前最新 `state_json`，不整行覆盖新产生的 `history` / `pending_action`；目标会话已被删除时返回 `False` 而绝不重建行。所有会话相关请求模型的 `session_id`（≤64 字符）、`text`（≤2000 字符）等加了长度上限，防止超大粘贴撑爆 SQLite 单行状态。
- **SQLite WAL 与列表查询瘦身**：连接统一开启 `PRAGMA journal_mode=WAL` 与 `synchronous=NORMAL`（`.gitignore` 同步忽略 `*.db-wal` / `*.db-shm`），读写在跨进程下不互锁；`sessions` 表冗余 `title`、`message_count` 摘要列（自动回填旧数据），会话列表接口直接按列 SQL 过滤分页，不再反序列化每个会话的完整 `state_json`。
- **LLM 网络层韧性**：全局限享 `httpx.Client` 连接池（keep-alive，避免每轮 FC 重新 TLS 握手）；超时拆分为 `connect≤5s / pool=5s / write≤15s / read`（本地 Ollama 挂掉时不会再每个请求卡满 45s 连接超时）；仅对连接/连接池错误和 HTTP `429/500/502/503/504` 做最多 2 次指数退避 + 抖动重试（不重试 4xx 和读超时，尊重 `Retry-After`）；按 `base_url` 维护熔断器（连续失败 3 次熔断 60s，期间快速失败走离线兜底）。设置页「测试连接」通过 `bypass_circuit=True` 绕过熔断探活，修改 LLM 设置会自动重置熔断状态；`llm.py` 失败原因写入 `logging` 便于排查（不记录 API Key）。
- **向量编码器并发安全与冷却自愈**：`LocalEmbeddingEncoder` 懒加载与推理全程加实例锁，并发首轮只初始化一次 ONNX 模型；失败后进入冷却窗口（默认 60s，可用 `TP_EMBED_RETRY_COOLDOWN` 调整），窗口内快速抛错让上层自动回退 BM25 而不反复冲击模型，窗口结束后自动允许重试，成功即清除错误状态——修复了早期「一次瞬时失败终身禁用向量模型直到重启」的问题。

### 6. 单元测试与质量门禁

共 **80 个离线单元测试**（含真实 MCP stdio 子进程协议测试、OpenAI HTTP Mock、模型传 `confirmed=true` 自授权防护、跨实例/跨线程并发确认原子消费与幂等防重、向量磁盘缓存跨实例复用与语料失效重算、城市先验排序；以及 `tests/test_stability.py` 新增并发/故障注入与假确认回归测试：跨实例并发退款与开票唯一成功、看板写与聊天并发锁互斥、重置防会话复活、`plan` 局部合并不覆盖历史、LLM 503/连接错误退避重试、400/读超时不重试、熔断快速失败与 bypass 探活恢复、FC 第 2 轮失败保留工具结果收尾、**假确认话术拦截纠正/诚实替换兜底、FC 流式增量与最终文本逐字一致**、向量模型并发单次初始化、编码器冷却自愈、WAL 与摘要列查询不解析 JSON、API 超长输入 422）。

**本地配置与测试隔离**：通过页面开启的真实大模型配置会持久化在被 git 忽略的 `config/assistant_llm.local.json`；单测通过 `TP_RUNTIME_CONFIG` 环境变量（显式 `RuntimeStore(path=...)` 优先于环境变量）配合 `tests/offline_env.py` 统一指向独立临时配置并强制离线默认——即使本机已开启真实 LLM，跑单测也不会误发外部模型请求、消耗真实额度或污染本地配置文件。本地门禁：`ruff check src tests`、`ruff format --check src tests`、`python scripts/validate_datasets.py`、`python -m unittest discover -s tests`，GitHub Actions 在 Python 3.12/3.13 上全部执行通过。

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

### 运行单元测试（80 个离线单测）

```bash
pip install -e ".[dev]"
ruff check src tests
ruff format --check src tests
python -m unittest discover -s tests -v
```

## 多轮对话与客服模块（travel_assistant，本地可运行）

本仓库还包含独立原创编写的对话客服模块 `src/travel_assistant/`（MIT，默认离线规则与 BM25 检索可完整运行，不依赖任何第三方课程代码，另支持可选的 Function Calling / MCP / Hybrid RAG 增强）：

- **四类意图分流与多轮记忆**：日常交流、知识问答、业务办理（任务流）、行程规划；会话状态与执行轨迹持久化在本地 SQLite。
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
