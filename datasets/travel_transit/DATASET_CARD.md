# travel_transit 重点城市公共交通静态数据集说明

## 覆盖范围与文件
- `transit_lines.jsonl`：29 个重点城市（北京、上海、广州、深圳、成都、杭州、西安、重庆、苏州、武汉、南京、天津、长沙、青岛、郑州、厦门、昆明、沈阳、大连、济南、合肥、福州、哈尔滨、无锡、宁波、佛山、东莞、南宁、南昌）的公共交通线路方向/线站记录。
- `transit_stops.jsonl`：对应停靠站点（含顺序号 `seq`、站名、经纬度（若有）、分站点首末班（若有））。
- `transit_lines_wikipedia.jsonl` / `transit_stops_wikipedia.jsonl`：维基百科来源的中间独立文件，合并后每条记录仍带各自的 `license` 与 `attribution_text`。
- `build_report.json`：记录行数、覆盖城市、首末班/票价覆盖量、SHA-256 哈希、许可与构建注意事项。

## 最终合并统计（v1.0.0）
- 线路方向记录 **2,574** 条（`beijing_official_gov_open` 2,313、`wikidata_cc0_qlever` 103、`wikipedia_cc_by_sa_4_0` 158），停靠站点记录 **66,195** 条，覆盖 **29** 座重点城市。
- 线路级首末班时刻非空 **105** 条（另北京轨道分站点首末班保存在 `transit_stops` 行内），票价说明非空 **2,434** 条；未公开字段全部保留 `null`。
- 带公开 GCJ-02 站点坐标的记录来自 Wikidata 缓存的 10 城地铁线（用于地图静态折线与周边站点距离参考）；北京官方表与维基百科线路无公开站点坐标，前端自动展示静态线表并引导按需换乘。

## 三类公开来源与许可（逐条记录 `license` 字段）
1. **北京市交通委员会出行数据下载（政府开放数据，无条件开放）**
   - 页面与直链：`https://service.jtw.beijing.gov.cn/cxsjxz/`，包含 `公交线路信息.xlsx`、`公交站点信息.xlsx`（58,697 行站点明细 → 1,165 个公交方向记录）、`轨道线路信息.xlsx`、`轨道站点信息.xlsx`（1,079 个车站方向记录，含逐站首班车/末班车 Excel 小数时刻转换）。
   - 票价依据：京发改〔2014〕2526 号（公交 10km 内 2 元，之后每 5km 加 1 元；地铁 6km 内 3 元分段计价），附官方链接：
     - `https://fgw.beijing.gov.cn/fgwzwgk/2024zcwj/bwqtwj/201912/t20191226_3725389.htm`
     - `https://www.beijing.gov.cn/fwcj/jiage/jtfw1/65c1e87611a82834a8639630.html`
   - **字段缺失如实标 null**：北京公交官方开放表只有线路名、方向代码与站点顺序，**不含首末班时间和站点经纬度**，因此公交 `first_time` / `last_time` / 站点 `lat` / `lng` 一律为 `null`，由 `timetable_note` 明确指引地图按需换乘核实。
2. **Wikidata（CC0-1.0，经 QLever SPARQL）**
   - 覆盖已本地缓存查询结果的 10 个城市（天津、上海、重庆、沈阳、大连、哈尔滨、南京、无锡、苏州、杭州）的地铁线路与车站拓扑。
   - 站序由同线相邻站关系（`P197`）图遍历恢复（谓词实测核实：`P81`=所在线路、`P197`=相邻车站），标签经 OpenCC（Apache-2.0）繁转简，WGS-84 坐标统一转 **GCJ-02** 后入库（用于前端地图叠加与周边站点距离提示）。
   - Wikidata 不含首末班与票价，相关字段保持 `null`。
3. **中文维基百科轨道交通公开条目（CC BY-SA 4.0）**
   - 其余 18 城通过 `api.wikimedia.org` 官方 Core REST API 读取中文维基百科城市轨道交通概览与线路条目（CC BY-SA 4.0）补充。
   - 提取线路名、车站表（剔除「规划中/暂缓开通/建设中」等未开通行）、概览首末班表（支持 colspan/rowspan 展开）与原文票价段落（逐字片段 ≤160 字，未找到则 `null`）。
   - **CC BY-SA 4.0 合规**：每条记录附 `source_url`、`attribution_text`、`license="CC BY-SA 4.0"` 与 `license_url`，不与 CC0 `travel_cities` 数据集混存；维基来源线路无公开站点坐标，坐标字段保留 `null` 且不做距离推算。

## 为什么不把地图 API 结果批量写入本库
- 腾讯位置服务协议禁止将交互查询结果封装成自有数据服务、批量遍历抓取或建立衍生数据库。因此本静态库只收录上述开放许可/无条件开放的公开数据。
- **按需公交换乘**通过前端 `TMap.service.Transit`（或后端配置了 `TMAP_WEB_KEY` 时的 WebService 代理，结果仅在内存缓存 15 分钟）实时查询，展示首末班、票价（分→元）、上下车站与经停站，**不永久落库**。

## 数据关联方式

- `transit_lines.jsonl` 与 `transit_stops.jsonl` 通过线路标识字段关联（停靠站点按 `seq` 排序）；若使用维基百科中间文件 `*_wikipedia.jsonl`，其每条记录同样带有 `license` 与 `attribution_text`。
- 展示线路或站点时请读取该条记录的 `source`、`license` 与 `attribution_text`；`null` 字段表示来源未公开，切勿自行填入猜测值。
