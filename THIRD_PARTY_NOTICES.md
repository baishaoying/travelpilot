# 第三方数据许可与署名声明

本仓库仅包含下列开放数据源与原创整理数据。各数据目录内的 `DATASET_CARD.md` 与数据文件中的许可字段是本声明的具体落地；再分发时请一并保留。

## 1. Wikidata（CC0 1.0）

- 用途：`datasets/travel_cities/` 的 POI 名称、类型、坐标与属性，城市行政层级标签，以及 `datasets/travel_transit/` 部分城市地铁拓扑。
- 许可：[CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/)，来源 https://www.wikidata.org/ （经 QLever SPARQL 公共端点 `https://qlever.dev/api/wikidata` 查询）。坐标由原始 WGS-84 转为 GCJ-02 属于本地坐标变换处理。

## 2. modood/Administrative-divisions-of-China（WTFPL）与 OpenCC（Apache-2.0）

- **行政区划名称与编码**：来自 https://github.com/modood/Administrative-divisions-of-China （许可证 WTFPL），上游整理自国家统计局公开统计用区划代码。
- **简繁转换字典（OpenCC）**：使用 `TSCharacters` / `TSPhrases` 字典做繁体标签转简体，遵循 [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)（© OpenCC Contributors，https://github.com/BYVoid/OpenCC ）；仅使用字典数据，未修改 OpenCC 软件本体。

## 3. Meteostat（CC BY 4.0）

- 用途：`datasets/travel_cities/` 的 2010–2024 逐月历史气候均值。
- 来源：https://meteostat.net/ （`stations.parquet` 与 `monthly.parquet`），站点观测与模型填补混合数据。
- 许可：[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，署名对象为 Meteostat 及原始气象数据提供方（如 NOAA、DWD、MET Norway、GHCN 等）。气候均值由本仓库筛选 12 个月均具备足够年份数据的站点、对城市 120km 内最多 3 个最近合格站做反距离平方加权计算得出，属于对上游数据的汇总加工，非实时天气预报。

## 4. 维基导游与中文维基百科（CC BY-SA 4.0）

- **维基导游中文库**（`datasets/travel_public_notes/`，1,473 条）：提取自维基媒体官方 dump `zhwikivoyage-latest-pages-articles.xml.bz2`（https://dumps.wikimedia.org/ ）。每条记录保留 `source_url`（原文链接字段 `url`）、`attribution_text`、`license="CC BY-SA 4.0"` 与 `license_url`。许可见 https://creativecommons.org/licenses/by-sa/4.0/ 。
- **中文维基百科轨道交通条目**（`datasets/travel_transit/`）：通过 `api.wikimedia.org` 官方 Core REST API 读取，提取线路/车站表及票价短摘录（≤160 字），逐条附 `source_url`、`attribution_text` 与 `license_url`。
- **相同方式共享范围**：CC BY-SA 4.0 适用于上述记录及其改编版；将其整合进本仓库不改变其他独立文件（如 CC0 城市表、CC0 时令建议、CC BY 4.0 数据）各自的许可。

## 5. 政府开放数据、政务公告与新闻元数据

- **北京市交通委员会出行数据下载**（`datasets/travel_transit/`）：北京市交通委“无条件开放”公共交通数据，来源页 `https://service.jtw.beijing.gov.cn/cxsjxz/` ；票价说明引用《关于调整本市公共交通价格有关事项的通知》（京发改〔2014〕2526 号）公开政策原文链接。转载时请保留来源说明。
- **文旅部门官方公告摘要**（14 条）：来自北京、四川、重庆、广州文旅部门官网公开通知公告栏目，仅保留事实摘要与逐字核验的短句引用（附发布日期、发布机关说明与原文链接）。请在使用时注明发布机关并核对原文时效。
- **新闻元数据**（27 条）：只收录标题、发布日期与原文 URL（来自中新网、人民网公开 RSS 与新华网旅游频道公开页面元数据），**未收录新闻正文**；文章正文版权归原媒体所有。

## 6. ChinaTravel Query Dataset（CC BY 4.0）

- 数据集：LAMDA-NeSy / ChinaTravel（`easy.csv`、`medium.csv`、`human.csv` 子集）。
- 许可：[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。
- 链接：Hugging Face https://huggingface.co/datasets/LAMDA-NeSy/ChinaTravel ；代码仓库 https://github.com/LAMDA-NeSy/ChinaTravel ；论文 https://openreview.net/forum?id=0YRVlxY9BH 。
- 修改说明：未修改 CSV 数据行内容，仅将 README frontmatter 的 `configs` 裁剪为实际随附的三个 split，并新增中文子集说明。

## 7. 原始时令建议（CC0 1.0）

`datasets/travel_weather/seasonal_tips.jsonl` 的 51 条时令旅游规则为本项目原创整理，以 CC0 1.0 提供，使用或商用无需署名，但建议标注来源仓库。
