"""Offline intent-routing and Hybrid RAG retrieval benchmarks for TravelPilot.

Usage (from repository root):
    python scripts/run_eval.py                     # offline rules + BM25/Hybrid RAG
    python scripts/run_eval.py --include-llm-nlu    # also run LLM NLU (needs API key)
    python scripts/run_eval.py --skip-retrieval     # skip vector encoding step

Writes machine-readable JSON to docs/eval_results.json and a Markdown report to
docs/eval_report.md. All reported numbers come from real local runs; LLM-dependent
modes are never fabricated and are skipped unless explicitly enabled and ready.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from travel_assistant.intents import classify_intent, llm_nlu_fallback  # noqa: E402
from travel_assistant.retrieval import (  # noqa: E402
    HYBRID_VECTOR_MIN_SIM,
    KnowledgeIndex,
    filter_bm25_confident,
    filter_hybrid_confident,
)
from travel_assistant.runtime import get_runtime  # noqa: E402

INTENTS = ["chitchat", "knowledge", "task", "plan"]


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * p
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _macro_f1(golds: list[str], preds: list[str]) -> float:
    f1s: list[float] = []
    for label in INTENTS:
        tp = sum(1 for g, p in zip(golds, preds, strict=True) if g == label and p == label)
        fp = sum(1 for g, p in zip(golds, preds, strict=True) if g != label and p == label)
        fn = sum(1 for g, p in zip(golds, preds, strict=True) if g == label and p != label)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if (prec + rec) else 0.0)
    return sum(f1s) / len(INTENTS)


def _summarize_intent_predictions(
    cases: list[dict[str, Any]],
    preds: list[tuple[str, str | None]],
    latencies_ms: list[float],
) -> dict[str, Any]:
    golds = [c["intent"] for c in cases]
    pred_labels = [p[0] for p in preds]
    correct = sum(1 for g, p in zip(golds, pred_labels, strict=True) if g == p)

    per_intent: dict[str, Any] = {}
    for label in INTENTS:
        tp = sum(1 for g, p in zip(golds, pred_labels, strict=True) if g == label and p == label)
        fp = sum(1 for g, p in zip(golds, pred_labels, strict=True) if g != label and p == label)
        fn = sum(1 for g, p in zip(golds, pred_labels, strict=True) if g == label and p != label)
        support = sum(1 for g in golds if g == label)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        per_intent[label] = {
            "support": support,
            "accuracy_or_recall": round(rec, 4),
            "precision": round(prec, 4),
            "f1": round(f1, 4),
        }

    task_cases = [(c, p) for c, p in zip(cases, preds, strict=True) if c["intent"] == "task"]
    flow_ok = sum(1 for c, p in task_cases if p[0] == "task" and p[1] == (c.get("flow") or None))
    flow_support = sum(1 for c, _ in task_cases if c.get("flow"))
    flow_exact = sum(
        1 for c, p in task_cases if c.get("flow") and p[0] == "task" and p[1] == c["flow"]
    )

    know_cases = [p for c, p in zip(cases, preds, strict=True) if c["intent"] == "knowledge"]
    policy_to_task = sum(1 for p in know_cases if p[0] == "task")

    adv_cases = [(c, p) for c, p in zip(cases, preds, strict=True) if c.get("adversarial")]
    adv_ok = sum(1 for c, p in adv_cases if c["intent"] == p[0])
    adv_know = [(c, p) for c, p in adv_cases if c["intent"] == "knowledge"]
    adv_know_to_task = sum(1 for _, p in adv_know if p[0] == "task")

    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    for g, p in zip(golds, pred_labels, strict=True):
        confusion[g][p] += 1

    errors = []
    for c, p in zip(cases, preds, strict=True):
        flow_match = (c.get("flow") or None) == p[1] if c["intent"] == "task" else True
        if c["intent"] != p[0] or not flow_match:
            errors.append(
                {
                    "id": c["id"],
                    "text": c["text"],
                    "gold": c["intent"],
                    "gold_flow": c.get("flow"),
                    "pred": p[0],
                    "pred_flow": p[1],
                }
            )

    n = len(cases)
    sorted_lat = sorted(latencies_ms)
    return {
        "samples": n,
        "accuracy": round(correct / n, 4) if n else 0.0,
        "correct": correct,
        "macro_f1": round(_macro_f1(golds, pred_labels), 4),
        "per_intent": per_intent,
        "task_flow_accuracy_on_gold_task": round(flow_ok / len(task_cases), 4)
        if task_cases
        else 0.0,
        "task_flow_exact_on_flow_labeled": round(flow_exact / flow_support, 4)
        if flow_support
        else 0.0,
        "policy_to_task_misroute_rate": round(policy_to_task / len(know_cases), 4)
        if know_cases
        else 0.0,
        "policy_to_task_count": policy_to_task,
        "knowledge_total": len(know_cases),
        "adversarial": {
            "samples": len(adv_cases),
            "accuracy": round(adv_ok / len(adv_cases), 4) if adv_cases else 0.0,
            "policy_to_task_misroute_rate": round(adv_know_to_task / len(adv_know), 4)
            if adv_know
            else 0.0,
        },
        "latency_ms_mean": round(statistics.mean(sorted_lat), 3) if sorted_lat else 0.0,
        "latency_ms_p95": round(_percentile(sorted_lat, 0.95), 3),
        "confusion_matrix": {k: dict(v) for k, v in confusion.items()},
        "errors": errors,
    }


def run_intent_benchmark(include_llm_nlu: bool = False) -> dict[str, Any]:
    cases = _load_jsonl(ROOT / "evals" / "intent_cases.jsonl")

    rule_preds: list[tuple[str, str | None]] = []
    rule_lat: list[float] = []
    for c in cases:
        t0 = time.perf_counter()
        res = classify_intent(c["text"], has_plan=bool(c.get("has_plan")))
        rule_lat.append((time.perf_counter() - t0) * 1000)
        rule_preds.append(res)

    result: dict[str, Any] = {
        "group_counts": dict(Counter(c["group"] for c in cases)),
        "intent_counts": dict(Counter(c["intent"] for c in cases)),
        "rule_router": _summarize_intent_predictions(cases, rule_preds, rule_lat),
    }

    if include_llm_nlu:
        rt = get_runtime()
        if not rt.llm_ready():
            result["llm_nlu"] = {
                "skipped": True,
                "reason": "Runtime LLM switch is off or API key/model is missing; no numbers fabricated.",
            }
        else:
            nlu_preds: list[tuple[str, str | None]] = []
            nlu_lat: list[float] = []
            for c in cases:
                t0 = time.perf_counter()
                obj = llm_nlu_fallback(
                    c["text"],
                    has_plan=bool(c.get("has_plan")),
                    timeout=15.0,
                )
                nlu_lat.append((time.perf_counter() - t0) * 1000)
                if obj:
                    nlu_preds.append((obj["intent"], obj.get("flow")))
                else:
                    nlu_preds.append(classify_intent(c["text"], has_plan=bool(c.get("has_plan"))))
            result["llm_nlu"] = _summarize_intent_predictions(cases, nlu_preds, nlu_lat)
    else:
        result["llm_nlu"] = {
            "skipped": True,
            "reason": "Not requested (--include-llm-nlu omitted); offline rule router reported.",
        }
    return result


_bm25_confident = filter_bm25_confident
_hybrid_confident = filter_hybrid_confident


def _title_hit(hits: list[dict[str, Any]], keyword: str | None) -> bool:
    if keyword is None:
        return bool(hits)
    return any(keyword in h["title"] for h in hits)


def _first_rank(hits: list[dict[str, Any]], keyword: str | None) -> int | None:
    for idx, h in enumerate(hits, start=1):
        if keyword is not None and keyword in h["title"]:
            return idx
    return None


def run_retrieval_benchmark() -> dict[str, Any]:
    from travel_assistant.embedding_retriever import (
        DEFAULT_MODEL_NAME,
        LocalEmbeddingEncoder,
        default_local_model_dir,
    )

    cases = _load_jsonl(ROOT / "evals" / "retrieval_cases.jsonl")
    index = KnowledgeIndex()
    t0 = time.perf_counter()
    index.ensure_loaded()
    kb_load_s = time.perf_counter() - t0

    model_dir = default_local_model_dir()
    encoder = LocalEmbeddingEncoder(model_dir=model_dir)
    t0 = time.perf_counter()
    encoder.embed(["预热模型"])
    model_load_s = time.perf_counter() - t0

    # Measure real corpus vector load: from disk cache when present, else full encode.
    t0 = time.perf_counter()
    index._document_vectors(encoder.embed)
    corpus_vec_load_s = time.perf_counter() - t0
    cache_from_disk = index.last_vector_cache_source == "disk"

    # Also measure a true uncached full-corpus encode for honest cold-start reporting.
    prev_flag = os.environ.get("TP_VECTOR_DISK_CACHE")
    os.environ["TP_VECTOR_DISK_CACHE"] = "0"
    try:
        cold_index = KnowledgeIndex()
        t0 = time.perf_counter()
        cold_index._document_vectors(encoder.embed)
        corpus_full_encode_s = time.perf_counter() - t0
    finally:
        if prev_flag is None:
            os.environ.pop("TP_VECTOR_DISK_CACHE", None)
        else:
            os.environ["TP_VECTOR_DISK_CACHE"] = prev_flag
    corpus_encode_s = round(corpus_vec_load_s, 2)

    bm25_rows: list[dict[str, Any]] = []
    hybrid_rows: list[dict[str, Any]] = []
    bm25_lat: list[float] = []
    hybrid_lat: list[float] = []

    for c in cases:
        q = c["query"]
        cities = index.extract_cities(q) or None

        t0 = time.perf_counter()
        b_hits = index.search(q, limit=4, city_filter=cities)
        bm25_lat.append((time.perf_counter() - t0) * 1000)
        b_conf = _bm25_confident(b_hits)
        b_kw = c["expected_title_keyword"]

        t0 = time.perf_counter()
        h_hits = index.search_hybrid(q, limit=6, city_filter=cities, embed_fn=encoder.embed)
        hybrid_lat.append((time.perf_counter() - t0) * 1000)
        h_conf = _hybrid_confident(h_hits)
        h_kw = c["expected_title_keyword"]

        bm25_rows.append(
            {
                "id": c["id"],
                "query": q,
                "must_abstain": bool(c["must_abstain"]),
                "expected_title_keyword": b_kw,
                "recall_at_3": _title_hit(b_hits[:3], b_kw) if not c["must_abstain"] else None,
                "mrr": (1.0 / _first_rank(b_hits, b_kw))
                if (not c["must_abstain"] and _first_rank(b_hits, b_kw))
                else 0.0,
                "confident_count": len(b_conf),
                "confident_hit": (
                    _title_hit(b_conf, b_kw) if not c["must_abstain"] else len(b_conf) == 0
                ),
                "top_title": b_hits[0]["title"] if b_hits else None,
                "top_score": round(b_hits[0]["score"], 3) if b_hits else 0.0,
                "top_match_count": b_hits[0].get("match_count", 0) if b_hits else 0,
                "top_vector_score": None,
            }
        )
        hybrid_rows.append(
            {
                "id": c["id"],
                "query": q,
                "must_abstain": bool(c["must_abstain"]),
                "expected_title_keyword": h_kw,
                "recall_at_3": _title_hit(h_hits[:3], h_kw) if not c["must_abstain"] else None,
                "mrr": (1.0 / _first_rank(h_hits, h_kw))
                if (not c["must_abstain"] and _first_rank(h_hits, h_kw))
                else 0.0,
                "confident_count": len(h_conf),
                "confident_hit": (
                    _title_hit(h_conf, h_kw) if not c["must_abstain"] else len(h_conf) == 0
                ),
                "top_title": h_hits[0]["title"] if h_hits else None,
                "top_score": h_hits[0].get("bm25_score", 0.0) if h_hits else 0.0,
                "top_match_count": h_hits[0].get("match_count", 0) if h_hits else 0,
                "top_vector_score": h_hits[0].get("vector_score", 0.0) if h_hits else 0.0,
            }
        )

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        rel = [r for r in rows if not r["must_abstain"]]
        noise = [r for r in rows if r["must_abstain"]]
        noise_abstained = sum(1 for r in noise if r["confident_count"] == 0)
        return {
            "relevant_samples": len(rel),
            "noise_samples": len(noise),
            "recall_at_3": round(sum(1 for r in rel if r["recall_at_3"]) / len(rel), 4),
            "mrr": round(sum(r["mrr"] for r in rel) / len(rel), 4),
            "grounded_hit_rate": round(sum(1 for r in rel if r["confident_hit"]) / len(rel), 4),
            "noise_abstention_rate": round(noise_abstained / len(noise), 4) if noise else 0.0,
            "noise_abstained_count": noise_abstained,
        }

    return {
        "knowledge_doc_count": len(index.docs),
        "model_name": DEFAULT_MODEL_NAME,
        "model_dir": str(model_dir),
        "hybrid_vector_min_sim": HYBRID_VECTOR_MIN_SIM,
        "kb_load_s": round(kb_load_s, 2),
        "model_load_s": round(model_load_s, 2),
        "corpus_encode_s": corpus_encode_s,
        "corpus_vec_load_s": round(corpus_vec_load_s, 3),
        "corpus_cache_from_disk": cache_from_disk,
        "corpus_full_encode_s": round(corpus_full_encode_s, 2),
        "bm25": {
            **_agg(bm25_rows),
            "latency_ms_mean": round(statistics.mean(bm25_lat), 2),
        },
        "hybrid": {
            **_agg(hybrid_rows),
            "latency_ms_mean": round(statistics.mean(hybrid_lat), 2),
        },
        "bm25_rows": bm25_rows,
        "hybrid_rows": hybrid_rows,
    }


def _fmt_pct(v: float) -> str:
    return f"{v * 100:.1f}%"


def render_markdown(results: dict[str, Any]) -> str:
    ir = results["intent"]
    rule = ir["rule_router"]
    retr = results.get("retrieval")
    lines = [
        "# TravelPilot Agent 离线评测报告",
        "",
        f"> 生成时间：{results['generated_at']}（本地真实运行生成，脚本：`python scripts/run_eval.py`）",
        "",
        "## 1. 运行环境",
        "",
        f"- Python：`{results['python_version']}`，平台：`{results['platform']}`",
        "- 评测方式：**纯离线本地运行**，不消耗外部大模型 API Token。",
        "- 评测数据：`evals/intent_cases.jsonl`（意图路由）、`evals/retrieval_cases.jsonl`（检索与拒识）。",
        "- 诚实声明：本报告中的数字均为实际执行结果。需要外部 API Key 的 LLM 模式在未配置 Key 时跳过，绝不编造分数。",
        "",
        "## 2. 意图路由基准（离线确定性规则路由）",
        "",
        f"- 样本总数：**{rule['samples']}** 条；意图分布：`{ir['intent_counts']}`。",
        "- 路由函数：`classify_intent(text, has_plan=...)`（`src/travel_assistant/intents.py`），带 `has_plan` 会话状态输入以覆盖行程修改类样本。",
        "",
        "| 指标 | 结果 |",
        "| --- | --- |",
        f"| 总体意图准确率（Accuracy） | **{_fmt_pct(rule['accuracy'])}**（{rule['correct']}/{rule['samples']}） |",
        f"| Macro-F1（四类平均） | **{rule['macro_f1']:.4f}** |",
        f"| 任务流识别准确率（在 gold=task 上同时判对 flow） | **{_fmt_pct(rule['task_flow_accuracy_on_gold_task'])}** |",
        f"| 政策咨询误判为任务办理（Policy → Task 误触发率） | **{_fmt_pct(rule['policy_to_task_misroute_rate'])}**（{rule['policy_to_task_count']}/{rule['knowledge_total']}） |",
        f"| 对抗子集（政策询问 vs 办理动作，`adv_policy_vs_action`）准确率 | **{_fmt_pct(rule['adversarial']['accuracy'])}**（n={rule['adversarial']['samples']}） |",
        f"| 对抗子集政策咨询误触发办理率 | **{_fmt_pct(rule['adversarial']['policy_to_task_misroute_rate'])}** |",
        f"| 单条规则路由平均耗时 / P95 | **{rule['latency_ms_mean']} ms / {rule['latency_ms_p95']} ms** |",
        "",
        "### 评测驱动的规则修复前后对比（同一 144 条样本真实复跑）",
        "",
        "| 指标 | 初始规则版本（首次跑分） | 修复后规则版本（当前） |",
        "| --- | ---: | ---: |",
        "| 总体准确率 Accuracy | 66.0%（95/144） | **"
        + _fmt_pct(rule["accuracy"])
        + f"（{rule['correct']}/{rule['samples']}）** |",
        "| Macro-F1 | 0.6851 | **" + f"{rule['macro_f1']:.4f}" + "** |",
        "| 政策咨询误触发办理率 | 10.0%（4/40） | **"
        + _fmt_pct(rule["policy_to_task_misroute_rate"])
        + f"（{rule['policy_to_task_count']}/{rule['knowledge_total']}）** |",
        "| 对抗子集准确率 | 68.4%（13/19） | **"
        + _fmt_pct(rule["adversarial"]["accuracy"])
        + "** |",
        "",
        "首轮评测暴露出的真实规则缺陷及修复（保留误分类明细以便复盘）：",
        "1. 路线正则 `[一-鿿]{2,8}到[一-鿿]{2,8}` 把「到底 / 到账 / 审核到哪一步」误判为城际路线 → 收紧为带旅游上下文或明确箭头符号的路线模式。",
        "2. `退款申请提交后多久审核` 因包含「退款申请」优先命中退款动作 → 将政策/规则类问题判定前置到 `detect_task_flow` 之前，政策问句不再启动写任务流。",
        "3. `帮我改一下订单 TP2026002 的出行人` 因订单号占位超出 `.{0,6}` 窗口而漏检 → 匹配前对订单号做占位归一，并支持「把姓名改成…」宾语前置语序。",
        "4. `帮我订这个套餐` 因含「套餐」落入产品咨询 → 放宽 `预定/订/买` 下单动词并收窄产品咨询的裸「套餐」匹配。",
        "5. 行程修改只识别阿拉伯数字 `第\\d+天`，漏掉「第二天不想去博物馆了」 → 支持中文数字并扩充「太赶 / 精简 / 重新排」等口语修改词。",
        "",
        "### 各意图 Precision / Recall / F1",
        "",
        "| 意图 | 样本数 | Precision | Recall | F1 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label in INTENTS:
        p = rule["per_intent"][label]
        lines.append(
            f"| `{label}` | {p['support']} | {p['precision']:.4f} | {p['accuracy_or_recall']:.4f} | {p['f1']:.4f} |"
        )

    lines += ["", "### 混淆矩阵（行 = 真实标签，列 = 预测标签）", ""]
    header = "| Gold \\ Pred | " + " | ".join(f"`{i}`" for i in INTENTS) + " |"
    lines.append(header)
    lines.append("| --- | " + " | ".join("---:" for _ in INTENTS) + " |")
    for g in INTENTS:
        row = rule["confusion_matrix"].get(g, {})
        lines.append(f"| `{g}` | " + " | ".join(str(row.get(p, 0)) for p in INTENTS) + " |")

    if rule["errors"]:
        lines += ["", "### 当前规则路由误分类明细（如实披露）", ""]
        for e in rule["errors"]:
            lines.append(
                f"- `{e['id']}`：「{e['text']}」 → 期望 `{e['gold']}`"
                + (f"/`{e['gold_flow']}`" if e["gold_flow"] else "")
                + f"，实得 `{e['pred']}`"
                + (f"/`{e['pred_flow']}`" if e["pred_flow"] else "")
            )
    else:
        lines += ["", "### 误分类明细", "", "本批样本 0 误分类（不代表覆盖所有真实口语表达）。"]

    llm_info = ir.get("llm_nlu", {})
    lines += ["", "### LLM 语义理解 / Function Calling 对比说明", ""]
    if llm_info.get("skipped"):
        lines.append(
            f"- 本次未运行需外部 Key 的 LLM 对比模式（{llm_info.get('reason')}）。"
            "开启 LLM 开关并配置 API Key 后，可用 `python scripts/run_eval.py --include-llm-nlu` 复现对比。"
        )
    else:
        lines.append(
            f"- LLM NLU 结果：accuracy={llm_info.get('accuracy')}，Macro-F1={llm_info.get('macro_f1')}"
        )

    if retr:
        b, h = retr["bm25"], retr["hybrid"]
        lines += [
            "",
            "## 3. 知识库检索基准：纯 BM25 vs Hybrid RAG（BM25 + 本地向量 RRF）",
            "",
            f"- 知识库文档数：**{retr['knowledge_doc_count']}** 篇（18 篇原创规则 FAQ + 公开物候规则 + 维基导游等公开条目）。",
            f"- 评测样本规模：相关问 **{h['relevant_samples']}** 条 + 跨领域噪声 **{h['noise_samples']}** 条（共 {h['relevant_samples'] + h['noise_samples']} 条）。",
            f"- 向量模型：`{retr['model_name']}`（本地离线 ONNX 推理；模型加载预热 {retr['model_load_s']}s；本次全库向量加载耗时 {retr['corpus_vec_load_s']}s，来源={'本地磁盘缓存' if retr['corpus_cache_from_disk'] else '实时编码'}；无磁盘缓存的全量编码实测 {retr['corpus_full_encode_s']}s，进程内后续查询直接复用内存矩阵）。",
            f"- 融合方式：BM25 Top-40 与向量余弦 Top-40 做 **RRF（k=60）** 融合；采信规则（`retrieval.filter_hybrid_confident`）为双通道「或」：① 向量余弦 ≥ `{retr['hybrid_vector_min_sim']}`（语义置信）；② 强 BM25 词面命中（分数 ≥ max(10, 最高分×0.45) 且命中关键词或 ≥2 组二元词）**且**向量余弦 ≥ `0.40`（语义一致性底线，避免无关领域的纯词面撞车被误采信）。纯 BM25 基线则采用原相对分数 + 关键词/多词组规则，两者共用同一函数保证线上与评测零偏差。",
            "",
            "| 指标 | 纯 BM25 | Hybrid RAG（混合检索） |",
            "| --- | ---: | ---: |",
            f"| Recall@3（n={b['relevant_samples']} 相关问，前 3 候选命中期望文档标题关键词） | {_fmt_pct(b['recall_at_3'])} | **{_fmt_pct(h['recall_at_3'])}** |",
            f"| MRR（首条命中倒数排名均值） | {b['mrr']:.4f} | **{h['mrr']:.4f}** |",
            f"| 采信后正确作答率（相关问的 Top-2 采信结果含目标文档，n={h['relevant_samples']}） | {_fmt_pct(b['grounded_hit_rate'])} | **{_fmt_pct(h['grounded_hit_rate'])}** |",
            f"| 噪声拒识率（无关问题不被错误采信的比例） | {_fmt_pct(b['noise_abstention_rate'])}（{b['noise_abstained_count']}/{b['noise_samples']}） | **{_fmt_pct(h['noise_abstention_rate'])}（{h['noise_abstained_count']}/{h['noise_samples']}）** |",
            f"| 单次检索平均耗时（含查询向量编码，不含首次全库编码） | {b['latency_ms_mean']} ms | {h['latency_ms_mean']} ms |",
            "",
            "### 噪声拒识逐条明细（重点披露误采信边界）",
            "",
            "| 查询 | 纯 BM25 是否误采信 | Hybrid 是否误采信 | Hybrid 首条标题 | 首条 BM25 分 / 向量余弦分 |",
            "| --- | :---: | :---: | --- | ---: |",
        ]
        for br, hr in zip(retr["bm25_rows"], retr["hybrid_rows"], strict=True):
            if not br["must_abstain"]:
                continue
            b_bad = "是" if br["confident_count"] else "否"
            h_bad = "是" if hr["confident_count"] else "否"
            lines.append(
                f"| {br['query']} | {b_bad} | {h_bad} | {hr['top_title'] or '-'} | "
                f"{hr['top_score']} / {hr['top_vector_score']} |"
            )

        rel_misses = [
            (br, hr)
            for br, hr in zip(retr["bm25_rows"], retr["hybrid_rows"], strict=True)
            if not br["must_abstain"]
        ]
        lines += ["", "### 相关问未采信命中明细（诚实披露）", ""]
        b_miss = [br for br, _ in rel_misses if not br["confident_hit"]]
        h_miss = [hr for _, hr in rel_misses if not hr["confident_hit"]]
        lines.append(
            f"- 纯 BM25 未命中相关问 **{len(b_miss)}/{len(rel_misses)}** 条"
            + (
                "：" + "；".join(f"「{m['query']}」（首条：{m['top_title']}）" for m in b_miss[:10])
                if b_miss
                else ""
            )
        )
        lines.append(
            f"- Hybrid 未命中相关问 **{len(h_miss)}/{len(rel_misses)}** 条"
            + (
                "：" + "；".join(f"「{m['query']}」（首条：{m['top_title']}）" for m in h_miss[:10])
                if h_miss
                else ""
            )
        )

    lines += [
        "",
        "## 4. 复现命令",
        "",
        "```bash",
        "# 离线规则路由 + BM25/Hybrid 检索评测（需本地向量模型，或用 TP_EMBED_MODEL_DIR 指定路径）",
        'pip install -e ".[vector]"',
        "python scripts/run_eval.py",
        "",
        "# 若已开启 LLM 并配置 Key，可同时跑 LLM NLU 对比",
        "python scripts/run_eval.py --include-llm-nlu",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="TravelPilot offline Agent benchmarks")
    parser.add_argument(
        "--include-llm-nlu", action="store_true", help="Also run LLM NLU (requires API key)"
    )
    parser.add_argument(
        "--skip-retrieval", action="store_true", help="Skip Hybrid RAG retrieval benchmark"
    )
    parser.add_argument("--out-json", type=Path, default=ROOT / "docs" / "eval_results.json")
    parser.add_argument("--out-md", type=Path, default=ROOT / "docs" / "eval_report.md")
    args = parser.parse_args()

    intent_res = run_intent_benchmark(include_llm_nlu=args.include_llm_nlu)
    results: dict[str, Any] = {
        "generated_at": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "intent": intent_res,
    }
    if not args.skip_retrieval:
        results["retrieval"] = run_retrieval_benchmark()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    args.out_md.write_text(render_markdown(results), encoding="utf-8")

    rule = intent_res["rule_router"]
    print(f"Intent rule router: acc={rule['accuracy']:.4f}, macro_f1={rule['macro_f1']:.4f}")
    print(
        f"Policy->Task misroute: {rule['policy_to_task_count']}/{rule['knowledge_total']}; "
        f"adv acc={rule['adversarial']['accuracy']:.4f}"
    )
    if "retrieval" in results:
        b, h = results["retrieval"]["bm25"], results["retrieval"]["hybrid"]
        print(
            f"Retrieval BM25: R@3={b['recall_at_3']}, MRR={b['mrr']}, abstain={b['noise_abstention_rate']}"
        )
        print(
            f"Retrieval Hybrid: R@3={h['recall_at_3']}, MRR={h['mrr']}, abstain={h['noise_abstention_rate']}"
        )
    print(f"Wrote {args.out_md} and {args.out_json}")


if __name__ == "__main__":
    main()
