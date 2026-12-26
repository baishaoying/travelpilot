"""FastAPI service exposing the original multi-turn travel assistant."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from travel_assistant.dialogue import DialogueEngine
from travel_assistant.llm import chat_completion
from travel_assistant.runtime import get_runtime
from travel_assistant.web_search import search_web

HERE = Path(__file__).resolve().parent

app = FastAPI(title="TravelPilot 旅途小助手（原创对话引擎）", version="0.2.1")

_engine: DialogueEngine | None = None


def get_engine() -> DialogueEngine:
    global _engine
    if _engine is None:
        _engine = DialogueEngine()
    return _engine


class ChatBody(BaseModel):
    session_id: str = Field(default="web_default", max_length=64)
    text: str = Field(default="", max_length=2000)


class SessionBody(BaseModel):
    session_id: str = Field(default="web_default", max_length=64)


class SpotActionBody(BaseModel):
    session_id: str = Field(default="web_default", max_length=64)
    day_number: int
    spot_name: str = Field(max_length=200)
    lock: bool = False


class SettingsBody(BaseModel):
    llm_enabled: bool | None = None
    api_key: str | None = None
    base_url: str | None = None
    model: str | None = None
    search_enabled: bool | None = None
    search_timeout: float | None = None
    agent_mode: str | None = None
    hybrid_search_enabled: bool | None = None
    clear_api_key: bool = False


class TestLlmBody(BaseModel):
    base_url: str | None = None
    model: str | None = None
    api_key: str | None = None


class PlanDateBody(BaseModel):
    session_id: str = Field(default="web_default", max_length=64)
    start_date: str = Field(max_length=32)


class PlanSessionBody(BaseModel):
    session_id: str = Field(default="web_default", max_length=64)


class RainyBody(BaseModel):
    session_id: str = Field(default="web_default", max_length=64)
    day_number: int | None = None


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(HERE / "web" / "index.html")


@app.get("/api/health")
def health() -> dict:
    rt = get_runtime().public_dict()
    return {
        "status": "ok",
        "llm_enabled": rt["llm_ready"],
        "llm_switch_on": rt["llm_enabled"],
        "search_enabled": rt["search_enabled"],
        "engine": "travel_assistant",
    }


@app.get("/api/bootstrap")
def bootstrap() -> dict:
    eng = get_engine()
    return {
        "orders": eng.storage.list_orders(),
        "llm_enabled": get_runtime().llm_ready(),
        "search_enabled": get_runtime().snapshot().search_enabled,
        "engine": "travel_assistant（独立重写 · MIT）",
    }


@app.get("/api/settings")
def read_settings() -> dict:
    return get_runtime().public_dict()


@app.post("/api/settings")
def update_settings(body: SettingsBody) -> dict:
    get_runtime().update(
        llm_enabled=body.llm_enabled,
        api_key=body.api_key,
        base_url=body.base_url,
        model=body.model,
        search_enabled=body.search_enabled,
        search_timeout=body.search_timeout,
        agent_mode=body.agent_mode,
        hybrid_search_enabled=body.hybrid_search_enabled,
        clear_api_key=body.clear_api_key,
    )
    from travel_assistant.llm import reset_llm_circuit_breakers

    reset_llm_circuit_breakers()
    return get_runtime().public_dict()


@app.post("/api/settings/test-llm")
def test_llm(body: TestLlmBody) -> dict:
    import time

    cfg = get_runtime().snapshot()
    base = (body.base_url or cfg.base_url).strip().rstrip("/")
    model = (body.model or cfg.model).strip()
    api_key = (body.api_key or "").strip() or cfg.api_key
    t0 = time.perf_counter()
    reply = chat_completion(
        "你是测试助手，请直接简短回复连接正常。",
        "请回复：连接正常",
        timeout=40.0,
        api_key=api_key,
        base_url=base,
        model=model,
        bypass_circuit=True,
    )
    ms = round((time.perf_counter() - t0) * 1000)
    if reply:
        return {
            "ok": True,
            "message": f"连接成功（{ms} ms），模型回复：{reply[:80]}",
            "latency_ms": ms,
        }
    return {
        "ok": False,
        "message": f"连接未成功（耗时 {ms} ms）：请检查接入地址、API Key、模型名或网络代理（思考型模型首次响应较慢时可重试）。",
        "latency_ms": ms,
    }


@app.post("/api/settings/test-search")
def test_search() -> dict:
    import time

    t0 = time.perf_counter()
    try:
        hits = search_web("成都旅游攻略", limit=3, timeout=get_runtime().snapshot().search_timeout)
        ms = round((time.perf_counter() - t0) * 1000)
        return {
            "ok": bool(hits),
            "count": len(hits),
            "titles": [h["title"] for h in hits[:3]],
            "message": f"联网检索成功（{ms} ms），获取到 {len(hits)} 条网页结果"
            if hits
            else "未解析到网页结果",
            "latency_ms": ms,
        }
    except Exception as exc:
        return {
            "ok": False,
            "message": f"联网检索失败：{type(exc).__name__}（请检查网络或稍后重试）",
        }


@app.post("/api/chat")
def chat(body: ChatBody) -> dict:
    sid = (body.session_id or "").strip() or "web_default"
    try:
        return get_engine().handle(sid, body.text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/chat/stream")
def chat_stream(body: ChatBody) -> StreamingResponse:
    sid = (body.session_id or "").strip() or "web_default"
    if not (body.text or "").strip():
        raise HTTPException(status_code=400, detail="消息内容不能为空")

    def sse_lines():
        for ev in get_engine().handle_stream(sid, body.text):
            yield f"data: {json.dumps(ev, ensure_ascii=False, default=str)}\n\n"

    return StreamingResponse(
        sse_lines(),
        media_type="text/event-stream; charset=utf-8",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/sessions")
def list_sessions() -> dict:
    return {"sessions": get_engine().storage.list_sessions()}


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str) -> dict:
    detail = get_engine().storage.session_detail(session_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="会话不存在或已被删除")
    return detail


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str) -> dict:
    get_engine().reset(session_id)
    return {"status": "ok", "deleted": session_id}


@app.post("/api/session/reset")
def reset_session(body: SessionBody) -> dict:
    get_engine().reset(body.session_id)
    return {"status": "ok"}


@app.post("/api/plan/replace")
def plan_replace(body: SpotActionBody) -> dict:
    from travel_planning import replace_spot_in_plan

    eng = get_engine()
    with eng.session_lock(body.session_id):
        ctx = eng.storage.load_session(body.session_id)
        if not ctx.plan or ctx.plan.get("status") != "ok":
            raise HTTPException(status_code=400, detail="当前还没有可调整的行程，请先生成行程。")
        try:
            new_plan = replace_spot_in_plan(
                ctx.plan,
                body.day_number,
                body.spot_name,
                ctx.plan.get("request") or {},
                allow_network=False,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        eng.storage.update_session_plan(body.session_id, new_plan)
    le = new_plan.get("last_edit") or {}
    text = (
        f"已在行程看板完成单点替换：第 {le.get('day', body.day_number)} 天「{le.get('from', body.spot_name)}」"
        f"换为「{le.get('to', '')}」，其余未调整点位保持不变。"
    )
    return {"plan": new_plan, "text": text}


@app.post("/api/plan/lock")
def plan_lock(body: SpotActionBody) -> dict:
    from travel_planning import TripRequest, plan_trip

    eng = get_engine()
    with eng.session_lock(body.session_id):
        ctx = eng.storage.load_session(body.session_id)
        if not ctx.plan or ctx.plan.get("status") != "ok":
            raise HTTPException(status_code=400, detail="当前还没有可调整的行程，请先生成行程。")
        req = dict(ctx.plan.get("request") or {})
        locked = list(req.get("locked_spots") or [])
        locked_days = dict(req.get("locked_days") or {})
        if body.lock:
            if body.spot_name not in locked:
                locked.append(body.spot_name)
            locked_days[body.spot_name] = int(body.day_number)
        else:
            locked = [n for n in locked if n != body.spot_name]
            locked_days.pop(body.spot_name, None)
        req["locked_spots"] = locked
        req["locked_days"] = locked_days
        try:
            new_plan = plan_trip(TripRequest.model_validate(req), allow_network=False)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        eng.storage.update_session_plan(body.session_id, new_plan)
    verb = "锁定" if body.lock else "解锁"
    text = f"已在行程看板{verb}「{body.spot_name}」，并重新核算了后续安排（当前锁定：{('、'.join(locked)) or '无'}）。"
    return {"plan": new_plan, "text": text}


def _load_ok_plan(session_id: str) -> dict:
    ctx = get_engine().storage.load_session(session_id)
    if not ctx.plan or ctx.plan.get("status") != "ok":
        raise HTTPException(status_code=400, detail="当前还没有可调整的行程，请先生成行程。")
    return ctx.plan


def _save_session_plan(session_id: str, plan: dict) -> None:
    get_engine().update_plan(session_id, plan)


@app.post("/api/plan/date")
def plan_date(body: PlanDateBody) -> dict:
    from travel_assistant.plan_tools import set_plan_date, weather_mode_label

    cur = _load_ok_plan(body.session_id)
    allow_net = get_runtime().snapshot().search_enabled
    try:
        new_plan = set_plan_date(cur, body.start_date, allow_network=allow_net)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _save_session_plan(body.session_id, new_plan)
    text = (
        f"出发日期已调整为 **{body.start_date}**，行程与每日天气已重新排定。\n"
        f"当前天气依据：{weather_mode_label(new_plan)}"
        + (
            ""
            if allow_net
            else "（顶部「联网搜索」开关关闭，未联网拉取实时预报；开启后选择 15 天内日期可获取实时预报）"
        )
    )
    return {"plan": new_plan, "text": text}


@app.post("/api/plan/weather")
def plan_weather(body: PlanSessionBody) -> dict:
    from travel_assistant.plan_tools import refresh_plan_weather, weather_mode_label

    cur = _load_ok_plan(body.session_id)
    allow_net = get_runtime().snapshot().search_enabled
    new_plan = refresh_plan_weather(cur, allow_network=allow_net)
    _save_session_plan(body.session_id, new_plan)
    text = (
        f"已刷新天气信息：{weather_mode_label(new_plan)}。\n"
        + ((new_plan.get("weather") or {}).get("summary_text") or "")
        + ("" if allow_net else "\n提示：联网搜索开关当前关闭，本次仅使用本地历史气候均值。")
    )
    return {"plan": new_plan, "text": text}


@app.post("/api/plan/rainy")
def plan_rainy(body: RainyBody) -> dict:
    from travel_assistant.plan_tools import rainy_indoor_swap

    cur = _load_ok_plan(body.session_id)
    try:
        new_plan, swapped = rainy_indoor_swap(cur, body.day_number)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not swapped:
        scope = f"第 {body.day_number} 天" if body.day_number else "全部天数"
        text = f"{scope}的户外点位已全部为室内、已锁定或无合适可替换的室内点位，行程保持不变。"
        return {"plan": cur, "text": text, "swapped": []}
    _save_session_plan(body.session_id, new_plan)
    lines = "\n".join(f"- 第 {s['day']} 天：{s['from']} → **{s['to']}**" for s in swapped)
    text = (
        f"已完成「雨天换室内」调整（共替换 {len(swapped)} 个未锁定户外点位）：\n{lines}\n"
        "已锁定景点保持不变，时间轴与预算已重新核算。"
    )
    return {"plan": new_plan, "text": text, "swapped": swapped}


@app.get("/api/plan/export")
def plan_export(session_id: str, fmt: str = "md") -> Response:
    from travel_assistant.plan_tools import content_disposition, export_response_meta

    cur = _load_ok_plan(session_id)
    try:
        fname, media_type, content = export_response_meta(cur, fmt.lower())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return Response(
        content=content.encode("utf-8"),
        media_type=media_type,
        headers={"Content-Disposition": content_disposition(fname)},
    )
