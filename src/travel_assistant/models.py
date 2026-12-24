"""Core data structures for the dialogue state, task frames and chat replies."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

IntentKind = Literal["chitchat", "knowledge", "task", "plan"]
FlowKind = Literal[
    "order_query",
    "refund_apply",
    "product_consult",
    "order_create",
    "invoice_apply",
    "change_traveler",
]

FLOW_LABELS: dict[str, str] = {
    "order_query": "订单查询",
    "refund_apply": "退款申请",
    "product_consult": "产品咨询",
    "order_create": "套餐预订",
    "invoice_apply": "发票申请",
    "change_traveler": "修改出行人",
}

INTENT_LABELS: dict[str, str] = {
    "chitchat": "日常交流",
    "knowledge": "知识问答",
    "task": "业务办理",
    "plan": "行程规划",
}


@dataclass
class TaskFrame:
    """One active business task and its collected slot values."""

    flow: str
    slots: dict[str, Any] = field(default_factory=dict)
    awaiting_confirm: bool = False
    context_note: str = ""

    def label(self) -> str:
        return FLOW_LABELS.get(self.flow, self.flow)


@dataclass
class SessionContext:
    """Persistent per-session conversation memory."""

    session_id: str
    active_task: TaskFrame | None = None
    paused_tasks: list[TaskFrame] = field(default_factory=list)
    plan: dict | None = None
    last_intent: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    pending_action: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SessionContext:
        raw_task = data.get("active_task")
        paused = [TaskFrame(**item) for item in data.get("paused_tasks") or []]
        task = TaskFrame(**raw_task) if isinstance(raw_task, dict) else None
        pending = data.get("pending_action")
        return cls(
            session_id=str(data.get("session_id") or "default"),
            active_task=task,
            paused_tasks=paused,
            plan=data.get("plan") if isinstance(data.get("plan"), dict) else None,
            last_intent=data.get("last_intent"),
            history=list(data.get("history") or []),
            pending_action=dict(pending) if isinstance(pending, dict) else None,
        )


@dataclass
class Reply:
    """Structured assistant response returned to both web UI and Python callers."""

    text: str
    intent: str
    intent_label: str
    session_id: str
    task_label: str | None = None
    sources: list[dict[str, str]] = field(default_factory=list)
    plan: dict | None = None
    products: list[dict[str, Any]] = field(default_factory=list)
    orders: list[dict[str, Any]] = field(default_factory=list)
    paused_hint: str | None = None
    latency_ms: float = 0.0
    execution_mode: str = "state_machine"
    trace: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
