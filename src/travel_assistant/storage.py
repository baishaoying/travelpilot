"""SQLite persistence for sessions, synthetic demo orders and refund records."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from travel_assistant.demo_seed import ORDERS, PRODUCTS
from travel_assistant.models import SessionContext

_LOCK = threading.Lock()


class Storage:
    """Thread-safe SQLite store. Order rows are demo data persisted locally only."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    @staticmethod
    def _history_summary(history: list[dict[str, Any]]) -> tuple[str, int]:
        first_user = next(
            (str(m["text"]) for m in history if m.get("role") == "user" and m.get("text")),
            "",
        )
        title = first_user if len(first_user) <= 20 else first_user[:19] + "…"
        return title, len(history)

    def _init_schema(self) -> None:
        with _LOCK, contextlib.closing(self._connect()) as conn, conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS sessions ("
                " session_id TEXT PRIMARY KEY,"
                " state_json TEXT NOT NULL,"
                " updated_at TEXT NOT NULL)"
            )
            scols = {r[1] for r in conn.execute("PRAGMA table_info(sessions)").fetchall()}
            if "title" not in scols:
                conn.execute("ALTER TABLE sessions ADD COLUMN title TEXT NOT NULL DEFAULT ''")
            if "message_count" not in scols:
                conn.execute(
                    "ALTER TABLE sessions ADD COLUMN message_count INTEGER NOT NULL DEFAULT 0"
                )
            for r in conn.execute(
                "SELECT session_id, state_json FROM sessions WHERE title = ''"
            ).fetchall():
                try:
                    hist = json.loads(r["state_json"]).get("history") or []
                except (ValueError, TypeError, AttributeError):
                    continue
                title, mcount = self._history_summary(hist)
                conn.execute(
                    "UPDATE sessions SET title = ?, message_count = ? WHERE session_id = ?",
                    (title, mcount, r["session_id"]),
                )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS orders ("
                " order_id TEXT PRIMARY KEY,"
                " product_id TEXT NOT NULL,"
                " user_name TEXT NOT NULL,"
                " city TEXT NOT NULL,"
                " status TEXT NOT NULL,"
                " amount INTEGER NOT NULL,"
                " travelers INTEGER NOT NULL,"
                " travel_date TEXT NOT NULL,"
                " paid_at TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS refunds ("
                " refund_id TEXT PRIMARY KEY,"
                " order_id TEXT NOT NULL,"
                " amount INTEGER NOT NULL,"
                " status TEXT NOT NULL,"
                " expected_arrival TEXT NOT NULL,"
                " created_at TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS invoices ("
                " invoice_id TEXT PRIMARY KEY,"
                " order_id TEXT NOT NULL,"
                " title TEXT NOT NULL,"
                " tax_no TEXT NOT NULL DEFAULT '',"
                " amount INTEGER NOT NULL,"
                " status TEXT NOT NULL,"
                " created_at TEXT NOT NULL)"
            )
            cols = {r[1] for r in conn.execute("PRAGMA table_info(orders)").fetchall()}
            if "traveler_id" not in cols:
                conn.execute("ALTER TABLE orders ADD COLUMN traveler_id TEXT NOT NULL DEFAULT ''")
            existing = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
            if existing == 0:
                conn.executemany(
                    "INSERT INTO orders (order_id, product_id, user_name, city, status,"
                    " amount, travelers, travel_date, paid_at) VALUES (?,?,?,?,?,?,?,?,?)",
                    [
                        (
                            o["order_id"],
                            o["product_id"],
                            o["user_name"],
                            o["city"],
                            o["status"],
                            o["amount"],
                            o["travelers"],
                            o["travel_date"],
                            o["paid_at"],
                        )
                        for o in ORDERS
                    ],
                )
        # Separate committed transaction so a legacy DB with pre-existing duplicate
        # refunds still opens cleanly (conditional UPDATEs still block new duplicates).
        with (
            contextlib.suppress(sqlite3.IntegrityError),
            contextlib.closing(self._connect()) as conn,
            conn,
        ):
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS ux_refunds_active_order"
                " ON refunds(order_id) WHERE status IN ('退款审核中', '已退款')"
            )

    def load_session(self, session_id: str) -> SessionContext:
        with _LOCK, contextlib.closing(self._connect()) as conn, conn:
            row = conn.execute(
                "SELECT state_json FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        if not row:
            return SessionContext(session_id=session_id)
        try:
            return SessionContext.from_dict(json.loads(row["state_json"]))
        except (ValueError, TypeError):
            return SessionContext(session_id=session_id)

    def save_session(self, ctx: SessionContext) -> None:
        ctx.history = ctx.history[-60:]
        payload = json.dumps(ctx.to_dict(), ensure_ascii=False, default=str)
        title, mcount = self._history_summary(ctx.history)
        now = datetime.now().isoformat(timespec="microseconds")
        with _LOCK, contextlib.closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO sessions (session_id, state_json, updated_at, title, message_count)"
                " VALUES (?,?,?,?,?) "
                "ON CONFLICT(session_id) DO UPDATE SET state_json=excluded.state_json,"
                " updated_at=excluded.updated_at, title=excluded.title,"
                " message_count=excluded.message_count",
                (ctx.session_id, payload, now, title, mcount),
            )

    def update_session_plan(self, session_id: str, plan: dict[str, Any]) -> bool:
        """Merge a new `plan` into the latest persisted session state atomically.

        Unlike `save_session` (full-snapshot last-writer-wins), this re-reads the row
        inside `BEGIN IMMEDIATE` and only replaces `state["plan"]`, preserving newer
        `history` / `pending_action` / task fields and never recreating a deleted row.
        Returns False when the session does not exist in the database.
        """
        now = datetime.now().isoformat(timespec="microseconds")
        with _LOCK:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT state_json FROM sessions WHERE session_id = ?", (session_id,)
                ).fetchone()
                if not row:
                    conn.rollback()
                    return False
                state = json.loads(row["state_json"])
                if not isinstance(state, dict):
                    state = {}
                state["plan"] = plan
                conn.execute(
                    "UPDATE sessions SET state_json = ?, updated_at = ? WHERE session_id = ?",
                    (json.dumps(state, ensure_ascii=False, default=str), now, session_id),
                )
                conn.commit()
                return True
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def consume_pending_action(
        self, session_id: str, action_id: str | None = None
    ) -> dict[str, Any] | None:
        """Atomically remove and return pending_action when present (and id matches).

        Uses BEGIN IMMEDIATE plus a conditional state check so concurrent double-clicked
        confirmations (even across processes sharing the SQLite file) can never both
        observe the same pending action as executable.
        """
        with _LOCK:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT state_json FROM sessions WHERE session_id = ?", (session_id,)
                ).fetchone()
                if not row:
                    conn.rollback()
                    return None
                state = json.loads(row["state_json"])
                pending = state.get("pending_action")
                if not isinstance(pending, dict) or (
                    action_id is not None and pending.get("action_id") != action_id
                ):
                    conn.rollback()
                    return None
                state["pending_action"] = None
                now = datetime.now().isoformat(timespec="microseconds")
                conn.execute(
                    "UPDATE sessions SET state_json = ?, updated_at = ? WHERE session_id = ?",
                    (json.dumps(state, ensure_ascii=False, default=str), now, session_id),
                )
                conn.commit()
                return pending
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def reset_session(self, session_id: str) -> None:
        with _LOCK, contextlib.closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return non-empty conversation summaries, newest updated first.

        Reads precomputed title/message_count columns instead of deserializing
        every session's full JSON state blob.
        """
        with _LOCK, contextlib.closing(self._connect()) as conn, conn:
            rows = conn.execute(
                "SELECT session_id, title, message_count, updated_at FROM sessions"
                " WHERE title != ''"
                " ORDER BY updated_at DESC, rowid DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "session_id": r["session_id"],
                "title": r["title"],
                "updated_at": r["updated_at"],
                "message_count": int(r["message_count"]),
            }
            for r in rows
        ]

    def session_detail(self, session_id: str) -> dict[str, Any] | None:
        with _LOCK, contextlib.closing(self._connect()) as conn, conn:
            row = conn.execute(
                "SELECT state_json, updated_at FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if not row:
            return None
        ctx = SessionContext.from_dict(json.loads(row["state_json"]))
        first_user = next((m["text"] for m in ctx.history if m.get("role") == "user"), "新会话")
        title = first_user if len(first_user) <= 20 else first_user[:19] + "…"
        return {
            "session_id": session_id,
            "title": title,
            "updated_at": row["updated_at"],
            "history": ctx.history,
            "plan": ctx.plan,
            "active_task": ctx.active_task.label() if ctx.active_task else None,
            "paused_tasks": [t.label() for t in ctx.paused_tasks],
        }

    @staticmethod
    def _public_order(row: dict[str, Any]) -> dict[str, Any]:
        d = dict(row)
        raw_id = d.pop("traveler_id", "") or ""
        d["traveler_id_masked"] = mask_id_number(raw_id)
        return d

    def get_order(self, order_id: str) -> dict[str, Any] | None:
        with _LOCK, contextlib.closing(self._connect()) as conn, conn:
            row = conn.execute(
                "SELECT * FROM orders WHERE UPPER(order_id) = UPPER(?)", (order_id.strip(),)
            ).fetchone()
        return self._public_order(dict(row)) if row else None

    def list_orders(self) -> list[dict[str, Any]]:
        with _LOCK, contextlib.closing(self._connect()) as conn, conn:
            rows = conn.execute("SELECT * FROM orders ORDER BY order_id").fetchall()
        return [self._public_order(dict(r)) for r in rows]

    def apply_refund(self, order_id: str) -> dict[str, Any]:
        """Atomically record a simulated refund and mark the order refunded.

        Everything runs inside a single `BEGIN IMMEDIATE` transaction with a
        conditional status UPDATE, so concurrent callers from different sessions
        or processes cannot both pass a stale pre-check and double-refund.
        """
        now = datetime.now()
        refund_id = "RF" + now.strftime("%Y%m%d%H%M%S") + uuid.uuid4().hex[:4].upper()
        arrival_end = (now + timedelta(days=7)).strftime("%Y-%m-%d")
        arrival_start = (now + timedelta(days=3)).strftime("%Y-%m-%d")
        expected = f"{arrival_start} 至 {arrival_end}"
        status = "退款审核中"
        created_at = now.strftime("%Y-%m-%d %H:%M:%S")
        with _LOCK:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT * FROM orders WHERE UPPER(order_id) = UPPER(?)", (order_id.strip(),)
                ).fetchone()
                if not row:
                    conn.rollback()
                    raise ValueError(f"未找到订单 {order_id}")
                current = dict(row)
                if current["status"] in ("已退款", "退款审核中"):
                    conn.rollback()
                    raise ValueError(
                        f"订单 {current['order_id']} 当前状态为「{current['status']}」，请勿重复提交退款"
                    )
                cur = conn.execute(
                    "UPDATE orders SET status = ? WHERE order_id = ?"
                    " AND status NOT IN ('已退款', '退款审核中')",
                    (status, current["order_id"]),
                )
                if cur.rowcount != 1:
                    conn.rollback()
                    raise ValueError(f"订单 {current['order_id']} 状态已变化，请勿重复提交退款")
                conn.execute(
                    "INSERT INTO refunds VALUES (?,?,?,?,?,?)",
                    (
                        refund_id,
                        current["order_id"],
                        current["amount"],
                        status,
                        expected,
                        created_at,
                    ),
                )
                conn.commit()
            except sqlite3.IntegrityError as exc:
                conn.rollback()
                raise ValueError(f"订单 {order_id} 已存在有效退款申请，请勿重复提交") from exc
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
        updated = self.get_order(current["order_id"]) or current
        return {
            "refund_id": refund_id,
            "order_id": current["order_id"],
            "amount": current["amount"],
            "status": status,
            "expected_arrival": expected,
            "order": updated,
        }

    def create_order(
        self,
        product_id: str,
        travelers: int = 1,
        travel_date: str | None = None,
        user_name: str = "演示用户·自助下单",
    ) -> dict[str, Any]:
        """Create a new simulated order in local SQLite from a catalog product."""
        prod = next((p for p in PRODUCTS if p["product_id"] == product_id.upper()), None)
        if not prod:
            raise ValueError(f"未找到产品编号 {product_id}")
        if not 1 <= int(travelers) <= 20:
            raise ValueError("出行人数需在 1–20 人之间")
        travelers = int(travelers)
        now = datetime.now()
        with _LOCK, contextlib.closing(self._connect()) as conn, conn:
            ids = [r[0] for r in conn.execute("SELECT order_id FROM orders").fetchall()]
            nums = [int(i[2:]) for i in ids if i.startswith("TP") and i[2:].isdigit()]
            next_num = max(nums + [2026000]) + 1
            order_id = f"TP{next_num:07d}"
            tdate = travel_date or (now + timedelta(days=14)).strftime("%Y-%m-%d")
            amount = int(prod["price"]) * travelers
            conn.execute(
                "INSERT INTO orders (order_id, product_id, user_name, city, status, amount,"
                " travelers, travel_date, paid_at, traveler_id) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    order_id,
                    prod["product_id"],
                    user_name.strip() or "演示用户·自助下单",
                    prod["city"],
                    "待出行",
                    amount,
                    travelers,
                    tdate,
                    now.strftime("%Y-%m-%d %H:%M:%S"),
                    "",
                ),
            )
        return self.get_order(order_id) or {}

    def get_invoice_for_order(self, order_id: str) -> dict[str, Any] | None:
        with _LOCK, contextlib.closing(self._connect()) as conn, conn:
            row = conn.execute(
                "SELECT * FROM invoices WHERE order_id = ? ORDER BY created_at DESC LIMIT 1",
                (order_id.strip().upper(),),
            ).fetchone()
        return dict(row) if row else None

    def apply_invoice(self, order_id: str, title: str, tax_no: str = "") -> dict[str, Any]:
        """Record a simulated invoice request atomically (no cross-session duplicates)."""
        clean_title = title.strip()
        clean_tax = tax_no.strip().upper()
        if clean_title != "个人" and not clean_tax:
            raise ValueError("企业抬头开票需要填写纳税人识别号（税号）")
        now = datetime.now()
        invoice_id = "INV" + now.strftime("%Y%m%d%H%M%S") + uuid.uuid4().hex[:3].upper()
        status = "开票申请已受理（演示）"
        created_at = now.strftime("%Y-%m-%d %H:%M:%S")
        with _LOCK:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT * FROM orders WHERE UPPER(order_id) = UPPER(?)", (order_id.strip(),)
                ).fetchone()
                if not row:
                    conn.rollback()
                    raise ValueError(f"未找到订单 {order_id}")
                order = dict(row)
                if order["status"] in ("已退款", "退款审核中"):
                    conn.rollback()
                    raise ValueError(
                        f"订单当前状态为「{order['status']}」，退款中或已退款订单不可开票"
                    )
                existing = conn.execute(
                    "SELECT * FROM invoices WHERE order_id = ? ORDER BY created_at DESC LIMIT 1",
                    (order["order_id"],),
                ).fetchone()
                if existing:
                    conn.rollback()
                    raise ValueError(
                        f"该订单已提交过发票申请（申请单号 {existing['invoice_id']}），请勿重复提交"
                    )
                conn.execute(
                    "INSERT INTO invoices VALUES (?,?,?,?,?,?,?)",
                    (
                        invoice_id,
                        order["order_id"],
                        clean_title,
                        clean_tax,
                        int(order["amount"]),
                        status,
                        created_at,
                    ),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
        return {
            "invoice_id": invoice_id,
            "order_id": order["order_id"],
            "title": clean_title,
            "tax_no": mask_id_number(clean_tax) if clean_tax else "",
            "amount": int(order["amount"]),
            "status": status,
            "created_at": created_at,
        }

    def change_traveler(self, order_id: str, new_name: str, traveler_id: str) -> dict[str, Any]:
        """Update traveler name & ID for a pending demo order in local SQLite."""
        order = self.get_order(order_id)
        if not order:
            raise ValueError(f"未找到订单 {order_id}")
        if order["status"] != "待出行":
            raise ValueError(f"当前状态为「{order['status']}」，仅「待出行」订单支持自助修改出行人")
        with _LOCK, contextlib.closing(self._connect()) as conn, conn:
            cur = conn.execute(
                "UPDATE orders SET user_name = ?, traveler_id = ? WHERE order_id = ?"
                " AND status = '待出行'",
                (new_name.strip(), traveler_id.strip().upper(), order["order_id"]),
            )
            if cur.rowcount != 1:
                raise ValueError("订单状态已变化，仅「待出行」订单支持自助修改出行人")
        updated = self.get_order(order_id) or order
        updated["traveler_id_masked"] = mask_id_number(updated.get("traveler_id", ""))
        updated.pop("traveler_id", None)
        return updated


def mask_id_number(raw: str) -> str:
    s = (raw or "").strip()
    if not s:
        return ""
    if len(s) >= 8:
        return f"{s[:4]}**********{s[-3:]}"
    return "*" * len(s)
