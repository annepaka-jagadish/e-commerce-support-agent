"""Audit sinks. Every executed gateway call is recorded (best effort for reads).

`result` holds only a status summary, never tool data, so PII stays out of the log.
`order_id` is set only for successful calls: `support_actions_log.order_id` has a
foreign key to `orders`, so a bogus or foreign order id would make the insert fail.
Such ids are still preserved inside `args`.
"""

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from psycopg.types.json import Jsonb

from support_agent.core.db import ecom_connection

Outcome = Literal["success", "denied", "error"]
Actor = Literal["agent", "human", "system"]


@dataclass(frozen=True, slots=True)
class AuditRecord:
    conversation_id: str
    customer_id: str | None
    tool_name: str
    args: dict[str, Any]
    result: dict[str, Any]
    outcome: Outcome
    order_id: str | None = None
    actor: Actor = "agent"


class AuditSink(Protocol):
    async def record(self, record: AuditRecord) -> None: ...


class NoopAuditSink:
    async def record(self, record: AuditRecord) -> None:
        return None


@dataclass(slots=True)
class RecordingAuditSink:
    """In-memory sink for tests."""

    records: list[AuditRecord] = field(default_factory=list)

    async def record(self, record: AuditRecord) -> None:
        self.records.append(record)


_INSERT = """
INSERT INTO support_actions_log
    (customer_id, conversation_id, order_id, tool_name, args_json, result_json, outcome, actor)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
"""


class EcomDbAuditSink:
    """Writes to the ecom DB's `support_actions_log` (the only table we write there)."""

    async def record(self, record: AuditRecord) -> None:
        async with ecom_connection() as conn, conn.transaction():
            await conn.execute(
                _INSERT,
                (
                    record.customer_id,
                    record.conversation_id,
                    record.order_id,
                    record.tool_name,
                    Jsonb(record.args),
                    Jsonb(record.result),
                    record.outcome,
                    record.actor,
                ),
            )
