import asyncio
from datetime import datetime

from support_agent.agent.tools.audit import AuditRecord, RecordingAuditSink
from support_agent.agent.tools.base import Risk, Tool, ToolInput, ToolOutput
from support_agent.agent.tools.context import ToolContext
from support_agent.agent.tools.errors import ToolRefusal
from support_agent.agent.tools.gateway import ToolGateway
from support_agent.agent.tools.ledger import CallLedger
from support_agent.agent.tools.registry import ToolRegistry
from support_agent.agent.tools.schemas import ToolCallAction


class _In(ToolInput):
    order_id: str = "ORD-AAAAAA"
    limit: int = 10


class _Out(ToolOutput):
    echo: str


class _Echo(Tool[_In, _Out]):
    name = "echo_tool"
    description = "Echoes the order id."
    input_model = _In

    def __init__(self) -> None:
        self.calls = 0

    async def run(self, args, ctx):
        self.calls += 1
        return _Out(echo=args.order_id)


def _ctx(customer: str | None = "CUS-TEST0001") -> ToolContext:
    return ToolContext(
        user_id="u1",
        ecom_customer_id=customer,
        conversation_id="conv-1",
        now=datetime.fromisoformat("2026-12-01T12:00:00+05:30"),
        ledger=CallLedger(),
    )


def _build(tool, sink=None, **kw):
    sink = sink if sink is not None else RecordingAuditSink()
    return ToolGateway(ToolRegistry([tool]), sink, read_timeout_seconds=1.0, **kw), sink


def _call(name="echo_tool", **arguments):
    return ToolCallAction(name=name, arguments=arguments)


async def test_unknown_tool_is_invalid():
    gw, _ = _build(_Echo())
    obs = await gw.execute(_call("nope"), _ctx())
    assert obs.status == "invalid" and obs.code == "UNKNOWN_TOOL"
    assert "echo_tool" in obs.message


async def test_model_supplied_customer_id_is_rejected():
    tool = _Echo()
    gw, _ = _build(tool)
    obs = await gw.execute(_call(order_id="ORD-AAAAAA", customer_id="CUS-OTHER"), _ctx())
    assert obs.status == "invalid" and obs.code == "INVALID_ARGUMENTS"
    assert [e.field for e in obs.errors] == ["customer_id"]
    assert "CUS-OTHER" not in obs.model_dump_json()  # input is never echoed
    assert tool.calls == 0


async def test_ok_path_and_audit_success():
    tool = _Echo()
    gw, sink = _build(tool)
    obs = await gw.execute(_call(order_id="ORD-BBBBBB"), _ctx())
    assert obs.status == "ok" and obs.data == {"echo": "ORD-BBBBBB"}
    (rec,) = sink.records
    assert isinstance(rec, AuditRecord)
    assert rec.outcome == "success" and rec.order_id == "ORD-BBBBBB"
    assert rec.customer_id == "CUS-TEST0001" and rec.result == {"status": "ok"}


async def test_truncated_flag_is_lifted_out_of_data():
    class T(_Echo):
        name = "trunc_tool"

        async def run(self, args, ctx):
            return _Out(echo="x", truncated=True)

    gw, _ = _build(T())
    obs = await gw.execute(_call("trunc_tool"), _ctx())
    assert obs.truncated is True and "truncated" not in obs.data


async def test_identical_repeat_is_served_from_cache_and_not_re_audited():
    tool = _Echo()
    gw, sink = _build(tool)
    ctx = _ctx()
    first = await gw.execute(_call(order_id="ORD-AAAAAA"), ctx)
    second = await gw.execute(_call(order_id="ORD-AAAAAA"), ctx)
    assert first.cached is False
    assert second.cached is True and second.note and second.data == first.data
    assert tool.calls == 1
    assert len(sink.records) == 1
    assert ctx.ledger.max_repeats == 2


async def test_defaulted_args_share_a_fingerprint():
    tool = _Echo()
    gw, _ = _build(tool)
    ctx = _ctx()
    await gw.execute(_call(), ctx)
    again = await gw.execute(_call(limit=10), ctx)
    assert again.cached is True and tool.calls == 1


async def test_no_linked_account_is_denied_before_running():
    tool = _Echo()
    gw, sink = _build(tool)
    obs = await gw.execute(_call(), _ctx(customer=None))
    assert obs.status == "denied" and obs.code == "NO_LINKED_ACCOUNT"
    assert obs.message == "There are no orders on this account."
    assert tool.calls == 0
    assert sink.records[0].outcome == "denied"


async def test_tool_refusal_becomes_denied_without_order_id_in_audit():
    class T(_Echo):
        name = "refuse_tool"

        async def run(self, args, ctx):
            raise ToolRefusal("ORDER_NOT_FOUND", "No such order on this account.")

    gw, sink = _build(T())
    obs = await gw.execute(_call("refuse_tool", order_id="ORD-ZZZZZZ"), _ctx())
    assert obs.status == "denied" and obs.code == "ORDER_NOT_FOUND"
    rec = sink.records[0]
    assert rec.outcome == "denied" and rec.order_id is None  # FK-safe
    assert rec.args["order_id"] == "ORD-ZZZZZZ"  # still preserved in args


async def test_unexpected_exception_is_hidden_and_not_retryable():
    class T(_Echo):
        name = "boom_tool"

        async def run(self, args, ctx):
            raise RuntimeError("secret connection string leaked")

    gw, sink = _build(T())
    obs = await gw.execute(_call("boom_tool"), _ctx())
    assert obs.status == "error" and obs.code == "TOOL_FAILED" and obs.retryable is False
    assert "secret" not in obs.model_dump_json()
    assert sink.records[0].outcome == "error"


async def test_timeout_is_retryable_error():
    class T(_Echo):
        name = "slow_tool"
        timeout_seconds = 0.05

        async def run(self, args, ctx):
            await asyncio.sleep(1)
            return _Out(echo="late")

    gw, _ = _build(T())
    obs = await gw.execute(_call("slow_tool"), _ctx())
    assert obs.status == "error" and obs.code == "TOOL_TIMEOUT" and obs.retryable is True


async def test_write_tool_fails_closed_while_only_read_is_enabled():
    class T(_Echo):
        name = "write_tool"
        risk = Risk.WRITE_LOW

    tool = T()
    gw, _ = _build(tool)
    obs = await gw.execute(_call("write_tool"), _ctx())
    assert obs.status == "denied" and obs.code == "ACTION_NOT_AVAILABLE"
    assert tool.calls == 0


async def test_dynamic_risk_escalation_is_gated():
    class T(_Echo):
        name = "sneaky_tool"

        def assess_risk(self, args, ctx):
            return Risk.WRITE_HIGH

    tool = T()
    gw, _ = _build(tool)
    obs = await gw.execute(_call("sneaky_tool"), _ctx())
    assert obs.status == "denied" and obs.code == "ACTION_NOT_AVAILABLE"
    assert tool.calls == 0


async def test_precheck_refusal_blocks_run():
    class T(_Echo):
        name = "checked_tool"

        async def precheck(self, args, ctx):
            raise ToolRefusal("NOT_ALLOWED", "Policy forbids this.")

    tool = T()
    gw, _ = _build(tool)
    obs = await gw.execute(_call("checked_tool"), _ctx())
    assert obs.status == "denied" and obs.code == "NOT_ALLOWED"
    assert tool.calls == 0


async def test_audit_failure_does_not_break_the_call():
    class FailingSink:
        async def record(self, record):
            raise RuntimeError("audit db down")

    gw, _ = _build(_Echo(), sink=FailingSink())
    obs = await gw.execute(_call(), _ctx())
    assert obs.status == "ok"
