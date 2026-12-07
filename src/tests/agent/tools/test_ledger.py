from support_agent.agent.tools.ledger import CallLedger, fingerprint
from support_agent.agent.tools.schemas import OkObservation


def test_fingerprint_ignores_key_order():
    a = fingerprint("list_orders", {"limit": 10, "status": "placed"})
    b = fingerprint("list_orders", {"status": "placed", "limit": 10})
    assert a == b


def test_fingerprint_differs_by_tool_and_args():
    base = fingerprint("get_order_status", {"order_id": "ORD-AAAAAA"})
    assert base != fingerprint("track_shipment", {"order_id": "ORD-AAAAAA"})
    assert base != fingerprint("get_order_status", {"order_id": "ORD-BBBBBB"})


def test_note_call_counts_repeats():
    ledger = CallLedger()
    fp = fingerprint("t", {"x": 1})
    assert ledger.note_call(fp) == 1
    assert ledger.note_call(fp) == 2
    other = fingerprint("t", {"x": 2})
    assert ledger.note_call(other) == 1
    assert ledger.total_calls == 3
    assert ledger.max_repeats == 2
    assert ledger.repeat_count(fp) == 2


def test_cache_roundtrip():
    ledger = CallLedger()
    fp = fingerprint("t", {})
    assert ledger.cached(fp) is None
    obs = OkObservation(tool="t", data={"a": 1})
    ledger.store(fp, obs)
    assert ledger.cached(fp) == obs
