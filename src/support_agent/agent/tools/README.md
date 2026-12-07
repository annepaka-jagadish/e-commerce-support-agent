# Tool Gateway: how to add a tool

Full design, pipeline and the approval/`interrupt()` plan: `docs/handover-02-tool-gateway.md`.

## Rules (enforced by `validate_tool_class` and `test_catalog_contract`)
- A tool's input model extends `ToolInput` (`extra="forbid"`) and **never** declares `customer_id`, `ecom_customer_id`, `user_id`, `conversation_id` or `actor`.
- Identity comes only from `require_customer_id(ctx)`.
- Every SQL function in `data/` takes a keyword-only `customer_id` and filters on it. Tables without that column join `orders`.
- Tools are singletons: no per-request state on `self`.
- Money as `*_paise` plus a `*_display` string; times in IST via `to_ist`; cap lists and set `truncated`.
- Free-text columns are untrusted. Return the minimum PII.
- Not found and not owned must raise the same `ToolRefusal` (`order_not_found()`).

## Steps
1. SQL in `data/<area>.py`.
2. Tool class in `catalog/<tool_name>.py`: `name`, `description`, `input_model`, `risk`, `run()`. Optional: `precheck()` (read-only business rules, raise `ToolRefusal`), `assess_risk()`.
3. Add the class to `ALL_TOOLS` in `catalog/__init__.py`.
4. Update the hard-coded tool-name lists: `test_catalog_contract.py`, `test_dev_router.py`, `scripts/smoke_tools.py`.
5. Add tests: pure logic runs in CI; anything needing the ecom DB is marked `@pytest.mark.ecom_db` and uses scenario IDs.

## Risk levels
`READ` runs. `WRITE_LOW` and `WRITE_HIGH` are refused (`ACTION_NOT_AVAILABLE`) until the write slice enables them. High-risk calls will return `needs_approval`; the runtime (not this package) turns that into LangGraph `interrupt()`. This package must never import LangGraph.