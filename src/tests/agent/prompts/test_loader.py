from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from support_agent.agent.prompts.loader import load_system_prompt

TOOL_NAMES = ["get_order_status", "list_orders", "track_shipment"]


def test_default_prompt_loads_with_a_version() -> None:
    prompt = load_system_prompt()
    assert prompt.version
    assert prompt.template


def test_render_inserts_the_date_and_leaves_no_placeholders() -> None:
    text = load_system_prompt().render(date(2026, 12, 7))
    assert "Monday, 7 December 2026" in text
    assert "{{" not in text


def test_render_is_deterministic_for_prompt_caching() -> None:
    prompt = load_system_prompt()
    assert prompt.render(date(2026, 12, 7)) == prompt.render(date(2026, 12, 7))


def test_prompt_states_the_safety_rules_it_depends_on() -> None:
    text = load_system_prompt().template.lower()
    assert "tool_result" in text
    assert "customer id" in text
    assert "cannot" in text


def test_prompt_does_not_duplicate_tool_names() -> None:
    text = load_system_prompt().template
    assert not [name for name in TOOL_NAMES if name in text]


def test_prompt_stays_short() -> None:
    assert len(load_system_prompt().template.split()) < 400


@pytest.mark.parametrize("raw", ["no header at all", "version:\n---\nbody", "title: x\n---\nbody"])
def test_a_bad_header_is_rejected(tmp_path: Path, raw: str) -> None:
    path = tmp_path / "p.md"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError):
        load_system_prompt(path)
