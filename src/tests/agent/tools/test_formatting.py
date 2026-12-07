from datetime import UTC, datetime

import pytest

from support_agent.agent.tools.formatting import format_inr, to_ist


@pytest.mark.parametrize(
    ("paise", "expected"),
    [
        (0, "₹0.00"),
        (5, "₹0.05"),
        (99900, "₹999.00"),
        (123456, "₹1,234.56"),
        (11209882, "₹1,12,098.82"),
        (1000000000, "₹1,00,00,000.00"),
    ],
)
def test_format_inr_uses_indian_grouping(paise, expected):
    assert format_inr(paise) == expected


def test_to_ist_converts_to_plus_0530():
    out = to_ist(datetime(2026, 12, 1, 6, 30, tzinfo=UTC))
    assert out is not None and out.isoformat() == "2026-12-01T12:00:00+05:30"
    assert to_ist(None) is None
