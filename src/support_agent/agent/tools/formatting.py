"""Display helpers so the LLM never does money or timezone arithmetic."""

from datetime import datetime, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30))


def format_inr(paise: int) -> str:
    """Format paise as rupees with Indian digit grouping: 11209882 -> ₹1,12,098.82."""
    sign = "-" if paise < 0 else ""
    rupees, fraction = divmod(abs(paise), 100)
    digits = str(rupees)
    if len(digits) > 3:
        head, tail = digits[:-3], digits[-3:]
        groups: list[str] = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        digits = ",".join([*groups, tail])
    return f"{sign}₹{digits}.{fraction:02d}"


def to_ist(value: datetime | None) -> datetime | None:
    return value.astimezone(IST) if value is not None else None
