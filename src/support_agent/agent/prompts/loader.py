"""Loads the system prompt from `system.md` and renders its only dynamic part, today's date.

The file starts with `version: <id>` and a `---` line. The version is stored on every turn so
behaviour can be traced to the exact prompt. Rendering takes a date, never reads the clock, and
puts the date in the system message only, so the prefix stays identical within a day.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

DEFAULT_PATH = Path(__file__).with_name("system.md")
_SEPARATOR = "\n---\n"


@dataclass(frozen=True, slots=True)
class SystemPrompt:
    version: str
    template: str

    def render(self, today: date) -> str:
        human = f"{today:%A}, {today.day} {today:%B} {today.year}"
        return self.template.replace("{{today}}", human)


def load_system_prompt(path: Path = DEFAULT_PATH) -> SystemPrompt:
    raw = path.read_text(encoding="utf-8")
    header, sep, body = raw.partition(_SEPARATOR)
    key, _, value = header.partition(":")
    if not sep or key.strip() != "version" or not value.strip():
        raise ValueError(f"{path.name} must start with 'version: <id>' followed by a '---' line.")
    return SystemPrompt(version=value.strip(), template=body.strip())
