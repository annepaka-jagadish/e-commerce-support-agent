"""Per-turn call ledger: fingerprinting, repeat counting, and result caching.

One ledger lives for one agent turn. The gateway uses it to answer identical
repeated calls from cache. The Loop Guard (runtime slice) reads the counters.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from support_agent.agent.tools.schemas import Observation


def fingerprint(tool_name: str, args: Mapping[str, Any]) -> str:
    """Stable hash of (tool, canonical args).

    Pass the *validated* args (`model.model_dump(mode="json")`) so that omitting a
    defaulted argument and passing its default produce the same fingerprint.
    """
    canonical = json.dumps(
        {"tool": tool_name, "args": args},
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:32]


@dataclass(slots=True)
class CallLedger:
    total_calls: int = 0
    _counts: dict[str, int] = field(default_factory=dict, init=False)
    _cache: dict[str, Observation] = field(default_factory=dict, init=False)

    def note_call(self, fp: str) -> int:
        """Record one attempt. Returns how many times this exact call has now been made."""
        self.total_calls += 1
        count = self._counts.get(fp, 0) + 1
        self._counts[fp] = count
        return count

    def repeat_count(self, fp: str) -> int:
        return self._counts.get(fp, 0)

    @property
    def max_repeats(self) -> int:
        """Highest repeat count of any single call this turn (Loop Guard input)."""
        return max(self._counts.values(), default=0)

    def cached(self, fp: str) -> Observation | None:
        return self._cache.get(fp)

    def store(self, fp: str, observation: Observation) -> None:
        self._cache[fp] = observation
