"""ToolContext: trusted, server-derived facts handed to every tool.

Built by the caller from `get_current_user` (and the runtime later). The model can
never read or write any of these fields.
"""

from dataclasses import dataclass
from datetime import datetime

from support_agent.agent.tools.ledger import CallLedger


@dataclass(frozen=True, slots=True)
class ToolContext:
    user_id: str
    ecom_customer_id: str | None
    conversation_id: str
    now: datetime  # simulated "now", for derived fields only
    ledger: CallLedger
