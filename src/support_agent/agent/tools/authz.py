"""Authorization preconditions that apply to every tool call.

Identity comes only from ToolContext. Tools call `require_customer_id` to obtain
the customer id they must pass to every data function.
"""

from typing import Any

from support_agent.agent.tools.base import Tool
from support_agent.agent.tools.context import ToolContext
from support_agent.agent.tools.errors import ToolRefusal

NO_LINKED_ACCOUNT = "NO_LINKED_ACCOUNT"


def authorize(tool: Tool[Any, Any], ctx: ToolContext) -> None:
    """Gateway-level checks. Raises ToolRefusal to deny."""
    if tool.requires_linked_account and ctx.ecom_customer_id is None:
        raise ToolRefusal(NO_LINKED_ACCOUNT, "There are no orders on this account.")


def require_customer_id(ctx: ToolContext) -> str:
    """For use inside tools. The gateway already checked, so this is a safety net."""
    if ctx.ecom_customer_id is None:
        raise ToolRefusal(NO_LINKED_ACCOUNT, "There are no orders on this account.")
    return ctx.ecom_customer_id
