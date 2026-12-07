"""Tool catalog. To add a tool: create a file here, then add its class to ALL_TOOLS."""

from support_agent.agent.tools.catalog.get_order_status import GetOrderStatus
from support_agent.agent.tools.catalog.list_orders import ListOrders
from support_agent.agent.tools.catalog.track_shipment import TrackShipment
from support_agent.agent.tools.registry import AnyTool, ToolRegistry

ALL_TOOLS: tuple[type[AnyTool], ...] = (ListOrders, GetOrderStatus, TrackShipment)


def build_registry() -> ToolRegistry:
    return ToolRegistry(tool() for tool in ALL_TOOLS)
