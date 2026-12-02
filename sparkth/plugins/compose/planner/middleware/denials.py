"""Recording the planner's calls to agents it wasn't given."""

from collections.abc import Awaitable, Callable
from typing import Any

from langchain.agents.middleware import ToolCallRequest, wrap_tool_call
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from sparkth.lib.audit import record_event_now
from sparkth.lib.audit.events import AuditOutcome, AuditTarget, PermissionDeniedAuditEvent


@wrap_tool_call(name="record_denied_agent_calls")
async def record_denied_agent_calls(
    request: ToolCallRequest, handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]]
) -> ToolMessage | Command[Any]:
    """Record a call to an agent the planner wasn't given as a denial, then let it go on.

    Args:
        request: the planner's call
        handler: runs the call

    Returns:
        The call's result; an agent the planner wasn't given gets an error back, unchanged
    """
    if request.tool is None:
        await record_event_now(
            PermissionDeniedAuditEvent(
                outcome=AuditOutcome.DENIED,
                target=AuditTarget(type="agent", id=request.tool_call["name"]),
            )
        )
    return await handler(request)
