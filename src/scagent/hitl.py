"""Human-in-the-loop interrupt logic for scAgent."""

from __future__ import annotations

import structlog
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import interrupt

from scagent.prompts import HITL_PROMPT_TEMPLATE
from scagent.state import CytoSeqState

logger = structlog.get_logger()

# Tool names that require human approval
HITL_TOOLS = {"filter_cells", "remove_doublets"}


def needs_hitl(state: CytoSeqState) -> bool:
    """Check if the last AI message contains tool calls that need HITL review."""
    config = state.get("config", {})
    if not config.get("hitl", True):
        return False

    messages = state.get("messages", [])
    if not messages:
        return False

    last_msg = messages[-1]
    if not isinstance(last_msg, AIMessage) or not last_msg.tool_calls:
        return False

    return any(tc["name"] in HITL_TOOLS for tc in last_msg.tool_calls)


def hitl_review(state: CytoSeqState) -> dict:
    """Interrupt execution and wait for human review.

    Uses LangGraph's interrupt() to pause the graph. The CLI layer
    presents the review prompt and collects user input, then resumes
    the graph with the user's decision.

    On approve: returns empty messages so the original tool calls
    proceed to the tools node via route_after_hitl.
    On reject/modify: returns a ToolMessage so the agent can re-reason.
    """
    messages = state.get("messages", [])
    last_msg = messages[-1]

    # Find the HITL tool call
    hitl_calls = [tc for tc in last_msg.tool_calls if tc["name"] in HITL_TOOLS]
    if not hitl_calls:
        return {"messages": []}

    tool_call = hitl_calls[0]
    step_name = tool_call["name"]
    args = tool_call["args"]

    review_prompt = HITL_PROMPT_TEMPLATE.format(
        step_name=step_name,
        action_description=f"Calling {step_name} with parameters: {args}",
        summary=f"The agent wants to execute '{step_name}'. Please review the parameters.",
    )

    logger.info("hitl_interrupt", step=step_name, args=args)

    # This pauses execution until the user provides input
    user_decision = interrupt({"review_prompt": review_prompt, "tool_call": tool_call})

    decision = user_decision.get("decision", "approve")
    feedback = user_decision.get("feedback", "")

    if decision == "approve":
        logger.info("hitl_approved", step=step_name)
        # Return empty — route_after_hitl will send to tools node
        return {"messages": []}

    elif decision == "reject":
        logger.info("hitl_rejected", step=step_name, feedback=feedback)
        reject_msg = ToolMessage(
            content=f"HITL REJECTED: User rejected {step_name}. "
            f"Feedback: {feedback or 'No specific feedback.'}. "
            f"Please try alternative parameters or approach.",
            tool_call_id=tool_call["id"],
        )
        return {"messages": [reject_msg]}

    elif decision == "modify":
        logger.info("hitl_modified", step=step_name, feedback=feedback)
        modify_msg = ToolMessage(
            content=f"HITL MODIFIED: User wants modifications to {step_name}. "
            f"User feedback: {feedback}. "
            f"Please adjust parameters accordingly and retry.",
            tool_call_id=tool_call["id"],
        )
        return {"messages": [modify_msg]}

    else:
        # Default to approve on unrecognized input
        return {"messages": []}
