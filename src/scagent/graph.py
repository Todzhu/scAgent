"""StateGraph definition and compilation for scAgent."""

from __future__ import annotations

from pathlib import Path

import structlog
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from scagent.config import CytoSeqConfig
from scagent.agent import create_agent_node
from scagent.hitl import HITL_TOOLS, hitl_review, needs_hitl
from scagent.state import CytoSeqState
from scagent.tools import ALL_TOOLS

logger = structlog.get_logger()

# Map tool names to pipeline step names for state tracking
TOOL_STEP_MAP = {
    "load_data": "load",
    "describe_adata": "inspect",
    "compute_qc_statistics": "inspect",
    "plot_qc_metrics": "inspect",
    "calculate_qc_metrics": "qc_metrics",
    "filter_cells": "qc_filter",
    "detect_doublets": "doublet_detect",
    "remove_doublets": "doublet_remove",
    "normalize_shifted_log": "normalization",
    "normalize_pearson_residuals": "normalization",
    "select_hvg": "feature_selection",
    "run_pca": "pca",
    "run_harmony": "integration",
    "run_scvi": "integration",
    "run_scanorama": "integration",
    "run_bbknn": "integration",
    "run_umap": "umap",
    "run_leiden": "clustering",
    "evaluate_clustering": "clustering_eval",
    "run_celltypist": "annotation",
    "validate_markers": "marker_validation",
    "run_rank_genes": "de",
    "run_pseudobulk_de": "pseudobulk_de",
    "run_decoupler_pathway": "pathway",
    "run_decoupler_tf": "tf_activity",
    "run_augur": "augur",
    "run_mixscape": "mixscape",
    "export_results": "export",
}

# Default maximum graph iterations to prevent runaway loops
DEFAULT_RECURSION_LIMIT = 100


def route_action(state: CytoSeqState) -> str:
    """Route based on the last AI message.

    - If tool calls present and HITL needed -> hitl_review
    - If tool calls present (no HITL) -> tools
    - If no tool calls -> END
    """
    messages = state.get("messages", [])
    if not messages:
        return END

    last_msg = messages[-1]

    if not isinstance(last_msg, AIMessage):
        return END

    if not last_msg.tool_calls:
        return END

    if needs_hitl(state):
        return "hitl_review"

    return "tools"


def route_after_hitl(state: CytoSeqState) -> str:
    """Route after HITL review.

    - If the last message is a ToolMessage (reject/modify), go back to agent
    - Otherwise (approve), proceed to execute the tools
    """
    messages = state.get("messages", [])
    if not messages:
        return "agent_reason"

    last_msg = messages[-1]
    if isinstance(last_msg, ToolMessage):
        # reject or modify — agent needs to re-reason
        return "agent_reason"

    # approve — proceed to execute the original tool calls
    return "tools"


def update_state_after_tools(state: CytoSeqState) -> dict:
    """Track completed steps based on tool results."""
    messages = state.get("messages", [])
    completed = list(state.get("completed_steps", []))
    current_step = state.get("current_step", "start")

    for msg in reversed(messages):
        if isinstance(msg, ToolMessage):
            content = str(msg.content) if msg.content else ""
            if content.startswith("ERROR"):
                break
            # Find which tool produced this message by looking at the
            # preceding AIMessage's tool_calls
            tool_name = msg.name if hasattr(msg, "name") and msg.name else None
            if tool_name and tool_name in TOOL_STEP_MAP:
                step = TOOL_STEP_MAP[tool_name]
                if step not in completed:
                    completed.append(step)
                current_step = step
            break
        elif isinstance(msg, AIMessage):
            break

    return {
        "completed_steps": completed,
        "current_step": current_step,
    }


def build_graph(config: CytoSeqConfig) -> StateGraph:
    """Build the scAgent StateGraph (uncompiled)."""
    agent_reason = create_agent_node(config)
    tool_node = ToolNode(ALL_TOOLS)

    graph = StateGraph(CytoSeqState)

    # Add nodes
    graph.add_node("agent_reason", agent_reason)
    graph.add_node("tools", tool_node)
    graph.add_node("hitl_review", hitl_review)
    graph.add_node("update_state", update_state_after_tools)

    # Set entry point
    graph.set_entry_point("agent_reason")

    # Conditional routing from agent
    graph.add_conditional_edges(
        "agent_reason",
        route_action,
        {
            "tools": "tools",
            "hitl_review": "hitl_review",
            END: END,
        },
    )

    # After tool execution, update state tracking then return to agent
    graph.add_edge("tools", "update_state")
    graph.add_edge("update_state", "agent_reason")

    # After HITL review, route based on decision
    graph.add_conditional_edges(
        "hitl_review",
        route_after_hitl,
        {
            "tools": "tools",
            "agent_reason": "agent_reason",
        },
    )

    return graph


def compile_graph(
    config: CytoSeqConfig,
    db_path: str | Path | None = None,
    recursion_limit: int = DEFAULT_RECURSION_LIMIT,
):
    """Compile the graph with SQLite checkpointer.

    Args:
        config: scAgent configuration.
        db_path: Path to SQLite database for checkpointing.
                 If None, uses in-memory checkpointer.
        recursion_limit: Maximum number of graph steps before stopping.

    Returns:
        Compiled graph, checkpointer, and recursion_limit.
    """
    graph = build_graph(config)

    if db_path is not None:
        db_path = str(db_path)
        checkpointer = SqliteSaver.from_conn_string(db_path)
    else:
        checkpointer = SqliteSaver.from_conn_string(":memory:")

    compiled = graph.compile(checkpointer=checkpointer)
    return compiled, checkpointer, recursion_limit
