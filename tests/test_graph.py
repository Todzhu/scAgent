"""Tests for graph routing and state update logic."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from scagent.graph import route_action, route_after_hitl, update_state_after_tools


class TestRouteAction:
    def test_empty_messages_returns_end(self):
        state = {"messages": [], "config": {"hitl": True}}
        assert route_action(state) == "__end__"

    def test_no_tool_calls_returns_end(self):
        state = {
            "messages": [AIMessage(content="All done.")],
            "config": {"hitl": True},
        }
        assert route_action(state) == "__end__"

    def test_human_message_returns_end(self):
        state = {
            "messages": [HumanMessage(content="hello")],
            "config": {"hitl": True},
        }
        assert route_action(state) == "__end__"

    def test_tool_calls_without_hitl_routes_to_tools(self):
        msg = AIMessage(
            content="",
            tool_calls=[{"id": "1", "name": "run_pca", "args": {"adata_path": "/tmp/x.h5ad"}}],
        )
        state = {"messages": [msg], "config": {"hitl": True}}
        assert route_action(state) == "tools"

    def test_hitl_tool_call_routes_to_hitl_review(self):
        msg = AIMessage(
            content="",
            tool_calls=[{"id": "1", "name": "filter_cells", "args": {"adata_path": "/tmp/x.h5ad"}}],
        )
        state = {"messages": [msg], "config": {"hitl": True}}
        assert route_action(state) == "hitl_review"

    def test_hitl_disabled_routes_to_tools(self):
        msg = AIMessage(
            content="",
            tool_calls=[{"id": "1", "name": "filter_cells", "args": {"adata_path": "/tmp/x.h5ad"}}],
        )
        state = {"messages": [msg], "config": {"hitl": False}}
        assert route_action(state) == "tools"


class TestRouteAfterHitl:
    def test_approve_routes_to_tools(self):
        msg = AIMessage(
            content="",
            tool_calls=[{"id": "1", "name": "filter_cells", "args": {}}],
        )
        state = {"messages": [msg]}
        assert route_after_hitl(state) == "tools"

    def test_reject_routes_to_agent(self):
        tool_msg = ToolMessage(content="HITL REJECTED: ...", tool_call_id="1")
        state = {"messages": [tool_msg]}
        assert route_after_hitl(state) == "agent_reason"

    def test_empty_messages_routes_to_agent(self):
        state = {"messages": []}
        assert route_after_hitl(state) == "agent_reason"


class TestUpdateStateAfterTools:
    def test_updates_completed_steps(self):
        tool_msg = ToolMessage(content="PCA completed.", tool_call_id="1", name="run_pca")
        state = {
            "messages": [tool_msg],
            "completed_steps": ["load"],
            "current_step": "load",
        }
        result = update_state_after_tools(state)
        assert "pca" in result["completed_steps"]
        assert result["current_step"] == "pca"

    def test_does_not_duplicate_steps(self):
        tool_msg = ToolMessage(content="PCA completed.", tool_call_id="1", name="run_pca")
        state = {
            "messages": [tool_msg],
            "completed_steps": ["load", "pca"],
            "current_step": "pca",
        }
        result = update_state_after_tools(state)
        assert result["completed_steps"].count("pca") == 1

    def test_error_does_not_update_steps(self):
        tool_msg = ToolMessage(content="ERROR: PCA failed", tool_call_id="1", name="run_pca")
        state = {
            "messages": [tool_msg],
            "completed_steps": ["load"],
            "current_step": "load",
        }
        result = update_state_after_tools(state)
        assert "pca" not in result["completed_steps"]

    def test_unknown_tool_preserves_state(self):
        tool_msg = ToolMessage(content="Done.", tool_call_id="1", name="some_unknown_tool")
        state = {
            "messages": [tool_msg],
            "completed_steps": ["load"],
            "current_step": "load",
        }
        result = update_state_after_tools(state)
        assert result["completed_steps"] == ["load"]
