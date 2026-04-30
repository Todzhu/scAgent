"""Tests for HITL logic."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage

from scagent.hitl import HITL_TOOLS, needs_hitl


class TestNeedsHitl:
    def test_hitl_disabled(self):
        msg = AIMessage(
            content="",
            tool_calls=[{"id": "1", "name": "filter_cells", "args": {}}],
        )
        state = {"messages": [msg], "config": {"hitl": False}}
        assert needs_hitl(state) is False

    def test_hitl_tool_detected(self):
        msg = AIMessage(
            content="",
            tool_calls=[{"id": "1", "name": "filter_cells", "args": {}}],
        )
        state = {"messages": [msg], "config": {"hitl": True}}
        assert needs_hitl(state) is True

    def test_non_hitl_tool(self):
        msg = AIMessage(
            content="",
            tool_calls=[{"id": "1", "name": "run_pca", "args": {}}],
        )
        state = {"messages": [msg], "config": {"hitl": True}}
        assert needs_hitl(state) is False

    def test_empty_messages(self):
        state = {"messages": [], "config": {"hitl": True}}
        assert needs_hitl(state) is False

    def test_human_message_last(self):
        state = {
            "messages": [HumanMessage(content="hi")],
            "config": {"hitl": True},
        }
        assert needs_hitl(state) is False

    def test_no_tool_calls(self):
        msg = AIMessage(content="No tools needed.")
        state = {"messages": [msg], "config": {"hitl": True}}
        assert needs_hitl(state) is False

    def test_remove_doublets_detected(self):
        msg = AIMessage(
            content="",
            tool_calls=[{"id": "1", "name": "remove_doublets", "args": {}}],
        )
        state = {"messages": [msg], "config": {"hitl": True}}
        assert needs_hitl(state) is True

    def test_mixed_tool_calls_with_hitl(self):
        """When both HITL and non-HITL tools are called, needs_hitl should return True."""
        msg = AIMessage(
            content="",
            tool_calls=[
                {"id": "1", "name": "run_pca", "args": {}},
                {"id": "2", "name": "filter_cells", "args": {}},
            ],
        )
        state = {"messages": [msg], "config": {"hitl": True}}
        assert needs_hitl(state) is True


class TestHitlTools:
    def test_expected_tools(self):
        assert "filter_cells" in HITL_TOOLS
        assert "remove_doublets" in HITL_TOOLS
        assert len(HITL_TOOLS) == 2
