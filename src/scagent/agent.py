"""Agent reasoning node and LLM setup."""

from __future__ import annotations

import structlog
from langchain_core.messages import SystemMessage

from scagent.config import CytoSeqConfig
from scagent.prompts import SYSTEM_PROMPT
from scagent.state import CytoSeqState
from scagent.tools import ALL_TOOLS

logger = structlog.get_logger()


def create_llm(config: CytoSeqConfig):
    """Create LLM instance based on configuration."""
    llm_config = config.llm

    if llm_config.provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=llm_config.model,
            temperature=llm_config.temperature,
            max_tokens=llm_config.max_tokens,
        )
    elif llm_config.provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=llm_config.model,
            temperature=llm_config.temperature,
            max_tokens=llm_config.max_tokens,
        )
    else:
        raise ValueError(f"Unsupported LLM provider: {llm_config.provider}")


def create_agent_node(config: CytoSeqConfig):
    """Create the agent reasoning node function."""
    llm = create_llm(config)
    llm_with_tools = llm.bind_tools(ALL_TOOLS)

    def agent_reason(state: CytoSeqState) -> dict:
        """Agent reasoning node: inspect state and decide next action."""
        logger.info(
            "agent_reasoning",
            current_step=state.get("current_step", "start"),
            completed_steps=state.get("completed_steps", []),
        )

        messages = state.get("messages", [])

        # Always refresh system message with current context
        context = _build_context(state)
        sys_msg = SystemMessage(content=SYSTEM_PROMPT + "\n\n" + context)
        if messages and isinstance(messages[0], SystemMessage):
            messages = [sys_msg] + messages[1:]
        else:
            messages = [sys_msg] + messages

        response = llm_with_tools.invoke(messages)

        return {"messages": [response]}

    return agent_reason


def _build_context(state: CytoSeqState) -> str:
    """Build dynamic context string from current state."""
    parts = ["## Current State"]

    adata_path = state.get("adata_path", "")
    if adata_path:
        parts.append(f"- Data file: {adata_path}")

    output_dir = state.get("output_dir", "")
    if output_dir:
        parts.append(f"- Output directory: {output_dir}")

    completed = state.get("completed_steps", [])
    if completed:
        parts.append(f"- Completed steps: {', '.join(completed)}")
    else:
        parts.append("- No steps completed yet")

    metrics = state.get("pipeline_metrics", {})
    if metrics:
        parts.append("- Pipeline metrics:")
        for k, v in metrics.items():
            parts.append(f"  - {k}: {v}")

    has_batch = state.get("has_batch", False)
    parts.append(f"- Has batch information: {has_batch}")

    has_perturbation = state.get("has_perturbation", False)
    parts.append(f"- Has perturbation data: {has_perturbation}")

    last_error = state.get("last_error")
    if last_error:
        parts.append(f"- Last error: {last_error}")

    config = state.get("config", {})
    if config:
        parts.append(f"- HITL enabled: {config.get('hitl', True)}")

    return "\n".join(parts)
