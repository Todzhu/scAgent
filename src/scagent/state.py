"""LangGraph state definition for scAgent."""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class CytoSeqState(TypedDict):
    """State object passed through the LangGraph ReAct loop.

    AnnData is passed via file path (not in-memory) because:
    1. LangGraph state must be JSON-serializable for checkpointing
    2. Supports interrupt/resume across sessions
    3. Intermediate results are traceable on disk
    """

    messages: Annotated[list[AnyMessage], add_messages]
    adata_path: str
    output_dir: str
    current_step: str
    completed_steps: list[str]
    pipeline_metrics: dict
    config: dict
    has_batch: bool
    has_perturbation: bool
    last_error: str | None
