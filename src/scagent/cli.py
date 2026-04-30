"""Typer CLI entry point for scAgent."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

import structlog
import typer
from langchain_core.messages import HumanMessage
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from scagent.config import load_config
from scagent.graph import compile_graph

logger = structlog.get_logger()
console = Console()
app = typer.Typer(
    name="scagent",
    help="scAgent: autonomous single-cell RNA-seq analysis agent.",
)


def _configure_logging() -> None:
    """Configure structlog with structured output and level filtering."""
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.StackInfoRenderer(),
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


@app.callback()
def main_callback() -> None:
    """Initialize logging on app startup."""
    _configure_logging()


@app.command()
def run(
    input_path: str = typer.Argument(..., help="Path to input data (h5ad, 10x mtx dir, or 10x h5)"),
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to YAML config file"),
    output: str = typer.Option("./scagent_output", "--output", "-o", help="Output directory"),
    no_hitl: bool = typer.Option(False, "--no-hitl", help="Disable human-in-the-loop confirmations"),
    thread_id: str | None = typer.Option(None, "--thread-id", help="Thread ID for resuming"),
) -> None:
    """Run the scAgent analysis pipeline."""
    cfg = load_config(config)
    if no_hitl:
        cfg.hitl = False

    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)
    db_path = output_dir / "checkpoints.db"

    compiled, checkpointer, recursion_limit = compile_graph(cfg, db_path=db_path)

    tid = thread_id or str(uuid.uuid4())
    console.print(Panel(f"Thread ID: [bold]{tid}[/bold]\nUse this to resume if interrupted."))

    initial_state = {
        "messages": [
            HumanMessage(
                content=f"Analyze the single-cell RNA-seq data at: {input_path}\n"
                f"Output directory: {output}\n"
                f"Please start by loading and inspecting the data, then proceed "
                f"through the full analysis pipeline."
            )
        ],
        "adata_path": "",
        "output_dir": str(output_dir),
        "current_step": "start",
        "completed_steps": [],
        "pipeline_metrics": {},
        "config": cfg.model_dump(),
        "has_batch": False,
        "has_perturbation": False,
        "last_error": None,
    }

    graph_config = {"configurable": {"thread_id": tid}, "recursion_limit": recursion_limit}

    console.print("\n[bold green]Starting scAgent analysis...[/bold green]\n")

    try:
        _run_graph_loop(compiled, initial_state, graph_config)
    finally:
        checkpointer.conn.close()


@app.command()
def resume(
    thread_id: str = typer.Argument(..., help="Thread ID to resume"),
    output: str = typer.Option("./scagent_output", "--output", "-o", help="Output directory"),
    config: Path | None = typer.Option(None, "--config", "-c", help="Path to YAML config file"),
) -> None:
    """Resume a previously interrupted analysis."""
    cfg = load_config(config)
    output_dir = Path(output)
    db_path = output_dir / "checkpoints.db"

    if not db_path.exists():
        console.print(f"[red]No checkpoint database found at {db_path}[/red]")
        raise typer.Exit(1)

    compiled, checkpointer, recursion_limit = compile_graph(cfg, db_path=db_path)

    graph_config = {"configurable": {"thread_id": thread_id}, "recursion_limit": recursion_limit}

    console.print(f"\n[bold green]Resuming analysis for thread {thread_id}...[/bold green]\n")

    try:
        # Resume with None input to continue from checkpoint
        _run_graph_loop(compiled, None, graph_config)
    finally:
        checkpointer.conn.close()


def _run_graph_loop(compiled, initial_input, graph_config) -> None:
    """Execute the graph with streaming and HITL handling."""
    try:
        for event in compiled.stream(initial_input, config=graph_config, stream_mode="updates"):
            for node_name, updates in event.items():
                if node_name == "agent_reason":
                    _display_agent_message(updates)
                elif node_name == "tools":
                    _display_tool_results(updates)
                elif node_name == "__interrupt__":
                    _handle_interrupt(compiled, graph_config, updates)

    except KeyboardInterrupt:
        console.print("\n[yellow]Analysis interrupted. Use 'resume' command to continue.[/yellow]")
        return

    except Exception as e:
        logger.exception("graph_execution_error")
        console.print(f"\n[red]Error: {e}[/red]")
        raise typer.Exit(1)

    console.print("\n[bold green]Analysis complete![/bold green]")


def _display_agent_message(updates: dict) -> None:
    """Display agent reasoning to the console."""
    messages = updates.get("messages", [])
    for msg in messages:
        if hasattr(msg, "content") and msg.content:
            console.print(Panel(str(msg.content), title="Agent", border_style="blue"))
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for tc in msg.tool_calls:
                console.print(f"  [dim]Calling tool: {tc['name']}({tc['args']})[/dim]")


def _display_tool_results(updates: dict) -> None:
    """Display tool execution results."""
    messages = updates.get("messages", [])
    for msg in messages:
        if hasattr(msg, "content"):
            content = str(msg.content)
            if content.startswith("ERROR:"):
                console.print(Panel(content, title="Tool Error", border_style="red"))
            else:
                console.print(Panel(content, title="Tool Result", border_style="green"))


def _handle_interrupt(compiled, graph_config, updates: dict) -> None:
    """Handle HITL interrupt by prompting the user."""
    console.print("\n[bold yellow]--- Human Review Required ---[/bold yellow]")

    # Display interrupt data
    if isinstance(updates, dict):
        review = updates.get("review_prompt", "Please review the pending action.")
        console.print(review)

    decision = Prompt.ask(
        "\nYour decision",
        choices=["approve", "reject", "modify"],
        default="approve",
    )

    feedback = ""
    if decision in ("reject", "modify"):
        feedback = Prompt.ask("Feedback / modified parameters")

    # Resume the graph with the user's decision using Command
    from langgraph.types import Command

    compiled.invoke(
        Command(resume={"decision": decision, "feedback": feedback}),
        config=graph_config,
    )


if __name__ == "__main__":
    app()
