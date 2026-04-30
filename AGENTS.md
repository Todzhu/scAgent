# scAgent

Autonomous single-cell RNA-seq analysis agent powered by LangGraph and scverse.

## Project Overview

A ReAct-loop agent that receives scRNA-seq quantification data and autonomously executes the full analysis pipeline (QC → normalization → integration → clustering → annotation → DE → pathway/perturbation analysis), making scientific decisions at each step.

## Tech Stack

- **Agent framework**: LangGraph StateGraph (ReAct loop), LangChain (tool binding, LLM providers)
- **LLM**: Multi-provider — Codex Sonnet (default), configurable via `configs/default.yaml`
- **scRNA-seq**: scanpy, anndata, scvi-tools, celltypist, decoupler, pertpy, scrublet, pydeseq2
- **Infrastructure**: Pydantic (config), Typer (CLI), Rich (output), structlog (logging)
- **Build**: Hatchling, Python >=3.10

## Project Structure

```
src/scagent/
├── state.py          # CytoSeqState TypedDict (LangGraph state)
├── config.py         # Pydantic config models + YAML loader
├── utils.py          # MAD calculation, path helpers, doublet rate estimation
├── prompts.py        # System prompt templates
├── agent.py          # LLM setup (create_llm) + agent reasoning node
├── hitl.py           # Human-in-the-loop interrupt logic
├── graph.py          # StateGraph build + compile (with SQLite checkpointer)
├── cli.py            # Typer CLI: `run` and `resume` commands
└── tools/            # 12 modules, 26 @tool functions
    ├── __init__.py   # ALL_TOOLS list (import all tools here)
    ├── io_tools.py
    ├── inspect_tools.py
    ├── qc_tools.py
    ├── normalization_tools.py
    ├── feature_tools.py
    ├── dimred_tools.py
    ├── integration_tools.py
    ├── clustering_tools.py
    ├── annotation_tools.py
    ├── de_tools.py
    ├── pathway_tools.py
    └── perturbation_tools.py
```

## Key Architecture Decisions

- **AnnData via file path**: Tools receive `adata_path: str`, load h5ad, process, save back. AnnData objects are never passed in state (not JSON-serializable). This enables checkpointing and interrupt/resume.
- **HITL tools**: Only `filter_cells` and `remove_doublets` trigger human-in-the-loop interrupt. Controlled by `--no-hitl` flag or `config.hitl`.
- **Tool pattern**: Every `@tool` function follows: load h5ad → execute → save h5ad → return text summary. Errors return `"ERROR: ..."` strings (agent-readable).
- **Graph flow**: `agent_reason → route_action → {tools | hitl_review | END} → agent_reason → ...`

## Commands

```bash
pip install -e .                                      # Install
pip install -e ".[dev]"                               # Install with dev deps
scagent run <input.h5ad> [--config] [--output]  # Run analysis
scagent run <input.h5ad> --no-hitl              # Fully autonomous
scagent resume <thread-id>                      # Resume from checkpoint
pytest tests/                                         # Run tests
```

## Adding a New Tool

1. Create or edit the appropriate module in `src/scagent/tools/`
2. Use `@tool` decorator from `langchain_core.tools`
3. First parameter must be `adata_path: str`; return a string summary
4. Wrap body in `try/except`, return `f"ERROR: {e}"` on failure
5. Use `structlog.get_logger()` for logging
6. Add the import and tool reference to `tools/__init__.py` → `ALL_TOOLS`

## Configuration

All defaults live in `configs/default.yaml`. Override per-run with `--config path/to/custom.yaml`. Config is validated by Pydantic models in `config.py`.

## Testing

- Fixtures in `tests/conftest.py` provide small AnnData objects (200-300 cells, 100 genes)
- Tool tests invoke `.invoke()` directly on the `@tool` functions
- Run: `pytest tests/ -v`
