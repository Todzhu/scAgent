"""I/O tools for loading, checkpointing, and exporting scRNA-seq data."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import anndata as ad
import scanpy as sc
import structlog
from langchain_core.tools import tool

from scagent.utils import ensure_output_dir

logger = structlog.get_logger()


@tool
def load_data(input_path: str, output_dir: str, sample_dict_json: str = "") -> str:
    """Load single-cell data from h5ad, 10x mtx, or 10x h5 format.

    Supports two modes:
    1. Single-file mode (default): loads one .h5ad, .mtx, or .h5 file.
    2. Multi-sample mode: when sample_dict_json is provided, input_path is
       treated as the root data directory. Each sample's folder lives directly
       under that directory. Adds 'sample' and 'group' columns to obs and
       concatenates all samples into one AnnData.

    Args:
        input_path: Path to input file (.h5ad, .mtx, .h5), OR the root
            directory containing per-sample sub-folders when sample_dict_json
            is provided.
        output_dir: Directory to save the processed h5ad file.
        sample_dict_json: Optional JSON string mapping group labels to lists of
            sample folder names, e.g.
            '{"A": ["A1", "A2"], "HC": ["HC1", "HC2"], "R": ["R1", "R4"]}'.
            When provided, multi-sample mode is activated.
    """
    try:
        # ── Multi-sample mode ─────────────────────────────────────────────
        if sample_dict_json:
            sample_dict = json.loads(sample_dict_json)
            data_dir = Path(input_path)

            logger.info(
                "loading_multi_sample",
                data_dir=str(data_dir),
                n_groups=len(sample_dict),
            )

            adatas_list = []
            missing = []
            for group, sample_list in sample_dict.items():
                for sample in sample_list:
                    sample_path = data_dir / sample
                    if not sample_path.is_dir():
                        missing.append(str(sample_path))
                        continue
                    s_adata = sc.read_10x_mtx(
                        str(sample_path),
                        var_names="gene_symbols",
                        cache=True,
                    )
                    s_adata.obs["sample"] = sample
                    s_adata.obs["group"] = group
                    adatas_list.append(s_adata)
                    logger.info(
                        "sample_loaded",
                        sample=sample,
                        group=group,
                        n_cells=s_adata.n_obs,
                    )

            if not adatas_list:
                return f"ERROR: No samples could be loaded. Missing paths: {missing}"

            adata = ad.concat(adatas_list, uns_merge="unique", index_unique="-")
            adata.obs_names_make_unique()
            adata.var_names_make_unique()

            name = data_dir.name
            warning = ""
            if missing:
                warning = f"\n  WARNING: {len(missing)} sample path(s) not found: {missing}"

            out_dir = ensure_output_dir(output_dir)
            out_path = str(out_dir / f"{name}.h5ad")
            adata.write_h5ad(out_path)

            groups_summary = {
                g: s for g, s in sample_dict.items()
            }
            summary = (
                f"Multi-sample load complete ({len(adatas_list)} samples):\n"
                f"  Groups: {groups_summary}\n"
                f"  Shape: {adata.n_obs} cells x {adata.n_vars} genes\n"
                f"  obs columns: {list(adata.obs.columns)}\n"
                f"  Saved to: {out_path}"
                f"{warning}"
            )
            logger.info(
                "multi_sample_loaded",
                n_samples=len(adatas_list),
                n_cells=adata.n_obs,
                n_genes=adata.n_vars,
            )
            return summary

        # ── Single-file mode ──────────────────────────────────────────────
        input_path_obj = Path(input_path)
        suffix = input_path_obj.suffix.lower()
        name = input_path_obj.stem

        logger.info("loading_data", path=input_path, format=suffix)

        if suffix == ".h5ad":
            adata = ad.read_h5ad(input_path)
        elif suffix == ".mtx":
            # Expect parent directory to contain barcodes and features/genes
            mtx_dir = input_path_obj.parent
            adata = sc.read_10x_mtx(str(mtx_dir))
        elif suffix == ".h5":
            adata = sc.read_10x_h5(input_path)
        else:
            return f"ERROR: Unsupported file format '{suffix}'. Supported: .h5ad, .mtx, .h5"

        adata.var_names_make_unique()

        out_dir = ensure_output_dir(output_dir)
        out_path = str(out_dir / f"{name}.h5ad")
        adata.write_h5ad(out_path)

        obs_cols = list(adata.obs.columns)
        var_cols = list(adata.var.columns)

        summary = (
            f"Loaded dataset from {input_path}\n"
            f"  Shape: {adata.n_obs} cells x {adata.n_vars} genes\n"
            f"  obs columns: {obs_cols}\n"
            f"  var columns: {var_cols}\n"
            f"  Saved to: {out_path}"
        )
        logger.info("data_loaded", n_cells=adata.n_obs, n_genes=adata.n_vars)
        return summary

    except Exception as e:
        logger.error("load_data_failed", error=str(e))
        return f"ERROR: Failed to load data: {e}"


@tool
def save_checkpoint(adata_path: str, output_dir: str, step_name: str) -> str:
    """Save a checkpoint copy of the current AnnData file.

    Args:
        adata_path: Path to the current h5ad file.
        output_dir: Base output directory.
        step_name: Name of the pipeline step (used as filename).
    """
    try:
        ckpt_dir = ensure_output_dir(Path(output_dir) / "checkpoints")
        ckpt_path = str(ckpt_dir / f"{step_name}.h5ad")
        shutil.copy2(adata_path, ckpt_path)
        logger.info("checkpoint_saved", step=step_name, path=ckpt_path)
        return f"Checkpoint saved: {ckpt_path}"
    except Exception as e:
        logger.error("save_checkpoint_failed", error=str(e))
        return f"ERROR: Failed to save checkpoint: {e}"


@tool
def export_results(adata_path: str, output_dir: str) -> str:
    """Export final results: h5ad, obs metadata CSV, and summary JSON.

    Args:
        adata_path: Path to the final h5ad file.
        output_dir: Base output directory.
    """
    try:
        adata = ad.read_h5ad(adata_path)
        out_dir = ensure_output_dir(output_dir)

        # Save final h5ad
        final_h5ad = str(out_dir / "final.h5ad")
        adata.write_h5ad(final_h5ad)

        # Save obs metadata as CSV
        obs_csv = str(out_dir / "obs_metadata.csv")
        adata.obs.to_csv(obs_csv)

        # Build summary JSON
        summary_data = {
            "n_cells": int(adata.n_obs),
            "n_genes": int(adata.n_vars),
            "obs_columns": list(adata.obs.columns),
            "var_columns": list(adata.var.columns),
            "obsm_keys": list(adata.obsm.keys()),
            "uns_keys": list(adata.uns.keys()),
        }
        summary_json = str(out_dir / "summary.json")
        with open(summary_json, "w") as f:
            json.dump(summary_data, f, indent=2)

        logger.info("results_exported", output_dir=output_dir)
        return (
            f"Results exported to {output_dir}:\n"
            f"  h5ad: {final_h5ad}\n"
            f"  obs CSV: {obs_csv}\n"
            f"  summary JSON: {summary_json}"
        )
    except Exception as e:
        logger.error("export_results_failed", error=str(e))
        return f"ERROR: Failed to export results: {e}"
