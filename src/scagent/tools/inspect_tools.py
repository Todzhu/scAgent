"""Inspection tools for exploring and summarizing scRNA-seq data."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import scanpy as sc
import structlog
from langchain_core.tools import tool

from scagent.utils import figures_dir

matplotlib.use("Agg")

logger = structlog.get_logger()

BATCH_COLUMNS = {"batch", "sample", "donor", "patient", "library", "pool"}
PERTURBATION_COLUMNS = {
    "perturbation",
    "condition",
    "treatment",
    "guide",
    "guide_id",
    "gene_target",
}


@tool
def describe_adata(adata_path: str) -> str:
    """Describe the structure and contents of an AnnData object.

    Reports shape, column names, obsm/uns keys, and flags whether
    batch or perturbation columns are detected.

    Args:
        adata_path: Path to the h5ad file.
    """
    try:
        adata = ad.read_h5ad(adata_path)

        obs_cols = list(adata.obs.columns)
        var_cols = list(adata.var.columns)
        obsm_keys = list(adata.obsm.keys())
        uns_keys = list(adata.uns.keys())

        # Detect batch / perturbation columns
        obs_lower = {c.lower(): c for c in obs_cols}
        detected_batch = [
            obs_lower[k] for k in BATCH_COLUMNS if k in obs_lower
        ]
        detected_pert = [
            obs_lower[k] for k in PERTURBATION_COLUMNS if k in obs_lower
        ]

        summary = (
            f"AnnData: {adata_path}\n"
            f"  Shape: {adata.n_obs} cells x {adata.n_vars} genes\n"
            f"  obs columns ({len(obs_cols)}): {obs_cols}\n"
            f"  var columns ({len(var_cols)}): {var_cols}\n"
            f"  obsm keys: {obsm_keys}\n"
            f"  uns keys: {uns_keys}\n"
            f"  Batch columns detected: {detected_batch or 'None'}\n"
            f"  Perturbation columns detected: {detected_pert or 'None'}"
        )
        logger.info(
            "adata_described",
            n_cells=adata.n_obs,
            batch_cols=detected_batch,
            pert_cols=detected_pert,
        )
        return summary
    except Exception as e:
        logger.error("describe_adata_failed", error=str(e))
        return f"ERROR: Failed to describe adata: {e}"


@tool
def compute_qc_statistics(adata_path: str) -> str:
    """Compute basic QC statistics for the dataset.

    Reports cells per sample (if batch column exists), median genes/cell,
    median counts/cell, and other summary statistics.

    Args:
        adata_path: Path to the h5ad file.
    """
    try:
        adata = ad.read_h5ad(adata_path)

        # Ensure QC metrics exist
        if "n_genes_by_counts" not in adata.obs.columns:
            sc.pp.calculate_qc_metrics(adata, inplace=True)

        lines = [f"QC Statistics for {adata_path}"]
        lines.append(f"  Total cells: {adata.n_obs}")
        lines.append(f"  Total genes: {adata.n_vars}")
        lines.append(
            f"  Median genes/cell: {np.median(adata.obs['n_genes_by_counts']):.0f}"
        )
        lines.append(
            f"  Median counts/cell: {np.median(adata.obs['total_counts']):.0f}"
        )

        if "pct_counts_mito" in adata.obs.columns:
            lines.append(
                f"  Median % mito: {np.median(adata.obs['pct_counts_mito']):.2f}%"
            )

        # Per-sample breakdown if a batch column is present
        obs_lower = {c.lower(): c for c in adata.obs.columns}
        batch_col = None
        for candidate in BATCH_COLUMNS:
            if candidate in obs_lower:
                batch_col = obs_lower[candidate]
                break

        if batch_col is not None:
            lines.append(f"\n  Per-{batch_col} breakdown:")
            for val, sub in adata.obs.groupby(batch_col):
                lines.append(
                    f"    {val}: {len(sub)} cells, "
                    f"median genes={np.median(sub['n_genes_by_counts']):.0f}, "
                    f"median counts={np.median(sub['total_counts']):.0f}"
                )

        logger.info("qc_statistics_computed", n_cells=adata.n_obs)
        return "\n".join(lines)
    except Exception as e:
        logger.error("compute_qc_statistics_failed", error=str(e))
        return f"ERROR: Failed to compute QC statistics: {e}"


@tool
def plot_qc_metrics(adata_path: str, output_dir: str) -> str:
    """Generate violin plots for key QC metrics.

    Creates plots for n_genes_by_counts, total_counts, and pct_counts_mito
    (if available). Saves figures to the output figures directory.

    Args:
        adata_path: Path to the h5ad file.
        output_dir: Base output directory.
    """
    try:
        adata = ad.read_h5ad(adata_path)

        if "n_genes_by_counts" not in adata.obs.columns:
            sc.pp.calculate_qc_metrics(adata, inplace=True)

        fig_dir = figures_dir(output_dir)
        saved_paths = []

        metrics = ["n_genes_by_counts", "total_counts"]
        if "pct_counts_mito" in adata.obs.columns:
            metrics.append("pct_counts_mito")

        for metric in metrics:
            sc.pl.violin(adata, keys=metric, show=False)
            fig_path = str(fig_dir / f"violin_{metric}.png")
            plt.savefig(fig_path, dpi=150, bbox_inches="tight")
            plt.close()
            saved_paths.append(fig_path)

        logger.info("qc_plots_saved", n_plots=len(saved_paths))
        return (
            f"QC violin plots saved:\n"
            + "\n".join(f"  {p}" for p in saved_paths)
        )
    except Exception as e:
        logger.error("plot_qc_metrics_failed", error=str(e))
        return f"ERROR: Failed to plot QC metrics: {e}"
