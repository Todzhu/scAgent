"""Quality control tools for filtering and doublet detection."""

from __future__ import annotations

import anndata as ad
import numpy as np
import scanpy as sc
import scrublet as scr
import structlog
from langchain_core.tools import tool

from scagent.utils import estimate_doublet_rate, mad_based_outlier

logger = structlog.get_logger()


@tool
def calculate_qc_metrics(adata_path: str, mito_prefix: str = "MT-") -> str:
    """Calculate QC metrics including mitochondrial gene percentages.

    Adds n_genes_by_counts, total_counts, pct_counts_mito to obs.

    Args:
        adata_path: Path to the h5ad file.
        mito_prefix: Prefix for mitochondrial genes (default "MT-").
    """
    try:
        adata = ad.read_h5ad(adata_path)

        adata.var["mt"] = adata.var_names.str.startswith(mito_prefix)
        n_mito = int(adata.var["mt"].sum())

        sc.pp.calculate_qc_metrics(
            adata, qc_vars=["mt"], percent_top=None, inplace=True
        )

        adata.write_h5ad(adata_path)

        summary = (
            f"QC metrics calculated (mito_prefix='{mito_prefix}'):\n"
            f"  Mitochondrial genes found: {n_mito}\n"
            f"  Median genes/cell: {np.median(adata.obs['n_genes_by_counts']):.0f}\n"
            f"  Median counts/cell: {np.median(adata.obs['total_counts']):.0f}\n"
            f"  Median % mito: {np.median(adata.obs['pct_counts_mito']):.2f}%\n"
            f"  Saved to: {adata_path}"
        )
        logger.info("qc_metrics_calculated", n_mito_genes=n_mito)
        return summary
    except Exception as e:
        logger.error("calculate_qc_metrics_failed", error=str(e))
        return f"ERROR: Failed to calculate QC metrics: {e}"


@tool
def filter_cells(
    adata_path: str,
    min_genes: int = 200,
    min_cells: int = 3,
    mad_n_genes: float = 5.0,
    mad_n_counts: float = 5.0,
    mad_pct_mito: float = 3.0,
) -> str:
    """Filter cells and genes using MAD-based thresholds.

    Applies minimum gene/cell filters, then uses MAD-based outlier detection
    for n_genes_by_counts, total_counts, and pct_counts_mito.

    [HITL] This step removes cells — the agent should verify thresholds
    with the user before proceeding.

    Args:
        adata_path: Path to the h5ad file.
        min_genes: Minimum genes per cell.
        min_cells: Minimum cells per gene.
        mad_n_genes: Number of MADs for n_genes_by_counts outlier detection.
        mad_n_counts: Number of MADs for total_counts outlier detection.
        mad_pct_mito: Number of MADs for pct_counts_mito outlier detection.
    """
    try:
        adata = ad.read_h5ad(adata_path)
        n_cells_before = adata.n_obs
        n_genes_before = adata.n_vars

        # Ensure QC metrics exist
        if "n_genes_by_counts" not in adata.obs.columns:
            return "ERROR: QC metrics not found. Run calculate_qc_metrics first."

        # Basic filters
        sc.pp.filter_cells(adata, min_genes=min_genes)
        sc.pp.filter_genes(adata, min_cells=min_cells)

        # MAD-based filtering
        thresholds = {}

        lo, hi, mask = mad_based_outlier(
            adata.obs["n_genes_by_counts"].values, n_mads=mad_n_genes
        )
        thresholds["n_genes_by_counts"] = (lo, hi)
        adata = adata[~mask].copy()

        lo, hi, mask = mad_based_outlier(
            adata.obs["total_counts"].values, n_mads=mad_n_counts
        )
        thresholds["total_counts"] = (lo, hi)
        adata = adata[~mask].copy()

        if "pct_counts_mito" in adata.obs.columns:
            lo, hi, mask = mad_based_outlier(
                adata.obs["pct_counts_mito"].values, n_mads=mad_pct_mito
            )
            thresholds["pct_counts_mito"] = (lo, hi)
            adata = adata[~mask].copy()

        adata.write_h5ad(adata_path)

        threshold_lines = "\n".join(
            f"    {k}: [{lo:.1f}, {hi:.1f}]"
            for k, (lo, hi) in thresholds.items()
        )

        summary = (
            f"[HITL] Cell filtering complete:\n"
            f"  Cells: {n_cells_before} -> {adata.n_obs} "
            f"(removed {n_cells_before - adata.n_obs})\n"
            f"  Genes: {n_genes_before} -> {adata.n_vars} "
            f"(removed {n_genes_before - adata.n_vars})\n"
            f"  MAD thresholds used:\n{threshold_lines}\n"
            f"  Saved to: {adata_path}"
        )
        logger.info(
            "cells_filtered",
            before=n_cells_before,
            after=adata.n_obs,
            removed=n_cells_before - adata.n_obs,
        )
        return summary
    except Exception as e:
        logger.error("filter_cells_failed", error=str(e))
        return f"ERROR: Failed to filter cells: {e}"


@tool
def detect_doublets(
    adata_path: str, expected_rate: float | None = None
) -> str:
    """Detect doublets using Scrublet.

    Stores doublet scores and predictions in obs columns
    'doublet_score' and 'predicted_doublet'.

    Args:
        adata_path: Path to the h5ad file.
        expected_rate: Expected doublet rate. None = auto-estimate from cell count.
    """
    try:
        adata = ad.read_h5ad(adata_path)

        if expected_rate is None:
            expected_rate = estimate_doublet_rate(adata.n_obs)

        logger.info(
            "detecting_doublets",
            n_cells=adata.n_obs,
            expected_rate=expected_rate,
        )

        scrub = scr.Scrublet(adata.X, expected_doublet_rate=expected_rate)
        scores, predictions = scrub.scrub_doublets()

        adata.obs["doublet_score"] = scores
        adata.obs["predicted_doublet"] = predictions

        n_doublets = int(predictions.sum())
        doublet_pct = 100 * n_doublets / adata.n_obs

        adata.write_h5ad(adata_path)

        summary = (
            f"Doublet detection complete (Scrublet):\n"
            f"  Expected rate: {expected_rate:.3f}\n"
            f"  Detected doublets: {n_doublets} / {adata.n_obs} "
            f"({doublet_pct:.1f}%)\n"
            f"  Threshold used: {scrub.threshold_:.3f}\n"
            f"  Columns added: doublet_score, predicted_doublet\n"
            f"  Saved to: {adata_path}"
        )
        logger.info(
            "doublets_detected", n_doublets=n_doublets, rate=doublet_pct
        )
        return summary
    except Exception as e:
        logger.error("detect_doublets_failed", error=str(e))
        return f"ERROR: Failed to detect doublets: {e}"


@tool
def remove_doublets(
    adata_path: str, score_threshold: float | None = None
) -> str:
    """Remove predicted doublets from the dataset.

    [HITL] This step removes cells — the agent should verify with the user.

    Args:
        adata_path: Path to the h5ad file.
        score_threshold: Custom score threshold. None = use Scrublet's auto-threshold
            (requires 'predicted_doublet' column from detect_doublets).
    """
    try:
        adata = ad.read_h5ad(adata_path)
        n_before = adata.n_obs

        if "doublet_score" not in adata.obs.columns:
            return "ERROR: Run detect_doublets first — 'doublet_score' column not found."

        if score_threshold is not None:
            mask = adata.obs["doublet_score"] < score_threshold
        else:
            if "predicted_doublet" not in adata.obs.columns:
                return "ERROR: No 'predicted_doublet' column and no score_threshold provided."
            mask = ~adata.obs["predicted_doublet"]

        adata = adata[mask].copy()
        n_removed = n_before - adata.n_obs

        adata.write_h5ad(adata_path)

        summary = (
            f"[HITL] Doublet removal complete:\n"
            f"  Cells: {n_before} -> {adata.n_obs} (removed {n_removed})\n"
            f"  Threshold: {score_threshold if score_threshold is not None else 'auto (Scrublet)'}\n"
            f"  Saved to: {adata_path}"
        )
        logger.info(
            "doublets_removed", before=n_before, after=adata.n_obs, removed=n_removed
        )
        return summary
    except Exception as e:
        logger.error("remove_doublets_failed", error=str(e))
        return f"ERROR: Failed to remove doublets: {e}"
