"""Normalization tools for scRNA-seq count data."""

from __future__ import annotations

import anndata as ad
import numpy as np
import scanpy as sc
import structlog
from langchain_core.tools import tool

logger = structlog.get_logger()


@tool
def normalize_shifted_log(
    adata_path: str, target_sum: float | None = None
) -> str:
    """Perform shifted log normalization (normalize_total + log1p).

    Stores raw counts in adata.raw before normalization.

    Args:
        adata_path: Path to the h5ad file.
        target_sum: Target total counts per cell. None = median library size.
    """
    try:
        adata = ad.read_h5ad(adata_path)

        # Store raw counts if not already saved
        if adata.raw is None:
            adata.raw = adata.copy()

        sc.pp.normalize_total(adata, target_sum=target_sum)
        sc.pp.log1p(adata)

        adata.write_h5ad(adata_path)

        actual_target = target_sum if target_sum is not None else "median library size"
        summary = (
            f"Shifted log normalization complete:\n"
            f"  Method: normalize_total + log1p\n"
            f"  Target sum: {actual_target}\n"
            f"  Raw counts stored in .raw\n"
            f"  Shape: {adata.n_obs} cells x {adata.n_vars} genes\n"
            f"  Saved to: {adata_path}"
        )
        logger.info("normalized_shifted_log", target_sum=actual_target)
        return summary
    except Exception as e:
        logger.error("normalize_shifted_log_failed", error=str(e))
        return f"ERROR: Failed to perform shifted log normalization: {e}"


@tool
def normalize_pearson_residuals(adata_path: str) -> str:
    """Perform analytic Pearson residuals normalization.

    Uses scanpy's experimental Pearson residuals implementation.

    Args:
        adata_path: Path to the h5ad file.
    """
    try:
        adata = ad.read_h5ad(adata_path)

        # Store raw counts if not already saved
        if adata.raw is None:
            adata.raw = adata.copy()

        sc.experimental.pp.normalize_pearson_residuals(adata)

        adata.write_h5ad(adata_path)

        summary = (
            f"Pearson residuals normalization complete:\n"
            f"  Method: analytic Pearson residuals\n"
            f"  Raw counts stored in .raw\n"
            f"  Shape: {adata.n_obs} cells x {adata.n_vars} genes\n"
            f"  Saved to: {adata_path}"
        )
        logger.info("normalized_pearson_residuals")
        return summary
    except Exception as e:
        logger.error("normalize_pearson_residuals_failed", error=str(e))
        return f"ERROR: Failed to perform Pearson residuals normalization: {e}"
