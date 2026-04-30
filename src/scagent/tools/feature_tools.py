"""Feature selection tools for scAgent."""

from __future__ import annotations

import anndata as ad
import scanpy as sc
import structlog
from langchain_core.tools import tool

logger = structlog.get_logger()


@tool
def select_hvg(
    adata_path: str,
    method: str = "seurat_v3",  # 'seurat_v3' or 'cell_ranger'
    n_top_genes: int = 2000,
    batch_key: str | None = None,
) -> str:
    """Select highly variable genes (HVGs) using scanpy.

    Identifies genes with high cell-to-cell variability, which are most
    informative for downstream analysis like PCA and clustering.

    Args:
        adata_path: Path to the AnnData .h5ad file.
        method: HVG selection method ('seurat_v3' or 'cell_ranger').
        n_top_genes: Number of top variable genes to select.
        batch_key: Obs column for batch-aware HVG selection. If provided,
            HVGs are selected per batch and combined.

    Returns:
        Summary string with the number of HVGs selected.
    """
    try:
        logger.info(
            "select_hvg.start",
            adata_path=adata_path,
            method=method,
            n_top_genes=n_top_genes,
            batch_key=batch_key,
        )
        adata = ad.read_h5ad(adata_path)

        kwargs: dict = {
            "flavor": method,
            "n_top_genes": n_top_genes,
            "subset": False,
        }
        if batch_key is not None:
            if batch_key not in adata.obs.columns:
                return f"ERROR: batch_key '{batch_key}' not found in adata.obs"
            kwargs["batch_key"] = batch_key

        sc.pp.highly_variable_genes(adata, **kwargs)

        n_hvg = int(adata.var["highly_variable"].sum())
        logger.info("select_hvg.done", n_hvg=n_hvg)

        adata.write_h5ad(adata_path)
        return (
            f"Selected {n_hvg} highly variable genes using method='{method}' "
            f"(requested n_top_genes={n_top_genes}). "
            f"Results stored in adata.var['highly_variable']."
        )
    except Exception as e:
        logger.error("select_hvg.error", error=str(e))
        return f"ERROR: Failed to select HVGs: {e}"
