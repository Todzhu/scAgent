"""Dimensionality reduction tools for scAgent."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import scanpy as sc
import structlog
from langchain_core.tools import tool

from scagent.utils import figures_dir

logger = structlog.get_logger()


@tool
def run_pca(adata_path: str, n_comps: int = 50) -> str:
    """Run PCA on highly variable genes.

    Computes principal component analysis, storing results in
    adata.obsm['X_pca'] and variance ratios in adata.uns['pca'].

    Args:
        adata_path: Path to the AnnData .h5ad file.
        n_comps: Number of principal components to compute.

    Returns:
        Summary with variance explained by top components.
    """
    try:
        logger.info("run_pca.start", adata_path=adata_path, n_comps=n_comps)
        adata = ad.read_h5ad(adata_path)

        if "highly_variable" not in adata.var.columns:
            return "ERROR: No highly variable genes found. Run select_hvg first."

        n_comps = min(n_comps, adata.n_obs - 1, adata.var["highly_variable"].sum() - 1)
        sc.tl.pca(adata, n_comps=n_comps, use_highly_variable=True)

        var_ratio = adata.uns["pca"]["variance_ratio"]
        cumvar = np.cumsum(var_ratio)
        n_90 = int(np.searchsorted(cumvar, 0.9)) + 1

        summary_lines = [
            f"PCA completed with {n_comps} components.",
            f"Variance explained by PC1: {var_ratio[0]:.2%}",
            f"Variance explained by top 10 PCs: {cumvar[min(9, len(cumvar)-1)]:.2%}",
            f"Components needed for 90% variance: {n_90}",
            "Results stored in adata.obsm['X_pca'].",
        ]

        logger.info("run_pca.done", n_comps=n_comps, n_90_pct=n_90)
        adata.write_h5ad(adata_path)
        return "\n".join(summary_lines)
    except Exception as e:
        logger.error("run_pca.error", error=str(e))
        return f"ERROR: PCA failed: {e}"


@tool
def run_umap(
    adata_path: str,
    use_rep: str | None = None,
    n_neighbors: int = 15,
) -> str:
    """Compute neighbor graph and UMAP embedding.

    Automatically selects the best available representation if use_rep
    is not specified (prefers integrated embeddings over raw PCA).

    Args:
        adata_path: Path to the AnnData .h5ad file.
        use_rep: Key in obsm to use (e.g. 'X_pca', 'X_pca_harmony', 'X_scVI').
            Auto-detected if None.
        n_neighbors: Number of neighbors for the neighbor graph.

    Returns:
        Summary of UMAP computation and figure path.
    """
    try:
        logger.info(
            "run_umap.start",
            adata_path=adata_path,
            use_rep=use_rep,
            n_neighbors=n_neighbors,
        )
        adata = ad.read_h5ad(adata_path)

        # Auto-detect best representation
        if use_rep is None:
            for candidate in ["X_pca_harmony", "X_scVI", "X_scanorama", "X_pca"]:
                if candidate in adata.obsm:
                    use_rep = candidate
                    break
            if use_rep is None:
                return "ERROR: No PCA or integrated embedding found. Run PCA first."

        if use_rep not in adata.obsm:
            return f"ERROR: Representation '{use_rep}' not found in adata.obsm."

        sc.pp.neighbors(adata, use_rep=use_rep, n_neighbors=n_neighbors)
        sc.tl.umap(adata)

        # Save UMAP plot
        output_dir = str(Path(adata_path).parent)
        fig_dir = figures_dir(output_dir)
        sc.settings.figdir = str(fig_dir)
        sc.pl.umap(adata, show=False, save="_embedding.png")
        fig_path = fig_dir / "umap_embedding.png"

        logger.info("run_umap.done", use_rep=use_rep)
        adata.write_h5ad(adata_path)
        return (
            f"UMAP computed using representation='{use_rep}' with "
            f"n_neighbors={n_neighbors}.\n"
            f"Results stored in adata.obsm['X_umap'].\n"
            f"Figure saved to {fig_path}"
        )
    except Exception as e:
        logger.error("run_umap.error", error=str(e))
        return f"ERROR: UMAP failed: {e}"
