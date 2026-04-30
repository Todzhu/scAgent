"""Cell type annotation tools for scAgent."""

from __future__ import annotations

import anndata as ad
import scanpy as sc
import structlog
from langchain_core.tools import tool

logger = structlog.get_logger()


@tool
def run_celltypist(adata_path: str, model_name: str = "Immune_All_Low.pkl") -> str:
    """Run CellTypist automated cell type annotation.

    Stores predicted labels in obs['cell_type'] and confidence scores
    in obs['cell_type_conf'].

    Args:
        adata_path: Path to the h5ad file.
        model_name: CellTypist model name (default: Immune_All_Low.pkl).
    """
    try:
        import celltypist
        from celltypist import models

        adata = ad.read_h5ad(adata_path)
        logger.info("running_celltypist", model=model_name, n_cells=adata.n_obs)

        # Download model if not already cached
        models.download_models(model=model_name)
        model = models.Model.load(model=model_name)

        # CellTypist expects log-normalized data with gene symbols
        predictions = celltypist.annotate(adata, model=model, majority_voting=True)
        result_adata = predictions.to_adata()

        # Store predictions
        adata.obs["cell_type"] = result_adata.obs["majority_voting"]
        adata.obs["cell_type_conf"] = result_adata.obs["conf_score"]

        adata.write_h5ad(adata_path)

        # Summarize results
        counts = adata.obs["cell_type"].value_counts()
        top_types = counts.head(15)
        lines = [f"CellTypist annotation complete (model: {model_name})"]
        lines.append(f"  Total cells annotated: {adata.n_obs}")
        lines.append(f"  Unique cell types: {counts.shape[0]}")
        lines.append("  Top cell types:")
        for ct, n in top_types.items():
            pct = 100 * n / adata.n_obs
            lines.append(f"    {ct}: {n} ({pct:.1f}%)")

        logger.info("celltypist_complete", n_types=counts.shape[0])
        return "\n".join(lines)

    except Exception as e:
        logger.error("run_celltypist_failed", error=str(e))
        return f"ERROR: CellTypist annotation failed: {e}"


@tool
def validate_markers(
    adata_path: str, cell_type_key: str = "cell_type", n_markers: int = 5
) -> str:
    """Validate cell type annotations by finding marker genes per group.

    Runs sc.tl.rank_genes_groups on the given cell type key and returns
    top marker genes per cell type for manual validation.

    Args:
        adata_path: Path to the h5ad file.
        cell_type_key: obs column with cell type labels.
        n_markers: Number of top marker genes per group to return.
    """
    try:
        adata = ad.read_h5ad(adata_path)

        if cell_type_key not in adata.obs.columns:
            return f"ERROR: Column '{cell_type_key}' not found in obs. Available: {list(adata.obs.columns)}"

        logger.info("validating_markers", cell_type_key=cell_type_key, n_markers=n_markers)

        sc.tl.rank_genes_groups(adata, groupby=cell_type_key, method="wilcoxon")
        adata.write_h5ad(adata_path)

        # Extract top markers per group
        groups = adata.obs[cell_type_key].cat.categories if hasattr(adata.obs[cell_type_key], "cat") else adata.obs[cell_type_key].unique()
        lines = [f"Top {n_markers} marker genes per cell type (key: {cell_type_key}):"]
        lines.append("")

        for group in groups:
            genes = sc.get.rank_genes_groups_df(adata, group=str(group)).head(n_markers)
            lines.append(f"  {group}:")
            for _, row in genes.iterrows():
                lines.append(
                    f"    {row['names']:>15s}  logFC={row['logfoldchanges']:.2f}  "
                    f"pval_adj={row['pvals_adj']:.2e}  score={row['scores']:.1f}"
                )
            lines.append("")

        logger.info("marker_validation_complete", n_groups=len(groups))
        return "\n".join(lines)

    except Exception as e:
        logger.error("validate_markers_failed", error=str(e))
        return f"ERROR: Marker validation failed: {e}"
