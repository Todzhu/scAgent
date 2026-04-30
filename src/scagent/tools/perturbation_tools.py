"""Perturbation analysis tools for scAgent."""

from __future__ import annotations

import anndata as ad
import structlog
from langchain_core.tools import tool

logger = structlog.get_logger()


@tool
def run_augur(
    adata_path: str,
    perturbation_key: str = "perturbation",
    control_label: str = "control",
    cell_type_key: str = "cell_type",
) -> str:
    """Run Augur cell type prioritization to identify cell types most responsive to perturbation.

    Uses pertpy's Augur implementation to rank cell types by their
    transcriptional response to a perturbation.

    Args:
        adata_path: Path to the h5ad file.
        perturbation_key: obs column with perturbation labels.
        control_label: Label for control cells in perturbation_key.
        cell_type_key: obs column with cell type annotations.
    """
    try:
        import pertpy as pt

        adata = ad.read_h5ad(adata_path)

        for key in [perturbation_key, cell_type_key]:
            if key not in adata.obs.columns:
                return f"ERROR: Column '{key}' not found in obs. Available: {list(adata.obs.columns)}"

        logger.info(
            "running_augur",
            perturbation_key=perturbation_key,
            control_label=control_label,
            cell_type_key=cell_type_key,
        )

        ag = pt.tl.Augur(estimator="random_forest_classifier")
        loaded_adata, results = ag.predict(
            adata,
            condition_label=perturbation_key,
            cell_type_col=cell_type_key,
            treatment_label=None,  # use all non-control as treatment
            control_label=control_label,
        )

        # Store results back
        adata.uns["augur_results"] = results
        adata.write_h5ad(adata_path)

        # Build summary
        lines = ["Augur cell type prioritization complete"]
        lines.append(f"  Perturbation key: {perturbation_key}")
        lines.append(f"  Control label: {control_label}")
        lines.append(f"  Cell type key: {cell_type_key}")
        lines.append("")

        if "summary_metrics" in results:
            summary = results["summary_metrics"]
            if hasattr(summary, "sort_values"):
                summary = summary.sort_values("auc", ascending=False)
                lines.append("  Cell types ranked by perturbation response (AUC):")
                for _, row in summary.iterrows():
                    lines.append(f"    {row['cell_type']:>25s}: AUC = {row['auc']:.3f}")
            else:
                lines.append(f"  Results: {summary}")

        logger.info("augur_complete")
        return "\n".join(lines)

    except Exception as e:
        logger.error("run_augur_failed", error=str(e))
        return f"ERROR: Augur analysis failed: {e}"


@tool
def run_mixscape(
    adata_path: str,
    perturbation_key: str = "perturbation",
    control_label: str = "control",
) -> str:
    """Run Mixscape to classify perturbed vs non-perturbed cells in CRISPR screens.

    Uses pertpy's Mixscape implementation to identify cells where the
    perturbation had a transcriptional effect vs non-responding cells.

    Args:
        adata_path: Path to the h5ad file.
        perturbation_key: obs column with perturbation/guide labels.
        control_label: Label for control (non-targeting) cells.
    """
    try:
        import pertpy as pt

        adata = ad.read_h5ad(adata_path)

        if perturbation_key not in adata.obs.columns:
            return f"ERROR: Column '{perturbation_key}' not found in obs. Available: {list(adata.obs.columns)}"

        logger.info(
            "running_mixscape",
            perturbation_key=perturbation_key,
            control_label=control_label,
        )

        ms = pt.tl.Mixscape()

        # Run perturbation signature calculation
        ms.perturbation_signature(
            adata,
            pert_key=perturbation_key,
            control=control_label,
        )

        # Run mixscape classification
        ms.mixscape(
            adata,
            pert_key=perturbation_key,
            control=control_label,
            labels="gene_target" if "gene_target" in adata.obs.columns else perturbation_key,
        )

        adata.write_h5ad(adata_path)

        # Summarize classification results
        lines = ["Mixscape perturbation classification complete"]
        lines.append(f"  Perturbation key: {perturbation_key}")
        lines.append(f"  Control label: {control_label}")
        lines.append("")

        if "mixscape_class" in adata.obs.columns:
            class_counts = adata.obs["mixscape_class"].value_counts()
            lines.append("  Classification results:")
            for cls, count in class_counts.items():
                pct = 100 * count / adata.n_obs
                lines.append(f"    {cls}: {count} ({pct:.1f}%)")

        if "mixscape_class_global" in adata.obs.columns:
            global_counts = adata.obs["mixscape_class_global"].value_counts()
            lines.append("")
            lines.append("  Global classification:")
            for cls, count in global_counts.items():
                pct = 100 * count / adata.n_obs
                lines.append(f"    {cls}: {count} ({pct:.1f}%)")

        logger.info("mixscape_complete")
        return "\n".join(lines)

    except Exception as e:
        logger.error("run_mixscape_failed", error=str(e))
        return f"ERROR: Mixscape analysis failed: {e}"
