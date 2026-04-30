"""Pathway and transcription factor activity tools for scAgent."""

from __future__ import annotations

import anndata as ad
import pandas as pd
import structlog
from langchain_core.tools import tool

logger = structlog.get_logger()


@tool
def run_decoupler_pathway(adata_path: str, organism: str = "human") -> str:
    """Run pathway activity analysis using decoupler with PROGENy model.

    Estimates pathway activities per cell and stores results in obsm['progeny'].

    Args:
        adata_path: Path to the h5ad file.
        organism: Organism for PROGENy model ('human' or 'mouse').
    """
    try:
        import decoupler as dc

        adata = ad.read_h5ad(adata_path)
        logger.info("running_pathway_analysis", organism=organism, n_cells=adata.n_obs)

        # Get PROGENy pathway model
        progeny = dc.get_progeny(organism=organism, top=300)

        # Run multivariate linear model
        dc.run_mlm(
            mat=adata,
            net=progeny,
            source="source",
            target="target",
            weight="weight",
            verbose=True,
            use_raw=False,
        )

        # Move results to dedicated key and clean up shared key
        if "mlm_estimate" in adata.obsm:
            adata.obsm["progeny"] = adata.obsm["mlm_estimate"]
            del adata.obsm["mlm_estimate"]
        if "mlm_pvals" in adata.obsm:
            adata.obsm["progeny_pvals"] = adata.obsm["mlm_pvals"]
            del adata.obsm["mlm_pvals"]

        adata.write_h5ad(adata_path)

        # Summarize pathway activities
        lines = ["Pathway activity analysis complete (PROGENy via decoupler)"]
        lines.append(f"  Organism: {organism}")
        lines.append(f"  Cells analyzed: {adata.n_obs}")

        if "progeny" in adata.obsm:
            progeny_data = adata.obsm["progeny"]
            if isinstance(progeny_data, pd.DataFrame):
                pathway_df = progeny_data
            else:
                pathway_df = pd.DataFrame(progeny_data)

            mean_activity = pathway_df.mean().sort_values(ascending=False)
            lines.append(f"  Pathways scored: {len(mean_activity)}")
            lines.append("  Mean pathway activities (ranked):")
            for pathway, score in mean_activity.items():
                lines.append(f"    {pathway:>20s}: {score:.4f}")

        lines.append("  Results stored in obsm['progeny']")

        logger.info("pathway_analysis_complete")
        return "\n".join(lines)

    except Exception as e:
        logger.error("run_decoupler_pathway_failed", error=str(e))
        return f"ERROR: Pathway activity analysis failed: {e}"


@tool
def run_decoupler_tf(adata_path: str, organism: str = "human") -> str:
    """Run transcription factor activity analysis using decoupler with DoRothEA.

    Estimates TF activities per cell and stores results in obsm['dorothea'].

    Args:
        adata_path: Path to the h5ad file.
        organism: Organism for DoRothEA model ('human' or 'mouse').
    """
    try:
        import decoupler as dc

        adata = ad.read_h5ad(adata_path)
        logger.info("running_tf_analysis", organism=organism, n_cells=adata.n_obs)

        # Get DoRothEA TF-target network (confidence levels A, B, C)
        dorothea = dc.get_dorothea(organism=organism, levels=["A", "B", "C"])

        # Run multivariate linear model
        dc.run_mlm(
            mat=adata,
            net=dorothea,
            source="source",
            target="target",
            weight="weight",
            verbose=True,
            use_raw=False,
        )

        # Move results to dedicated key and clean up shared key
        if "mlm_estimate" in adata.obsm:
            adata.obsm["dorothea"] = adata.obsm["mlm_estimate"]
            del adata.obsm["mlm_estimate"]
        if "mlm_pvals" in adata.obsm:
            adata.obsm["dorothea_pvals"] = adata.obsm["mlm_pvals"]
            del adata.obsm["mlm_pvals"]

        adata.write_h5ad(adata_path)

        # Summarize TF activities
        lines = ["TF activity analysis complete (DoRothEA via decoupler)"]
        lines.append(f"  Organism: {organism}")
        lines.append(f"  Cells analyzed: {adata.n_obs}")

        if "dorothea" in adata.obsm:
            dorothea_data = adata.obsm["dorothea"]
            if isinstance(dorothea_data, pd.DataFrame):
                tf_df = dorothea_data
            else:
                tf_df = pd.DataFrame(dorothea_data)

            # Show top TFs by absolute mean activity
            mean_activity = tf_df.mean()
            top_tfs = mean_activity.abs().sort_values(ascending=False).head(20)
            lines.append(f"  TFs scored: {len(mean_activity)}")
            lines.append("  Top 20 TFs by absolute mean activity:")
            for tf_name in top_tfs.index:
                score = mean_activity[tf_name]
                lines.append(f"    {tf_name:>15s}: {score:.4f}")

        lines.append("  Results stored in obsm['dorothea']")

        logger.info("tf_analysis_complete")
        return "\n".join(lines)

    except Exception as e:
        logger.error("run_decoupler_tf_failed", error=str(e))
        return f"ERROR: TF activity analysis failed: {e}"
