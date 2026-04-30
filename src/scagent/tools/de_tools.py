"""Differential expression tools for scAgent."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import pandas as pd
import scanpy as sc
import structlog
from langchain_core.tools import tool

from scagent.utils import tables_dir

logger = structlog.get_logger()


@tool
def run_rank_genes(
    adata_path: str,
    groupby: str = "cell_type",
    method: str = "wilcoxon",
    reference: str = "rest",
) -> str:
    """Run differential expression analysis with sc.tl.rank_genes_groups.

    Exports results to CSV and returns a summary of top DE genes per group.

    Args:
        adata_path: Path to the h5ad file.
        groupby: obs column to group cells by.
        method: Statistical method (wilcoxon, t-test, t-test_overestim_var, logreg).
        reference: Reference group for comparison (default: rest).
    """
    try:
        adata = ad.read_h5ad(adata_path)

        if groupby not in adata.obs.columns:
            return f"ERROR: Column '{groupby}' not found in obs. Available: {list(adata.obs.columns)}"

        logger.info("running_rank_genes", groupby=groupby, method=method, reference=reference)

        sc.tl.rank_genes_groups(adata, groupby=groupby, method=method, reference=reference)
        adata.write_h5ad(adata_path)

        # Export results to CSV
        output_dir = Path(adata_path).parent
        tbl_dir = tables_dir(output_dir)
        groups = adata.obs[groupby].unique()
        all_results = []
        for group in groups:
            df = sc.get.rank_genes_groups_df(adata, group=str(group))
            df["group"] = group
            all_results.append(df)

        combined = pd.concat(all_results, ignore_index=True)
        csv_path = str(tbl_dir / f"de_{groupby}_{method}.csv")
        combined.to_csv(csv_path, index=False)

        # Build summary
        lines = [f"Differential expression analysis complete"]
        lines.append(f"  Method: {method}, Groupby: {groupby}, Reference: {reference}")
        lines.append(f"  Results exported to: {csv_path}")
        lines.append(f"  Groups analyzed: {len(groups)}")
        lines.append("")
        lines.append("  Top 5 DE genes per group:")

        for group in sorted(groups, key=str):
            df = sc.get.rank_genes_groups_df(adata, group=str(group)).head(5)
            lines.append(f"    {group}:")
            for _, row in df.iterrows():
                lines.append(
                    f"      {row['names']:>15s}  logFC={row['logfoldchanges']:.2f}  "
                    f"pval_adj={row['pvals_adj']:.2e}"
                )

        logger.info("rank_genes_complete", n_groups=len(groups), csv=csv_path)
        return "\n".join(lines)

    except Exception as e:
        logger.error("run_rank_genes_failed", error=str(e))
        return f"ERROR: Rank genes analysis failed: {e}"


@tool
def run_pseudobulk_de(
    adata_path: str,
    groupby: str = "cell_type",
    sample_key: str = "sample",
    condition_key: str = "condition",
) -> str:
    """Run pseudobulk differential expression using PyDESeq2.

    Aggregates cells to pseudobulk using decoupler, then runs DESeq2-style
    analysis per cell type. Exports results to CSV.

    Args:
        adata_path: Path to the h5ad file.
        groupby: obs column for cell type grouping.
        sample_key: obs column identifying biological samples.
        condition_key: obs column identifying experimental conditions.
    """
    try:
        import decoupler as dc
        from pydeseq2.dds import DeseqDataSet
        from pydeseq2.ds import DeseqStats

        adata = ad.read_h5ad(adata_path)

        for key in [groupby, sample_key, condition_key]:
            if key not in adata.obs.columns:
                return f"ERROR: Column '{key}' not found in obs. Available: {list(adata.obs.columns)}"

        logger.info(
            "running_pseudobulk_de",
            groupby=groupby,
            sample_key=sample_key,
            condition_key=condition_key,
        )

        output_dir = Path(adata_path).parent
        tbl_dir = tables_dir(output_dir)

        conditions = adata.obs[condition_key].unique()
        if len(conditions) != 2:
            return f"ERROR: Expected 2 conditions for DE, found {len(conditions)}: {list(conditions)}"

        cell_types = adata.obs[groupby].unique()
        all_results = []
        summary_lines = [f"Pseudobulk DE analysis (PyDESeq2)"]
        summary_lines.append(f"  Groupby: {groupby}, Sample: {sample_key}, Condition: {condition_key}")
        summary_lines.append(f"  Conditions: {list(conditions)}")
        summary_lines.append("")

        for ct in sorted(cell_types, key=str):
            ct_adata = adata[adata.obs[groupby] == ct].copy()

            # Aggregate to pseudobulk
            try:
                pdata = dc.get_pseudobulk(
                    ct_adata,
                    sample_col=sample_key,
                    groups_col=condition_key,
                    min_cells=10,
                    min_counts=1000,
                )
            except Exception:
                summary_lines.append(f"  {ct}: skipped (insufficient cells/samples)")
                continue

            if pdata.n_obs < 4:
                summary_lines.append(f"  {ct}: skipped (fewer than 4 pseudobulk samples)")
                continue

            # Run DESeq2
            try:
                dds = DeseqDataSet(
                    adata=pdata,
                    design_factors=condition_key,
                )
                dds.deseq2()
                stat_res = DeseqStats(dds)
                stat_res.summary()
                results_df = stat_res.results_df
                results_df["cell_type"] = ct
                all_results.append(results_df)

                n_sig = (results_df["padj"] < 0.05).sum()
                n_up = ((results_df["padj"] < 0.05) & (results_df["log2FoldChange"] > 0)).sum()
                n_down = ((results_df["padj"] < 0.05) & (results_df["log2FoldChange"] < 0)).sum()
                summary_lines.append(f"  {ct}: {n_sig} DE genes ({n_up} up, {n_down} down)")
            except Exception as inner_e:
                summary_lines.append(f"  {ct}: failed ({inner_e})")
                continue

        if all_results:
            combined = pd.concat(all_results)
            csv_path = str(tbl_dir / f"pseudobulk_de_{condition_key}.csv")
            combined.to_csv(csv_path)
            summary_lines.append(f"\n  Results exported to: {csv_path}")
        else:
            summary_lines.append("\n  No cell types had sufficient samples for DE analysis.")

        logger.info("pseudobulk_de_complete", n_cell_types=len(cell_types))
        return "\n".join(summary_lines)

    except Exception as e:
        logger.error("run_pseudobulk_de_failed", error=str(e))
        return f"ERROR: Pseudobulk DE analysis failed: {e}"
