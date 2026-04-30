"""Tests for clustering tools."""

from __future__ import annotations

import anndata as ad
import scanpy as sc


def _prepare_for_clustering(adata_path: str) -> None:
    """Helper: normalize, HVG, PCA, neighbors."""
    from scagent.tools.normalization_tools import normalize_shifted_log
    from scagent.tools.feature_tools import select_hvg
    from scagent.tools.dimred_tools import run_pca

    normalize_shifted_log.invoke({"adata_path": adata_path})
    select_hvg.invoke({"adata_path": adata_path, "n_top_genes": 50})
    run_pca.invoke({"adata_path": adata_path, "n_comps": 20})
    # Compute neighbors manually
    adata = ad.read_h5ad(adata_path)
    sc.pp.neighbors(adata, use_rep="X_pca", n_neighbors=10)
    adata.write_h5ad(adata_path)


class TestRunLeiden:
    def test_leiden(self, small_adata_path: str):
        from scagent.tools.clustering_tools import run_leiden

        _prepare_for_clustering(small_adata_path)
        result = run_leiden.invoke({"adata_path": small_adata_path, "resolution": 0.5})
        assert "ERROR" not in result
        adata = ad.read_h5ad(small_adata_path)
        assert "leiden" in adata.obs.columns

    def test_leiden_without_neighbors_fails(self, small_adata_path: str):
        from scagent.tools.clustering_tools import run_leiden

        result = run_leiden.invoke({"adata_path": small_adata_path})
        assert "ERROR" in result


class TestEvaluateClustering:
    def test_evaluate(self, small_adata_path: str):
        from scagent.tools.clustering_tools import evaluate_clustering

        _prepare_for_clustering(small_adata_path)
        result = evaluate_clustering.invoke({
            "adata_path": small_adata_path,
            "resolutions": "0.3,0.5,1.0",
        })
        assert "ERROR" not in result
        assert "Recommended resolution" in result

        # Verify intermediate columns are cleaned up (only best kept)
        adata = ad.read_h5ad(small_adata_path)
        res_cols = [c for c in adata.obs.columns if c.startswith("leiden_res")]
        assert len(res_cols) == 1  # Only the best resolution remains
        assert "clustering_eval" in adata.uns
