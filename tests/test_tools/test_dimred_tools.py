"""Tests for dimensionality reduction tools."""

from __future__ import annotations

import anndata as ad
import scanpy as sc


class TestRunPCA:
    def test_pca(self, small_adata_path: str):
        from scagent.tools.normalization_tools import normalize_shifted_log
        from scagent.tools.feature_tools import select_hvg
        from scagent.tools.dimred_tools import run_pca

        normalize_shifted_log.invoke({"adata_path": small_adata_path})
        select_hvg.invoke({"adata_path": small_adata_path, "n_top_genes": 50})

        result = run_pca.invoke({"adata_path": small_adata_path})
        assert "ERROR" not in result
        adata = ad.read_h5ad(small_adata_path)
        assert "X_pca" in adata.obsm

    def test_pca_without_hvg_fails(self, small_adata_path: str):
        from scagent.tools.dimred_tools import run_pca

        result = run_pca.invoke({"adata_path": small_adata_path})
        assert "ERROR" in result


class TestRunUMAP:
    def test_umap_without_pca_fails(self, small_adata_path: str):
        from scagent.tools.dimred_tools import run_umap

        result = run_umap.invoke({"adata_path": small_adata_path})
        assert "ERROR" in result
