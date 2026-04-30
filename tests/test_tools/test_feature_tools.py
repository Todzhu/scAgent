"""Tests for feature selection tools."""

from __future__ import annotations

import anndata as ad


class TestSelectHVG:
    def test_selects_hvgs(self, small_adata_path: str):
        from scagent.tools.normalization_tools import normalize_shifted_log
        from scagent.tools.feature_tools import select_hvg

        # HVG selection needs normalized data for seurat_v3 flavor
        normalize_shifted_log.invoke({"adata_path": small_adata_path})

        result = select_hvg.invoke({
            "adata_path": small_adata_path,
            "n_top_genes": 50,
        })
        assert "ERROR" not in result
        adata = ad.read_h5ad(small_adata_path)
        assert "highly_variable" in adata.var.columns

    def test_invalid_batch_key(self, small_adata_path: str):
        from scagent.tools.normalization_tools import normalize_shifted_log
        from scagent.tools.feature_tools import select_hvg

        normalize_shifted_log.invoke({"adata_path": small_adata_path})

        result = select_hvg.invoke({
            "adata_path": small_adata_path,
            "batch_key": "nonexistent_column",
        })
        assert "ERROR" in result
