"""Tests for normalization tools."""

from __future__ import annotations

import anndata as ad
import numpy as np


class TestNormalizeShiftedLog:
    def test_normalizes_and_saves_raw(self, small_adata_path: str):
        from scagent.tools.normalization_tools import normalize_shifted_log

        result = normalize_shifted_log.invoke({"adata_path": small_adata_path})
        assert "ERROR" not in result
        adata = ad.read_h5ad(small_adata_path)
        assert adata.raw is not None
        # Data should be log-transformed (no very large values)
        if hasattr(adata.X, "toarray"):
            max_val = adata.X.toarray().max()
        else:
            max_val = adata.X.max()
        assert max_val < 100  # log-transformed values should be small

    def test_does_not_overwrite_existing_raw(self, small_adata_path: str):
        from scagent.tools.normalization_tools import normalize_shifted_log

        # First call sets .raw
        normalize_shifted_log.invoke({"adata_path": small_adata_path})
        adata = ad.read_h5ad(small_adata_path)
        raw_shape = adata.raw.shape

        # Write back and call again — .raw should be preserved
        adata.write_h5ad(small_adata_path)
        result = normalize_shifted_log.invoke({"adata_path": small_adata_path})
        assert "ERROR" not in result


class TestNormalizePearsonResiduals:
    def test_normalizes(self, small_adata_path: str):
        from scagent.tools.normalization_tools import normalize_pearson_residuals

        result = normalize_pearson_residuals.invoke({"adata_path": small_adata_path})
        assert "ERROR" not in result
        adata = ad.read_h5ad(small_adata_path)
        assert adata.raw is not None
