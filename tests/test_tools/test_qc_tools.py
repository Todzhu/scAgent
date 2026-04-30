"""Unit tests for QC tools."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pytest


class TestCalculateQCMetrics:
    def test_adds_qc_columns(self, small_adata_path: str):
        from scagent.tools.qc_tools import calculate_qc_metrics

        result = calculate_qc_metrics.invoke({"adata_path": small_adata_path})

        assert "ERROR" not in result
        # Verify QC metrics were added to the adata
        adata = ad.read_h5ad(small_adata_path)
        assert "n_genes_by_counts" in adata.obs.columns
        assert "total_counts" in adata.obs.columns
        assert "pct_counts_mito" in adata.obs.columns

    def test_custom_mito_prefix(self, small_adata_path: str):
        from scagent.tools.qc_tools import calculate_qc_metrics

        result = calculate_qc_metrics.invoke(
            {"adata_path": small_adata_path, "mito_prefix": "MT-"}
        )
        assert "ERROR" not in result

    def test_invalid_path(self):
        from scagent.tools.qc_tools import calculate_qc_metrics

        result = calculate_qc_metrics.invoke({"adata_path": "/nonexistent/path.h5ad"})
        assert "ERROR" in result


class TestFilterCells:
    def test_filters_cells(self, small_adata_path: str):
        from scagent.tools.qc_tools import calculate_qc_metrics, filter_cells

        # First calculate QC metrics
        calculate_qc_metrics.invoke({"adata_path": small_adata_path})

        result = filter_cells.invoke({"adata_path": small_adata_path})

        assert "ERROR" not in result
        assert "[HITL]" in result
        # Verify some cells were processed
        adata = ad.read_h5ad(small_adata_path)
        assert adata.n_obs > 0


class TestDetectDoublets:
    def test_detect_doublets(self, small_adata_path: str):
        from scagent.tools.qc_tools import detect_doublets

        result = detect_doublets.invoke({"adata_path": small_adata_path})

        assert "ERROR" not in result
        adata = ad.read_h5ad(small_adata_path)
        assert "doublet_score" in adata.obs.columns


class TestRemoveDoublets:
    def test_remove_doublets(self, small_adata_path: str):
        from scagent.tools.qc_tools import detect_doublets, remove_doublets

        # First detect doublets
        detect_doublets.invoke({"adata_path": small_adata_path})

        result = remove_doublets.invoke({"adata_path": small_adata_path})

        assert "ERROR" not in result
        assert "[HITL]" in result
