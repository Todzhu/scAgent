"""Shared test fixtures for scAgent."""

from __future__ import annotations

import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp


@pytest.fixture
def tmp_output_dir(tmp_path: Path) -> Path:
    """Temporary output directory."""
    out = tmp_path / "output"
    out.mkdir()
    return out


@pytest.fixture
def small_adata() -> ad.AnnData:
    """Create a small AnnData object for testing.

    200 cells x 100 genes, with:
    - 5 mitochondrial genes (MT- prefix)
    - batch column with 2 batches
    - sample column
    """
    np.random.seed(42)
    n_cells = 200
    n_genes = 100

    # Sparse count matrix
    counts = sp.random(n_cells, n_genes, density=0.3, format="csr")
    counts.data = np.random.poisson(5, size=counts.data.shape).astype(np.float32)

    # Gene names: 5 mito genes + 95 regular genes
    var_names = [f"MT-{i}" for i in range(5)] + [f"Gene_{i}" for i in range(95)]
    obs_names = [f"Cell_{i}" for i in range(n_cells)]

    adata = ad.AnnData(
        X=counts,
        obs=pd.DataFrame(
            {
                "batch": np.random.choice(["batch_1", "batch_2"], n_cells),
                "sample": np.random.choice(["sample_1", "sample_2", "sample_3"], n_cells),
            },
            index=obs_names,
        ),
        var=pd.DataFrame(index=var_names),
    )
    return adata


@pytest.fixture
def small_adata_path(small_adata: ad.AnnData, tmp_path: Path) -> str:
    """Save small AnnData to h5ad and return path."""
    path = str(tmp_path / "test_data.h5ad")
    small_adata.write_h5ad(path)
    return path


@pytest.fixture
def perturbation_adata(tmp_path: Path) -> str:
    """Create AnnData with perturbation metadata."""
    np.random.seed(42)
    n_cells = 300
    n_genes = 100

    counts = sp.random(n_cells, n_genes, density=0.3, format="csr")
    counts.data = np.random.poisson(5, size=counts.data.shape).astype(np.float32)

    var_names = [f"MT-{i}" for i in range(5)] + [f"Gene_{i}" for i in range(95)]
    obs_names = [f"Cell_{i}" for i in range(n_cells)]

    adata = ad.AnnData(
        X=counts,
        obs=pd.DataFrame(
            {
                "batch": np.random.choice(["batch_1", "batch_2"], n_cells),
                "sample": np.random.choice(["s1", "s2", "s3", "s4"], n_cells),
                "perturbation": np.random.choice(["control", "drug_A", "drug_B"], n_cells),
                "condition": np.random.choice(["control", "treated"], n_cells),
            },
            index=obs_names,
        ),
        var=pd.DataFrame(index=var_names),
    )

    path = str(tmp_path / "perturbation_data.h5ad")
    adata.write_h5ad(path)
    return path
