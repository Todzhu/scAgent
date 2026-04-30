"""Utility functions for scAgent."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import structlog

logger = structlog.get_logger()


def compute_mad(values: np.ndarray) -> float:
    """Compute Median Absolute Deviation (MAD)."""
    median = np.median(values)
    return float(np.median(np.abs(values - median)))


def mad_based_outlier(
    values: np.ndarray, n_mads: float = 5.0
) -> tuple[float, float, np.ndarray]:
    """Identify outliers using MAD-based thresholds.

    Returns (lower_bound, upper_bound, outlier_mask).
    """
    median = np.median(values)
    mad = compute_mad(values)
    # Use 1.4826 scaling factor for consistency with normal distribution
    lower = median - n_mads * 1.4826 * mad
    upper = median + n_mads * 1.4826 * mad
    outlier_mask = (values < lower) | (values > upper)
    return float(lower), float(upper), outlier_mask


def ensure_output_dir(output_dir: str | Path) -> Path:
    """Create output directory if it doesn't exist."""
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def checkpoint_path(output_dir: str | Path, step: str) -> str:
    """Generate a checkpoint file path for a given step."""
    path = ensure_output_dir(Path(output_dir) / "checkpoints")
    return str(path / f"{step}.h5ad")


def figures_dir(output_dir: str | Path) -> Path:
    """Get or create the figures output directory."""
    return ensure_output_dir(Path(output_dir) / "figures")


def tables_dir(output_dir: str | Path) -> Path:
    """Get or create the tables output directory."""
    return ensure_output_dir(Path(output_dir) / "tables")


def estimate_doublet_rate(n_cells: int) -> float:
    """Estimate expected doublet rate based on cell count.

    Approximation: ~0.8% per 1000 cells loaded (10x Genomics).
    """
    rate = 0.008 * (n_cells / 1000)
    return max(min(rate, 0.15), 0.01)  # Floor at 1%, cap at 15%
