"""Batch integration tools for scAgent."""

from __future__ import annotations

import anndata as ad
import scanpy as sc
import structlog
from langchain_core.tools import tool

logger = structlog.get_logger()


@tool
def run_harmony(adata_path: str, batch_key: str = "batch") -> str:
    """Run Harmony integration to correct batch effects in PCA space.

    Produces a corrected embedding stored in adata.obsm['X_pca_harmony'].

    Args:
        adata_path: Path to the AnnData .h5ad file.
        batch_key: Column in adata.obs identifying batches.

    Returns:
        Summary of Harmony integration.
    """
    try:
        logger.info("run_harmony.start", adata_path=adata_path, batch_key=batch_key)
        adata = ad.read_h5ad(adata_path)

        if batch_key not in adata.obs.columns:
            return f"ERROR: batch_key '{batch_key}' not found in adata.obs."
        if "X_pca" not in adata.obsm:
            return "ERROR: PCA not found. Run run_pca first."

        sc.external.pp.harmony_integrate(adata, key=batch_key)

        n_batches = adata.obs[batch_key].nunique()
        n_comps = adata.obsm["X_pca_harmony"].shape[1]

        logger.info("run_harmony.done", n_batches=n_batches, n_comps=n_comps)
        adata.write_h5ad(adata_path)
        return (
            f"Harmony integration completed across {n_batches} batches.\n"
            f"Corrected embedding with {n_comps} components stored in "
            f"adata.obsm['X_pca_harmony']."
        )
    except Exception as e:
        logger.error("run_harmony.error", error=str(e))
        return f"ERROR: Harmony integration failed: {e}"


@tool
def run_scvi(
    adata_path: str,
    batch_key: str = "batch",
    n_latent: int = 30,
    max_epochs: int = 200,
) -> str:
    """Run scVI deep generative model for batch integration.

    Trains an scVI model and stores the latent representation in
    adata.obsm['X_scVI'].

    Args:
        adata_path: Path to the AnnData .h5ad file.
        batch_key: Column in adata.obs identifying batches.
        n_latent: Dimensionality of the latent space.
        max_epochs: Maximum number of training epochs.

    Returns:
        Summary including training metrics.
    """
    try:
        import scvi as scvi_pkg

        logger.info(
            "run_scvi.start",
            adata_path=adata_path,
            batch_key=batch_key,
            n_latent=n_latent,
            max_epochs=max_epochs,
        )
        adata = ad.read_h5ad(adata_path)

        if batch_key not in adata.obs.columns:
            return f"ERROR: batch_key '{batch_key}' not found in adata.obs."

        scvi_pkg.model.SCVI.setup_anndata(adata, batch_key=batch_key)
        model = scvi_pkg.model.SCVI(adata, n_latent=n_latent)
        model.train(max_epochs=max_epochs)

        adata.obsm["X_scVI"] = model.get_latent_representation()

        history = model.history
        train_loss = history["train_loss_epoch"].iloc[-1]
        n_batches = adata.obs[batch_key].nunique()

        logger.info(
            "run_scvi.done",
            n_batches=n_batches,
            final_train_loss=float(train_loss),
        )
        adata.write_h5ad(adata_path)
        return (
            f"scVI integration completed across {n_batches} batches.\n"
            f"Latent representation ({n_latent}D) stored in adata.obsm['X_scVI'].\n"
            f"Training: {max_epochs} max epochs, final train loss={train_loss:.4f}."
        )
    except Exception as e:
        logger.error("run_scvi.error", error=str(e))
        return f"ERROR: scVI integration failed: {e}"


@tool
def run_scanorama(adata_path: str, batch_key: str = "batch") -> str:
    """Run Scanorama integration for batch correction.

    Produces a corrected embedding stored in adata.obsm['X_scanorama'].

    Args:
        adata_path: Path to the AnnData .h5ad file.
        batch_key: Column in adata.obs identifying batches.

    Returns:
        Summary of Scanorama integration.
    """
    try:
        logger.info(
            "run_scanorama.start", adata_path=adata_path, batch_key=batch_key
        )
        adata = ad.read_h5ad(adata_path)

        if batch_key not in adata.obs.columns:
            return f"ERROR: batch_key '{batch_key}' not found in adata.obs."

        sc.external.pp.scanorama_integrate(adata, key=batch_key)

        n_batches = adata.obs[batch_key].nunique()
        n_comps = adata.obsm["X_scanorama"].shape[1]

        logger.info("run_scanorama.done", n_batches=n_batches, n_comps=n_comps)
        adata.write_h5ad(adata_path)
        return (
            f"Scanorama integration completed across {n_batches} batches.\n"
            f"Corrected embedding with {n_comps} components stored in "
            f"adata.obsm['X_scanorama']."
        )
    except Exception as e:
        logger.error("run_scanorama.error", error=str(e))
        return f"ERROR: Scanorama integration failed: {e}"


@tool
def run_bbknn(adata_path: str, batch_key: str = "batch") -> str:
    """Run BBKNN (Batch Balanced KNN) for batch integration.

    Unlike other methods, BBKNN directly modifies the neighbor graph
    rather than producing a corrected embedding.

    Args:
        adata_path: Path to the AnnData .h5ad file.
        batch_key: Column in adata.obs identifying batches.

    Returns:
        Summary of BBKNN integration.
    """
    try:
        import bbknn

        logger.info("run_bbknn.start", adata_path=adata_path, batch_key=batch_key)
        adata = ad.read_h5ad(adata_path)

        if batch_key not in adata.obs.columns:
            return f"ERROR: batch_key '{batch_key}' not found in adata.obs."
        if "X_pca" not in adata.obsm:
            return "ERROR: PCA not found. Run run_pca first."

        bbknn.bbknn(adata, batch_key=batch_key)

        n_batches = adata.obs[batch_key].nunique()

        logger.info("run_bbknn.done", n_batches=n_batches)
        adata.write_h5ad(adata_path)
        return (
            f"BBKNN integration completed across {n_batches} batches.\n"
            f"Batch-balanced neighbor graph stored in adata.obsp "
            f"(connectivities and distances).\n"
            f"Note: BBKNN modifies the neighbor graph directly. "
            f"Proceed to UMAP/clustering without specifying use_rep."
        )
    except Exception as e:
        logger.error("run_bbknn.error", error=str(e))
        return f"ERROR: BBKNN integration failed: {e}"
