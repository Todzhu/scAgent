"""Clustering tools for scAgent."""

from __future__ import annotations

import anndata as ad
import numpy as np
import scanpy as sc
import structlog
from langchain_core.tools import tool

logger = structlog.get_logger()


@tool
def run_leiden(
    adata_path: str,
    resolution: float = 1.0,
    key_added: str = "leiden",
) -> str:
    """Run Leiden community detection clustering.

    Requires a precomputed neighbor graph (from run_umap or similar).

    Args:
        adata_path: Path to the AnnData .h5ad file.
        resolution: Resolution parameter controlling granularity.
            Higher values yield more clusters.
        key_added: Key under which to store cluster labels in adata.obs.

    Returns:
        Number of clusters and per-cluster cell counts.
    """
    try:
        logger.info(
            "run_leiden.start",
            adata_path=adata_path,
            resolution=resolution,
            key_added=key_added,
        )
        adata = ad.read_h5ad(adata_path)

        if "connectivities" not in adata.obsp:
            return "ERROR: No neighbor graph found. Run run_umap or compute neighbors first."

        sc.tl.leiden(adata, resolution=resolution, key_added=key_added)

        cluster_counts = adata.obs[key_added].value_counts().sort_index()
        n_clusters = len(cluster_counts)

        lines = [
            f"Leiden clustering completed at resolution={resolution}.",
            f"Found {n_clusters} clusters (stored in adata.obs['{key_added}']).",
            "",
            "Cluster sizes:",
        ]
        for cluster_id, count in cluster_counts.items():
            pct = count / adata.n_obs * 100
            lines.append(f"  Cluster {cluster_id}: {count} cells ({pct:.1f}%)")

        logger.info("run_leiden.done", n_clusters=n_clusters, resolution=resolution)
        adata.write_h5ad(adata_path)
        return "\n".join(lines)
    except Exception as e:
        logger.error("run_leiden.error", error=str(e))
        return f"ERROR: Leiden clustering failed: {e}"


@tool
def evaluate_clustering(
    adata_path: str,
    cluster_key: str = "leiden",
    resolutions: str = "0.3,0.5,0.8,1.0,1.5,2.0",
) -> str:
    """Evaluate clustering across multiple resolutions using silhouette scores.

    Runs Leiden clustering at each resolution and computes the silhouette
    score on the PCA embedding to help select the best resolution.

    Args:
        adata_path: Path to the AnnData .h5ad file.
        cluster_key: Base key for storing cluster labels.
        resolutions: Comma-separated list of resolutions to test.

    Returns:
        Comparison table with silhouette scores and recommended resolution.
    """
    try:
        from sklearn.metrics import silhouette_score

        logger.info(
            "evaluate_clustering.start",
            adata_path=adata_path,
            resolutions=resolutions,
        )
        adata = ad.read_h5ad(adata_path)

        if "connectivities" not in adata.obsp:
            return "ERROR: No neighbor graph found. Run run_umap or compute neighbors first."

        # Determine embedding for silhouette computation
        pca_key = None
        for candidate in ["X_pca_harmony", "X_scVI", "X_scanorama", "X_pca"]:
            if candidate in adata.obsm:
                pca_key = candidate
                break
        if pca_key is None:
            return "ERROR: No PCA or integrated embedding found for silhouette scoring."

        res_list = [float(r.strip()) for r in resolutions.split(",")]
        embedding = adata.obsm[pca_key]

        # Subsample for silhouette if dataset is large
        n_cells = adata.n_obs
        subsample_size = min(n_cells, 10000)
        if subsample_size < n_cells:
            rng = np.random.default_rng(42)
            idx = rng.choice(n_cells, subsample_size, replace=False)
            embed_sub = embedding[idx]
        else:
            idx = np.arange(n_cells)
            embed_sub = embedding

        results = []
        temp_keys = []
        for res in res_list:
            temp_key = f"{cluster_key}_res{res}"
            temp_keys.append(temp_key)
            sc.tl.leiden(adata, resolution=res, key_added=temp_key)
            labels = adata.obs[temp_key].values[idx]
            n_clusters = len(np.unique(labels))

            if n_clusters < 2:
                sil = float("nan")
            else:
                sil = float(silhouette_score(embed_sub, labels, sample_size=None))

            results.append((res, n_clusters, sil))

        # Clean up intermediate clustering columns, keep only best
        # Build comparison table
        lines = [
            f"Clustering evaluation on {pca_key} embedding "
            f"({subsample_size} cells for silhouette):",
            "",
            f"{'Resolution':>12} {'Clusters':>10} {'Silhouette':>12}",
            f"{'-'*12:>12} {'-'*10:>10} {'-'*12:>12}",
        ]
        best_res, best_sil = None, -1.0
        for res, nc, sil in results:
            sil_str = f"{sil:.4f}" if not np.isnan(sil) else "N/A"
            lines.append(f"{res:>12.2f} {nc:>10d} {sil_str:>12}")
            if not np.isnan(sil) and sil > best_sil:
                best_sil = sil
                best_res = res

        if best_res is not None:
            # Store evaluation results in uns
            adata.uns["clustering_eval"] = {
                "resolutions": [r for r, _, _ in results],
                "n_clusters": [nc for _, nc, _ in results],
                "silhouette_scores": [s for _, _, s in results],
                "best_resolution": best_res,
                "best_silhouette": best_sil,
            }
            # Keep the best resolution result, remove other temp columns
            best_key = f"{cluster_key}_res{best_res}"
            for key in temp_keys:
                if key != best_key:
                    del adata.obs[key]

            lines.append("")
            lines.append(
                f"Recommended resolution: {best_res} "
                f"(silhouette={best_sil:.4f})"
            )

        logger.info(
            "evaluate_clustering.done",
            best_resolution=best_res,
            best_silhouette=best_sil,
        )
        adata.write_h5ad(adata_path)
        return "\n".join(lines)
    except Exception as e:
        logger.error("evaluate_clustering.error", error=str(e))
        return f"ERROR: Clustering evaluation failed: {e}"
