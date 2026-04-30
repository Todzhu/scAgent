"""scAgent tools for single-cell RNA-seq analysis."""

from scagent.tools.annotation_tools import run_celltypist, validate_markers
from scagent.tools.clustering_tools import evaluate_clustering, run_leiden
from scagent.tools.de_tools import run_pseudobulk_de, run_rank_genes
from scagent.tools.dimred_tools import run_pca, run_umap
from scagent.tools.feature_tools import select_hvg
from scagent.tools.inspect_tools import (
    compute_qc_statistics,
    describe_adata,
    plot_qc_metrics,
)
from scagent.tools.integration_tools import (
    run_bbknn,
    run_harmony,
    run_scanorama,
    run_scvi,
)
from scagent.tools.io_tools import export_results, load_data, save_checkpoint
from scagent.tools.normalization_tools import (
    normalize_pearson_residuals,
    normalize_shifted_log,
)
from scagent.tools.pathway_tools import run_decoupler_pathway, run_decoupler_tf
from scagent.tools.perturbation_tools import run_augur, run_mixscape
from scagent.tools.qc_tools import (
    calculate_qc_metrics,
    detect_doublets,
    filter_cells,
    remove_doublets,
)

ALL_TOOLS = [
    # I/O
    load_data,
    save_checkpoint,
    export_results,
    # Inspection
    describe_adata,
    compute_qc_statistics,
    plot_qc_metrics,
    # QC
    calculate_qc_metrics,
    filter_cells,
    detect_doublets,
    remove_doublets,
    # Normalization
    normalize_shifted_log,
    normalize_pearson_residuals,
    # Feature selection
    select_hvg,
    # Dimensionality reduction
    run_pca,
    run_umap,
    # Integration
    run_harmony,
    run_scvi,
    run_scanorama,
    run_bbknn,
    # Clustering
    run_leiden,
    evaluate_clustering,
    # Annotation
    run_celltypist,
    validate_markers,
    # Differential expression
    run_rank_genes,
    run_pseudobulk_de,
    # Pathway & TF activity
    run_decoupler_pathway,
    run_decoupler_tf,
    # Perturbation
    run_augur,
    run_mixscape,
]
