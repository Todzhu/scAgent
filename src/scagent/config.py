"""Pydantic configuration loading and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class LLMConfig(BaseModel):
    provider: Literal["anthropic", "openai", "minimax", "openai_compatible"] = "anthropic"
    model: str = "claude-sonnet-4-20250514"
    temperature: float = 0.1
    max_tokens: int = 4096
    base_url: str | None = None   # custom endpoint, e.g. MiniMax / DeepSeek
    api_key: str | None = None    # override env var if needed


class QCConfig(BaseModel):
    mito_prefix: str = "MT-"
    mad_n_genes: float = 5.0
    mad_n_counts: float = 5.0
    mad_pct_mito: float = 3.0
    min_genes: int = 200
    min_cells: int = 3


class DoubletConfig(BaseModel):
    expected_rate: float | None = None  # None = auto-detect based on cell count
    score_threshold: float | None = None  # None = use scrublet auto-threshold


class NormalizationConfig(BaseModel):
    method: Literal["shifted_log", "pearson_residuals"] = "shifted_log"
    target_sum: float | None = None  # None = median library size


class FeatureConfig(BaseModel):
    method: Literal["seurat_v3", "cell_ranger"] = "seurat_v3"
    n_top_genes: int = 2000


class IntegrationConfig(BaseModel):
    method: Literal["harmony", "scvi", "scanorama", "bbknn"] = "harmony"
    batch_key: str = "batch"


class ClusteringConfig(BaseModel):
    resolution_range: tuple[float, float] = (0.3, 2.0)
    resolution_steps: int = 8
    n_neighbors: int = 15


class AnnotationConfig(BaseModel):
    celltypist_model: str = "Immune_All_Low.pkl"


class DEConfig(BaseModel):
    method: Literal["wilcoxon", "t-test"] = "wilcoxon"
    groupby: str = "cell_type"
    pseudobulk: bool = True
    sample_key: str | None = None


class PerturbationConfig(BaseModel):
    perturbation_key: str = "perturbation"
    control_label: str = "control"


class CytoSeqConfig(BaseModel):
    llm: LLMConfig = Field(default_factory=LLMConfig)
    qc: QCConfig = Field(default_factory=QCConfig)
    doublet: DoubletConfig = Field(default_factory=DoubletConfig)
    normalization: NormalizationConfig = Field(default_factory=NormalizationConfig)
    feature: FeatureConfig = Field(default_factory=FeatureConfig)
    integration: IntegrationConfig = Field(default_factory=IntegrationConfig)
    clustering: ClusteringConfig = Field(default_factory=ClusteringConfig)
    annotation: AnnotationConfig = Field(default_factory=AnnotationConfig)
    de: DEConfig = Field(default_factory=DEConfig)
    perturbation: PerturbationConfig = Field(default_factory=PerturbationConfig)
    hitl: bool = True


def load_config(config_path: str | Path | None = None) -> CytoSeqConfig:
    """Load configuration from YAML file, falling back to defaults."""
    if config_path is None:
        return CytoSeqConfig()

    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        raw = yaml.safe_load(f) or {}

    return CytoSeqConfig(**raw)
