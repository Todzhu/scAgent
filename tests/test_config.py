"""Tests for configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from scagent.config import CytoSeqConfig, load_config


class TestCytoSeqConfig:
    def test_default_config(self):
        cfg = CytoSeqConfig()
        assert cfg.llm.provider == "anthropic"
        assert cfg.qc.min_genes == 200
        assert cfg.hitl is True

    def test_feature_method_validation(self):
        cfg = CytoSeqConfig()
        assert cfg.feature.method in ("seurat_v3", "cell_ranger")

    def test_model_dump_roundtrip(self):
        cfg = CytoSeqConfig()
        dumped = cfg.model_dump()
        cfg2 = CytoSeqConfig(**dumped)
        assert cfg == cfg2


class TestLoadConfig:
    def test_default_without_file(self):
        cfg = load_config(None)
        assert isinstance(cfg, CytoSeqConfig)

    def test_load_from_yaml(self, tmp_path: Path):
        yaml_content = "llm:\n  temperature: 0.5\nqc:\n  min_genes: 300\n"
        config_file = tmp_path / "test_config.yaml"
        config_file.write_text(yaml_content)
        cfg = load_config(config_file)
        assert cfg.llm.temperature == 0.5
        assert cfg.qc.min_genes == 300

    def test_missing_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/config.yaml")
