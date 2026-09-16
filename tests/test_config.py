from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml

from app.config import ConfigError, load_config


def test_default_manifest_loads():
    config = load_config()
    assert config.default_adapter == "json"
    assert config.adapter().kind == "json"
    assert config.embedding.dimension == 768
    assert config.embedding.endpoint_env == "EMBEDDING_SERVICE_URL"
    assert config.embedding.api_key_env == "EMBEDDING_API_KEY"
    assert len(config.embedding.model_artifact.sha256) == 64
    assert len(config.embedding.model_alias.rsplit("-", 1)[-1]) == 64
    assert len(config.embedding.fingerprint) == 64
    assert len(config.chunking_fingerprint) == 64
    assert config.mcp.namespace == "rag"


def test_disabled_adapter_cannot_be_selected():
    config = load_config()
    with pytest.raises(ConfigError, match="disabled"):
        config.adapter("gong")


def test_manifest_requires_an_enabled_default_adapter(tmp_path: Path):
    raw = yaml.safe_load(Path("rag-engine.yaml").read_text())
    raw["adapters"]["json"]["enabled"] = False
    raw["adapters"]["gong"]["enabled"] = True
    path = tmp_path / "rag-engine.yaml"
    path.write_text(yaml.safe_dump(raw))

    with pytest.raises(ConfigError, match="default_adapter.*enabled"):
        load_config(path)


def test_manifest_requires_at_least_one_enabled_adapter(tmp_path: Path):
    raw = yaml.safe_load(Path("rag-engine.yaml").read_text())
    for adapter in raw["adapters"].values():
        adapter["enabled"] = False
    path = tmp_path / "rag-engine.yaml"
    path.write_text(yaml.safe_dump(raw))

    with pytest.raises(ConfigError, match="at least one adapter must be enabled"):
        load_config(path)


def test_cross_field_chunking_validation(tmp_path: Path):
    raw = yaml.safe_load(Path("rag-engine.yaml").read_text())
    invalid = copy.deepcopy(raw)
    invalid["content"]["chunking"]["overlap_tokens"] = 500
    path = tmp_path / "rag-engine.yaml"
    path.write_text(yaml.safe_dump(invalid))

    with pytest.raises(ConfigError, match="overlap_tokens"):
        load_config(path)
