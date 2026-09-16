from __future__ import annotations

import json
import runpy
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError

import pytest
import yaml

import app.embeddings.openai_compatible as module
from app.config import load_config
from app.contracts import EmbeddingFatalError, EmbeddingInputError
from app.embeddings.openai_compatible import OpenAICompatibleEmbeddingProvider


class Response:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self):
        return json.dumps(self.payload).encode()


@pytest.fixture(autouse=True)
def hermetic_embedding_environment(monkeypatch):
    config = load_config().embedding
    monkeypatch.setenv(config.endpoint_env, "http://embedding.test")
    monkeypatch.setenv(config.api_key_env, "test-key")


def test_embedding_provider_uses_manifest_prefixes(monkeypatch):
    config = load_config().embedding
    observed = []

    def urlopen(request, timeout):
        body = json.loads(request.data)
        observed.extend(body["input"])
        return Response(
            {
                "model": config.model_alias,
                "data": [
                    {"index": index, "embedding": [0.1] * config.dimension}
                    for index in range(len(body["input"]))
                ],
            }
        )

    monkeypatch.setattr(module, "urlopen", urlopen)
    provider = OpenAICompatibleEmbeddingProvider(config)
    vectors = provider.embed_documents(["one", "two"])
    query = provider.embed_query("three")

    assert len(vectors) == 2
    assert len(query) == config.dimension
    assert observed == [
        f"{config.document_prefix}one",
        f"{config.document_prefix}two",
        f"{config.query_prefix}three",
    ]


def test_embedding_provider_rejects_input_over_hard_budget():
    config = load_config().embedding
    provider = OpenAICompatibleEmbeddingProvider(config)
    oversized = "x" * config.model_artifact.context_tokens

    with pytest.raises(EmbeddingInputError, match="byte budget"):
        provider.embed_documents([oversized])


def test_malformed_embedding_response_is_fatal(monkeypatch):
    config = load_config().embedding

    def urlopen(request, timeout):
        return Response({"model": config.model_alias, "data": []})

    monkeypatch.setattr(module, "urlopen", urlopen)
    provider = OpenAICompatibleEmbeddingProvider(config)

    with pytest.raises(EmbeddingFatalError, match="expected 1 embedding rows"):
        provider.embed_documents(["valid input"])


def test_generic_bad_request_is_fatal_not_an_item_error(monkeypatch):
    config = load_config().embedding

    def urlopen(request, timeout):
        raise HTTPError(
            request.full_url,
            400,
            "Bad Request",
            {},
            BytesIO(b'{"error":{"message":"invalid request"}}'),
        )

    monkeypatch.setattr(module, "urlopen", urlopen)
    provider = OpenAICompatibleEmbeddingProvider(config)

    with pytest.raises(EmbeddingFatalError, match="embedding HTTP 400"):
        provider.embed_documents(["valid input"])


def test_embedding_provider_rejects_wrong_serving_identity(monkeypatch):
    config = load_config().embedding

    def urlopen(request, timeout):
        return Response(
            {
                "model": "unexpected-model",
                "data": [{"index": 0, "embedding": [0.1] * config.dimension}],
            }
        )

    monkeypatch.setattr(module, "urlopen", urlopen)
    provider = OpenAICompatibleEmbeddingProvider(config)

    with pytest.raises(EmbeddingFatalError, match="does not match required alias"):
        provider.embed_query("identity check")


def test_embedding_provider_requires_response_identity(monkeypatch):
    config = load_config().embedding

    def urlopen(request, timeout):
        return Response({"data": [{"index": 0, "embedding": [0.1] * config.dimension}]})

    monkeypatch.setattr(module, "urlopen", urlopen)

    with pytest.raises(EmbeddingFatalError, match="missing required model identity"):
        OpenAICompatibleEmbeddingProvider(config).embed_query("identity check")


@pytest.mark.parametrize(
    "changed",
    [
        lambda config: replace(
            config,
            model_artifact=replace(config.model_artifact, pooling="cls"),
        ),
        lambda config: replace(
            config,
            model_artifact=replace(
                config.model_artifact,
                context_tokens=config.model_artifact.context_tokens + 1,
            ),
        ),
        lambda config: replace(config, normalized=not config.normalized),
    ],
    ids=["pooling", "context", "normalization"],
)
def test_server_contract_mismatches_are_rejected(changed, monkeypatch):
    config = load_config().embedding
    changed_config = changed(config)

    def urlopen(request, timeout):
        return Response({"data": [{"id": config.model_alias}]})

    monkeypatch.setattr(module, "urlopen", urlopen)
    result = OpenAICompatibleEmbeddingProvider(changed_config).service_identity()

    assert changed_config.model_alias != config.model_alias
    assert result["status"] == "unhealthy"
    assert "exactly match required alias" in result["error"]


def test_generated_server_alias_and_normalization_match_client_config():
    embedding = yaml.safe_load(Path("rag-engine.yaml").read_text())["embedding"]
    prepare_model = runpy.run_path("embedding-service/prepare_model.py")
    environment = prepare_model["runtime_environment"](embedding)
    config = load_config().embedding

    assert environment["EMBEDDING_MODEL"] == config.model_alias
    assert environment["EMBEDDING_NORMALIZE"] == ("2" if config.normalized else "-1")
    assert (
        prepare_model["runtime_environment"]({**embedding, "normalized": False})[
            "EMBEDDING_NORMALIZE"
        ]
        == "-1"
    )
    assert '--embd-normalize "${NORMALIZE}"' in Path("embedding-service/start.sh").read_text()


def test_model_list_must_contain_only_the_required_alias(monkeypatch):
    config = load_config().embedding

    def urlopen(request, timeout):
        return Response(
            {
                "data": [
                    {"id": config.model_alias},
                    {"id": "unexpected-extra-model"},
                ]
            }
        )

    monkeypatch.setattr(module, "urlopen", urlopen)
    result = OpenAICompatibleEmbeddingProvider(config).service_identity()

    assert result["status"] == "unhealthy"
    assert "exactly match required alias" in result["error"]


def test_readiness_probe_checks_identity_and_inference_once(monkeypatch):
    config = load_config().embedding
    monkeypatch.setenv(config.endpoint_env, "http://embedding.test")
    monkeypatch.setenv(config.api_key_env, "secret")
    requests = []

    def urlopen(request, timeout):
        requests.append((request.full_url, timeout))
        if request.full_url.endswith("/v1/models"):
            return Response({"data": [{"id": config.model_alias}]})
        return Response(
            {
                "model": config.model_alias,
                "data": [{"index": 0, "embedding": [0.1] * config.dimension}],
            }
        )

    monkeypatch.setattr(module, "urlopen", urlopen)
    result = OpenAICompatibleEmbeddingProvider(config).probe_readiness(timeout_seconds=2)

    assert result["status"] == "ok"
    assert result["identity_verified"] is True
    assert [url.rsplit("/", 1)[-1] for url, _timeout in requests] == [
        "models",
        "embeddings",
    ]
    assert all(0 < timeout <= 2 for _url, timeout in requests)
