from __future__ import annotations

import asyncio
import uuid
from dataclasses import replace

import httpx
import pytest
from mcp import Client

import app.mcp.tools as tools_module
from app.adapters.json.adapter import JsonAdapter
from app.config import load_config
from app.db import connection
from app.mcp.server import create_app, create_mcp
from app.pipeline.embed import drain_embeddings
from app.pipeline.load import process_batch
from app.repository import upsert_document


class FakeProvider:
    def __init__(self, config):
        self.config = config

    def embed_documents(self, texts):
        return [[0.1] * self.config.dimension for _ in texts]

    def embed_query(self, _text):
        return [0.1] * self.config.dimension


@pytest.fixture(autouse=True)
def hermetic_embedding_service(monkeypatch):
    config = load_config()
    monkeypatch.setenv(config.embedding.endpoint_env, "http://embedding.test")
    monkeypatch.setenv(config.embedding.api_key_env, "test-key")

    def provider(_config):
        return FakeProvider(config.embedding)

    monkeypatch.setattr(tools_module, "create_embedding_provider", provider)
    adapter = JsonAdapter(config.adapter("json"))
    refs = adapter.discover(None, None, None)
    process_batch(config, adapter, refs)
    drain_embeddings(
        config,
        FakeProvider(config.embedding),
        source_id="json",
    )


def test_generic_mcp_tool_surface_and_search():
    async def run():
        async with Client(create_mcp(load_config())) as client:
            listed = await client.list_tools()
            assert [tool.name for tool in listed.tools] == [
                "rag.schema.describe",
                "rag.sources.list",
                "rag.documents.list",
                "rag.documents.get",
                "rag.search.keyword",
                "rag.search.semantic",
                "rag.search.hybrid",
            ]
            keyword = await client.call_tool(
                "rag.search.keyword", {"query": "budget", "source_id": "json"}
            )
            passage = keyword.structured_content["passages"][0]
            assert passage["external_id"] == "sales-note-017"
            assert passage["citation"]["locator"]

            semantic = await client.call_tool(
                "rag.search.semantic",
                {"query": "customer onboarding difficulties", "limit": 3},
            )
            assert semantic.structured_content["passages"]

            hybrid = await client.call_tool(
                "rag.search.hybrid",
                {"query": "webhook queue delay", "limit": 3},
            )
            assert hybrid.structured_content["passages"][0]["external_id"] == (
                "support-incident-042"
            )

    asyncio.run(run())


def test_documents_list_and_get_include_citations():
    async def run():
        async with Client(create_mcp(load_config())) as client:
            listed = await client.call_tool("rag.documents.list", {"source_id": "json", "limit": 1})
            document = listed.structured_content["documents"][0]
            assert document["citation"]["source_id"] == "json"
            detail = await client.call_tool("rag.documents.get", {"document_id": document["id"]})
            assert detail.structured_content["units"]
            assert detail.structured_content["citation"]["document_id"] == document["id"]
            public_document = detail.structured_content["document"]
            assert {"raw", "content_hash", "full_text"}.isdisjoint(public_document)

    asyncio.run(run())


def test_documents_get_hides_tombstones():
    config = load_config()
    adapter = JsonAdapter(config.adapter("json"))
    external_id = f"mcp-tombstone-{uuid.uuid4()}"
    with connection() as conn:
        document_id, _ = upsert_document(
            conn,
            adapter.normalize({"id": external_id, "deleted": True}),
        )

    async def run():
        async with Client(create_mcp(config)) as client:
            detail = await client.call_tool(
                "rag.documents.get",
                {"document_id": document_id},
            )
            assert detail.is_error
            assert "document not found" in detail.content[0].text

    try:
        asyncio.run(run())
    finally:
        with connection() as conn:
            conn.execute("DELETE FROM documents WHERE id = %s", (document_id,))


def test_gong_adapter_adds_optional_domain_tools():
    async def run():
        config = load_config()
        adapters = {
            **config.adapters,
            "gong": replace(config.adapters["gong"], enabled=True),
        }
        async with Client(create_mcp(replace(config, adapters=adapters))) as client:
            listed = await client.list_tools()
            names = {tool.name for tool in listed.tools}
            assert {"rag.gong.calls.list", "rag.gong.calls.get"} <= names

    asyncio.run(run())


def test_manifest_namespace_controls_tool_names():
    async def run():
        config = load_config()
        renamed = replace(config, mcp=replace(config.mcp, namespace="knowledge"))
        async with Client(create_mcp(renamed)) as client:
            listed = await client.list_tools()
            assert all(tool.name.startswith("knowledge.") for tool in listed.tools)

    asyncio.run(run())


def test_http_auth_and_constant_time_liveness():
    config = load_config()

    async def run():
        transport = httpx.ASGITransport(app=create_app(config))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            health = await client.get("/health")
            livez = await client.get("/livez")
            unauthorized = await client.post("/mcp", json={})
            return health, livez, unauthorized

    health, livez, unauthorized = asyncio.run(run())
    assert health.json() == livez.json() == {"status": "ok"}
    assert health.status_code == livez.status_code == 200
    assert unauthorized.status_code == 401
