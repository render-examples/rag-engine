from __future__ import annotations

import json
import uuid
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.adapters.gong.adapter import GongAdapter
from app.adapters.json.adapter import JsonAdapter
from app.chunking import ConsecutiveUnitChunker
from app.config import load_config
from app.db import connection, fetch_one
from app.models import Entity, NormalizedDocument
from app.repository import TombstonedRecordError, replace_chunks, upsert_document

FIXTURES = Path(__file__).parent / "fixtures"


def test_canonical_document_upsert_is_idempotent():
    config = load_config()
    adapter = JsonAdapter(config.adapter("json"))
    raw = adapter.fetch_batch(
        adapter.discover(
            None,
            None,
            None,
        )
    )[0]
    raw = {**raw, "id": f"{raw['id']}-repository-test"}
    document = adapter.normalize(raw)
    chunker = ConsecutiveUnitChunker(config.chunking)

    with connection() as conn:
        with conn.transaction(force_rollback=True):
            document_id, changed = upsert_document(conn, document)
            replace_chunks(
                conn,
                document_id,
                chunker.chunk(document.units),
                config.chunking_fingerprint,
            )
            second_id, second_changed = upsert_document(conn, document)
            assert second_id == document_id
            assert changed is True
            assert second_changed is False
            counts = fetch_one(
                conn,
                """
                SELECT
                  (SELECT count(*) FROM content_units WHERE document_id = %s)::int AS units,
                  (SELECT count(*) FROM chunks WHERE document_id = %s)::int AS chunks
                """,
                (document_id, document_id),
            )
            assert counts["units"] == len(document.units)
            assert counts["chunks"] > 0

            deleted_id, deleted_changed = upsert_document(conn, replace(document, status="deleted"))
            deleted = fetch_one(
                conn,
                """
                SELECT
                  d.status, d.kind, d.title, d.url, d.metadata, d.raw,
                  d.content_hash, d.chunking_fingerprint,
                  (SELECT count(*) FROM content_units WHERE document_id = d.id)::int AS units,
                  (SELECT count(*) FROM document_entities WHERE document_id = d.id)::int
                    AS document_entities,
                  (SELECT count(*) FROM chunks WHERE document_id = d.id)::int AS chunks
                FROM documents d WHERE d.id = %s
                """,
                (deleted_id,),
            )
            assert deleted_changed is True
            assert deleted == {
                "status": "deleted",
                "kind": "tombstone",
                "title": None,
                "url": None,
                "metadata": {},
                "raw": None,
                "content_hash": replace(document, status="deleted").content_hash,
                "chunking_fingerprint": None,
                "units": 0,
                "document_entities": 0,
                "chunks": 0,
            }
            with pytest.raises(TombstonedRecordError):
                upsert_document(conn, document)


def test_tombstone_scrubs_shared_entity_metadata_and_deletes_orphans():
    suffix = uuid.uuid4().hex
    shared_external_id = f"shared-{suffix}"
    orphan_external_id = f"orphan-{suffix}"
    common = {
        "source_id": "json",
        "kind": "test",
        "title": None,
        "occurred_at": datetime.now(timezone.utc),
        "updated_at": None,
        "url": None,
        "metadata": {},
        "units": (),
    }
    deleted_document = NormalizedDocument(
        **common,
        external_id=f"deleted-{suffix}",
        entities=(
            Entity(
                type="person",
                external_id=shared_external_id,
                name="Shared identity",
                metadata={"deleted_record_secret": "remove me"},
            ),
            Entity(
                type="person",
                external_id=orphan_external_id,
                name="Orphan identity",
                metadata={"deleted_record_secret": "remove me too"},
            ),
        ),
    )
    surviving_document = NormalizedDocument(
        **common,
        external_id=f"surviving-{suffix}",
        entities=(
            Entity(
                type="person",
                external_id=shared_external_id,
                name="Shared identity",
                metadata={"mutable_source_detail": "also scrubbed"},
            ),
        ),
    )

    with connection() as conn:
        with conn.transaction(force_rollback=True):
            deleted_id, _ = upsert_document(conn, deleted_document)
            surviving_id, _ = upsert_document(conn, surviving_document)
            upsert_document(conn, replace(deleted_document, status="deleted"))

            shared = fetch_one(
                conn,
                """
                SELECT e.external_id, e.name, e.metadata,
                       count(de.document_id)::int AS links
                FROM entities e
                JOIN document_entities de ON de.entity_id = e.id
                WHERE e.source_id = 'json' AND e.external_id = %s
                GROUP BY e.id
                """,
                (shared_external_id,),
            )
            orphan = fetch_one(
                conn,
                """
                SELECT id FROM entities
                WHERE source_id = 'json' AND external_id = %s
                """,
                (orphan_external_id,),
            )
            surviving_link = fetch_one(
                conn,
                """
                SELECT 1
                FROM document_entities de
                JOIN entities e ON e.id = de.entity_id
                WHERE de.document_id = %s AND e.external_id = %s
                """,
                (surviving_id, shared_external_id),
            )
            deleted_links = fetch_one(
                conn,
                "SELECT 1 FROM document_entities WHERE document_id = %s",
                (deleted_id,),
            )

            assert shared == {
                "external_id": shared_external_id,
                "name": "Shared identity",
                "metadata": {},
                "links": 1,
            }
            assert surviving_link is not None
            assert orphan is None
            assert deleted_links is None


def test_entity_update_prunes_old_orphans_before_later_tombstone():
    suffix = uuid.uuid4().hex
    old_external_id = f"old-{suffix}"
    shared_external_id = f"shared-update-{suffix}"
    current_external_id = f"current-{suffix}"
    retained_external_id = f"retained-{suffix}"
    common = {
        "source_id": "json",
        "kind": "test",
        "occurred_at": datetime.now(timezone.utc),
        "updated_at": None,
        "url": None,
        "metadata": {},
        "units": (),
    }
    document = NormalizedDocument(
        **common,
        external_id=f"updated-document-{suffix}",
        title="before",
        entities=(
            Entity(
                type="person",
                external_id=old_external_id,
                name="Old",
                metadata={"old": "orphan"},
            ),
            Entity(
                type="person",
                external_id=shared_external_id,
                name="Shared",
                metadata={"source": "removed document"},
            ),
            Entity(
                type="person",
                external_id=retained_external_id,
                name="Retained",
                metadata={"version": "old"},
            ),
        ),
    )
    surviving_document = NormalizedDocument(
        **common,
        external_id=f"surviving-document-{suffix}",
        title="survivor",
        entities=(
            Entity(
                type="person",
                external_id=shared_external_id,
                name="Shared",
                metadata={"source": "ambiguous shared value"},
            ),
        ),
    )
    updated_document = replace(
        document,
        title="after",
        entities=(
            Entity(
                type="person",
                external_id=current_external_id,
                name="Current",
                metadata={"current": True},
            ),
            Entity(
                type="person",
                external_id=retained_external_id,
                name="Retained",
                metadata={"version": "new"},
            ),
        ),
    )

    with connection() as conn:
        with conn.transaction(force_rollback=True):
            upsert_document(conn, document)
            upsert_document(conn, surviving_document)
            updated_id, changed = upsert_document(conn, updated_document)

            after_update = {
                row["external_id"]: {
                    "links": int(row["links"]),
                    "metadata": row["metadata"],
                }
                for row in conn.execute(
                    """
                    SELECT e.external_id, e.metadata,
                           count(de.document_id)::int AS links
                    FROM entities e
                    LEFT JOIN document_entities de ON de.entity_id = e.id
                    WHERE e.source_id = 'json'
                      AND e.external_id = ANY(%s)
                    GROUP BY e.id
                    """,
                    (
                        [
                            old_external_id,
                            shared_external_id,
                            current_external_id,
                            retained_external_id,
                        ],
                    ),
                ).fetchall()
            }

            assert changed is True
            assert after_update == {
                shared_external_id: {"links": 1, "metadata": {}},
                current_external_id: {
                    "links": 1,
                    "metadata": {"current": True},
                },
                retained_external_id: {
                    "links": 1,
                    "metadata": {"version": "new"},
                },
            }

            upsert_document(conn, replace(updated_document, status="deleted"))
            after_delete = {
                row["external_id"]
                for row in conn.execute(
                    """
                    SELECT external_id
                    FROM entities
                    WHERE source_id = 'json' AND external_id = ANY(%s)
                    """,
                    (
                        [
                            old_external_id,
                            shared_external_id,
                            current_external_id,
                            retained_external_id,
                        ],
                    ),
                ).fetchall()
            }
            deleted_links = fetch_one(
                conn,
                "SELECT 1 FROM document_entities WHERE document_id = %s",
                (updated_id,),
            )

            assert after_delete == {shared_external_id}
            assert deleted_links is None


def test_gong_projection_links_to_canonical_document():
    config = load_config()
    adapter = GongAdapter(config.adapters["gong"])
    document = adapter.normalize(
        {
            "basic": json.loads((FIXTURES / "call_basic.json").read_text()),
            "extensive": json.loads((FIXTURES / "call_extensive.json").read_text()),
            "transcript": json.loads((FIXTURES / "transcript.json").read_text()),
        }
    )
    with connection() as conn:
        with conn.transaction(force_rollback=True):
            if fetch_one(conn, "SELECT to_regclass('public.gong_calls') AS name")["name"] is None:
                conn.execute((Path("app/adapters/gong/migrations/001_gong.sql")).read_text())
            document_id, _ = upsert_document(conn, document)
            replace_chunks(
                conn,
                document_id,
                ConsecutiveUnitChunker(config.chunking).chunk(document.units),
                config.chunking_fingerprint,
            )
            adapter.persist_projection(conn, document_id, document.raw, document)
            row = fetch_one(
                conn,
                """
                SELECT external_id, scope, participant_count, crm, topics
                FROM gong_call_context WHERE id = %s
                """,
                (document_id,),
            )
            assert row["external_id"] == "5599332235511222779"
            assert row["scope"] == "External"
            assert row["participant_count"] == 2
            assert len(row["crm"]) == 2
            assert row["topics"][0]["name"] == "Pricing"
