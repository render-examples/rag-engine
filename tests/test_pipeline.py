import uuid
from datetime import datetime, timedelta, timezone

from app.adapters.json.adapter import JsonAdapter
from app.config import load_config
from app.db import connection, fetch_one
from app.models import RecordRef, SourceLocator
from app.pipeline.load import process_batch, resolve_window, update_checkpoint


def test_checkpoint_is_monotonic_and_never_future():
    now = datetime.now(timezone.utc)
    update_checkpoint("json", now + timedelta(days=30))
    with connection() as conn:
        first = fetch_one(
            conn,
            "SELECT watermark_at FROM source_checkpoints WHERE source_id = 'json'",
        )["watermark_at"]
    assert first <= datetime.now(timezone.utc)

    update_checkpoint("json", now - timedelta(days=30))
    with connection() as conn:
        second = fetch_one(
            conn,
            "SELECT watermark_at FROM source_checkpoints WHERE source_id = 'json'",
        )["watermark_at"]
    assert second >= first


def test_window_resolution_handles_existing_checkpoint():
    start, end, _ = resolve_window(load_config(), "json", None, None)
    assert start < end
    assert end <= datetime.now(timezone.utc)


def test_unchanged_replay_repairs_stale_chunking_policy(monkeypatch):
    config = load_config()
    adapter = JsonAdapter(config.adapter("json"))
    external_id = f"chunk-policy-{uuid.uuid4()}"
    raw = {
        "id": external_id,
        "kind": "test",
        "occurred_at": "2026-01-01T00:00:00Z",
        "text": "unchanged content",
    }
    monkeypatch.setattr(adapter, "_records", lambda: [raw])
    refs = [RecordRef(external_id, SourceLocator({"index": 0}))]
    try:
        first = process_batch(config, adapter, refs)
        assert first["changed"] == 1
        with connection() as conn:
            conn.execute(
                """
                UPDATE documents SET chunking_fingerprint = NULL
                WHERE source_id = 'json' AND external_id = %s
                """,
                (external_id,),
            )

        second = process_batch(config, adapter, refs)

        assert second["changed"] == 0
        with connection() as conn:
            fingerprint = conn.execute(
                """
                SELECT chunking_fingerprint FROM documents
                WHERE source_id = 'json' AND external_id = %s
                """,
                (external_id,),
            ).fetchone()["chunking_fingerprint"]
        assert fingerprint == config.chunking_fingerprint
    finally:
        with connection() as conn:
            conn.execute(
                "DELETE FROM documents WHERE source_id = 'json' AND external_id = %s",
                (external_id,),
            )


def test_deleted_replay_is_suppressed_before_fetch(monkeypatch):
    config = load_config()
    adapter = JsonAdapter(config.adapter("json"))
    external_id = f"sticky-delete-{uuid.uuid4()}"
    ref = RecordRef(external_id, SourceLocator({"test": True}))
    normal = {
        "id": external_id,
        "kind": "test",
        "title": "sensitive",
        "occurred_at": "2026-01-01T00:00:00Z",
        "text": "sensitive body",
        "metadata": {"sensitive": True},
        "entities": [{"type": "account", "name": "Sensitive Account"}],
    }
    deletion = {
        "id": external_id,
        "deleted": True,
        "updated_at": "2026-01-02T00:00:00Z",
        "text": "must be ignored",
    }
    try:
        monkeypatch.setattr(adapter, "fetch_batch", lambda refs: [normal])
        assert process_batch(config, adapter, [ref])["documents"] == 1

        monkeypatch.setattr(adapter, "fetch_batch", lambda refs: [deletion])
        deleted = process_batch(config, adapter, [ref])
        assert deleted["deleted"] == 1
        assert deleted["suppressed"] == 0

        fetched_refs = None

        def fetch_batch(refs):
            nonlocal fetched_refs
            fetched_refs = list(refs)
            return [normal] if refs else []

        monkeypatch.setattr(adapter, "fetch_batch", fetch_batch)
        replay = process_batch(config, adapter, [ref])
        assert fetched_refs == []
        assert replay == {
            "requested": 1,
            "fetched": 0,
            "documents": 0,
            "changed": 0,
            "deleted": 0,
            "suppressed": 1,
            "failed": 0,
            "errors": [],
        }
        with connection() as conn:
            status = fetch_one(
                conn,
                """
                SELECT status FROM documents
                WHERE source_id = 'json' AND external_id = %s
                """,
                (external_id,),
            )
        assert status == {"status": "deleted"}
    finally:
        with connection() as conn:
            conn.execute(
                "DELETE FROM documents WHERE source_id = 'json' AND external_id = %s",
                (external_id,),
            )


def test_unknown_deletion_creates_tombstone(monkeypatch):
    config = load_config()
    adapter = JsonAdapter(config.adapter("json"))
    external_id = f"unknown-delete-{uuid.uuid4()}"
    ref = RecordRef(external_id, SourceLocator({"test": True}))
    monkeypatch.setattr(
        adapter,
        "fetch_batch",
        lambda refs: [{"id": external_id, "deleted": True}],
    )
    try:
        result = process_batch(config, adapter, [ref])
        assert result["documents"] == result["deleted"] == result["changed"] == 1
        with connection() as conn:
            tombstone = fetch_one(
                conn,
                """
                SELECT status, title, url, metadata, raw
                FROM documents
                WHERE source_id = 'json' AND external_id = %s
                """,
                (external_id,),
            )
        assert tombstone == {
            "status": "deleted",
            "title": None,
            "url": None,
            "metadata": {},
            "raw": None,
        }
    finally:
        with connection() as conn:
            conn.execute(
                "DELETE FROM documents WHERE source_id = 'json' AND external_id = %s",
                (external_id,),
            )
