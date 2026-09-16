from __future__ import annotations

import uuid
from datetime import datetime, timezone

import pytest

from app.config import load_config
from app.contracts import EmbeddingInputError, EmbeddingTransientError
from app.db import connection
from app.pipeline.embed import (
    EmbeddingDrainIncomplete,
    drain_embeddings,
    embed_pending,
    requeue_dead_letters,
)
from app.pipeline.load import (
    SourceRunBusy,
    create_sync_run,
    finalize_source_run,
    finish_sync_run,
)


class FakeProvider:
    def __init__(self, poison: str | None = None) -> None:
        self.config = load_config().embedding
        self.poison = poison

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.poison and any(self.poison in text for text in texts):
            raise EmbeddingInputError("input rejected")
        return [[0.1] * self.config.dimension for _ in texts]

    def embed_query(self, _text: str) -> list[float]:
        return [0.1] * self.config.dimension


class UnavailableProvider(FakeProvider):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise EmbeddingTransientError("service unavailable")


@pytest.fixture
def queue_document():
    source_id = f"queue-test-{uuid.uuid4()}"
    with connection() as conn:
        conn.execute(
            """
            INSERT INTO sources (id, adapter_kind, display_name)
            VALUES (%s, 'test', 'Embedding queue test')
            """,
            (source_id,),
        )

    def create(texts: list[str]) -> str:
        with connection() as conn:
            row = conn.execute(
                """
                INSERT INTO documents (
                  source_id, external_id, kind, occurred_at, content_hash
                ) VALUES (%s, %s, 'test', now(), %s)
                RETURNING id
                """,
                (source_id, str(uuid.uuid4()), str(uuid.uuid4())),
            ).fetchone()
            document_id = str(row["id"])
            for sequence, text in enumerate(texts, start=1):
                conn.execute(
                    """
                    INSERT INTO chunks (
                      document_id, sequence, start_unit_sequence,
                      end_unit_sequence, text, token_estimate, content_hash
                    ) VALUES (%s, %s, %s, %s, %s, 1, %s)
                    """,
                    (
                        document_id,
                        sequence,
                        sequence,
                        sequence,
                        text,
                        str(uuid.uuid4()),
                    ),
                )
        return document_id

    yield source_id, create

    with connection() as conn:
        conn.execute("DELETE FROM sync_runs WHERE source_id = %s", (source_id,))
        conn.execute("DELETE FROM documents WHERE source_id = %s", (source_id,))
        conn.execute("DELETE FROM sources WHERE id = %s", (source_id,))


def test_drain_processes_all_pages_on_chunks(queue_document):
    source_id, create = queue_document
    document_id = create(["one", "two", "three", "four", "five"])
    create(["six", "seven"])

    result = drain_embeddings(
        load_config(),
        FakeProvider(),
        source_id=source_id,
        page_limit=2,
        max_pages=4,
    )

    assert result["chunks"] == 7
    assert result["documents"] == 2
    assert result["remaining"] == result["dead_letter"] == 0
    with connection() as conn:
        rows = conn.execute(
            """
            SELECT embedding_status, embedding_profile_id, embedding_fingerprint
            FROM chunks WHERE document_id = %s
            """,
            (document_id,),
        ).fetchall()
    config = load_config()
    assert {row["embedding_status"] for row in rows} == {"complete"}
    assert {row["embedding_profile_id"] for row in rows} == {config.embedding.profile_id}
    assert {row["embedding_fingerprint"] for row in rows} == {config.embedding.fingerprint}


def test_bad_input_isolated_without_starving_siblings(queue_document):
    source_id, create = queue_document
    document_id = create(["healthy one", "poison", "healthy two"])

    result = drain_embeddings(
        load_config(),
        FakeProvider(poison="poison"),
        source_id=source_id,
    )

    assert result["chunks"] == 2
    assert result["dead_letter"] == result["failed"] == 1
    assert result["partial"] is True
    with connection() as conn:
        rows = conn.execute(
            """
            SELECT text, embedding_status
            FROM chunks WHERE document_id = %s ORDER BY sequence
            """,
            (document_id,),
        ).fetchall()
    assert [(row["text"], row["embedding_status"]) for row in rows] == [
        ("healthy one", "complete"),
        ("poison", "dead_letter"),
        ("healthy two", "complete"),
    ]


def test_transient_failure_keeps_work_pending(queue_document):
    source_id, create = queue_document
    document_id = create(["retry me"])

    with pytest.raises(EmbeddingTransientError):
        embed_pending(load_config(), UnavailableProvider(), source_id=source_id)

    with connection() as conn:
        row = conn.execute(
            """
            SELECT embedding_status, embedding_attempts, last_error
            FROM chunks WHERE document_id = %s
            """,
            (document_id,),
        ).fetchone()
    assert row["embedding_status"] == "pending"
    assert row["embedding_attempts"] == 1
    assert "unavailable" in row["last_error"]


def test_bound_and_dead_letter_block_checkpoint(queue_document):
    source_id, create = queue_document
    create(["one", "two"])
    config = load_config()
    run_id = create_sync_run(source_id, "incremental", None, None)

    with pytest.raises(EmbeddingDrainIncomplete):
        drain_embeddings(
            config,
            FakeProvider(),
            source_id=source_id,
            page_limit=1,
            max_pages=1,
        )
    with pytest.raises(RuntimeError, match="queue is not complete"):
        finalize_source_run(
            config,
            run_id,
            source_id,
            watermark_at=datetime.now(timezone.utc),
            update_source_checkpoint=True,
        )
    finish_sync_run(run_id, "failed", {}, "bounded drain")

    create(["poison"])
    dead_letter_run = create_sync_run(source_id, "incremental", None, None)
    poisoned = drain_embeddings(
        config,
        FakeProvider(poison="poison"),
        source_id=source_id,
    )
    assert poisoned["dead_letter"] == 1
    with pytest.raises(RuntimeError, match="queue is not complete"):
        finalize_source_run(
            config,
            dead_letter_run,
            source_id,
            watermark_at=datetime.now(timezone.utc),
            update_source_checkpoint=True,
        )
    finish_sync_run(dead_letter_run, "partial", poisoned, "dead letter")

    requeue_dead_letters(
        config,
        source_id=source_id,
        limit=10,
        max_attempts=3,
        operator_reason="test repair",
    )
    drain_embeddings(config, FakeProvider(), source_id=source_id)
    next_run = create_sync_run(source_id, "incremental", None, None)
    finalize_source_run(
        config,
        next_run,
        source_id,
        watermark_at=datetime.now(timezone.utc),
        update_source_checkpoint=True,
    )
    finish_sync_run(next_run, "complete", {})
    with connection() as conn:
        checkpoint = conn.execute(
            "SELECT 1 FROM source_checkpoints WHERE source_id = %s",
            (source_id,),
        ).fetchone()
    assert checkpoint is not None


def test_running_sync_row_excludes_same_source_and_recovers_only_when_stale(
    queue_document,
):
    source_id, _create = queue_document
    first = create_sync_run(source_id, "incremental", None, None)

    with pytest.raises(SourceRunBusy, match="already has a running sync"):
        create_sync_run(source_id, "incremental", None, None)

    with connection() as conn:
        conn.execute(
            """
            UPDATE sync_runs
            SET started_at = now() - interval '26 hours'
            WHERE id = %s
            """,
            (first,),
        )
    second = create_sync_run(source_id, "incremental", None, None)
    with connection() as conn:
        old_status = conn.execute(
            "SELECT status FROM sync_runs WHERE id = %s",
            (first,),
        ).fetchone()["status"]
    assert old_status == "failed"
    finish_sync_run(second, "failed", {}, "test cleanup")
