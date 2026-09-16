"""Canonical pending-chunk embedding pipeline."""

from __future__ import annotations

import math
from typing import Any

from app.config import RagEngineConfig
from app.contracts import EmbeddingInputError, EmbeddingProvider
from app.db import connection, execute, fetch_all


def vector_literal(vector: list[float]) -> str:
    if not vector or not all(math.isfinite(value) for value in vector):
        raise ValueError("embedding contains invalid values")
    return "[" + ",".join(format(value, ".9g") for value in vector) + "]"


def _prepare_queue(
    config: RagEngineConfig,
    *,
    source_id: str | None,
) -> None:
    profile = config.embedding
    with connection() as conn:
        profiles = conn.execute(
            "SELECT id, fingerprint, active FROM embedding_profiles"
        ).fetchall()
        if (
            len(profiles) != 1
            or not profiles[0]["active"]
            or profiles[0]["id"] != profile.profile_id
            or profiles[0]["fingerprint"] != profile.fingerprint
        ):
            raise RuntimeError(
                "database embedding profile does not match the manifest; run "
                "scripts/change_embedding_profile.py in a maintenance window"
            )
        execute(
            conn,
            """
            UPDATE chunks c SET
              embedding = NULL,
              embedding_profile_id = %s,
              embedding_fingerprint = %s,
              embedding_status = 'pending',
              embedded_at = NULL,
              embedding_dead_lettered_at = NULL,
              last_error = 'embedding contract changed; re-embedding required'
            FROM documents d
            WHERE d.id = c.document_id
              AND (%s::text IS NULL OR d.source_id = %s)
              AND (
                c.embedding_profile_id IS DISTINCT FROM %s
                OR c.embedding_fingerprint IS DISTINCT FROM %s
              )
            """,
            (
                profile.profile_id,
                profile.fingerprint,
                source_id,
                source_id,
                profile.profile_id,
                profile.fingerprint,
            ),
        )


def _take_pending(
    *,
    source_id: str | None,
    limit: int,
) -> list[dict[str, Any]]:
    with connection() as conn:
        with conn.transaction():
            rows = fetch_all(
                conn,
                """
                SELECT c.id, c.document_id, c.text
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE (%s::text IS NULL OR d.source_id = %s)
                  AND c.embedding_status = 'pending'
                ORDER BY c.document_id, c.sequence
                LIMIT %s
                FOR UPDATE OF c
                """,
                (source_id, source_id, limit),
            )
            if rows:
                conn.execute(
                    """
                    UPDATE chunks SET
                      embedding_attempts = embedding_attempts + 1,
                      last_error = NULL
                    WHERE id = ANY(%s)
                    """,
                    ([row["id"] for row in rows],),
                )
    return rows


def _complete(
    rows: list[dict[str, Any]],
    vectors: list[list[float]],
    *,
    config: RagEngineConfig,
) -> int:
    profile = config.embedding
    if len(vectors) != len(rows):
        raise RuntimeError("embedding provider returned the wrong number of vectors")
    literals = [vector_literal(vector) for vector in vectors]
    completed = 0
    with connection() as conn:
        with conn.transaction():
            for row, literal in zip(rows, literals, strict=True):
                cursor = conn.execute(
                    """
                    UPDATE chunks SET
                      embedding = %s::vector,
                      embedding_status = 'complete',
                      embedding_profile_id = %s,
                      embedding_fingerprint = %s,
                      embedded_at = now(),
                      embedding_dead_lettered_at = NULL,
                      last_error = NULL
                    WHERE id = %s
                      AND embedding_status = 'pending'
                    """,
                    (
                        literal,
                        profile.profile_id,
                        profile.fingerprint,
                        row["id"],
                    ),
                )
                completed += cursor.rowcount
    return completed


def _dead_letter(
    row: dict[str, Any],
    error: Exception,
) -> int:
    with connection() as conn:
        cursor = conn.execute(
            """
            UPDATE chunks SET
              embedding = NULL,
              embedding_status = 'dead_letter',
              embedding_dead_lettered_at = now(),
              last_error = %s
            WHERE id = %s
              AND embedding_status = 'pending'
            """,
            (str(error)[:2000], row["id"]),
        )
        return cursor.rowcount


def _record_batch_error(rows: list[dict[str, Any]], error: Exception) -> None:
    if not rows:
        return
    with connection() as conn:
        execute(
            conn,
            """
            UPDATE chunks SET last_error = %s
            WHERE id = ANY(%s) AND embedding_status = 'pending'
            """,
            (str(error)[:2000], [row["id"] for row in rows]),
        )


def _embed_claimed(
    config: RagEngineConfig,
    provider: EmbeddingProvider,
    rows: list[dict[str, Any]],
) -> tuple[int, int]:
    if not rows:
        return 0, 0
    try:
        vectors = provider.embed_documents([str(row["text"]) for row in rows])
    except EmbeddingInputError as exc:
        if len(rows) == 1:
            return 0, _dead_letter(rows[0], exc)
        middle = len(rows) // 2
        left = _embed_claimed(config, provider, rows[:middle])
        right = _embed_claimed(config, provider, rows[middle:])
        return left[0] + right[0], left[1] + right[1]
    return _complete(rows, vectors, config=config), 0


def embedding_queue_state(
    *,
    source_id: str | None,
) -> dict[str, int]:
    with connection() as conn:
        row = conn.execute(
            """
            SELECT
              count(*) FILTER (WHERE c.embedding_status = 'pending')::int
                AS pending,
              count(*) FILTER (WHERE c.embedding_status = 'dead_letter')::int
                AS dead_letter
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE (%s::text IS NULL OR d.source_id = %s)
            """,
            (source_id, source_id),
        ).fetchone()
    pending = int(row["pending"])
    return {
        "pending": pending,
        "dead_letter": int(row["dead_letter"]),
        "remaining": pending,
    }


def embed_pending(
    config: RagEngineConfig,
    provider: EmbeddingProvider,
    *,
    source_id: str | None = None,
    limit: int = 1000,
) -> dict[str, Any]:
    """Process one bounded, source-scoped page of embedding work."""
    if limit < 1:
        raise ValueError("limit must be positive")
    if provider.config != config.embedding:
        raise ValueError("provider must use the deployment embedding configuration")
    _prepare_queue(config, source_id=source_id)
    rows = _take_pending(
        source_id=source_id,
        limit=min(limit, config.embedding.batch_size),
    )
    document_ids = {str(row["document_id"]) for row in rows}
    completed = dead_lettered = 0
    try:
        completed, dead_lettered = _embed_claimed(config, provider, rows)
    except Exception as exc:
        _record_batch_error(rows, exc)
        raise
    state = embedding_queue_state(source_id=source_id)
    return {
        "chunks": completed,
        "documents": len(document_ids),
        "document_ids": sorted(document_ids),
        "failed": dead_lettered,
        "claimed": len(rows),
        **state,
    }


class EmbeddingDrainIncomplete(RuntimeError):
    def __init__(self, result: dict[str, Any]) -> None:
        super().__init__(f"embedding queue did not drain: {result}")
        self.result = result


def drain_embeddings(
    config: RagEngineConfig,
    provider: EmbeddingProvider,
    *,
    source_id: str | None,
    page_limit: int = 1000,
    max_pages: int = 1000,
) -> dict[str, Any]:
    """Drain bounded pages; dead letters remain visible and fail the caller."""
    totals: dict[str, Any] = {
        "chunks": 0,
        "documents": 0,
        "failed": 0,
        "pages": 0,
    }
    document_ids: set[str] = set()
    for _ in range(max_pages):
        page = embed_pending(
            config,
            provider,
            source_id=source_id,
            limit=page_limit,
        )
        totals["chunks"] += page["chunks"]
        document_ids.update(page["document_ids"])
        totals["documents"] = len(document_ids)
        totals["failed"] += page["failed"]
        totals["pages"] += 1
        totals.update({key: page[key] for key in ("pending", "dead_letter", "remaining")})
        if page["remaining"] == 0:
            totals["failed"] = max(totals["failed"], page["dead_letter"])
            totals["partial"] = page["dead_letter"] > 0
            return totals
        if page["claimed"] == 0:
            raise EmbeddingDrainIncomplete(totals)
    raise EmbeddingDrainIncomplete(totals)


def requeue_dead_letters(
    config: RagEngineConfig,
    *,
    source_id: str,
    limit: int,
    max_attempts: int,
    operator_reason: str,
) -> dict[str, int]:
    """Explicitly requeue a bounded set of eligible source dead letters."""
    if limit < 1 or max_attempts < 1:
        raise ValueError("limit and max_attempts must be positive")
    reason = operator_reason.strip()
    if not reason:
        raise ValueError("operator_reason is required")
    with connection() as conn:
        rows = fetch_all(
            conn,
            """
            WITH candidates AS (
              SELECT c.id
              FROM chunks c
              JOIN documents d ON d.id = c.document_id
              WHERE d.source_id = %s
                AND c.embedding_status = 'dead_letter'
                AND c.embedding_attempts < %s
              ORDER BY c.embedding_dead_lettered_at, c.id
              LIMIT %s
            )
            UPDATE chunks c SET
              embedding_status = 'pending',
              embedding_dead_lettered_at = NULL,
              last_error = %s
            FROM candidates
            WHERE c.id = candidates.id
            RETURNING c.document_id
            """,
            (
                source_id,
                max_attempts,
                limit,
                f"requeued by operator: {reason}"[:2000],
            ),
        )
    document_ids = {str(row["document_id"]) for row in rows}
    return {"requeued": len(rows), "documents": len(document_ids)}
