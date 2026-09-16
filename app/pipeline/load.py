"""Source-neutral discovery, persistence, and checkpoint orchestration."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence

from psycopg.errors import UniqueViolation

from app.chunking import ConsecutiveUnitChunker
from app.config import RagEngineConfig
from app.contracts import SourceAdapter
from app.db import connection, execute, fetch_one
from app.models import RecordRef
from app.repository import (
    TombstonedRecordError,
    document_needs_rechunk,
    replace_chunks,
    tombstoned_external_ids,
    upsert_document,
)

SYNC_RUN_STALE_AFTER_SECONDS = 90_000


class SourceRunBusy(RuntimeError):
    pass


def resolve_window(
    config: RagEngineConfig,
    adapter_id: str,
    from_datetime: datetime | None,
    to_datetime: datetime | None,
) -> tuple[datetime, datetime, dict[str, Any] | None]:
    now = datetime.now(timezone.utc)
    resolved_to = to_datetime or now
    with connection() as conn:
        checkpoint = fetch_one(
            conn,
            "SELECT cursor, watermark_at FROM source_checkpoints WHERE source_id = %s",
            (adapter_id,),
        )
    if from_datetime:
        resolved_from = from_datetime
    elif checkpoint and checkpoint["watermark_at"]:
        lookback = int(config.adapter(adapter_id).config.get("lookback_hours", 24))
        watermark = min(checkpoint["watermark_at"], resolved_to)
        resolved_from = watermark - timedelta(hours=lookback)
    else:
        initial_days = int(config.adapter(adapter_id).config.get("initial_load_days", 90))
        resolved_from = resolved_to - timedelta(days=initial_days)
    if resolved_from >= resolved_to:
        raise ValueError("from_datetime must be before to_datetime")
    return resolved_from, resolved_to, checkpoint


def create_sync_run(
    source_id: str,
    mode: str,
    from_datetime: datetime | None,
    to_datetime: datetime | None,
) -> str:
    with connection() as conn:
        with conn.transaction():
            conn.execute(
                """
                UPDATE sync_runs SET
                  status = 'failed',
                  error = 'automatically recovered after exceeding the 25-hour stale-run timeout',
                  finished_at = now()
                WHERE source_id = %s
                  AND status = 'running'
                  AND started_at < now() - make_interval(secs => %s)
                """,
                (source_id, SYNC_RUN_STALE_AFTER_SECONDS),
            )
            try:
                row = conn.execute(
                    """
                    INSERT INTO sync_runs (
                      source_id, mode, from_datetime, to_datetime
                    ) VALUES (%s, %s, %s, %s)
                    RETURNING id
                    """,
                    (source_id, mode, from_datetime, to_datetime),
                ).fetchone()
            except UniqueViolation as exc:
                raise SourceRunBusy(
                    f"source {source_id} already has a running sync; wait for it "
                    "to finish or mark it failed during an operator recovery"
                ) from exc
    return str(row["id"])


def finish_sync_run(
    run_id: str,
    status: str,
    counts: dict[str, Any],
    error: str | None = None,
) -> None:
    if status not in {"complete", "partial", "failed"}:
        raise ValueError("sync run status must be terminal")
    with connection() as conn:
        cursor = conn.execute(
            """
            UPDATE sync_runs SET
              status = %s,
              counts = %s,
              error = %s,
              finished_at = now()
            WHERE id = %s AND status = 'running'
            """,
            (status, json.dumps(counts), error[:4000] if error else None, run_id),
        )
        if cursor.rowcount != 1:
            raise RuntimeError(f"sync run {run_id} is missing or already terminal")


def process_batch(
    config: RagEngineConfig,
    adapter: SourceAdapter,
    refs: Sequence[RecordRef],
) -> dict[str, Any]:
    with connection() as conn:
        tombstoned = tombstoned_external_ids(
            conn,
            adapter.id,
            [ref.external_id for ref in refs],
        )
    active_refs = [ref for ref in refs if ref.external_id not in tombstoned]
    raw_records = adapter.fetch_batch(active_refs)
    chunker = ConsecutiveUnitChunker(config.chunking, config.embedding)
    stats: dict[str, Any] = {
        "requested": len(refs),
        "fetched": len(raw_records),
        "documents": 0,
        "changed": 0,
        "deleted": 0,
        "suppressed": len(refs) - len(active_refs),
        "failed": 0,
        "errors": [],
    }
    for raw in raw_records:
        try:
            document = adapter.normalize(raw)
            with connection() as conn:
                with conn.transaction():
                    document_id, changed = upsert_document(conn, document)
                    if document.status != "deleted":
                        stale_chunks = document_needs_rechunk(
                            conn,
                            document_id,
                            config.chunking_fingerprint,
                        )
                        if changed or stale_chunks:
                            replace_chunks(
                                conn,
                                document_id,
                                chunker.chunk(document.units),
                                config.chunking_fingerprint,
                            )
                        adapter.persist_projection(conn, document_id, raw, document)
            stats["documents"] += 1
            stats["changed"] += int(changed)
            stats["deleted"] += int(document.status == "deleted")
        except TombstonedRecordError:
            stats["suppressed"] += 1
        except Exception as exc:
            stats["failed"] += 1
            stats["errors"].append(
                {
                    "error": str(exc),
                    "external_id": getattr(raw, "external_id", None)
                    or (raw.get("id") if isinstance(raw, dict) else None),
                }
            )
    missing = len(active_refs) - len(raw_records)
    if missing > 0:
        stats["failed"] += missing
        stats["errors"].append({"error": f"adapter omitted {missing} records"})
    stats["errors"] = stats["errors"][:10]
    return stats


def _update_checkpoint(
    conn,
    source_id: str,
    watermark_at: datetime,
    cursor: dict[str, Any] | None = None,
) -> None:
    watermark_at = min(watermark_at, datetime.now(timezone.utc))
    execute(
        conn,
        """
        INSERT INTO source_checkpoints (source_id, cursor, watermark_at)
        VALUES (%s, %s, %s)
        ON CONFLICT (source_id) DO UPDATE SET
          cursor = COALESCE(EXCLUDED.cursor, source_checkpoints.cursor),
          watermark_at = CASE
            WHEN source_checkpoints.watermark_at IS NULL THEN EXCLUDED.watermark_at
            ELSE GREATEST(
              LEAST(source_checkpoints.watermark_at, now()),
              EXCLUDED.watermark_at
            )
          END,
          updated_at = now()
        """,
        (
            source_id,
            json.dumps(cursor) if cursor is not None else None,
            watermark_at,
        ),
    )


def update_checkpoint(
    source_id: str,
    watermark_at: datetime,
    cursor: dict[str, Any] | None = None,
) -> None:
    """Administrative checkpoint update; load paths use finalize_source_run."""
    with connection() as conn:
        _update_checkpoint(conn, source_id, watermark_at, cursor)


def finalize_source_run(
    config: RagEngineConfig,
    run_id: str,
    source_id: str,
    *,
    watermark_at: datetime,
    update_source_checkpoint: bool,
    cursor: dict[str, Any] | None = None,
) -> dict[str, int]:
    """Verify complete source vectors before optionally advancing its checkpoint."""
    with connection() as conn:
        with conn.transaction():
            running = conn.execute(
                """
                SELECT 1 FROM sync_runs
                WHERE id = %s AND source_id = %s AND status = 'running'
                FOR UPDATE
                """,
                (run_id, source_id),
            ).fetchone()
            if not running:
                raise RuntimeError(f"sync run {run_id} is not running for {source_id}")
            profiles = conn.execute(
                "SELECT id, fingerprint, active FROM embedding_profiles"
            ).fetchall()
            if (
                len(profiles) != 1
                or not profiles[0]["active"]
                or profiles[0]["id"] != config.embedding.profile_id
                or profiles[0]["fingerprint"] != config.embedding.fingerprint
            ):
                raise RuntimeError(
                    "database embedding profile does not match the manifest"
                )
            state = conn.execute(
                """
                SELECT
                  count(*) FILTER (
                    WHERE c.embedding_status = 'pending'
                  )::int AS pending,
                  count(*) FILTER (
                    WHERE c.embedding_status = 'dead_letter'
                  )::int AS dead_letter,
                  count(*) FILTER (
                    WHERE c.embedding_status = 'complete'
                      AND (
                        c.embedding IS NULL
                        OR c.embedding_profile_id IS DISTINCT FROM %s
                        OR c.embedding_fingerprint IS DISTINCT FROM %s
                      )
                  )::int AS incomplete
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE d.source_id = %s
                """,
                (
                    config.embedding.profile_id,
                    config.embedding.fingerprint,
                    source_id,
                ),
            ).fetchone()
            result = {key: int(value) for key, value in state.items()}
            if any(result.values()):
                raise RuntimeError(f"source embedding queue is not complete: {result}")
            if update_source_checkpoint:
                _update_checkpoint(
                    conn,
                    source_id,
                    watermark_at,
                    cursor,
                )
    return result


def deserialize_refs(values: Sequence[dict[str, Any]]) -> list[RecordRef]:
    return [RecordRef.from_dict(value) for value in values]
