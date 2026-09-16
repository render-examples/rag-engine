#!/usr/bin/env python3
"""Re-embed the deployment during an explicit model maintenance window."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from app.config import load_config
from app.db import connection
from app.pipeline.embed import EmbeddingDrainIncomplete, drain_embeddings
from app.registry import create_embedding_provider


def verify_service_identity(config, provider) -> dict:
    profile = config.embedding
    identity = provider.probe_readiness(timeout_seconds=15)
    advertised = set(identity.get("advertised_models", []))
    if (
        identity.get("status") != "ok"
        or identity.get("model") != profile.model_alias
        or identity.get("fingerprint") != profile.fingerprint
        or int(identity.get("dimension", -1)) != profile.dimension
        or advertised != {profile.model_alias}
    ):
        raise RuntimeError(
            f"the single embedding service failed identity/inference verification: {identity}"
        )
    return identity


def prepare_target_profile(config, confirm_dimension: int | None) -> bool:
    """Transition storage once; return False when resuming the target contract."""
    profile = config.embedding
    with connection() as conn:
        rows = conn.execute(
            """
            SELECT id, dimension, fingerprint, active
            FROM embedding_profiles
            FOR UPDATE
            """
        ).fetchall()
        if len(rows) != 1 or not rows[0]["active"]:
            raise RuntimeError("expected exactly one active embedding profile before maintenance")
        running = conn.execute(
            "SELECT count(*)::int AS count FROM sync_runs WHERE status = 'running'"
        ).fetchone()["count"]
        if running:
            raise RuntimeError(
                f"{running} sync run(s) are still running; stop or recover them first"
            )
        storage = conn.execute(
            """
            SELECT format_type(a.atttypid, a.atttypmod) AS vector_type
            FROM pg_attribute a
            JOIN pg_class c ON c.oid = a.attrelid
            WHERE c.relname = 'chunks' AND a.attname = 'embedding'
            """
        ).fetchone()
        match = re.fullmatch(r"vector\((\d+)\)", str(storage["vector_type"]))
        if not match:
            raise RuntimeError(f"unexpected embedding storage: {storage}")
        old_dimension = int(match.group(1))
        if old_dimension != profile.dimension and confirm_dimension != profile.dimension:
            raise ValueError(
                "dimension change requires "
                f"--confirm-dimension {profile.dimension}; this rebuilds the "
                "vector column and HNSW index"
            )
        target_is_active = (
            rows[0]["id"] == profile.profile_id
            and rows[0]["fingerprint"] == profile.fingerprint
            and int(rows[0]["dimension"]) == profile.dimension
            and old_dimension == profile.dimension
        )
        if target_is_active:
            return False

        with conn.transaction():
            if old_dimension != profile.dimension:
                conn.execute("DROP INDEX IF EXISTS chunks_embedding_hnsw")
                conn.execute(
                    f"""
                    ALTER TABLE chunks
                    ALTER COLUMN embedding TYPE vector({profile.dimension})
                    USING NULL::vector({profile.dimension})
                    """
                )
            conn.execute(
                """
                UPDATE chunks SET
                  embedding = NULL,
                  embedding_profile_id = NULL,
                  embedding_fingerprint = NULL,
                  embedding_status = 'pending',
                  embedding_attempts = 0,
                  embedded_at = NULL,
                  embedding_dead_lettered_at = NULL,
                  last_error = NULL
                """
            )
            conn.execute("DELETE FROM embedding_profiles")
            conn.execute(
                """
                INSERT INTO embedding_profiles (
                  id, provider, model, dimension, document_prefix, query_prefix,
                  normalized, fingerprint, active
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, true)
                """,
                (
                    profile.profile_id,
                    profile.provider,
                    profile.model,
                    profile.dimension,
                    profile.document_prefix,
                    profile.query_prefix,
                    profile.normalized,
                    profile.fingerprint,
                ),
            )
            if old_dimension != profile.dimension:
                conn.execute(
                    """
                    CREATE INDEX chunks_embedding_hnsw ON chunks
                    USING hnsw (embedding vector_cosine_ops)
                    WITH (m = 16, ef_construction = 64)
                    """
                )
    return True


def embedding_coverage(config) -> dict:
    profile = config.embedding
    with connection() as conn:
        return conn.execute(
            """
            SELECT
              count(*)::int AS total,
              count(*) FILTER (
                WHERE embedding_status = 'pending'
              )::int AS pending,
              count(*) FILTER (
                WHERE embedding_status = 'dead_letter'
              )::int AS dead_letter,
              count(*) FILTER (
                WHERE embedding_status <> 'complete'
                  OR embedding IS NULL
                  OR embedding_profile_id IS DISTINCT FROM %s
                  OR embedding_fingerprint IS DISTINCT FROM %s
              )::int AS mismatch
            FROM chunks
            """,
            (profile.profile_id, profile.fingerprint),
        ).fetchone()


def run_embedding_maintenance(
    config,
    provider,
    *,
    confirm_dimension: int | None,
    page_limit: int,
    max_pages: int,
) -> dict:
    profile = config.embedding
    identity = verify_service_identity(config, provider)
    transitioned = prepare_target_profile(config, confirm_dimension)
    try:
        embedding = drain_embeddings(
            config,
            provider,
            source_id=None,
            page_limit=page_limit,
            max_pages=max_pages,
        )
    except EmbeddingDrainIncomplete as exc:
        coverage = embedding_coverage(config)
        return {
            "status": "failed" if coverage["dead_letter"] else "incomplete",
            "transitioned": transitioned,
            "profile_id": profile.profile_id,
            "fingerprint": profile.fingerprint,
            "dimension": profile.dimension,
            "identity": identity,
            "embedding": exc.result,
            "coverage": coverage,
        }

    coverage = embedding_coverage(config)
    if coverage["dead_letter"]:
        return {
            "status": "failed",
            "transitioned": transitioned,
            "profile_id": profile.profile_id,
            "fingerprint": profile.fingerprint,
            "dimension": profile.dimension,
            "identity": identity,
            "embedding": embedding,
            "coverage": coverage,
        }
    if coverage["pending"] or coverage["mismatch"]:
        raise RuntimeError(f"post-maintenance coverage verification failed: {coverage}")

    return {
        "status": "complete",
        "transitioned": transitioned,
        "profile_id": profile.profile_id,
        "fingerprint": profile.fingerprint,
        "dimension": profile.dimension,
        "identity": identity,
        "embedding": embedding,
        "coverage": coverage,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--confirm-maintenance",
        action="store_true",
        help="Confirm sync, MCP traffic, and schedulers are paused",
    )
    parser.add_argument(
        "--confirm-dimension",
        type=int,
        help="Required new dimension when the vector column dimension changes",
    )
    parser.add_argument("--page-limit", type=int, default=1000)
    parser.add_argument("--max-pages", type=int, default=1000)
    args = parser.parse_args()
    if not args.confirm_maintenance:
        parser.error(
            "pause the scheduler, Workflow syncs, and MCP traffic, then repeat "
            "with --confirm-maintenance"
        )
    if args.page_limit < 1 or args.max_pages < 1:
        parser.error("--page-limit and --max-pages must be positive")

    config = load_config()
    result = run_embedding_maintenance(
        config,
        create_embedding_provider(config),
        confirm_dimension=args.confirm_dimension,
        page_limit=args.page_limit,
        max_pages=args.max_pages,
    )
    print(json.dumps(result, default=str))
    return {"complete": 0, "incomplete": 2, "failed": 1}[result["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
