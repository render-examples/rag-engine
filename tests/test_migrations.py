from __future__ import annotations

import uuid

from app.config import load_config
from app.contracts import SourceAdapter
from app.db import connection
from scripts.migrate import (
    ensure_migration_catalog,
    migration_files,
    migration_id,
    render_sql,
    seed_configuration,
)


def test_fresh_schema_contains_only_the_simplified_runtime_model():
    config = load_config()
    schema = f"fresh_{uuid.uuid4().hex}"
    files = migration_files(config, {"gong"})
    assert all("physical_deletion" not in str(path) for path in files)
    assert not hasattr(SourceAdapter, "capture_projection_cleanup_candidates")
    assert not hasattr(SourceAdapter, "prune_projection_cleanup_candidates")

    with connection() as conn:
        with conn.transaction(force_rollback=True):
            conn.execute(f'CREATE SCHEMA "{schema}"')
            conn.execute(f'SET LOCAL search_path TO "{schema}", public')
            ensure_migration_catalog(conn)
            for path in files:
                conn.execute(render_sql(path, config))
                conn.execute(
                    "INSERT INTO schema_migrations (id) VALUES (%s)",
                    (migration_id(path),),
                )
            seed_configuration(conn, config)

            relations = {
                row["relname"]
                for row in conn.execute(
                    """
                    SELECT relname
                    FROM pg_class
                    WHERE relnamespace = current_schema()::regnamespace
                    """
                ).fetchall()
            }
            columns = {
                row["column_name"]
                for row in conn.execute(
                    """
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_schema = current_schema()
                      AND table_name = 'chunks'
                    """
                ).fetchall()
            }
            indexes = {
                row["indexname"]
                for row in conn.execute(
                    """
                    SELECT indexname
                    FROM pg_indexes
                    WHERE schemaname = current_schema()
                    """
                ).fetchall()
            }
            function = conn.execute(
                """
                SELECT pg_get_functiondef(
                  'search_chunks_semantic(vector,integer,double precision,text,text,timestamptz,timestamptz,text)'::regprocedure
                ) AS definition
                """
            ).fetchone()["definition"]
            profile = conn.execute(
                """
                SELECT id, fingerprint, active
                FROM embedding_profiles
                """
            ).fetchone()

            assert "embedding_jobs" not in relations
            assert "chunk_embeddings" not in relations
            assert "source_run_leases" not in relations
            assert "source_tombstones" not in relations
            assert "gong_document_users" not in relations
            assert {
                "embedding",
                "embedding_attempts",
                "embedding_dead_lettered_at",
            } <= columns
            assert "embedding_lease_token" not in columns
            assert "sync_runs_one_running_per_source" in indexes
            assert "ep.active" in function
            assert "ep.fingerprint = c.embedding_fingerprint" in function
            assert profile == {
                "id": config.embedding.profile_id,
                "fingerprint": config.embedding.fingerprint,
                "active": True,
            }
