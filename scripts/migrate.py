#!/usr/bin/env python3
"""Apply core and enabled-adapter migrations for a fresh template deployment."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from app.config import RagEngineConfig, load_config
from app.db import connection, execute, fetch_all

ROOT = Path(__file__).resolve().parents[1]


def migration_files(config: RagEngineConfig, include_adapters: set[str]) -> list[Path]:
    files = sorted((ROOT / "migrations" / "core").glob("*.sql"))
    enabled = {
        adapter.kind for adapter in config.adapters.values() if adapter.enabled
    } | include_adapters
    for adapter_id in sorted(enabled):
        files.extend(sorted((ROOT / "app" / "adapters" / adapter_id / "migrations").glob("*.sql")))
    return files


def migration_id(path: Path) -> str:
    return str(path.relative_to(ROOT))


def render_sql(path: Path, config: RagEngineConfig) -> str:
    replacements = {
        "{{EMBEDDING_DIMENSION}}": str(config.embedding.dimension),
        "{{FULL_TEXT_LANGUAGE}}": config.full_text_language,
    }
    rendered = path.read_text()
    for token, value in replacements.items():
        rendered = rendered.replace(token, value)
    return rendered


def ensure_migration_catalog(conn) -> None:
    execute(
        conn,
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
          id TEXT PRIMARY KEY,
          applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """,
    )


def seed_configuration(conn, config: RagEngineConfig) -> None:
    for adapter in config.adapters.values():
        execute(
            conn,
            """
            INSERT INTO sources (id, adapter_kind, display_name, config, enabled)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE SET
              adapter_kind = EXCLUDED.adapter_kind,
              display_name = EXCLUDED.display_name,
              config = EXCLUDED.config,
              enabled = EXCLUDED.enabled,
              updated_at = now()
            """,
            (
                adapter.id,
                adapter.kind,
                adapter.id.replace("-", " ").title(),
                json.dumps(adapter.config),
                adapter.enabled,
            ),
        )
    embedding = config.embedding
    storage = conn.execute(
        """
        SELECT format_type(a.atttypid, a.atttypmod) AS vector_type
        FROM pg_attribute a
        JOIN pg_class c ON c.oid = a.attrelid
        WHERE c.relname = 'chunks' AND a.attname = 'embedding'
        """
    ).fetchone()
    if storage and storage["vector_type"] != f"vector({embedding.dimension})":
        raise RuntimeError(
            f"candidate dimension {embedding.dimension} differs from database "
            f"storage {storage['vector_type']}; run "
            "scripts/change_embedding_profile.py with explicit dimension confirmation"
        )
    profiles = conn.execute(
        """
        SELECT id, fingerprint, active
        FROM embedding_profiles
        FOR UPDATE
        """,
    ).fetchall()
    if profiles and (
        len(profiles) != 1
        or not profiles[0]["active"]
        or profiles[0]["id"] != embedding.profile_id
        or profiles[0]["fingerprint"] != embedding.fingerprint
    ):
        raise RuntimeError(
            "database vectors use a different embedding contract. Normal migration "
            "will not activate it silently; schedule a maintenance window and run "
            "`python scripts/change_embedding_profile.py --confirm-maintenance`"
        )
    if not profiles:
        execute(
            conn,
            """
            INSERT INTO embedding_profiles (
              id, provider, model, dimension, document_prefix, query_prefix,
              normalized, fingerprint, active
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, true)
            """,
            (
                embedding.profile_id,
                embedding.provider,
                embedding.model,
                embedding.dimension,
                embedding.document_prefix,
                embedding.query_prefix,
                embedding.normalized,
                embedding.fingerprint,
            ),
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--include-adapter",
        action="append",
        default=[],
        help="Apply an adapter migration even when disabled (repeatable)",
    )
    args = parser.parse_args()
    config = load_config()
    files = migration_files(config, set(args.include_adapter))
    if not files:
        print("No migrations found", file=sys.stderr)
        return 1

    with connection() as conn:
        ensure_migration_catalog(conn)
        applied = {row["id"] for row in fetch_all(conn, "SELECT id FROM schema_migrations")}
        pending = [path for path in files if migration_id(path) not in applied]
        for path in pending:
            identifier = migration_id(path)
            print(f"Applying {identifier}...")
            with conn.transaction():
                conn.execute(render_sql(path, config))
                execute(
                    conn,
                    "INSERT INTO schema_migrations (id) VALUES (%s)",
                    (identifier,),
                )
        with conn.transaction():
            seed_configuration(conn, config)

    print(f"Applied {len(pending)} migration(s).")
    print("Embedding configuration is active.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
