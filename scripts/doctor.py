#!/usr/bin/env python3
"""Run bounded, synchronous deployment diagnostics."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from app.config import load_config
from app.db import connection, fetch_one
from app.registry import create_adapter, create_embedding_provider


def result(name: str, ok: bool, detail: Any) -> dict[str, Any]:
    return {"check": name, "status": "ok" if ok else "failed", "detail": detail}


def adapter_checks(config) -> tuple[dict[str, Any], dict[str, Any]]:
    details: list[dict[str, Any]] = []
    required = {
        config.embedding.endpoint_env,
        config.embedding.api_key_env,
        config.mcp.token_env,
        "DATABASE_URL",
    }
    for adapter_config in sorted(config.adapters.values(), key=lambda item: item.id):
        if not adapter_config.enabled:
            continue
        required.update(adapter_config.required_env)
        try:
            adapter = create_adapter(config, adapter_config.id)
            missing = sorted(adapter.missing_environment())
            details.append(
                {
                    "id": adapter.id,
                    "configured": not missing,
                    "missing": missing,
                }
            )
        except Exception as exc:
            details.append(
                {
                    "id": adapter_config.id,
                    "configured": False,
                    "error": str(exc),
                }
            )
    missing_environment = sorted(name for name in required if not os.environ.get(name, "").strip())
    return (
        result(
            "adapters",
            all(detail["configured"] for detail in details),
            {"enabled": details},
        ),
        result(
            "environment",
            not missing_environment,
            {"missing": missing_environment},
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=10,
        help="Per-dependency timeout (default: 10)",
    )
    args = parser.parse_args()
    if args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be positive")
    checks: list[dict[str, Any]] = []

    try:
        config = load_config()
        checks.append(result("manifest", True, str(config.path)))
    except Exception as exc:
        print(json.dumps({"status": "failed", "checks": [result("manifest", False, str(exc))]}))
        return 1

    checks.extend(adapter_checks(config))

    try:
        with connection(
            connect_timeout_seconds=3,
            statement_timeout_seconds=3,
        ) as conn:
            database = fetch_one(
                conn,
                """
                SELECT
                  (SELECT count(*) FROM schema_migrations)::int AS migrations,
                  (SELECT count(*) FROM documents)::int AS documents,
                  (SELECT count(*) FROM chunks)::int AS chunks,
                  (
                    SELECT count(*) FROM sync_runs WHERE status = 'running'
                  )::int AS running_syncs
                """,
            )
            profiles = conn.execute(
                """
                SELECT id, dimension, fingerprint, active
                FROM embedding_profiles
                ORDER BY id
                """
            ).fetchall()
            storage = fetch_one(
                conn,
                """
                SELECT format_type(a.atttypid, a.atttypmod) AS vector_type
                FROM pg_attribute a
                JOIN pg_class c ON c.oid = a.attrelid
                WHERE c.relname = 'chunks' AND a.attname = 'embedding'
                """,
            )
            coverage = fetch_one(
                conn,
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
                    WHERE embedding_status = 'complete'
                      AND (
                        embedding IS NULL
                        OR embedding_profile_id IS DISTINCT FROM %s
                        OR embedding_fingerprint IS DISTINCT FROM %s
                      )
                  )::int AS mismatched_complete
                FROM chunks
                """,
                (config.embedding.profile_id, config.embedding.fingerprint),
            )
        checks.append(result("database", True, database))
        match = re.fullmatch(r"vector\((\d+)\)", str(storage["vector_type"]))
        profile_ok = (
            len(profiles) == 1
            and profiles[0]["active"]
            and profiles[0]["id"] == config.embedding.profile_id
            and profiles[0]["fingerprint"] == config.embedding.fingerprint
            and int(profiles[0]["dimension"]) == config.embedding.dimension
            and match is not None
            and int(match.group(1)) == config.embedding.dimension
        )
        checks.append(
            result(
                "embedding_profile",
                profile_ok,
                {"database": profiles, "manifest": config.embedding.profile_id},
            )
        )
        coverage_ok = not any(
            int(coverage[key]) for key in ("pending", "dead_letter", "mismatched_complete")
        )
        checks.append(result("embedding_coverage", coverage_ok, coverage))
    except Exception as exc:
        checks.append(result("database", False, str(exc)))

    try:
        identity = create_embedding_provider(config).probe_readiness(
            timeout_seconds=args.timeout_seconds
        )
        identity_ok = (
            identity.get("status") == "ok"
            and identity.get("identity_verified")
            and identity.get("model") == config.embedding.model_alias
            and identity.get("fingerprint") == config.embedding.fingerprint
            and int(identity.get("dimension", -1)) == config.embedding.dimension
        )
        checks.append(result("embedding_service", bool(identity_ok), identity))
    except Exception as exc:
        checks.append(result("embedding_service", False, str(exc)))

    ok = all(check["status"] == "ok" for check in checks)
    print(json.dumps({"status": "ok" if ok else "failed", "checks": checks}, indent=2, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
