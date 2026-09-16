#!/usr/bin/env python3
"""Rebuild documents missing the current chunking policy in resumable pages."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from app.chunking import ConsecutiveUnitChunker
from app.config import load_config
from app.db import connection, fetch_all
from app.models import ContentUnit, SourceLocator
from app.repository import replace_chunks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Source to rebuild")
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")

    config = load_config()
    chunker = ConsecutiveUnitChunker(config.chunking, config.embedding)
    processed = chunk_count = 0
    with connection() as conn:
        documents = fetch_all(
            conn,
            """
            SELECT id
            FROM documents
            WHERE source_id = %s
              AND chunking_fingerprint IS DISTINCT FROM %s
            ORDER BY id
            LIMIT %s
            """,
            (args.source, config.chunking_fingerprint, args.limit),
        )

    for document in documents:
        with connection() as conn:
            with conn.transaction():
                rows = fetch_all(
                    conn,
                    """
                    SELECT sequence, text, author, started_at_ms, ended_at_ms,
                           locator, metadata
                    FROM content_units
                    WHERE document_id = %s
                    ORDER BY sequence
                    """,
                    (document["id"],),
                )
                units = [
                    ContentUnit(
                        sequence=row["sequence"],
                        text=row["text"],
                        author=row["author"],
                        started_at_ms=row["started_at_ms"],
                        ended_at_ms=row["ended_at_ms"],
                        locator=SourceLocator(dict(row["locator"])),
                        metadata=dict(row["metadata"]),
                    )
                    for row in rows
                ]
                chunks = chunker.chunk(units)
                replace_chunks(
                    conn,
                    str(document["id"]),
                    chunks,
                    config.chunking_fingerprint,
                )
        processed += 1
        chunk_count += len(chunks)

    with connection() as conn:
        remaining = conn.execute(
            """
            SELECT count(*)::int AS count
            FROM documents
            WHERE source_id = %s
              AND chunking_fingerprint IS DISTINCT FROM %s
            """,
            (args.source, config.chunking_fingerprint),
        ).fetchone()["count"]
    print(
        json.dumps(
            {
                "documents": processed,
                "chunks": chunk_count,
                "remaining": remaining,
                "chunking_fingerprint": config.chunking_fingerprint,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
