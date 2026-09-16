#!/usr/bin/env python3
"""Embed pending chunks for the database-active profile."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from app.config import load_config
from app.pipeline.embed import drain_embeddings, requeue_dead_letters
from app.registry import create_embedding_provider


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        help="Source queue to drain (defaults to the configured default adapter)",
    )
    parser.add_argument("--page-limit", type=int, default=1000)
    parser.add_argument("--max-pages", type=int, default=1000)
    parser.add_argument("--requeue-dead-letters", action="store_true")
    parser.add_argument("--requeue-limit", type=int, default=100)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--reason", help="Required operator reason when requeueing")
    args = parser.parse_args()
    config = load_config()
    source_id = config.adapter(args.source).id
    provider = create_embedding_provider(config)
    requeued = None
    if args.requeue_dead_letters:
        if not args.reason:
            parser.error("--reason is required with --requeue-dead-letters")
        requeued = requeue_dead_letters(
            config,
            source_id=source_id,
            limit=args.requeue_limit,
            max_attempts=args.max_attempts,
            operator_reason=args.reason,
        )
    result = drain_embeddings(
        config,
        provider,
        source_id=source_id,
        page_limit=args.page_limit,
        max_pages=args.max_pages,
    )
    if requeued is not None:
        result["requeue"] = requeued
    print(json.dumps(result))
    return 1 if result["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
