"""Canonical Postgres connection helpers."""

from __future__ import annotations

import os
from contextlib import contextmanager
from math import ceil
from typing import Any, Iterator

import psycopg
from psycopg.rows import dict_row


def database_url() -> str:
    value = os.environ.get("DATABASE_URL", "").strip()
    if not value:
        raise RuntimeError("DATABASE_URL is not set")
    return value.replace("postgres://", "postgresql://", 1)


@contextmanager
def connection(
    *,
    connect_timeout_seconds: float | None = None,
    statement_timeout_seconds: float | None = None,
) -> Iterator[psycopg.Connection]:
    options: dict[str, Any] = {}
    if connect_timeout_seconds is not None:
        options["connect_timeout"] = max(1, ceil(connect_timeout_seconds))
    if statement_timeout_seconds is not None:
        milliseconds = max(1, ceil(statement_timeout_seconds * 1000))
        options["options"] = f"-c statement_timeout={milliseconds}"
    with psycopg.connect(database_url(), row_factory=dict_row, **options) as conn:
        yield conn


def execute(
    conn: psycopg.Connection,
    sql: str,
    params: tuple[Any, ...] | dict[str, Any] | None = None,
) -> None:
    conn.execute(sql, params)


def fetch_all(
    conn: psycopg.Connection,
    sql: str,
    params: tuple[Any, ...] | dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    return list(conn.execute(sql, params).fetchall())


def fetch_one(
    conn: psycopg.Connection,
    sql: str,
    params: tuple[Any, ...] | dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    return conn.execute(sql, params).fetchone()
