from __future__ import annotations

import uuid

from app.config import load_config
from app.db import connection
from app.pipeline.embed import drain_embeddings
from scripts.change_embedding_profile import run_embedding_maintenance


class FakeProvider:
    def __init__(self) -> None:
        self.config = load_config().embedding

    def probe_readiness(self, timeout_seconds: float = 15):
        return {
            "status": "ok",
            "identity_verified": True,
            "model": self.config.model_alias,
            "advertised_models": [self.config.model_alias],
            "dimension": self.config.dimension,
            "fingerprint": self.config.fingerprint,
        }

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * self.config.dimension for _ in texts]

    def embed_query(self, _text: str) -> list[float]:
        return [0.1] * self.config.dimension


def test_bounded_maintenance_rerun_preserves_progress_and_converges():
    config = load_config()
    drain_embeddings(config, FakeProvider(), source_id=None)
    source_id = f"maintenance-{uuid.uuid4()}"
    with connection() as conn:
        conn.execute(
            """
            INSERT INTO sources (id, adapter_kind, display_name)
            VALUES (%s, 'test', 'Maintenance resume test')
            """,
            (source_id,),
        )
        document_id = conn.execute(
            """
            INSERT INTO documents (
              source_id, external_id, kind, occurred_at, content_hash
            ) VALUES (%s, 'one', 'test', now(), 'document')
            RETURNING id
            """,
            (source_id,),
        ).fetchone()["id"]
        for sequence in range(1, 4):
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
                    f"chunk {sequence}",
                    f"chunk-{sequence}",
                ),
            )

    try:
        first = run_embedding_maintenance(
            config,
            FakeProvider(),
            confirm_dimension=None,
            page_limit=1,
            max_pages=1,
        )
        with connection() as conn:
            first_completed = conn.execute(
                """
                SELECT id, embedding_attempts, embedded_at
                FROM chunks
                WHERE document_id = %s AND embedding_status = 'complete'
                """,
                (document_id,),
            ).fetchone()

        assert first["status"] == "incomplete"
        assert first["transitioned"] is False
        assert first["coverage"]["pending"] == 2
        assert first_completed["embedding_attempts"] == 1

        second = run_embedding_maintenance(
            config,
            FakeProvider(),
            confirm_dimension=None,
            page_limit=1,
            max_pages=10,
        )
        with connection() as conn:
            rows = conn.execute(
                """
                SELECT id, embedding_status, embedding_attempts, embedded_at
                FROM chunks
                WHERE document_id = %s
                ORDER BY sequence
                """,
                (document_id,),
            ).fetchall()

        preserved = next(row for row in rows if row["id"] == first_completed["id"])
        assert second["status"] == "complete"
        assert second["transitioned"] is False
        assert second["coverage"]["pending"] == 0
        assert {row["embedding_status"] for row in rows} == {"complete"}
        assert preserved["embedding_attempts"] == 1
        assert preserved["embedded_at"] == first_completed["embedded_at"]
    finally:
        with connection() as conn:
            conn.execute("DELETE FROM documents WHERE source_id = %s", (source_id,))
            conn.execute("DELETE FROM sources WHERE id = %s", (source_id,))
