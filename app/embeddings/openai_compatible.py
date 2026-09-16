"""OpenAI-compatible private embedding provider."""

from __future__ import annotations

import json
import math
import os
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from app.config import EmbeddingConfig
from app.contracts import (
    EmbeddingFatalError,
    EmbeddingInputError,
    EmbeddingTransientError,
)

INPUT_ERROR_CODES = {
    "context_length_exceeded",
    "input_too_large",
    "max_input_tokens_exceeded",
}
INPUT_ERROR_SIGNALS = (
    "maximum context length",
    "context window exceeded",
    "input is too long",
    "input too large",
    "too many input tokens",
)


def _is_unmistakable_input_error(detail: str) -> bool:
    lowered = detail.lower()
    if any(signal in lowered for signal in INPUT_ERROR_SIGNALS):
        return True
    try:
        payload = json.loads(detail)
    except (json.JSONDecodeError, TypeError):
        return False
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict):
        return False
    return str(error.get("code", "")).lower() in INPUT_ERROR_CODES


class OpenAICompatibleEmbeddingProvider:
    def __init__(self, config: EmbeddingConfig) -> None:
        self.config = config
        endpoint = os.environ.get(config.endpoint_env, "").strip().rstrip("/")
        self.endpoint = endpoint if not endpoint or "://" in endpoint else f"http://{endpoint}"
        self.api_key = os.environ.get(config.api_key_env, "").strip()

    def configured(self) -> bool:
        return bool(self.endpoint and self.api_key)

    def _input(self, prefix: str, text: str) -> str:
        value = f"{prefix}{text.strip()}"
        budget = self.config.model_artifact.context_tokens - self.config.input_reserve_tokens
        if len(value.encode()) > budget:
            raise EmbeddingInputError(f"embedding input exceeds conservative {budget}-byte budget")
        return value

    def _request(
        self,
        texts: list[str],
        attempts: int = 4,
        timeout: float = 120,
    ) -> list[list[float]]:
        if not self.configured():
            raise EmbeddingFatalError(
                f"{self.config.endpoint_env} and {self.config.api_key_env} are required"
            )
        body = json.dumps({"model": self.config.model_alias, "input": texts}).encode()
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        for attempt in range(attempts):
            request = Request(
                f"{self.endpoint}/v1/embeddings",
                method="POST",
                data=body,
                headers=headers,
            )
            try:
                with urlopen(request, timeout=timeout) as response:
                    payload = json.loads(response.read().decode())
                response_model = payload.get("model")
                if response_model is None:
                    raise EmbeddingFatalError(
                        "embedding response is missing required model identity"
                    )
                if response_model != self.config.model_alias:
                    raise EmbeddingFatalError(
                        f"embedding response model {response_model!r} does not "
                        f"match required alias {self.config.model_alias!r}"
                    )
                return self._parse(payload, len(texts))
            except HTTPError as exc:
                detail = exc.read().decode(errors="replace") if exc.fp else ""
                message = f"embedding HTTP {exc.code}: {detail[:300]}"
                retryable = exc.code in (429, 500, 502, 503, 504)
                if not retryable:
                    if exc.code in (400, 413, 422) and (_is_unmistakable_input_error(detail)):
                        raise EmbeddingInputError(message) from exc
                    raise EmbeddingFatalError(message) from exc
                if attempt == attempts - 1:
                    raise EmbeddingTransientError(message) from exc
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                time.sleep(float(retry_after) if retry_after else 2**attempt)
            except (URLError, TimeoutError) as exc:
                if attempt == attempts - 1:
                    raise EmbeddingTransientError(f"embedding service unavailable: {exc}") from exc
                time.sleep(2**attempt)
        raise EmbeddingTransientError("embedding request exhausted retries")

    def _parse(self, payload: dict[str, Any], count: int) -> list[list[float]]:
        rows = payload.get("data")
        if not isinstance(rows, list) or len(rows) != count:
            raise EmbeddingFatalError(f"expected {count} embedding rows")
        try:
            ordered = sorted(rows, key=lambda row: int(row["index"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise EmbeddingFatalError("embedding rows are malformed") from exc
        vectors: list[list[float]] = []
        for index, row in enumerate(ordered):
            if int(row["index"]) != index:
                raise EmbeddingFatalError("embedding indexes are invalid")
            try:
                vector = [float(value) for value in row["embedding"]]
            except (KeyError, TypeError, ValueError) as exc:
                raise EmbeddingFatalError("embedding vector is malformed") from exc
            if len(vector) != self.config.dimension:
                raise EmbeddingFatalError(
                    f"expected dimension {self.config.dimension}, got {len(vector)}"
                )
            if not all(math.isfinite(value) for value in vector):
                raise EmbeddingFatalError("embedding contains non-finite values")
            vectors.append(vector)
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for offset in range(0, len(texts), self.config.batch_size):
            batch = texts[offset : offset + self.config.batch_size]
            vectors.extend(
                self._request([self._input(self.config.document_prefix, text) for text in batch])
            )
        return vectors

    def embed_query(self, text: str) -> list[float]:
        query = text.strip()
        if not query:
            raise ValueError("query must not be empty")
        return self._request([self._input(self.config.query_prefix, query)])[0]

    def service_identity(self, timeout_seconds: float = 10) -> dict[str, Any]:
        if not self.configured():
            return {"status": "unconfigured"}
        timeout = max(0.1, timeout_seconds)
        request = Request(
            f"{self.endpoint}/v1/models",
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        try:
            with urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode())
            models = payload.get("data")
            if not isinstance(models, list):
                raise EmbeddingFatalError("identity probe returned malformed model list")
            identities = {
                str(model.get("id"))
                for model in models
                if isinstance(model, dict) and model.get("id") is not None
            }
            if identities != {self.config.model_alias}:
                raise EmbeddingFatalError(
                    "service model identities do not exactly match required alias "
                    f"{self.config.model_alias!r}: {sorted(identities)}"
                )
            return {
                "status": "ok",
                "identity_verified": True,
                "advertised_models": sorted(identities),
                "model": self.config.model_alias,
            }
        except Exception as exc:
            return {"status": "unhealthy", "error": str(exc)}

    def probe_readiness(self, timeout_seconds: float = 10) -> dict[str, Any]:
        started_at = time.monotonic()
        identity = self.service_identity(timeout_seconds=timeout_seconds)
        if identity.get("status") != "ok":
            return identity
        remaining = max(0.1, timeout_seconds - (time.monotonic() - started_at))
        try:
            probe = self._request(
                [self._input(self.config.query_prefix, "embedding health check")],
                attempts=1,
                timeout=remaining,
            )[0]
            return {
                **identity,
                "dimension": len(probe),
                "fingerprint": self.config.fingerprint,
            }
        except Exception as exc:
            return {"status": "unhealthy", "error": str(exc)}

    def health(self, timeout_seconds: float = 10) -> dict[str, Any]:
        """Backward-compatible alias for explicit service readiness probes."""
        return self.probe_readiness(timeout_seconds=timeout_seconds)
