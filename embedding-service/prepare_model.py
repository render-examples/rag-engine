"""Download the manifest-selected GGUF and emit runtime server defaults."""

from __future__ import annotations

import hashlib
import json
import shlex
from pathlib import Path

import yaml


def model_alias(embedding: dict) -> str:
    artifact = embedding["model_artifact"]
    material = json.dumps(
        {
            "artifact_sha256": artifact["sha256"],
            "context_tokens": artifact["context_tokens"],
            "model": embedding["model"],
            "normalized": embedding["normalized"],
            "pooling": artifact["pooling"],
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    contract_hash = hashlib.sha256(material.encode()).hexdigest()
    safe_model = "".join(
        character if character.isalnum() or character in "._-" else "-"
        for character in embedding["model"]
    )
    return f"{safe_model}-{contract_hash}"


def runtime_environment(embedding: dict) -> dict[str, str]:
    artifact = embedding["model_artifact"]
    return {
        "EMBEDDING_MODEL": model_alias(embedding),
        "EMBEDDING_POOLING": artifact["pooling"],
        "EMBEDDING_CONTEXT_TOKENS": str(artifact["context_tokens"]),
        "EMBEDDING_NORMALIZE": "2" if embedding["normalized"] else "-1",
    }


def main() -> None:
    from huggingface_hub import hf_hub_download

    manifest = yaml.safe_load(Path("/build/rag-engine.yaml").read_text())
    embedding = manifest["embedding"]
    artifact = embedding["model_artifact"]
    downloaded = hf_hub_download(
        repo_id=artifact["repository"],
        filename=artifact["filename"],
        revision=artifact["revision"],
    )
    model_bytes = Path(downloaded).read_bytes()
    actual_sha256 = hashlib.sha256(model_bytes).hexdigest()
    if actual_sha256 != artifact["sha256"]:
        raise RuntimeError(
            f"model artifact SHA-256 mismatch: expected {artifact['sha256']}, got {actual_sha256}"
        )
    Path("/build/model.gguf").write_bytes(model_bytes)

    values = runtime_environment(embedding)
    Path("/build/model.env").write_text(
        "\n".join(f"{key}={shlex.quote(value)}" for key, value in values.items()) + "\n"
    )


if __name__ == "__main__":
    main()
