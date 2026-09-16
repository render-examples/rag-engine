# Documentation

- [Configuration, MCP, and diagnostics](configuration.md) — `rag-engine.yaml`,
  the three inert config keys, the embedding contract, MCP connection details,
  and `scripts/doctor.py`.
- [Storage, sync correctness, and deletion](correctness.md) — the schema, sync
  concurrency, the 32,000-chunk drain ceiling, error classification, operator
  commands, and tombstone semantics.
- [Model-change maintenance](model-change.md) — the downtime procedure for
  changing the embedding model or dimension.
