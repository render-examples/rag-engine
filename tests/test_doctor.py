from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import yaml

from app.config import load_config
from scripts.doctor import adapter_checks, main


def test_doctor_checks_every_enabled_adapter_and_aggregates_missing_env(
    monkeypatch,
):
    config = load_config()
    config = replace(
        config,
        adapters={
            **config.adapters,
            "gong": replace(config.adapters["gong"], enabled=True),
        },
    )
    for name in (
        "DATABASE_URL",
        config.embedding.endpoint_env,
        config.embedding.api_key_env,
        config.mcp.token_env,
        *config.adapters["gong"].required_env,
    ):
        monkeypatch.delenv(name, raising=False)
    for name in (
        "DATABASE_URL",
        config.embedding.endpoint_env,
        config.embedding.api_key_env,
        config.mcp.token_env,
        "GONG_BASE_URL",
    ):
        monkeypatch.setenv(name, "configured")

    adapters, environment = adapter_checks(config)

    details = {detail["id"]: detail for detail in adapters["detail"]["enabled"]}
    assert set(details) == {"gong", "json"}
    assert details["json"]["configured"] is True
    assert details["gong"] == {
        "id": "gong",
        "configured": False,
        "missing": ["GONG_ACCESS_KEY", "GONG_ACCESS_KEY_SECRET"],
    }
    assert adapters["status"] == "failed"
    assert environment == {
        "check": "environment",
        "status": "failed",
        "detail": {"missing": ["GONG_ACCESS_KEY", "GONG_ACCESS_KEY_SECRET"]},
    }


def test_doctor_clearly_reports_disabled_default_adapter(
    tmp_path,
    monkeypatch,
    capsys,
):
    raw = yaml.safe_load(Path("rag-engine.yaml").read_text())
    raw["adapters"]["json"]["enabled"] = False
    raw["adapters"]["gong"]["enabled"] = True
    path = tmp_path / "rag-engine.yaml"
    path.write_text(yaml.safe_dump(raw))
    monkeypatch.setenv("RAG_CONFIG_PATH", str(path))
    monkeypatch.setattr(sys, "argv", ["doctor.py"])

    assert main() == 1

    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "failed"
    assert payload["checks"] == [
        {
            "check": "manifest",
            "status": "failed",
            "detail": "default_adapter must reference an enabled adapter",
        }
    ]
