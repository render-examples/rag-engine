"""Authenticated stateless Streamable HTTP MCP service."""

from __future__ import annotations

import hmac
import os
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from app.config import RagEngineConfig, load_config
from app.mcp.tools import register_core_tools


def create_mcp(config: RagEngineConfig) -> MCPServer:
    server = MCPServer(
        name=f"{config.project_name} MCP",
        version="1.0.0",
        instructions=(
            "Use search.hybrid by default. Every document and passage includes "
            "a canonical citation."
        ),
    )
    register_core_tools(server, config)
    for adapter in config.adapters.values():
        if adapter.enabled and adapter.kind == "gong":
            from app.adapters.gong.tools import register_gong_tools

            register_gong_tools(server, config.mcp.namespace)
    return server


def create_app(config: RagEngineConfig):
    mcp = create_mcp(config)
    app = mcp.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        max_request_body_size=1_048_576,
        host="0.0.0.0",
    )
    token = os.environ.get(config.mcp.token_env, "").strip()
    if not token:
        raise RuntimeError(f"{config.mcp.token_env} is required")

    app.state.mcp_session_manager = mcp.session_manager

    async def liveness(_request: Request) -> JSONResponse:
        return JSONResponse(
            {"status": "ok"},
            headers={"Cache-Control": "no-store"},
        )

    app.routes[0:0] = [
        Route("/livez", liveness, methods=["GET"]),
        Route("/health", liveness, methods=["GET"]),
    ]

    class BearerMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request: Request, call_next):
            if request.url.path.startswith("/mcp"):
                header = request.headers.get("authorization", "")
                provided = header[7:] if header.startswith("Bearer ") else ""
                if not hmac.compare_digest(provided, token):
                    return JSONResponse({"error": "unauthorized"}, status_code=401)
            return await call_next(request)

    app.add_middleware(BearerMiddleware)
    return app


def create_app_from_environment():
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    return create_app(load_config())


def main() -> None:
    uvicorn.run(
        create_app_from_environment(),
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "3011")),
        log_level="info",
    )


if __name__ == "__main__":
    main()
