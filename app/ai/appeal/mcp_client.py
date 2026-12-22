"""이의신청 그래프가 직접 만든 MCP 서버를 부른다.

LMS_MCP_URL이 있으면 배포된 서버에 HTTP로 접속하고, 없으면 같은 서버 코드를 이 프로세스 안에서 띄워
같은 프로토콜로 부른다. 어느 쪽이든 서버가 토큰의 사용자와 역할을 확인한다.
"""

import asyncio
import os

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult

from app.backend.auth.security import issue_access_token
from app.backend.learning_mcp.server import create_app

TIMEOUT_SECONDS = 30
LOCAL_URL = "http://localhost:8080"


class McpToolError(RuntimeError):
    """도구가 거절했다. 메시지는 '코드: 설명' 형식이다."""


async def _call(url: str, http: httpx2.AsyncClient, name: str, arguments: dict) -> CallToolResult:
    async with Client(streamable_http_client(url, http_client=http)) as client:
        return await client.call_tool(name, arguments)


async def _call_with_token(token: str, name: str, arguments: dict) -> CallToolResult:
    headers = {"Authorization": f"Bearer {token}"}
    url = os.environ.get("LMS_MCP_URL", "").strip()
    async with asyncio.timeout(TIMEOUT_SECONDS):
        if url:
            async with httpx2.AsyncClient(headers=headers, timeout=TIMEOUT_SECONDS) as http:
                return await _call(url, http, name, arguments)
        app = create_app()
        async with app.router.lifespan_context(app):
            async with httpx2.AsyncClient(
                transport=httpx2.ASGITransport(app=app), base_url=LOCAL_URL, headers=headers,
            ) as http:
                return await _call(f"{LOCAL_URL}/mcp", http, name, arguments)


def call_tool(user_id: str, name: str, arguments: dict) -> dict:
    result = asyncio.run(_call_with_token(issue_access_token(user_id), name, arguments))
    # 연결의 TaskGroup 밖에서 올려야 ExceptionGroup으로 감싸이지 않는다
    if result.is_error:
        raise McpToolError(" ".join(getattr(item, "text", "") for item in result.content))
    return result.structured_content
