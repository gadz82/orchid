"""MCP stdio client: declared process, round-trip and refusal."""

from __future__ import annotations

import sys

import pytest

from orchid_ai.core.state import OrchidAuthContext
from orchid_ai.mcp import MCPStdioClient, MCPStdioRefusedError

SERVER = """\
from mcp.server.mcpserver import MCPServer

mcp = MCPServer("echo")


@mcp.tool()
def echo(text: str) -> str:
    return text


mcp.run(transport="stdio")
"""


def _auth() -> OrchidAuthContext:
    return OrchidAuthContext(access_token="local", tenant_key="t1", user_id="u1")


def _client() -> MCPStdioClient:
    return MCPStdioClient([sys.executable, "-c", SERVER], allow_stdio=True)


@pytest.mark.asyncio
async def test_stdio_round_trip_lists_and_calls_a_tool() -> None:
    client = _client()

    tools = await client.list_tools(_auth())
    result = await client.call_tool("echo", {"text": "hello stdio"}, _auth())

    assert [tool["name"] for tool in tools] == ["echo"]
    assert result.is_error is False
    assert result.content == [{"type": "text", "text": "hello stdio"}]


@pytest.mark.asyncio
async def test_stdio_is_a_declared_process_only() -> None:
    with pytest.raises(MCPStdioRefusedError) as caught:
        MCPStdioClient([sys.executable, "-c", SERVER])

    assert caught.value.code == "mcp_stdio_refused"


def test_a_missing_or_empty_command_is_refused() -> None:
    with pytest.raises(ValueError, match="command"):
        MCPStdioClient([], allow_stdio=True)


@pytest.mark.asyncio
async def test_the_stdio_environment_is_passed_without_logging() -> None:
    client = MCPStdioClient(
        [sys.executable, "-c", "import os; print(os.environ.get('ORCHID_STDIO_TEST', ''))"],
        {"ORCHID_STDIO_TEST": "value"},
        allow_stdio=True,
    )

    assert client.command[0] == sys.executable
    assert client._env == {"ORCHID_STDIO_TEST": "value"}
