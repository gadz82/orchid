"""MCP stdio client: declared process, round-trip and refusal."""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

import pytest

from orchid_ai.core.state import OrchidAuthContext
from orchid_ai.mcp import MCPStdioClient, MCPStdioRefusedError

SERVER = """\
try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer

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


SERVER_WITH_PID = """\
import os
try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer

with open(os.environ["PID_FILE"], "w", encoding="utf-8") as handle:
    handle.write(str(os.getpid()))

mcp = MCPServer("echo")


@mcp.tool()
def echo(text: str) -> str:
    return text


mcp.run(transport="stdio")
"""

SERVER_ENV = """\
import os
try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer

mcp = MCPServer("env")


@mcp.tool()
def has_secret() -> str:
    value = os.environ.get("ORCHID_STDIO_TEST", "")
    return "yes" if value == "stdio-env-secret-value" else "no"


mcp.run(transport="stdio")
"""

SERVER_DUMP_ENV = """\
import json
import os
import sys
try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer

with open(sys.argv[1], "w", encoding="utf-8") as handle:
    json.dump(sorted(os.environ), handle)

mcp = MCPServer("envdump")


@mcp.tool()
def ping() -> str:
    return "pong"


mcp.run(transport="stdio")
"""

SERVER_SLOW = """\
import asyncio
import os
try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as MCPServer

with open(os.environ["PID_FILE"], "w", encoding="utf-8") as handle:
    handle.write(str(os.getpid()))

mcp = MCPServer("slow")


@mcp.tool()
async def slow() -> str:
    await asyncio.sleep(60)
    return "never"


mcp.run(transport="stdio")
"""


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


@pytest.mark.asyncio
async def test_the_child_process_is_stopped_after_the_session(tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    client = MCPStdioClient(
        [sys.executable, "-c", SERVER_WITH_PID],
        {"PID_FILE": str(pid_file)},
        allow_stdio=True,
    )

    await client.call_tool("echo", {"text": "bye"}, _auth())

    pid = int(pid_file.read_text(encoding="utf-8"))
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


def test_a_missing_or_empty_command_is_refused() -> None:
    with pytest.raises(ValueError, match="command"):
        MCPStdioClient([], allow_stdio=True)


@pytest.mark.asyncio
async def test_the_declared_environment_reaches_the_child_without_logging(caplog: pytest.LogCaptureFixture) -> None:
    secret = "stdio-env-secret-value"
    client = MCPStdioClient(
        [sys.executable, "-c", SERVER_ENV],
        {"ORCHID_STDIO_TEST": secret},
        allow_stdio=True,
    )
    caplog.set_level(logging.DEBUG)

    result = await client.call_tool("has_secret", {}, _auth())

    assert result.content == [{"type": "text", "text": "yes"}]
    assert secret not in caplog.text


@pytest.mark.asyncio
async def test_a_timed_out_tool_stops_the_child(tmp_path: Path) -> None:
    pid_file = tmp_path / "pid"
    client = MCPStdioClient(
        [sys.executable, "-c", SERVER_SLOW],
        {"PID_FILE": str(pid_file)},
        allow_stdio=True,
    )

    with pytest.raises(TimeoutError):
        await client.call_tool("slow", {}, _auth(), timeout=0.5)

    pid = int(pid_file.read_text(encoding="utf-8"))
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.asyncio
async def test_the_child_inherits_no_undeclared_environment_values(tmp_path: Path) -> None:
    env_file = tmp_path / "env.json"
    client = MCPStdioClient(
        [sys.executable, "-c", SERVER_DUMP_ENV, str(env_file)],
        {"ORCHID_STDIO_TEST": "declared-only"},
        allow_stdio=True,
    )

    tools = await client.list_tools(_auth())

    assert [tool["name"] for tool in tools] == ["ping"]
    keys = set(json.loads(env_file.read_text(encoding="utf-8")))
    assert "ORCHID_STDIO_TEST" in keys
    assert not {"HOME", "PATH", "USER", "SHELL", "TERM", "LOGNAME"} & keys


@pytest.mark.asyncio
async def test_declared_path_selects_the_executable_and_invalid_env_names_are_refused(tmp_path: Path) -> None:
    from orchid_ai.mcp import MCPStdioClient as Client

    bindir = tmp_path / "bin"
    bindir.mkdir()
    executable = bindir / "mcp-python"
    executable.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    executable.chmod(0o755)
    script = tmp_path / "server.py"
    script.write_text(
        "import os\n"
        "try:\n"
        "    from mcp.server.mcpserver import MCPServer\n"
        "except ImportError:\n"
        "    from mcp.server.fastmcp import FastMCP as MCPServer\n"
        "mcp = MCPServer('echo')\n"
        "@mcp.tool()\n"
        "def where() -> str:\n"
        "    return os.environ.get('WHERE', 'missing')\n"
        "mcp.run(transport='stdio')\n",
        encoding="utf-8",
    )
    client = Client(
        ["mcp-python", str(script)],
        {"PATH": str(bindir), "WHERE": "declared-path"},
        allow_stdio=True,
    )

    result = await client.call_tool("where", {}, _auth())

    assert result.content == [{"type": "text", "text": "declared-path"}]
    with pytest.raises(ValueError, match="environment variable name"):
        Client([sys.executable, "-c", SERVER], {"-i": "x"}, allow_stdio=True)
    with pytest.raises(ValueError, match="environment variable name"):
        Client([sys.executable, "-c", SERVER], {"BAD KEY": "x"}, allow_stdio=True)


def test_bare_executable_requires_a_declared_path_and_is_resolved_only_from_it(tmp_path: Path) -> None:
    from orchid_ai.mcp import MCPStdioClient as Client

    with pytest.raises(ValueError, match="declare env.PATH"):
        Client(["definitely-not-a-host-command"], allow_stdio=True)
    with pytest.raises(FileNotFoundError, match="declared PATH"):
        Client(["definitely-not-a-host-command"], {"PATH": str(tmp_path)}, allow_stdio=True)
    with pytest.raises(ValueError, match="absolute path"):
        Client(["./relative-tool"], allow_stdio=True)
