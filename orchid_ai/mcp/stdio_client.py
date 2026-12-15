"""MCP client over newline-delimited JSON-RPC on a declared child process.

Stdio is deliberately a declared executable only: there is no shell, no
dynamic discovery and no implicit permission. The ``allow_stdio`` flag is the
operator's explicit grant. The MCP SDK owns the JSON-RPC framing, process
lifecycle and bounded shutdown; stderr is redirected to ``os.devnull`` so a
noisy server cannot grow an in-process buffer. The capability cache and tool
surface are inherited from :class:`StreamableHttpMCPClient`, so callers see the
same client contract for every transport.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from ..core.state import OrchidAuthContext
from .client import StreamableHttpMCPClient
from .errors import MCPStdioRefusedError

__all__ = ["MCPStdioClient"]

_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


# ORCHID-MEM: 01a274a6-d0a2-7e06-ab3c-c5bb4dd61251 — Declared stdio MCP transport with explicit allow, bounded stderr and the shared client contract.
class MCPStdioClient(StreamableHttpMCPClient):
    """Run one declared MCP server over stdio and expose the shared client API."""

    def __init__(
        self,
        command: Sequence[str],
        env: Mapping[str, str] | None = None,
        *,
        allow_stdio: bool = False,
        server_name: str = "stdio",
        timeout: float = 30.0,
        host_env: Mapping[str, str] | None = None,
    ) -> None:
        if not allow_stdio:
            raise MCPStdioRefusedError(
                f"MCP stdio server {server_name!r} requires allow_stdio=true; "
                "declare the executable explicitly before using it"
            )
        argv = tuple(str(part) for part in command)
        if not argv or any(not part or "\x00" in part for part in argv):
            raise ValueError("stdio command must be a non-empty sequence without NUL bytes")
        self._command = argv
        self._env = _validate_env(env)
        self._host_env = _validate_env(host_env) if host_env is not None else {}
        self._executable = _resolve_declared_executable(argv[0], self._env)
        self._timeout = timeout
        super().__init__("", server_type="local", transport="stdio", server_name=server_name, auth_mode="none")

    @property
    def command(self) -> tuple[str, ...]:
        return self._command

    @asynccontextmanager
    async def _connect(
        self,
        auth: OrchidAuthContext,
        *,
        timeout: float | None = None,
    ) -> AsyncGenerator[ClientSession, None]:
        """Spawn the declared process, initialize the session and stop it on exit."""

        del auth  # stdio is a local process and has no HTTP bearer token
        effective_timeout = self._timeout if timeout is None else timeout
        # The SDK merges process defaults (HOME/PATH/USER/...) with server.env;
        # wrapping in `env -i` clears those defaults so the child sees only the
        # declared variables (or the explicit host_env needed by a launcher).
        executable = self._executable
        env_binary = shutil.which("env") or "/usr/bin/env"
        wrapper_env = dict(self._env)
        wrapper_env.update(self._host_env)
        wrapper = [env_binary, "-i", *[f"{key}={value}" for key, value in sorted(wrapper_env.items())]]
        params = StdioServerParameters(
            command=wrapper[0],
            args=[*wrapper[1:], executable, *self._command[1:]],
            env=None,
        )
        async with asyncio.timeout(effective_timeout):
            # ``stdio_client`` needs a file object with a descriptor; opening
            # /dev/null is synchronous and does not block on the child process.
            with open(os.devnull, "w", encoding="utf-8") as stderr:  # noqa: ASYNC230
                async with (
                    stdio_client(params, errlog=stderr) as (read_stream, write_stream),
                    ClientSession(read_stream, write_stream) as session,
                ):
                    await session.initialize()
                    yield session

    async def _resolve_auth_headers(self, auth: OrchidAuthContext) -> dict[str, str]:
        """Stdio has no HTTP headers; keep the inherited API harmless."""

        del auth
        return {}


def _validate_env(env: Mapping[str, str] | None) -> dict[str, str]:
    result: dict[str, str] = {}
    for key, value in (env or {}).items():
        key_text = str(key)
        value_text = str(value)
        if not _ENV_NAME.fullmatch(key_text):
            raise ValueError(f"invalid stdio environment variable name {key_text!r}")
        if "\x00" in value_text:
            raise ValueError(f"stdio environment variable {key_text!r} contains a NUL byte")
        result[key_text] = value_text
    return result


def _resolve_declared_executable(command: str, env: Mapping[str, str]) -> str:
    if os.path.isabs(command):
        return command
    if "/" in command or (os.altsep and os.altsep in command):
        raise ValueError(
            f"stdio executable {command!r} must be an absolute path or declare env.PATH; "
            "relative paths are never resolved"
        )
    declared_path = env.get("PATH")
    if declared_path is None:
        raise ValueError(
            f"stdio executable {command!r} must be an absolute path or declare env.PATH; "
            "host PATH is never used for dynamic discovery"
        )
    executable = shutil.which(command, path=declared_path)
    if executable is None:
        raise FileNotFoundError(f"stdio executable {command!r} was not found in declared PATH {declared_path!r}")
    return executable
