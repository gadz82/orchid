"""Contract tests for the MCP transport seam.

Pins the v1 wiring between ``OrchidMCPServerConfig.transport``, the runtime
factory and the transport clients, including the typed unknown-transport error
and the declared stdio selection.  The HTTP transport entry points are replaced
with sentinels, so nothing here opens a network connection.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from orchid_ai.config.schema import OrchidMCPServerConfig
from orchid_ai.core.state import OrchidAuthContext
from orchid_ai.mcp import MCPStdioClient, MCPStdioRefusedError, MCPTransportError
from orchid_ai.mcp.client import StreamableHttpMCPClient
from orchid_ai.runtime import OrchidRuntime

URL = "https://mcp.example.com/mcp"
TRANSPORTS = ("streamable_http", "sse")


class _TransportSelected(Exception):
    """Sentinel raised by the faked transport entry points."""

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self.name = name


def _auth() -> OrchidAuthContext:
    return OrchidAuthContext(access_token="graph-token", tenant_key="t1", user_id="u1")


def _raising_context(name: str) -> MagicMock:
    """Async context manager that reports reaching *name* without connecting."""
    context = MagicMock()
    context.__aenter__ = AsyncMock(side_effect=_TransportSelected(name))
    context.__aexit__ = AsyncMock(return_value=False)
    return context


async def _selected_transport(client: StreamableHttpMCPClient) -> str:
    with pytest.raises(_TransportSelected) as excinfo:
        async with client._connect(_auth()):
            pytest.fail("_connect reached the ClientSession handshake")
    return excinfo.value.name


class TestTransportSelection:
    @pytest.mark.asyncio
    async def test_streamable_http_selects_the_http_transport(self) -> None:
        client = StreamableHttpMCPClient(URL, transport="streamable_http", auth_mode="none")
        http_context = _raising_context("streamable_http")
        http_calls: list[str] = []

        def _http_entry(self, url: str, *, http_client: object) -> MagicMock:
            http_calls.append(url)
            return http_context

        with (
            patch("orchid_ai.mcp.client.sse_client") as sse,
            patch.object(StreamableHttpMCPClient, "_normalized_streamablehttp_client", new=_http_entry),
        ):
            selected = await _selected_transport(client)

        assert selected == "streamable_http"
        assert http_calls == [URL]
        sse.assert_not_called()

    @pytest.mark.asyncio
    async def test_sse_selects_the_sse_transport(self) -> None:
        client = StreamableHttpMCPClient(URL, transport="sse", auth_mode="none")
        sse_context = _raising_context("sse")

        def _forbidden_http_entry(self, url: str, *, http_client: object) -> MagicMock:
            raise AssertionError("streamable_http must not be selected for transport='sse'")

        with (
            patch("orchid_ai.mcp.client.sse_client", return_value=sse_context) as sse,
            patch.object(StreamableHttpMCPClient, "_normalized_streamablehttp_client", new=_forbidden_http_entry),
        ):
            selected = await _selected_transport(client)

        assert selected == "sse"
        assert sse.call_args.args == (URL,)
        assert sse.call_args.kwargs == {"headers": {}}


class TestConfigTransport:
    @pytest.mark.parametrize("transport", TRANSPORTS)
    def test_allowed_transport_values_are_accepted(self, transport: str) -> None:
        config = OrchidMCPServerConfig(name="server", transport=transport, url=URL)

        assert config.transport == transport
        assert config.url == URL

    @pytest.mark.parametrize("transport", TRANSPORTS)
    def test_url_remains_required_for_http_and_sse(self, transport: str) -> None:
        with pytest.raises(ValidationError) as excinfo:
            OrchidMCPServerConfig(name="server", transport=transport)

        assert excinfo.value.errors()[0]["loc"] == ("url",)

    @pytest.mark.parametrize("transport", TRANSPORTS)
    def test_config_transport_is_forwarded_to_the_client(self, transport: str) -> None:
        config = OrchidMCPServerConfig(name="server", transport=transport, url=URL)

        client = OrchidRuntime.default_mcp_client_factory(config)

        assert isinstance(client, StreamableHttpMCPClient)
        assert client.server_url == URL
        assert client._transport == transport

    def test_stdio_is_accepted_with_a_declared_command(self) -> None:
        config = OrchidMCPServerConfig(
            name="local",
            transport="stdio",
            command=["sh", "-m", "server"],
            env={"PATH": "/bin:/usr/bin"},
            allow_stdio=True,
        )

        client = OrchidRuntime.default_mcp_client_factory(config)

        assert isinstance(client, MCPStdioClient)
        assert client.command == ("sh", "-m", "server")

    def test_stdio_is_refused_without_the_explicit_allow(self) -> None:
        config = OrchidMCPServerConfig(name="local", transport="stdio", command=["python", "-m", "server"])

        with pytest.raises(MCPStdioRefusedError):
            OrchidRuntime.default_mcp_client_factory(config)


class TestUnknownTransport:
    @pytest.mark.asyncio
    async def test_unknown_transport_raises_before_connecting(self) -> None:
        with (
            patch(
                "orchid_ai.mcp.client.streamablehttp_client", return_value=_raising_context("streamable_http")
            ) as http,
            patch("orchid_ai.mcp.client.sse_client", return_value=_raising_context("sse")) as sse,
            pytest.raises(MCPTransportError, match="transport") as excinfo,
        ):
            client = StreamableHttpMCPClient(URL, transport="websocket", auth_mode="none")
            async with client._connect(_auth()):
                pytest.fail("_connect reached the ClientSession handshake")

        assert excinfo.value.code == "mcp_transport_invalid"
        http.assert_not_called()
        sse.assert_not_called()
