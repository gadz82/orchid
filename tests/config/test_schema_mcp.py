"""MCP server schema: transport-specific fields and v0 compatibility."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from orchid_ai.config.schema import OrchidMCPServerConfig

URL = "https://mcp.example.com/mcp"


def test_stdio_accepts_declared_command_env_and_allow() -> None:
    config = OrchidMCPServerConfig(
        name="local",
        transport="stdio",
        command=["python", "-m", "server"],
        env={"NODE_ENV": "production"},
        allow_stdio=True,
    )

    assert config.transport == "stdio"
    assert config.command == ["python", "-m", "server"]
    assert config.env == {"NODE_ENV": "production"}
    assert config.allow_stdio is True
    assert config.url == ""


def test_stdio_requires_a_non_empty_command() -> None:
    with pytest.raises(ValidationError) as excinfo:
        OrchidMCPServerConfig(name="local", transport="stdio")

    assert excinfo.value.errors()[0]["loc"] == ("command",)
    assert "command" in str(excinfo.value)


@pytest.mark.parametrize("command", [[], [""], ["python", "\x00"]])
def test_stdio_refuses_an_empty_or_nul_command(command: list[str]) -> None:
    with pytest.raises(ValidationError) as excinfo:
        OrchidMCPServerConfig(name="local", transport="stdio", command=command)

    assert excinfo.value.errors()[0]["loc"] == ("command",)


def test_stdio_refuses_a_url() -> None:
    with pytest.raises(ValidationError) as excinfo:
        OrchidMCPServerConfig(name="local", transport="stdio", url=URL, command=["python"])

    assert excinfo.value.errors()[0]["loc"] == ("url",)


@pytest.mark.parametrize("transport", ["streamable_http", "sse"])
def test_http_transports_still_require_url_and_refuse_stdio_fields(transport: str) -> None:
    with pytest.raises(ValidationError) as missing:
        OrchidMCPServerConfig(name="remote", transport=transport)

    assert missing.value.errors()[0]["loc"] == ("url",)

    with pytest.raises(ValidationError) as command:
        OrchidMCPServerConfig(name="remote", transport=transport, url=URL, command=["python"])

    assert command.value.errors()[0]["loc"] == ("command",)

    with pytest.raises(ValidationError) as env:
        OrchidMCPServerConfig(name="remote", transport=transport, url=URL, env={"TOKEN": "secret"})

    assert env.value.errors()[0]["loc"] == ("env",)


@pytest.mark.parametrize("transport", ["streamable_http", "sse"])
def test_existing_http_and_sse_configs_are_unchanged(transport: str) -> None:
    config = OrchidMCPServerConfig(name="remote", type="remote", transport=transport, url=URL)

    assert config.url == URL
    assert config.command == []
    assert config.env == {}
    assert config.allow_stdio is False


def test_allow_stdio_is_not_implied_by_command() -> None:
    config = OrchidMCPServerConfig(name="local", transport="stdio", command=["python"])

    assert config.allow_stdio is False


@pytest.mark.parametrize("transport", ["streamable_http", "sse"])
def test_allow_stdio_is_refused_for_http_transports(transport: str) -> None:
    with pytest.raises(ValidationError) as excinfo:
        OrchidMCPServerConfig(name="remote", transport=transport, url=URL, allow_stdio=True)

    assert excinfo.value.errors()[0]["loc"] == ("allow_stdio",)


def test_stdio_does_not_accept_http_auth() -> None:
    with pytest.raises(ValidationError) as excinfo:
        OrchidMCPServerConfig(
            name="local",
            transport="stdio",
            command=["python"],
            auth={"mode": "oauth"},
        )

    assert excinfo.value.errors()[0]["loc"] == ("auth",)
