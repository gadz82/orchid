"""Typed errors for MCP transport selection and stdio policy."""

from __future__ import annotations

__all__ = ["MCPStdioRefusedError", "MCPTransportError"]


class MCPTransportError(RuntimeError):
    """The configured transport is unknown or cannot be used by this client."""

    code = "mcp_transport_invalid"


class MCPStdioRefusedError(MCPTransportError):
    """A stdio server was not explicitly allowed by the operator."""

    code = "mcp_stdio_refused"
