"""
OrchidRuntime — typed dependency bag for framework consumers.

Holds the resolved dependencies needed by ``build_graph()`` and agent
instantiation.  Integrators construct one ``OrchidRuntime``, override
what they need, and pass it in — no need to understand internal wiring.

Example — using all defaults::

    runtime = OrchidRuntime(default_model="gemini/gemini-2.5-flash")
    graph = build_graph(config=config, runtime=runtime)

Example — custom chat model and MCP factory::

    runtime = OrchidRuntime(
        default_model="openai/gpt-4o",
        chat_model=ChatOpenAI(model="gpt-4o"),
        reader=my_qdrant_reader,
        mcp_client_factory=lambda cfg: MyMCPClient(cfg.url),
    )
    graph = build_graph(config=config, runtime=runtime)
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from langchain_core.language_models import BaseChatModel

from .core.content import OrchidContentSource
from .core.decision import OrchidDecisionModel, OrchidDecisionPointBinding
from .core.doc_store import OrchidDocStore
from .core.graph_store import OrchidGraphStore
from .core.mcp import OrchidMCPClient, OrchidMCPClientRegistrationStore, OrchidMCPTokenStore
from .core.mcp_gateway_state import (
    OrchidMCPGatewayAuthCodeStore,
    OrchidMCPGatewayClientStore,
    OrchidMCPGatewayTokenStore,
)
from .core.repository import OrchidVectorReader
from .core.sparse import OrchidSparseEncoder

if TYPE_CHECKING:
    from langgraph.checkpoint.base import BaseCheckpointSaver

    from .config.schema import OrchidMCPServerConfig
    from .mcp.auth_registry import OrchidMCPAuthRegistry
    from .persistence.base import OrchidChatStorage

logger = logging.getLogger(__name__)

# Type alias for the MCP client factory callable.
# Takes a server config, returns a ready-to-use OrchidMCPClient.
MCPClientFactory = Callable[["OrchidMCPServerConfig"], OrchidMCPClient]


def _default_chat_model(model: str = "", **kwargs) -> BaseChatModel:
    """Create the default LangChain chat model via the factory."""
    if not model:
        raise RuntimeError(
            "No LLM model configured. Set 'llm.model' in orchid.yml or pass "
            "'model=' to OrchidRuntime (e.g. 'gemini/gemini-2.5-flash', 'openai/gpt-4o')."
        )
    from .llm_factory import build_chat_model

    return build_chat_model(model, **kwargs)


@dataclass
class OrchidRuntime:
    """
    Resolved dependencies for the Orchid framework.

    Integrators construct this once and pass it to ``build_graph()``.
    Every field has a sensible default — override only what you need.

    Attributes
    ----------
    default_model : str
        LiteLLM model identifier (e.g. ``"gemini/gemini-2.5-flash"``).
    reader : OrchidVectorReader | None
        Vector store backend.  ``None`` → ``NullVectorReader`` (no RAG).
    chat_model : BaseChatModel | None
        LangChain chat model.  ``None`` → built via ``build_chat_model(default_model)``.
    mcp_client_factory : MCPClientFactory | None
        Factory for creating MCP clients from server config.
        ``None`` → ``StreamableHttpMCPClient`` (default).
    checkpointer : BaseCheckpointSaver | None
        LangGraph checkpointer for graph state persistence.
        ``None`` → no checkpointing (current request replays full history).
        When set, the compiled graph persists state keyed by ``thread_id``
        (= ``chat_id``).  Use :func:`orchid_ai.checkpointing.build_checkpointer`
        to create one from a type string or dotted class path.
    """

    default_model: str = ""
    reader: OrchidVectorReader | None = None
    chat_model: BaseChatModel | None = None
    mcp_client_factory: MCPClientFactory | None = None
    mcp_token_store: OrchidMCPTokenStore | None = None
    mcp_client_registration_store: OrchidMCPClientRegistrationStore | None = None
    #: Optional pluggable RAG backends.  All three default to
    #: ``None`` and are resolved lazily through ``get_*()`` accessors —
    #: integrators inject custom backends here once at construction.
    doc_store: OrchidDocStore | None = None
    graph_store: OrchidGraphStore | None = None
    sparse_encoder: OrchidSparseEncoder | None = None
    #: Shared store for the inbound MCP gateway's OAuth state
    #: (RFC 7591 DCR clients, in-flight auth codes, issued tokens).
    #: A single instance implements all three ABCs — the three typed
    #: references below point at the same object for type-safety.
    #: ``None`` when the gateway runs against its own local stores
    #: rather than orchid-api.
    mcp_gateway_client_store: OrchidMCPGatewayClientStore | None = None
    mcp_gateway_auth_code_store: OrchidMCPGatewayAuthCodeStore | None = None
    mcp_gateway_token_store: OrchidMCPGatewayTokenStore | None = None
    mcp_auth_registry: OrchidMCPAuthRegistry | None = field(default=None)
    checkpointer: BaseCheckpointSaver | None = None
    content_sources: list[OrchidContentSource] | None = None
    chat_storage: OrchidChatStorage | None = None
    #: Namespace where uploaded document chunks are stored in the vector
    #: store.  Queried by :meth:`OrchidAgent.fetch_all_rag_context` alongside
    #: the agent's own ``rag_namespace``.  Defaults to ``"uploads"`` for
    #: backward compatibility.
    upload_namespace: str = "uploads"
    #: Security: hosts allowed to receive passthrough bearer tokens.
    #: Empty list means no restriction (all hosts trusted).
    allowed_passthrough_hosts: list[str] = field(default_factory=list)
    #: Optional signal emitter for the Pollen event subsystem.  When
    #: ``events.enabled: true`` in ``agents.yaml``, the bootstrap injects a
    #: :class:`DispatcherSignalEmitter` here — the ``Orchid`` facade then
    #: propagates it to every agent instance.  ``None`` when events are
    #: disabled, which makes ``OrchidAgent.emit_signal()`` raise
    #: ``RuntimeError``.
    signal_emitter: Any | None = None
    #: Decision providers declared in ``decision_models:``. The composition
    #: root builds them once; consumers look them up by config key. Empty when
    #: the decision layer is not configured (the default).
    decision_models: dict[str, OrchidDecisionModel] = field(default_factory=dict)
    #: Narrow per-point bindings resolved from config (``graph/decision_bindings``).
    #: Consumers depend on this protocol, never on a provider or transport.
    decision_bindings: dict[str, OrchidDecisionPointBinding] = field(default_factory=dict)
    #: Compiled pipeline registry, built by the lifecycle after the chat graph.
    #: ``None`` when the configuration has no ``pipelines:`` block (or the block
    #: is disabled), so the pipeline feature is zero-impact when unused.
    pipeline_registry: Any | None = None

    # ── Resolved accessors (lazy defaults) ──────────────────────

    def get_reader(self) -> OrchidVectorReader:
        """Return the configured reader, falling back to NullVectorReader."""
        if self.reader is not None:
            return self.reader
        from .rag.backends.null import NullVectorReader

        return NullVectorReader()

    def get_chat_model(self) -> BaseChatModel:
        """Return the configured chat model, falling back to ChatLiteLLM."""
        if self.chat_model is not None:
            return self.chat_model
        return _default_chat_model(self.default_model)

    def get_doc_store(self) -> OrchidDocStore:
        """Return the configured doc store, falling back to NullDocStore."""
        if self.doc_store is not None:
            return self.doc_store
        from .rag.backends.null import NullDocStore

        return NullDocStore()

    def get_graph_store(self) -> OrchidGraphStore:
        """Return the configured graph store, falling back to NullGraphStore."""
        if self.graph_store is not None:
            return self.graph_store
        from .rag.backends.null import NullGraphStore

        return NullGraphStore()

    def get_sparse_encoder(self) -> OrchidSparseEncoder:
        """Return the configured sparse encoder, falling back to BM25Encoder.

        The Stage 1 BM25 encoder is a stub that returns empty sparse
        vectors — Stage 4 wires up the real lazy-IDF implementation.
        """
        if self.sparse_encoder is not None:
            return self.sparse_encoder
        from .rag.sparse.bm25 import BM25Encoder

        return BM25Encoder()

    def get_decision_model(self, name: str) -> OrchidDecisionModel | None:
        """Return a configured decision provider, or ``None`` when absent.

        # ORCHID-MEM: 01a1a1a4-b33b-7fa2-91ad-e092440143f0 — Runtime accessor for providers built at the composition root.
        """
        return self.decision_models.get(name)

    def get_decision_binding(self, point: str) -> OrchidDecisionPointBinding | None:
        """Return the resolved binding for ``point``, or ``None`` when unusable.

        Bindings are populated by
        :func:`orchid_ai.graph.decision_bindings.bind_decision_points` after
        bootstrap runtime assembly and again after every hot-reload rebuild.
        ``None`` means the point is disabled/unconfigured, or its provider was
        not built — consumers fall back in both cases.
        """
        return self.decision_bindings.get(point)

    def register_decision_binding(self, binding: OrchidDecisionPointBinding) -> None:
        """Expose ``binding`` by its point name for graph consumers."""
        point = getattr(binding, "point", "")
        if not isinstance(point, str) or not point.strip():
            raise ValueError("a decision binding must expose a non-empty point name")
        self.decision_bindings[point] = binding

    def get_mcp_client_factory(self) -> MCPClientFactory:
        """Return the configured MCP factory, falling back to the default.

        When no explicit ``mcp_client_factory`` was supplied, returns a
        callable bound to this runtime's token + client-registration
        stores so ``oauth`` servers can resolve per-user tokens and
        refresh them against the discovered token endpoint.
        """
        if self.mcp_client_factory is not None:
            return self.mcp_client_factory
        token_store = self.mcp_token_store
        registration_store = self.mcp_client_registration_store
        allowed_hosts = self.allowed_passthrough_hosts
        return lambda cfg: self.default_mcp_client_factory(
            cfg,
            token_store=token_store,
            registration_store=registration_store,
            allowed_passthrough_hosts=allowed_hosts,
        )

    # ── Default MCP factory (override in subclasses) ────────────

    @staticmethod
    def default_mcp_client_factory(
        server_config: OrchidMCPServerConfig,
        *,
        token_store: OrchidMCPTokenStore | None = None,
        registration_store: OrchidMCPClientRegistrationStore | None = None,
        allowed_passthrough_hosts: list[str] | None = None,
    ) -> OrchidMCPClient:
        """Create the configured MCP client (HTTP/SSE or declared stdio).

        Override in a subclass to change the default transport / client
        without having to supply a full ``mcp_client_factory`` callable.

        Auth modes (unchanged contract):
          - ``none`` (default): no auth headers sent.
          - ``passthrough``: forwards the graph ``OrchidAuthContext`` bearer token.
          - ``oauth``: resolves per-user tokens from *token_store* and
            refreshes against the discovered endpoint persisted in
            *registration_store* (populated by the API's auth router on
            first Connect click).
        """
        if server_config.transport == "stdio":
            from .mcp.stdio_client import MCPStdioClient

            return MCPStdioClient(
                server_config.command,
                server_config.env,
                allow_stdio=server_config.allow_stdio,
                server_name=server_config.name,
            )

        from .mcp.client import StreamableHttpMCPClient

        return StreamableHttpMCPClient(
            server_config.url,
            server_type=server_config.type,
            transport=server_config.transport,
            server_name=server_config.name,
            auth_mode=server_config.auth.mode,
            token_store=token_store,
            registration_store=registration_store,
            allowed_passthrough_hosts=allowed_passthrough_hosts,
        )
