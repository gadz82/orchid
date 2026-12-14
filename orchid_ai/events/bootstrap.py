"""Wire ``OrchidEventsConfig`` → live runtime objects in the lifespan.

Encapsulates the §16.6 lifespan ordering so ``setup_orchid`` /
``teardown_orchid`` stay readable.  When ``events.enabled`` is
``False`` (the default), every helper is a no-op and zero new
runtime objects are created — that's the §rule-8 zero-overhead
opt-out.

What this module owns:

- Resolving ``events.store`` / ``events.queue`` dotted paths into live
  store / queue instances.  When either is omitted the dependency-free
  in-memory backend ships as the default.
- Building the trigger registry from
  :attr:`OrchidEventsConfig.triggers`, with the §13 / §25 / §26
  registration-time validations.
- Compiling :attr:`OrchidEventsConfig.ingestion.sources` into a
  :class:`SignalSourceRegistry` via :func:`build_signal_source_registry`
  (called by ``orchid-api`` when wiring the HTTP ingestion adapter).
- Resolving secret refs (``env:VAR``) for HMAC / bearer validators.
- Building the :class:`OrchidSignalDispatcher`,
  :class:`AsyncioWorkerPoolProcessor`, and the producer list per
  ``events.processors`` / ``events.producers``.
- Starting and stopping everything in the right order.

What it does NOT own: route registration, :class:`HTTPIngestionProducer`
construction (both are ``orchid-api`` concerns), and the §26 boot
warning when no admin-role mapping exists (that's
:func:`orchid_api.lifecycle`).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import Any

from orchid_ai.config.schema_events import (
    OrchidEventsConfig,
    OrchidIngestionSourceConfig,
    OrchidValidatorConfig,
)
from orchid_ai.core.decision import OrchidDecisionPointBinding
from orchid_ai.core.events.dispatcher import OrchidSignalDispatcher
from orchid_ai.core.events.errors import TriggerRegistrationError
from orchid_ai.core.events.producer import OrchidSignalProducer
from orchid_ai.core.events.queue import OrchidSignalQueue
from orchid_ai.core.events.runner import OrchidJobRunner
from orchid_ai.core.events.store import (
    OrchidJobStore,
    OrchidScheduleRecord,
    OrchidSignalStore,
)
from orchid_ai.events.auth.base import SignalAuthValidator
from orchid_ai.events.ingestion import SignalSource, SignalSourceRegistry
from orchid_ai.events.processors.asyncio_pool import AsyncioWorkerPoolProcessor
from orchid_ai.events.producers.internal import DispatcherSignalEmitter
from orchid_ai.events.registry import (
    InMemoryTriggerRegistry,
    build_registry_from_config,
)
from orchid_ai.events.streaming import BloomEventStream
from orchid_ai.utils import import_class

_logger = logging.getLogger(__name__)

# Reserved target names: ``agent`` always has a runner, ``pipeline`` only when
# the composition root supplies one. The extra-runner hook may add targets but
# never take these names.
_RESERVED_JOB_TARGETS: frozenset[str] = frozenset({"agent", "pipeline"})


@dataclass
class EventsRuntime:
    """Bag of live event-system objects, populated when
    ``events.enabled: true``.

    The lifespan stashes one of these on :class:`AppContext` so the
    routers (``signals``, ``jobs``, ``runs``, ``schedules``) and the
    eventual ``OrchidAgent.emit_signal`` plumbing can access them
    without re-resolving config every request.
    """

    enabled: bool = False
    dispatcher: OrchidSignalDispatcher | None = None
    signal_store: OrchidSignalStore | None = None
    signal_queue: OrchidSignalQueue | None = None
    job_store: OrchidJobStore | None = None
    schedule_store: Any | None = None
    trigger_store: Any | None = None
    trigger_registry: InMemoryTriggerRegistry | None = None
    storage: Any | None = None  # InMemoryEventStorage by default; SQLite/Postgres via plugins
    processor: AsyncioWorkerPoolProcessor | None = None
    producers: list[OrchidSignalProducer] = field(default_factory=list)
    http_producer: Any = None  # set by orchid-api after building HTTPIngestionProducer
    event_stream: BloomEventStream | None = None
    signal_emitter: DispatcherSignalEmitter | None = None
    #: Bound ``events`` decision point when both ``events.enabled`` and
    #: ``events.decision.enabled`` are true; ``None`` on the deterministic path.
    decision_binding: OrchidDecisionPointBinding | None = None


# ── Public lifespan helpers ─────────────────────────────────


async def start_events(
    *,
    events_config: OrchidEventsConfig | None,
    chat_storage: Any,
    identity_resolver: Any,
    session_warmer: Any | None,
    known_agents: set[str],
    known_pipelines: set[str] | frozenset[str] = frozenset(),
    graph_invoker: Any | None = None,
    pipeline_runner: Any | None = None,
    extra_job_runners: Mapping[str, OrchidJobRunner] | None = None,
    decision_binding: OrchidDecisionPointBinding | None = None,
) -> EventsRuntime:
    """Bring the events block online.

    Returns an :class:`EventsRuntime`.  When the config is absent or
    ``events.enabled`` is False, returns a default
    :class:`EventsRuntime` with ``enabled=False`` and every field
    ``None`` — exactly the zero-overhead path.

    ``known_pipelines`` and ``pipeline_runner`` are additive: the composition
    root passes the pipeline names it registered and an object exposing
    ``async run(name, input, *, auth, mode, correlation_id, chat_id,
    include_graph)`` (normally a facade over the compiled pipeline registry).
    When a pipeline runner is supplied, Bloom builds a pipeline adapter and a
    target dispatcher; otherwise the agent-only runner path is unchanged.  A
    config that declares a pipeline trigger without a runner is rejected at
    boot instead of silently dispatching to the agent runner.

    ``extra_job_runners`` adds targets to the dispatcher after ``agent`` and
    ``pipeline``.  It is the injection point that keeps the library unaware of
    the package that owns a custom runner.  ``agent`` and ``pipeline`` are
    reserved target names — ``pipeline`` is registered only when a pipeline
    runner is supplied — and an extra runner that uses one raises
    :class:`TriggerRegistrationError` before any storage or schedule write.
    A trigger that declares ``emits.coding`` requires a ``coding`` extra
    runner; boot fails before any storage write when it is missing.

    ``decision_binding`` is the optional fleet-scoped binding resolved by the
    composition root for ``events.decision.point``.  It is used only when both
    ``events.enabled`` and ``events.decision.enabled`` are true; otherwise the
    deterministic processors run unchanged.  The keyword is additive, so
    existing callers do not change.

    Raises any exception from store / queue / producer construction
    or from the trigger-registry validation (so misconfigured YAML
    surfaces at boot, not first-fire-time).
    """
    if events_config is None or not events_config.enabled:
        return EventsRuntime(enabled=False)

    # Reject bad extra-runner keys before the boot path creates storage or
    # writes trigger versions and schedules.
    registered_targets = {"agent"}
    if pipeline_runner is not None:
        registered_targets.add("pipeline")
    _check_extra_job_runners(extra_job_runners, registered=registered_targets)
    _check_coding_trigger_runner(events_config, extra_job_runners=extra_job_runners)

    runtime = EventsRuntime(enabled=True)
    runtime.decision_binding = _activate_event_decision(events_config, decision_binding)
    if pipeline_runner is None and any((cfg.emits.pipeline or "").strip() for cfg in events_config.triggers):
        raise TriggerRegistrationError(
            "events config declares pipeline triggers but no pipeline_runner "
            "was supplied; refusing to route pipeline jobs to the agent runner"
        )

    # ── Storage backend ──────────────────────────────────
    storage = await _build_storage(events_config)
    runtime.storage = storage
    runtime.signal_store = storage.signals
    runtime.job_store = storage.jobs
    runtime.schedule_store = storage.schedules
    runtime.trigger_store = storage.triggers

    # ── Queue ────────────────────────────────────────────
    runtime.signal_queue = await _build_queue(events_config, storage=storage)

    # ── Trigger registry (validates §13 / §25 / §26) ─────
    runtime.trigger_registry = build_registry_from_config(
        events_config.triggers,
        known_agents=known_agents,
        known_pipelines=known_pipelines,
        identity_resolver=identity_resolver,
    )

    # ── Persist trigger versions for retry-replay safety ─
    # Each boot snapshots the trigger config so a delayed retry can
    # replay against the same definition even if the YAML moved on.
    for cfg in events_config.triggers:
        from orchid_ai.core.events.store import OrchidTriggerRecord

        existing = await runtime.trigger_store.latest(cfg.id)
        version = (existing.version + 1) if existing is not None else 1
        if existing is not None and existing.config == cfg.model_dump(exclude_none=False):
            # Same config bytes — skip reinserting.
            continue
        await runtime.trigger_store.insert_version(
            OrchidTriggerRecord(
                trigger_id=cfg.id,
                version=version,
                config=cfg.model_dump(exclude_none=False),
                created_at=_now(),
                deleted_at=None,
            )
        )

    # ── Schedules → schedule store ────────────────────────
    for sched in events_config.schedules:
        await runtime.schedule_store.upsert(
            OrchidScheduleRecord(
                schedule_id=sched.id,
                trigger_id=sched.trigger_id,
                cron=sched.cron,
                interval_seconds=sched.interval_seconds,
                identity_claim=sched.identity.model_dump(),
                last_fire_at=None,
                next_fire_at=None,
                enabled=sched.enabled,
            )
        )

    # ── Dispatcher + emitter ─────────────────────────────
    runtime.dispatcher = OrchidSignalDispatcher(
        store=runtime.signal_store,
        queue=runtime.signal_queue,
    )
    runtime.signal_emitter = DispatcherSignalEmitter(runtime.dispatcher)

    # ── Bloom event stream ───────────────────────────────
    runtime.event_stream = BloomEventStream()

    # ── Processor pool ───────────────────────────────────
    if events_config.processors:
        # First processor wins — multi-processor support is deferred.
        proc_cfg = events_config.processors[0]
        runtime.processor = AsyncioWorkerPoolProcessor(
            concurrency=proc_cfg.concurrency,
            poll_interval_ms=proc_cfg.poll_interval_ms,
            lease_seconds=proc_cfg.lease_seconds,
            max_attempts=proc_cfg.max_attempts,
            drain_timeout_seconds=proc_cfg.drain_timeout_seconds,
        )
        await runtime.processor.start(
            queue=runtime.signal_queue,
            signal_store=runtime.signal_store,
            triggers=runtime.trigger_registry,
            identity_resolver=identity_resolver,
            job_store=runtime.job_store,
            job_runner=_build_runner(
                chat_storage=chat_storage,
                graph_invoker=graph_invoker,
                pipeline_runner=pipeline_runner,
                extra_job_runners=extra_job_runners,
            ),
            session_warmer=session_warmer,
            event_stream=runtime.event_stream,
            decision_binding=runtime.decision_binding,
        )

    # ── Producers (scheduler, internal, custom) ──────────
    # HTTPIngestionProducer is a FastAPI adapter owned by orchid-api;
    # it is built and appended to runtime.producers there, then stored
    # on runtime.http_producer so main.py can mount its router.
    runtime.producers = await _build_producers(events_config, runtime)

    return runtime


async def stop_events(runtime: EventsRuntime | None) -> None:
    """Tear down the events runtime in reverse order.

    Idempotent — safe to call when ``events.enabled`` was False.
    Stops producers first (so no new signals arrive), then drains
    the processor (which acks any in-flight messages and finishes
    the runs they spawned), then closes the queue's owned pool when
    we own one.
    """
    if runtime is None or not runtime.enabled:
        return

    for producer in runtime.producers:
        try:
            await producer.stop()
        except Exception:
            _logger.exception(
                "events stop: producer %s failed during teardown",
                producer.name,
            )

    if runtime.processor is not None:
        try:
            await runtime.processor.stop()
        except Exception:
            _logger.exception("events stop: processor stop failed")

    if runtime.signal_queue is not None and hasattr(runtime.signal_queue, "close"):
        try:
            await runtime.signal_queue.close()
        except Exception:
            _logger.exception("events stop: queue close failed")

    if runtime.storage is not None and hasattr(runtime.storage, "close"):
        try:
            await runtime.storage.close()
        except Exception:
            _logger.exception("events stop: storage close failed")


# ── Private builders ────────────────────────────────────────


def _activate_event_decision(
    cfg: OrchidEventsConfig,
    binding: OrchidDecisionPointBinding | None,
) -> OrchidDecisionPointBinding | None:
    """Return the binding only when both event switches are on.

    ``events.decision.enabled`` is the second switch: a binding resolved from
    ``decisions.points`` is ignored while it is false, so an upgraded
    composition root cannot activate the point by accident. A missing binding
    or a point mismatch is diagnosed and falls back to the deterministic
    processors rather than failing boot — losing event delivery would be worse
    than a noisy warning.
    """
    if binding is None:
        if cfg.decision.enabled:
            _logger.warning(
                "events.decision.enabled is true but no decision binding was supplied — "
                "running the deterministic event processors"
            )
        return None
    if not cfg.decision.enabled:
        return None
    if binding.point != cfg.decision.point:
        _logger.warning(
            "events decision binding is for point %r but events.decision.point is %r — "
            "running the deterministic event processors",
            binding.point,
            cfg.decision.point,
        )
        return None
    _logger.info("events decision point %r active", cfg.decision.point)
    return binding


async def _build_storage(cfg: OrchidEventsConfig) -> Any:
    if cfg.store is None:
        # No store configured → dependency-free in-memory default.
        from orchid_ai.events.backends.inmemory import InMemoryEventStorage

        storage = InMemoryEventStorage()
        await storage.init_db()
        return storage

    cls = import_class(cfg.store.class_path)
    args = dict(cfg.store.extra_args)
    instance = cls(**args)
    if hasattr(instance, "init_db"):
        await instance.init_db()
    return instance


async def _build_queue(cfg: OrchidEventsConfig, *, storage: Any) -> OrchidSignalQueue:
    if cfg.queue is None:
        # No queue configured → dependency-free in-memory default.
        from orchid_ai.events.queues.inmemory import InMemorySignalQueue

        return InMemorySignalQueue()

    cls = import_class(cfg.queue.class_path)
    extras = {
        k: v
        for k, v in cfg.queue.model_dump().items()
        if k
        not in {
            "class_path",
            # ``OrchidQueueConfig`` allows extra=allow so unknown knobs
            # flow through; the constructor below will reject those it
            # doesn't accept.
        }
    }
    extras.pop("class_path", None)
    # Pass storage's connection / pool when the constructor accepts
    # it (production wiring shares the connection so the dispatcher's
    # outbox commits both the signal and queue rows atomically).
    if hasattr(storage, "_conn") and storage._conn is not None:
        extras.setdefault("conn", storage._conn)
    elif hasattr(storage, "_pool") and storage._pool is not None:
        extras.setdefault("pool", storage._pool)

    # Only pass kwargs the queue actually accepts to avoid TypeError.
    import inspect

    sig = inspect.signature(cls.__init__)
    accepted = {name: value for name, value in extras.items() if name in sig.parameters}
    instance = cls(**accepted)
    if hasattr(instance, "init_db"):
        await instance.init_db()
    return instance


def _check_extra_job_runners(
    extra_job_runners: Mapping[str, OrchidJobRunner] | None,
    *,
    registered: Collection[str],
) -> None:
    """Reject extra-runner keys that name a reserved target.

    ``registered`` names the reserved targets that already have a runner, so
    the error distinguishes an actual replacement from a reserved name that is
    simply not in use for this composition.
    """
    for target in extra_job_runners or {}:
        # The registered set wins over the reserved constant so a future
        # built-in target gets the clearer "already registered" diagnosis
        # without having to update this module in two places.
        if target in registered:
            reason = f"the built-in {target!r} runner is already registered"
        elif target in _RESERVED_JOB_TARGETS:
            reason = f"{target!r} is a reserved target name"
        else:
            continue
        raise TriggerRegistrationError(f"extra_job_runners cannot use target {target!r}: {reason}")


def _check_coding_trigger_runner(
    cfg: OrchidEventsConfig,
    *,
    extra_job_runners: Mapping[str, OrchidJobRunner] | None,
) -> None:
    """Refuse a coding trigger when no coding runner was injected.

    The library cannot build the runner itself, so a coding target without one
    would fail at first fire; fail before any storage or schedule write instead.
    """
    if extra_job_runners is not None and "coding" in extra_job_runners:
        return
    for trigger in cfg.triggers:
        if trigger.emits.coding is not None:
            raise TriggerRegistrationError(
                f"trigger {trigger.id!r} targets coding but no 'coding' job runner "
                "was supplied; register one through extra_job_runners"
            )


def _build_runner(
    *,
    chat_storage: Any,
    graph_invoker: Any | None = None,
    pipeline_runner: Any | None = None,
    extra_job_runners: Mapping[str, OrchidJobRunner] | None = None,
) -> Any:
    """Construct the agent runner, or the target dispatcher when targets fan out.

    When ``graph_invoker`` is supplied (the production path — a closure over
    the compiled LangGraph built by the API/CLI lifespan), it is passed
    straight through.  When ``None`` (tests, or deployments that haven't
    wired up the full graph yet), a no-op stub that returns the run
    parameters as a string is used so the processor can still mark runs
    SUCCEEDED and the ``bloom.run.finished`` event carries something visible.

    ``pipeline_runner`` is the object supplied by the composition root.  It
    exposes ``async run(name, input, *, auth, mode, correlation_id, chat_id,
    include_graph)``.  When it is present, Bloom registers the ``pipeline``
    target.

    ``extra_job_runners`` registers additional targets after ``agent`` and
    ``pipeline``.  Reserved target names are rejected: ``agent`` is always
    registered, ``pipeline`` only when a pipeline runner is supplied, and an
    extra runner may use neither.  The dispatcher is built when any non-agent
    target exists; agent-only deployments keep the previous bare-runner path.
    """
    from orchid_ai.events.runners.graph_runner import GraphJobRunner

    if graph_invoker is not None:
        agent_runner = GraphJobRunner(invoker=graph_invoker, chat_storage=chat_storage)
    else:

        async def _stub_invoker(run, auth) -> dict:
            return {
                "final_response": (
                    f"[bloom-default-invoker] run={run.run_id} agent={run.spec.agent_name} prompt={run.spec.prompt!r}"
                )
            }

        agent_runner = GraphJobRunner(invoker=_stub_invoker, chat_storage=chat_storage)

    runners: dict[str, OrchidJobRunner] = {"agent": agent_runner}
    if pipeline_runner is not None:
        from orchid_ai.events.runners.pipeline_runner import PipelineJobRunner

        runners["pipeline"] = PipelineJobRunner(pipeline_runner=pipeline_runner, chat_storage=chat_storage)

    # Defence in depth: start_events already validated the keys before boot.
    _check_extra_job_runners(extra_job_runners, registered=runners)
    for target, runner in (extra_job_runners or {}).items():
        runners[target] = runner

    if len(runners) == 1:
        return agent_runner

    from orchid_ai.events.runners.dispatch_runner import DispatchJobRunner

    return DispatchJobRunner(runners=runners)


async def _build_producers(cfg: OrchidEventsConfig, runtime: EventsRuntime) -> list[OrchidSignalProducer]:
    """Build every producer referenced in ``events.producers``.

    ``HTTPIngestionProducer`` is a FastAPI adapter that belongs in
    ``orchid-api``; it is NOT handled here.  Any entry in
    ``events.producers`` whose class resolves to a name ending in
    ``HTTPIngestionProducer`` is silently skipped — orchid-api's
    lifecycle constructs it from the ``events.ingestion`` block and
    appends it to ``runtime.producers`` itself.
    """
    assert runtime.dispatcher is not None  # set just before this is called
    producers: list[OrchidSignalProducer] = []

    for ref in cfg.producers:
        cls_path = ref.class_path
        if cls_path.endswith("HTTPIngestionProducer"):
            # FastAPI adapter — owned by orchid-api, not the library.
            continue

        # Generic producer — the constructor takes its kwargs from
        # ``extra_args``.  Schedule + relay recovery providers
        # deserve a small wiring helper because they need the
        # store / publisher; integrators with custom producers
        # supply their own kwargs.
        cls = import_class(cls_path)
        kwargs = dict(ref.extra_args)
        if cls_path.endswith("SchedulerProducer"):
            kwargs.setdefault("schedule_store", runtime.schedule_store)
        elif cls_path.endswith("RelayRecoveryProducer"):
            kwargs.setdefault("store", runtime.signal_store)
            # ``publisher`` must be supplied via extra_args — it's
            # integrator-specific (Kafka / Redis / SQS).
        # ``InternalEmissionProducer`` is implicit; the dispatcher
        # emitter is exposed via ``runtime.signal_emitter``.

        instance = cls(**kwargs)
        await instance.start(runtime.dispatcher)
        producers.append(instance)

    return producers


def build_signal_source_registry(
    configs: list[OrchidIngestionSourceConfig],
) -> SignalSourceRegistry:
    """Compile :class:`OrchidIngestionSourceConfig` rows into a live
    :class:`SignalSourceRegistry`.

    Called by ``orchid-api``'s lifecycle after ``start_events()`` to
    construct the registry that :class:`HTTPIngestionProducer` uses to
    validate inbound requests.  Returns an empty registry when
    ``configs`` is empty.
    """
    return SignalSourceRegistry(_compile_sources(configs))


def _compile_sources(
    configs: list[OrchidIngestionSourceConfig],
) -> list[SignalSource]:
    out: list[SignalSource] = []
    for src in configs:
        validator = _build_validator(src.validator)
        out.append(
            SignalSource(
                source_id=src.id,
                validator=validator,
                allowed_types=frozenset(src.allowed_types),
            )
        )
    return out


def _build_validator(cfg: OrchidValidatorConfig) -> SignalAuthValidator:
    cls = import_class(cfg.class_path)
    kwargs = dict(cfg.extra_args)
    if cfg.secret_ref is not None:
        kwargs["secret"] = _resolve_secret(cfg.secret_ref)
    return cls(**kwargs)


def _resolve_secret(ref: str) -> str:
    """Resolve ``env:VAR`` (or other prefixes) to a concrete secret.

    v1 supports ``env:`` only; consumers needing Vault / AWS Secrets
    Manager point ``OrchidValidatorConfig.class_path`` at a custom
    validator that pulls from their store.
    """
    if ref.startswith("env:"):
        var = ref[len("env:") :]
        value = os.environ.get(var)
        if value is None:
            raise RuntimeError(f"events validator secret_ref env:{var} but {var} is unset")
        return value
    raise RuntimeError(f"unsupported secret_ref scheme {ref!r} — only env: is supported in v1")


def _now() -> Any:
    import datetime as _dt

    return _dt.datetime.now(tz=_dt.UTC)
