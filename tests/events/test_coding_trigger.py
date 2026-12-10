"""Coding emit targets on Bloom triggers: schema, boot validation and job specs."""

from __future__ import annotations

import datetime as _dt
import json
import uuid as _uuid
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from orchid_ai.config.schema_events import (
    OrchidEventsConfig,
    OrchidProcessorConfig,
    OrchidTriggerCodingConfig,
    OrchidTriggerConfig,
    OrchidTriggerEmitConfig,
    OrchidTriggerMatchConfig,
    ServiceAccountIdentity,
)
from orchid_ai.core.events.errors import TriggerMatchError, TriggerRegistrationError
from orchid_ai.core.events.job import JobRun, JobSpec, JobStatus
from orchid_ai.core.events.runner import OrchidJobRunner
from orchid_ai.core.events.signal import Signal
from orchid_ai.events.bootstrap import start_events, stop_events
from orchid_ai.events.registry import build_registry_from_config


def _signal(*, payload: dict | None = None, signal_type: str = "coding.task.requested") -> Signal:
    return Signal(
        type=signal_type,
        payload=payload or {},
        source="test:fixture",
        occurred_at=_dt.datetime.now(tz=_dt.UTC),
        tenant_key="t-1",
        signal_id=_uuid.uuid4(),
        persisted_at=_dt.datetime.now(tz=_dt.UTC),
        user_id="u-1",
    )


def _coding_emit(
    *,
    goal_from: str = "payload.goal",
    acceptance_from: str | None = "payload.acceptance",
    base_ref: str = "main",
    **overrides,
) -> OrchidTriggerEmitConfig:
    values = {
        "coding": OrchidTriggerCodingConfig(
            goal_from=goal_from,
            acceptance_from=acceptance_from,
            base_ref=base_ref,
        ),
        "identity": ServiceAccountIdentity(name="coding-bot"),
    }
    values.update(overrides)
    return OrchidTriggerEmitConfig(**values)


def _coding_trigger(**emit_overrides) -> OrchidTriggerConfig:
    return OrchidTriggerConfig(
        id="coding-task",
        on=OrchidTriggerMatchConfig(signal="coding.task.requested"),
        emits=_coding_emit(**emit_overrides),
    )


def _agent_trigger() -> OrchidTriggerConfig:
    return OrchidTriggerConfig(
        id="agent-task",
        on=OrchidTriggerMatchConfig(signal="demo.event"),
        emits=OrchidTriggerEmitConfig(
            agent="notifications",
            prompt_template="Hello {{tenant_key}}",
            identity=ServiceAccountIdentity(name="bot"),
        ),
    )


def _pipeline_trigger() -> OrchidTriggerConfig:
    return OrchidTriggerConfig(
        id="pipeline-task",
        on=OrchidTriggerMatchConfig(signal="pipeline.requested"),
        emits=OrchidTriggerEmitConfig(
            pipeline="weekly_digest",
            input={"topic": "{{payload.topic}}"},
            identity=ServiceAccountIdentity(name="bot"),
        ),
    )


def _build_spec(cfg: OrchidTriggerConfig, *, signal: Signal | None = None) -> JobSpec:
    reg = build_registry_from_config([cfg], known_agents=set(), known_pipelines=frozenset())
    trigger = reg.get(cfg.id)
    assert trigger is not None
    return trigger.build_job_spec(signal or _signal())


# ── Schema ──────────────────────────────────────────────────


def test_coding_trigger_parses_without_agent_or_pipeline() -> None:
    cfg = _coding_trigger()
    assert cfg.emits.agent == ""
    assert cfg.emits.prompt_template == ""
    assert cfg.emits.pipeline is None
    assert cfg.emits.coding is not None
    assert cfg.emits.coding.goal_from == "payload.goal"
    assert cfg.emits.coding.acceptance_from == "payload.acceptance"
    assert cfg.emits.coding.base_ref == "main"


def test_coding_config_defaults_acceptance_and_base_ref() -> None:
    coding = OrchidTriggerCodingConfig(goal_from="payload.goal")
    assert coding.acceptance_from is None
    assert coding.base_ref == "main"


def test_coding_trigger_requires_goal_from() -> None:
    with pytest.raises(ValidationError, match="goal_from"):
        OrchidTriggerCodingConfig()


def test_coding_trigger_rejects_unknown_coding_keys() -> None:
    with pytest.raises(ValidationError, match="Extra inputs"):
        OrchidTriggerCodingConfig.model_validate({"goal_from": "payload.goal", "goal_to": "payload.goal"})


@pytest.mark.parametrize("expression_field", ["goal_from", "acceptance_from"])
def test_coding_trigger_rejects_invalid_jmespath_at_load(expression_field: str) -> None:
    values = {"goal_from": "payload.goal", expression_field: "payload["}
    with pytest.raises(ValidationError, match="not a valid JMESPath"):
        OrchidTriggerCodingConfig.model_validate(values)


def test_coding_trigger_rejects_blank_goal_expression() -> None:
    with pytest.raises(ValidationError, match="non-empty"):
        OrchidTriggerCodingConfig(goal_from="   ")


def test_trigger_requires_exactly_one_target_including_coding() -> None:
    with pytest.raises(ValidationError, match="exactly one of 'agent' or 'pipeline' or 'coding'"):
        OrchidTriggerEmitConfig(identity=ServiceAccountIdentity(name="bot"))
    with pytest.raises(ValidationError, match="exactly one of 'agent' or 'pipeline' or 'coding'"):
        OrchidTriggerEmitConfig(
            agent="notifications",
            prompt_template="hello",
            pipeline="weekly_digest",
            identity=ServiceAccountIdentity(name="bot"),
        )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"agent": "notifications", "prompt_template": "hello"}, "must not declare 'agent'"),
        ({"pipeline": "weekly_digest"}, "must not declare 'pipeline'"),
        ({"prompt_template": "hello"}, "must not declare 'prompt_template'"),
        ({"input": {"topic": "x"}}, "must not declare 'input'"),
        ({"input_from": "payload"}, "must not declare 'input_from'"),
        ({"persist_graph": True}, "must not declare 'persist_graph'"),
    ],
)
def test_coding_trigger_rejects_agent_and_pipeline_fields(overrides: dict, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _coding_emit(**overrides)


# ── Job spec ────────────────────────────────────────────────


def test_coding_job_spec_renders_goal_acceptance_and_base_ref() -> None:
    spec = _build_spec(
        _coding_trigger(base_ref="release/1.0"),
        signal=_signal(payload={"goal": "Fix the parser", "acceptance": ["tests pass", "ruff clean"]}),
    )
    assert spec.target == "coding"
    assert spec.coding_input == {
        "goal": "Fix the parser",
        "acceptance": ["tests pass", "ruff clean"],
        "base_ref": "release/1.0",
    }
    assert spec.coding_run_id is None


def test_coding_job_spec_defaults_acceptance_to_empty_list() -> None:
    spec = _build_spec(
        _coding_trigger(acceptance_from=None),
        signal=_signal(payload={"goal": "Add tests"}),
    )
    assert spec.coding_input == {"goal": "Add tests", "acceptance": [], "base_ref": "main"}


def test_coding_job_spec_sets_only_coding_fields() -> None:
    spec = _build_spec(
        _coding_trigger(acceptance_from=None),
        signal=_signal(payload={"goal": "Fix the parser"}),
    )
    assert spec.agent_name == ""
    assert spec.prompt == ""
    assert spec.pipeline_name is None
    assert spec.pipeline_input is None
    assert spec.persist_graph is False
    assert spec.coding_run_id is None
    assert spec.coding_input is not None


def test_coding_job_spec_acceptance_from_can_read_signal_context() -> None:
    spec = _build_spec(
        _coding_trigger(goal_from="signal.user_id", acceptance_from="payload.items[*].text"),
        signal=_signal(payload={"items": [{"text": "one"}, {"text": "two"}]}),
    )
    assert spec.coding_input == {"goal": "u-1", "acceptance": ["one", "two"], "base_ref": "main"}


def test_coding_job_spec_treats_base_ref_as_a_literal() -> None:
    spec = _build_spec(
        _coding_trigger(base_ref="{{payload.ref}}"),
        signal=_signal(payload={"goal": "Fix", "acceptance": [], "ref": "release"}),
    )
    assert spec.coding_input == {"goal": "Fix", "acceptance": [], "base_ref": "{{payload.ref}}"}


def test_coding_job_spec_accepts_an_empty_acceptance_list() -> None:
    spec = _build_spec(
        _coding_trigger(),
        signal=_signal(payload={"goal": "Fix", "acceptance": []}),
    )
    assert spec.coding_input == {"goal": "Fix", "acceptance": [], "base_ref": "main"}


@pytest.mark.parametrize("payload", [{}, {"goal": None}])
def test_coding_job_spec_unresolved_goal_raises(payload: dict) -> None:
    with pytest.raises(TriggerMatchError) as exc_info:
        _build_spec(_coding_trigger(), signal=_signal(payload=payload))
    message = str(exc_info.value)
    assert "coding-task" in message
    assert "payload.goal" in message


def test_coding_job_spec_unresolved_acceptance_raises() -> None:
    with pytest.raises(TriggerMatchError) as exc_info:
        _build_spec(_coding_trigger(), signal=_signal(payload={"goal": "Fix"}))
    message = str(exc_info.value)
    assert "coding-task" in message
    assert "payload.acceptance" in message


@pytest.mark.parametrize("goal", [42, True, ["Fix"], {"text": "Fix"}])
def test_coding_job_spec_goal_must_be_string(goal: object) -> None:
    with pytest.raises(TriggerMatchError) as exc_info:
        _build_spec(_coding_trigger(), signal=_signal(payload={"goal": goal}))
    message = str(exc_info.value)
    assert "must resolve to a string" in message
    assert "payload.goal" in message


@pytest.mark.parametrize("acceptance", ["tests pass", [1], ["ok", 2], {"test": "pass"}])
def test_coding_job_spec_acceptance_must_be_list_of_strings(acceptance: object) -> None:
    with pytest.raises(TriggerMatchError) as exc_info:
        _build_spec(
            _coding_trigger(),
            signal=_signal(payload={"goal": "Fix", "acceptance": acceptance}),
        )
    message = str(exc_info.value)
    assert "acceptance_from" in message
    assert "payload.acceptance" in message


def test_coding_job_spec_input_round_trips_as_json() -> None:
    spec = _build_spec(
        _coding_trigger(),
        signal=_signal(payload={"goal": "Résumé the parser", "acceptance": ["café tests pass"]}),
    )
    assert spec.coding_input is not None
    assert json.loads(json.dumps(spec.coding_input, ensure_ascii=False)) == spec.coding_input


def test_coding_job_spec_rejects_nul_in_goal() -> None:
    with pytest.raises(TriggerMatchError, match="not JSON-serializable"):
        _build_spec(
            _coding_trigger(acceptance_from=None),
            signal=_signal(payload={"goal": "Fix\x00it"}),
        )


def test_agent_job_spec_has_no_coding_input() -> None:
    reg = build_registry_from_config([_agent_trigger()], known_agents={"notifications"})
    trigger = reg.get("agent-task")
    assert trigger is not None
    spec = trigger.build_job_spec(_signal(signal_type="demo.event"))
    assert spec.target == "agent"
    assert spec.coding_input is None
    assert spec.coding_run_id is None


def test_pipeline_job_spec_has_no_coding_input() -> None:
    reg = build_registry_from_config(
        [_pipeline_trigger()],
        known_agents=set(),
        known_pipelines={"weekly_digest"},
    )
    trigger = reg.get("pipeline-task")
    assert trigger is not None
    spec = trigger.build_job_spec(_signal(payload={"topic": "release notes"}, signal_type="pipeline.requested"))
    assert spec.target == "pipeline"
    assert spec.coding_input is None
    assert spec.coding_run_id is None


# ── Boot ────────────────────────────────────────────────────


class _StubJobRunner(OrchidJobRunner):
    def __init__(self) -> None:
        self.calls: list[object] = []

    async def run(self, run: JobRun, *, auth: object) -> None:
        self.calls.append(auth)
        run.status = JobStatus.SUCCEEDED
        run.result = {"target": run.spec.target}


class _StubPipelineRunner:
    async def run(self, name, input, **kwargs) -> dict:
        return {"status": "succeeded", "pipeline": name}


def _events_config(*triggers: OrchidTriggerConfig) -> OrchidEventsConfig:
    return OrchidEventsConfig(
        enabled=True,
        processors=[
            OrchidProcessorConfig(
                class_path="orchid_ai.events.processors.asyncio_pool.AsyncioWorkerPoolProcessor",
                poll_interval_ms=10_000,
                drain_timeout_seconds=0.1,
            )
        ],
        triggers=list(triggers),
    )


async def test_start_events_rejects_coding_trigger_without_a_coding_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    storage_builder = AsyncMock()
    monkeypatch.setattr("orchid_ai.events.bootstrap._build_storage", storage_builder)

    with pytest.raises(TriggerRegistrationError) as exc_info:
        await start_events(
            events_config=_events_config(_coding_trigger()),
            chat_storage=None,
            identity_resolver=None,
            session_warmer=None,
            known_agents=set(),
        )

    message = str(exc_info.value)
    assert "coding-task" in message
    assert "'coding' job runner" in message
    assert "extra_job_runners" in message
    storage_builder.assert_not_awaited()


async def test_start_events_accepts_coding_trigger_with_a_coding_runner() -> None:
    coding = _StubJobRunner()
    runtime = await start_events(
        events_config=_events_config(_coding_trigger(acceptance_from=None)),
        chat_storage=None,
        identity_resolver=None,
        session_warmer=None,
        known_agents=set(),
        extra_job_runners={"coding": coding},
    )
    try:
        assert runtime.trigger_registry is not None
        trigger = runtime.trigger_registry.get("coding-task")
        assert trigger is not None
        spec = trigger.build_job_spec(_signal(payload={"goal": "Fix the parser"}))
        assert spec.target == "coding"
        assert spec.coding_input == {"goal": "Fix the parser", "acceptance": [], "base_ref": "main"}
    finally:
        await stop_events(runtime)


async def test_agent_only_config_boots_without_a_coding_runner() -> None:
    runtime = await start_events(
        events_config=_events_config(_agent_trigger()),
        chat_storage=None,
        identity_resolver=None,
        session_warmer=None,
        known_agents={"notifications"},
    )
    try:
        assert runtime.trigger_registry is not None
        assert runtime.trigger_registry.get("agent-task") is not None
    finally:
        await stop_events(runtime)


async def test_pipeline_only_config_boots_without_a_coding_runner() -> None:
    runtime = await start_events(
        events_config=_events_config(_pipeline_trigger()),
        chat_storage=None,
        identity_resolver=None,
        session_warmer=None,
        known_agents=set(),
        known_pipelines={"weekly_digest"},
        pipeline_runner=_StubPipelineRunner(),
    )
    try:
        assert runtime.trigger_registry is not None
        assert runtime.trigger_registry.get("pipeline-task") is not None
    finally:
        await stop_events(runtime)
