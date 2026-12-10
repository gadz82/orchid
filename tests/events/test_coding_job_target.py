"""Coding job target and injected extra job runners.

The library must be able to *describe* a coding job and accept a runner for it
without importing the package that implements the runner.  These tests pin the
additive contract: defaults keep old specs and stored rows on the agent target,
an injected ``coding`` runner receives the job, unknown targets still fail
terminally, and built-in targets cannot be replaced.
"""

from __future__ import annotations

import datetime as _dt
import uuid as _uuid
from unittest.mock import AsyncMock

import pytest

from orchid_ai.config.schema_events import OrchidEventsConfig, OrchidProcessorConfig
from orchid_ai.core.events.errors import JobRunnerError, TriggerRegistrationError
from orchid_ai.core.events.job import JobRun, JobSpec, JobStatus
from orchid_ai.core.events.runner import OrchidJobRunner
from orchid_ai.events.bootstrap import _build_runner, start_events, stop_events
from orchid_ai.events.runners.dispatch_runner import DispatchJobRunner


def _spec(**overrides: object) -> JobSpec:
    values: dict[str, object] = {
        "trigger_id": "t1",
        "signal_id": _uuid.uuid4(),
        "agent_name": "notifications",
        "prompt": "hello",
        "identity_claim": {"mode": "service_account", "name": "bot"},
        "correlation_id": None,
        "parallelism_key": "sa:t:bot",
    }
    values.update(overrides)
    return JobSpec(**values)


def _run(*, target: str = "agent", **spec_overrides: object) -> JobRun:
    spec_values: dict[str, object] = {"target": target}
    if target != "agent":
        spec_values["agent_name"] = ""
        spec_values["prompt"] = ""
    spec_values.update(spec_overrides)
    now = _dt.datetime.now(tz=_dt.UTC)
    return JobRun(
        run_id=_uuid.uuid4(),
        spec=_spec(**spec_values),
        attempt_number=1,
        status=JobStatus.RUNNING,
        queued_at=now,
        started_at=now,
    )


class _StubJobRunner(OrchidJobRunner):
    def __init__(self) -> None:
        self.calls: list[object] = []

    async def run(self, run: JobRun, *, auth: object) -> None:
        self.calls.append(auth)
        run.result = {"target": run.spec.target}
        run.status = JobStatus.SUCCEEDED
        run.finished_at = _dt.datetime.now(tz=_dt.UTC)


class _StubPipelineRunner:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    async def run(self, name, input, **kwargs) -> dict:
        self.calls.append({"name": name, "input": input, **kwargs})
        return {"final_response": "pipeline done", "status": "succeeded"}


def test_job_spec_defaults_to_agent_target_and_no_coding_fields() -> None:
    spec = _spec()

    assert spec.target == "agent"
    assert spec.coding_input is None
    assert spec.coding_run_id is None


def test_old_serialized_shape_constructs_with_agent_target_and_no_coding_fields() -> None:
    legacy_row = {
        "trigger_id": "legacy",
        "signal_id": _uuid.uuid4(),
        "agent_name": "notifications",
        "prompt": "hello",
        "identity_claim": {"mode": "service_account", "name": "bot"},
        "correlation_id": None,
        "parallelism_key": "sa:t:bot",
        "visibility": "admin",
        "visibility_user_id": None,
        "chat_binding": None,
        "proactive_chat": False,
        "pipeline_name": None,
        "pipeline_input": None,
        "persist_graph": False,
    }

    spec = JobSpec(**legacy_row)

    assert spec.target == "agent"
    assert spec.coding_input is None
    assert spec.coding_run_id is None


async def test_coding_target_routes_to_the_registered_stub_runner() -> None:
    agent = _StubJobRunner()
    pipeline = _StubJobRunner()
    coding = _StubJobRunner()
    dispatcher = DispatchJobRunner(runners={"agent": agent, "pipeline": pipeline, "coding": coding})

    coding_input = {"goal": "Fix the parser", "acceptance": ["tests pass"]}
    run = _run(target="coding", coding_input=coding_input, coding_run_id="cr-42")
    auth = object()

    await dispatcher.run(run, auth=auth)

    assert run.spec.coding_input == coding_input
    assert run.spec.coding_run_id == "cr-42"
    assert coding.calls == [auth]
    assert agent.calls == []
    assert pipeline.calls == []
    assert run.status == JobStatus.SUCCEEDED
    assert run.result == {"target": "coding"}


async def test_unknown_target_still_fails_terminally() -> None:
    dispatcher = DispatchJobRunner(runners={"agent": _StubJobRunner()})
    run = _run(target="coding", coding_input={"goal": "Anything"})

    with pytest.raises(JobRunnerError) as exc_info:
        await dispatcher.run(run, auth=object())

    assert exc_info.value.retryable is False
    assert "unknown job target 'coding'" in str(exc_info.value)
    assert run.status == JobStatus.FAILED
    assert run.finished_at is not None


async def test_coding_only_extra_runner_builds_the_dispatch_runner() -> None:
    coding = _StubJobRunner()
    runner = _build_runner(chat_storage=None, extra_job_runners={"coding": coding})
    assert isinstance(runner, DispatchJobRunner)
    auth = object()

    coding_run = _run(target="coding", coding_input={"goal": "Add tests"})
    await runner.run(coding_run, auth=auth)

    assert coding.calls == [auth]
    assert coding_run.status == JobStatus.SUCCEEDED
    assert coding_run.result == {"target": "coding"}

    agent_run = _run()
    await runner.run(agent_run, auth=auth)

    assert agent_run.status == JobStatus.SUCCEEDED
    assert agent_run.result is not None
    assert "[bloom-default-invoker]" in agent_run.result["final_response"]


async def test_extra_runner_adds_a_target_without_changing_agent_or_pipeline() -> None:
    coding = _StubJobRunner()
    pipeline = _StubPipelineRunner()
    runner = _build_runner(
        chat_storage=None,
        pipeline_runner=pipeline,
        extra_job_runners={"coding": coding},
    )
    assert isinstance(runner, DispatchJobRunner)
    auth = object()

    coding_run = _run(target="coding", coding_input={"goal": "Add tests"}, coding_run_id="cr-1")
    await runner.run(coding_run, auth=auth)

    assert coding.calls == [auth]
    assert coding_run.result == {"target": "coding"}

    agent_run = _run()
    await runner.run(agent_run, auth=auth)

    assert agent_run.status == JobStatus.SUCCEEDED
    assert agent_run.result is not None
    assert "[bloom-default-invoker]" in agent_run.result["final_response"]

    pipeline_run = _run(target="pipeline", pipeline_name="weekly_digest", pipeline_input={"topic": "x"})
    await runner.run(pipeline_run, auth=auth)

    assert pipeline_run.status == JobStatus.SUCCEEDED
    assert pipeline.calls[0]["name"] == "weekly_digest"
    assert pipeline.calls[0]["mode"] == "bloom"


@pytest.mark.parametrize(
    ("target", "reason"),
    [
        ("agent", "already registered"),
        ("pipeline", "reserved target name"),
    ],
)
def test_extra_runner_cannot_use_a_reserved_target(target: str, reason: str) -> None:
    with pytest.raises(TriggerRegistrationError) as exc_info:
        _build_runner(chat_storage=None, extra_job_runners={target: _StubJobRunner()})

    message = str(exc_info.value)
    assert f"cannot use target {target!r}" in message
    assert reason in message


def test_extra_runner_cannot_replace_a_registered_pipeline_runner() -> None:
    with pytest.raises(TriggerRegistrationError, match="already registered"):
        _build_runner(
            chat_storage=None,
            pipeline_runner=_StubPipelineRunner(),
            extra_job_runners={"pipeline": _StubJobRunner()},
        )


@pytest.mark.parametrize(
    ("target", "supply_pipeline_runner", "reason"),
    [
        ("agent", False, "already registered"),
        ("pipeline", False, "reserved target name"),
        ("pipeline", True, "already registered"),
    ],
)
async def test_start_events_rejects_a_duplicate_extra_runner_before_storage(
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    supply_pipeline_runner: bool,
    reason: str,
) -> None:
    storage_builder = AsyncMock()
    monkeypatch.setattr("orchid_ai.events.bootstrap._build_storage", storage_builder)
    config = OrchidEventsConfig(
        enabled=True,
        processors=[
            OrchidProcessorConfig(
                class_path="orchid_ai.events.processors.asyncio_pool.AsyncioWorkerPoolProcessor",
                poll_interval_ms=10_000,
                drain_timeout_seconds=0.1,
            )
        ],
    )

    with pytest.raises(TriggerRegistrationError) as exc_info:
        await start_events(
            events_config=config,
            chat_storage=None,
            identity_resolver=None,
            session_warmer=None,
            known_agents=set(),
            pipeline_runner=_StubPipelineRunner() if supply_pipeline_runner else None,
            extra_job_runners={target: _StubJobRunner()},
        )

    message = str(exc_info.value)
    assert f"cannot use target {target!r}" in message
    assert reason in message
    storage_builder.assert_not_awaited()


async def test_start_events_accepts_a_valid_coding_extra_runner() -> None:
    coding = _StubJobRunner()
    config = OrchidEventsConfig(
        enabled=True,
        processors=[
            OrchidProcessorConfig(
                class_path="orchid_ai.events.processors.asyncio_pool.AsyncioWorkerPoolProcessor",
                poll_interval_ms=10_000,
                drain_timeout_seconds=0.1,
            )
        ],
    )

    runtime = await start_events(
        events_config=config,
        chat_storage=None,
        identity_resolver=None,
        session_warmer=None,
        known_agents=set(),
        extra_job_runners={"coding": coding},
    )
    try:
        runner = runtime.processor._job_runner
        assert isinstance(runner, DispatchJobRunner)

        coding_run = _run(target="coding", coding_input={"goal": "Add tests"})
        await runner.run(coding_run, auth=object())

        assert coding.calls != []
        assert coding_run.status == JobStatus.SUCCEEDED
        assert coding_run.result == {"target": "coding"}

        agent_run = _run()
        await runner.run(agent_run, auth=object())

        assert agent_run.status == JobStatus.SUCCEEDED
        assert agent_run.result is not None
        assert "[bloom-default-invoker]" in agent_run.result["final_response"]
    finally:
        await stop_events(runtime)
