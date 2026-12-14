"""The coding trigger must keep the submitted run id in ``coding_input``.

P-022 renders only goal, acceptance and base ref. An async submission generates
the run id before the signal exists, so dropping it here would make the facade
return an id the Bloom runner never uses and leave the worktree orphaned under a
second identity.
"""

from __future__ import annotations

import pytest

from orchid_ai.core.events.errors import TriggerMatchError
from tests.events.test_coding_trigger import _build_spec, _coding_trigger, _signal


def test_coding_job_spec_preserves_the_submitted_run_id() -> None:
    spec = _build_spec(
        _coding_trigger(base_ref="release/1.0"),
        signal=_signal(
            payload={
                "goal": "Fix the parser",
                "acceptance": ["pytest tests -x"],
                "run_id": "run-from-the-facade",
            }
        ),
    )

    assert spec.coding_input == {
        "goal": "Fix the parser",
        "acceptance": ["pytest tests -x"],
        "base_ref": "release/1.0",
        "run_id": "run-from-the-facade",
    }
    # The id is a run identity, not a resume of an existing Bloom run.
    assert spec.coding_run_id is None


def test_coding_job_spec_omits_a_missing_run_id() -> None:
    spec = _build_spec(
        _coding_trigger(acceptance_from=None),
        signal=_signal(payload={"goal": "Add tests"}),
    )

    assert spec.coding_input == {"goal": "Add tests", "acceptance": [], "base_ref": "main"}
    assert "run_id" not in (spec.coding_input or {})


@pytest.mark.parametrize("run_id", ["", "   ", 7])
def test_coding_job_spec_rejects_a_malformed_run_id(run_id: object) -> None:
    payload: dict[str, object] = {"goal": "Fix the parser", "acceptance": [], "run_id": run_id}

    with pytest.raises(TriggerMatchError, match="run_id"):
        _build_spec(_coding_trigger(), signal=_signal(payload=payload))  # type: ignore[arg-type]
