from __future__ import annotations

from drugtrace.models import RunStatus

TRANSITIONS: dict[RunStatus, frozenset[RunStatus]] = {
    RunStatus.CREATED: frozenset({RunStatus.PLANNING, RunStatus.CANCELLED, RunStatus.FAILED}),
    RunStatus.PLANNING: frozenset({RunStatus.RETRIEVING, RunStatus.CANCELLED, RunStatus.FAILED}),
    RunStatus.RETRIEVING: frozenset({RunStatus.NORMALIZING, RunStatus.CANCELLED, RunStatus.FAILED}),
    RunStatus.NORMALIZING: frozenset({RunStatus.INDEXING, RunStatus.CANCELLED, RunStatus.FAILED}),
    RunStatus.INDEXING: frozenset({RunStatus.SYNTHESIZING, RunStatus.CANCELLED, RunStatus.FAILED}),
    RunStatus.SYNTHESIZING: frozenset({RunStatus.REVIEWING, RunStatus.CANCELLED, RunStatus.FAILED}),
    RunStatus.REVIEWING: frozenset({RunStatus.VALIDATING, RunStatus.CANCELLED, RunStatus.FAILED}),
    RunStatus.VALIDATING: frozenset(
        {RunStatus.WAITING_APPROVAL, RunStatus.COMPLETED, RunStatus.CANCELLED, RunStatus.FAILED}
    ),
    RunStatus.WAITING_APPROVAL: frozenset(
        {RunStatus.RETRIEVING, RunStatus.COMPLETED, RunStatus.CANCELLED, RunStatus.FAILED}
    ),
    RunStatus.COMPLETED: frozenset(),
    RunStatus.FAILED: frozenset(),
    RunStatus.CANCELLED: frozenset(),
}

FAKE_PIPELINE: dict[RunStatus, RunStatus] = {
    RunStatus.CREATED: RunStatus.PLANNING,
    RunStatus.PLANNING: RunStatus.RETRIEVING,
    RunStatus.RETRIEVING: RunStatus.NORMALIZING,
    RunStatus.NORMALIZING: RunStatus.INDEXING,
    RunStatus.INDEXING: RunStatus.SYNTHESIZING,
    RunStatus.SYNTHESIZING: RunStatus.REVIEWING,
    RunStatus.REVIEWING: RunStatus.VALIDATING,
    RunStatus.VALIDATING: RunStatus.COMPLETED,
}


class InvalidTransition(ValueError):
    pass


def assert_transition(current: RunStatus, target: RunStatus) -> None:
    if target not in TRANSITIONS[current]:
        raise InvalidTransition(f"invalid run transition: {current} -> {target}")


def next_fake_status(current: RunStatus) -> RunStatus:
    try:
        target = FAKE_PIPELINE[current]
    except KeyError as exc:
        raise InvalidTransition(f"fake pipeline cannot advance terminal state {current}") from exc
    assert_transition(current, target)
    return target
