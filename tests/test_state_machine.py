from __future__ import annotations

import pytest

from drugtrace.models import RunStatus
from drugtrace.state_machine import InvalidTransition, assert_transition, next_fake_status


def test_expected_transition_is_allowed() -> None:
    assert_transition(RunStatus.CREATED, RunStatus.PLANNING)
    assert next_fake_status(RunStatus.VALIDATING) == RunStatus.COMPLETED


def test_terminal_transition_is_rejected() -> None:
    with pytest.raises(InvalidTransition):
        assert_transition(RunStatus.COMPLETED, RunStatus.PLANNING)
