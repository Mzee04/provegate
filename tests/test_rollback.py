import random

import pytest

from provegate import RollbackMonitor, check
from tests.helpers import case


def _promote_decision():
    rows = []
    for i in range(12):
        rows.append(case(f"w{i}", "held", False, True, split="heldout"))
    for i in range(50):
        rows.append(case(f"p{i}", "held", True, True, split="heldout"))
    for i in range(20):
        rows.append(case(f"u{i}", "never", True, True, split="unseen"))
    decision = check(rows)
    assert decision.decision == "PROMOTE"
    return decision


def test_rollback_starts_only_after_promote():
    rows = [case("a", "held", True, False), case("b", "held", True, False)]
    decision = check(rows)
    assert decision.decision != "PROMOTE"
    with pytest.raises(ValueError, match="PROMOTE"):
        RollbackMonitor.from_decision(decision)


def test_rollback_uses_wilson_lower_bound():
    decision = _promote_decision()
    monitor = RollbackMonitor.from_decision(decision)
    expected_p0 = min(0.9, max(0.02, 1 - decision.heldout.candidate_ci[0]))
    assert monitor.sprt.p0 == expected_p0
    assert monitor.sprt.p1 == min(0.97, expected_p0 + 0.10)
    assert monitor.sprt.alpha == 0.02


def test_rollback_when_live_failures_climb():
    decision = _promote_decision()
    monitor = RollbackMonitor.from_decision(decision)
    rng = random.Random(1)
    state = None
    for _ in range(400):
        state = monitor.update(rng.random() < 0.80)
        if state == "rollback":
            break
    assert state == "rollback"
