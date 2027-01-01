import random

import pytest

from provegate import GateRules, RollbackMonitor, check, format_p_value
from provegate.stats import SPRT
from provegate.types import format_p_value as format_p_value_types
from provegate.utils import mix_replay
from tests.helpers import case


def _promote_rows():
    rows = []
    for i in range(12):
        rows.append(case(f"w{i}", "held", False, True, split="heldout"))
    for i in range(50):
        rows.append(case(f"p{i}", "held", True, True, split="heldout"))
    for i in range(20):
        rows.append(case(f"u{i}", "never", True, True, split="unseen"))
    return rows


def _loss_rows(reason):
    rows = []
    for i in range(70):
        rows.append(case(f"p{i}", "held", True, True, split="heldout"))
    for i in range(12):
        rows.append({
            **case(f"f{i}", "held", True, False, split="heldout"),
            "candidate_reason": reason,
        })
    for i in range(20):
        rows.append(case(f"u{i}", "never", True, True, split="unseen"))
    return rows


def test_model_side_failures_stay_scored_losses():
    for reason in ("sql_error", "timeout", "no_sql", "unsafe"):
        decision = check(_loss_rows(reason))
        assert decision.n_errored == 0
        assert decision.heldout.losses == 12
        assert decision.heldout.n == 82
        assert decision.decision == "REJECT"


def test_sql_error_cannot_dodge_a_wrong_result_reject():
    sql = check(_loss_rows("sql_error"))
    wrong = check(_loss_rows("wrong_result"))
    assert sql.decision == wrong.decision == "REJECT"
    assert sql.heldout.losses == wrong.heldout.losses == 12
    assert sql.n_errored == wrong.n_errored == 0


def test_infrastructure_failures_are_errored():
    rows = _promote_rows()
    rows.append({
        **case("api", "held", True, False, split="heldout"),
        "candidate_reason": "rate_limit",
    })
    decision = check(rows)
    assert decision.n_errored == 1
    assert decision.heldout.losses == 0
    assert decision.decision == "PROMOTE"


def test_family_floor_helper_defaults_to_min_family_size_five():
    from provegate.diagnose import family_floor_failures
    from provegate.types import FamilyStats

    tiny = FamilyStats(
        family="tiny",
        split="heldout",
        n=1,
        current_pass=1,
        candidate_pass=0,
        wins=0,
        losses=1,
        current_rate=1.0,
        candidate_rate=0.0,
        delta=-1.0,
        delta_exact="-1/1",
    )
    assert family_floor_failures([tiny], margin=0.20) == []
    assert family_floor_failures([tiny], margin=0.20, min_family_size=1) == [tiny]


def test_errored_cases_are_not_counted_as_losses():
    rows = _promote_rows()
    rows.append({
        **case("err", "held", True, False, split="heldout"),
        "candidate_reason": "api_error",
    })
    decision = check(rows)
    assert decision.n_errored == 1
    assert decision.heldout.losses == 0
    assert decision.heldout.n == 62
    assert decision.decision == "PROMOTE"
    assert any("errored" in r for r in decision.reasons)


def test_explicit_errored_outcome_is_excluded():
    rows = _promote_rows()
    rows.append({
        "case_id": "api",
        "family": "held",
        "current_passed": True,
        "candidate_outcome": "errored",
        "split": "heldout",
    })
    decision = check(rows)
    assert decision.heldout.errored == 1
    assert decision.heldout.losses == 0
    assert decision.decision == "PROMOTE"


def test_high_error_share_is_inconclusive():
    rows = _promote_rows()
    for i in range(8):
        rows.append({
            **case(f"e{i}", "held", True, False, split="heldout"),
            "candidate_errored": True,
        })
    decision = check(rows)
    assert decision.n_errored == 8
    assert decision.decision == "INCONCLUSIVE"
    assert any("will not decide" in r for r in decision.reasons)


def test_one_question_family_cannot_veto():
    rows = []
    for i in range(60):
        rows.append(case(f"w{i}", "bulk", False, True, split="heldout"))
    for i in range(40):
        rows.append(case(f"p{i}", "bulk", True, True, split="heldout"))
    rows.append(case("solo", "tiny", True, False, split="heldout"))
    for i in range(20):
        rows.append(case(f"u{i}", "never", True, True, split="unseen"))
    decision = check(rows)
    assert decision.heldout.wins == 60
    assert decision.heldout.losses == 1
    assert decision.decision == "PROMOTE"
    assert "tiny" not in decision.family_floor_failures

    veto = check(rows, rules=GateRules(min_family_size=1))
    assert veto.decision == "REJECT"
    assert "tiny" in veto.family_floor_failures


def test_same_model_three_case_never_trained_swing_is_noise():
    rows = []
    for i in range(12):
        rows.append(case(f"w{i}", "held", False, True, split="heldout"))
    for i in range(50):
        rows.append(case(f"p{i}", "held", True, True, split="heldout"))
    for i in range(45):
        rows.append(case(f"u{i}", "never", True, i >= 3, split="unseen"))
    decision = check(rows)
    assert decision.unseen is not None
    assert decision.unseen.current_pass == 45
    assert decision.unseen.candidate_pass == 42
    assert decision.decision == "PROMOTE"
    assert any("within the" in r and "3/45" in r for r in decision.reasons)


def test_never_trained_drop_past_noise_still_rejects():
    rows = []
    for i in range(12):
        rows.append(case(f"w{i}", "held", False, True, split="heldout"))
    for i in range(50):
        rows.append(case(f"p{i}", "held", True, True, split="heldout"))
    for i in range(45):
        rows.append(case(f"u{i}", "never", True, i >= 5, split="unseen"))
    decision = check(rows)
    assert decision.decision == "REJECT"
    assert any("5/45" in r and "past the" in r for r in decision.reasons)


def test_family_margin_default_matches_molt():
    assert GateRules().family_margin == 0.20
    assert "Defaults match Molt's live gate" in GateRules.__doc__


def test_readable_p_value_format():
    assert format_p_value(2.0876568218419767e-05) == "0.00002"
    assert format_p_value_types(1.0) == "1"
    rows = []
    i = 0
    for _ in range(13):
        rows.append(case(f"c{i}", "held", True, True)); i += 1
    for _ in range(44):
        rows.append(case(f"c{i}", "held", True, False)); i += 1
    for _ in range(12):
        rows.append(case(f"c{i}", "held", False, True)); i += 1
    for _ in range(25):
        rows.append(case(f"c{i}", "held", False, False)); i += 1
    decision = check(rows)
    assert "p = 0.00002" in decision.report
    assert "376078819397/18014398509481984" not in decision.report
    assert decision.heldout.p_exact == "376078819397/18014398509481984"


def test_replay_helpers_live_in_utils():
    mix = mix_replay([{"id": "f1"}], [{"id": "p1"}], pass_share=0.5, seed=0)
    assert mix.n_fixes == 1
    from provegate import mix_replay as top_level_mix
    assert top_level_mix is mix_replay


def _promote_decision():
    decision = check(_promote_rows())
    assert decision.decision == "PROMOTE"
    return decision


def test_rollback_long_run_false_alarm_stays_controlled():
    decision = _promote_decision()
    p0 = RollbackMonitor.from_decision(decision).sprt.p0
    alarms = 0
    runs = 200
    for seed in range(runs):
        rng = random.Random(seed)
        monitor = RollbackMonitor.from_decision(decision)
        for _ in range(5000):
            if monitor.update(rng.random() < p0) == "rollback":
                alarms += 1
                break
    # Uncontrolled restarts rolled this back in most 5,000-request runs.
    # Alpha spending keeps the long-run false rollback rate near the SPRT alpha.
    assert alarms / runs < 0.12


def test_sprt_restart_spends_alpha():
    t = SPRT(0.10, 0.20, alpha=0.05, beta=0.10)
    first_alpha = t.round_alpha
    states = [t.update(False) for _ in range(80)]
    assert "holding" in states
    assert t.accepted_rounds >= 1
    assert t.round_alpha < first_alpha
