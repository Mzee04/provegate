import json
from fractions import Fraction
from pathlib import Path

import pytest

from provegate import (
    AlphaBudget,
    CandidateRegistry,
    GateRules,
    ReplayBuffer,
    check,
    check_vintages,
    classify_reason,
    diagnose,
    filter_training_pairs,
    keep_training_pair,
    mix_replay,
    one_row_check,
    summarize_failures,
)
from provegate.cli import main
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


def test_classify_wrong_rows_vs_never_ran():
    assert classify_reason("sql_error", passed=False) == "never_ran"
    assert classify_reason("timeout", passed=False) == "never_ran"
    assert classify_reason("no_sql", passed=False) == "never_ran"
    assert classify_reason("wrong_result", passed=False) == "wrong_rows"
    assert classify_reason("empty", passed=False) == "wrong_rows"
    assert classify_reason("ok", passed=True) == "ok"
    assert classify_reason(None, passed=False) == "unknown"


def test_summarize_failures_splits_never_ran_and_wrong_rows():
    rows = [
        {**case("a", "mom", True, False), "candidate_reason": "sql_error"},
        {**case("b", "mom", True, False), "candidate_reason": "wrong_result"},
        {**case("c", "mom", True, True), "candidate_reason": "ok"},
        {**case("d", "rank", False, False), "current_reason": "timeout", "candidate_reason": "wrong_rows"},
    ]
    summary = summarize_failures(rows)
    assert summary.candidate_never_ran == 1
    assert summary.candidate_wrong_rows == 2
    families = {row["family"]: row for row in summary.per_family}
    assert families["mom"]["never_ran"] == 1
    assert families["mom"]["wrong_rows"] == 1


def test_one_row_check_keeps_only_surviving_fixes():
    assert keep_training_pair(original_passed=True, perturbed_passed=True) is True
    assert keep_training_pair(original_passed=True, perturbed_passed=False) is False
    dropped = one_row_check(original_passed=True, perturbed_passed=False, pair_id="m1")
    assert dropped.keep is False
    assert "one row changed" in dropped.reason
    kept = one_row_check(
        original_rows=[(1, "a")],
        original_gold=[(1, "a")],
        perturbed_rows=[(2, "b")],
        perturbed_gold=[(2, "b")],
        pair_id="m2",
    )
    assert kept.keep is True
    rows, checks = filter_training_pairs([
        {"pair_id": "keep", "original_passed": True, "perturbed_passed": True, "sql": "select 1"},
        {"pair_id": "drop", "original_passed": True, "perturbed_passed": False, "sql": "select 2"},
        {"pair_id": "csv", "original_passed": "true", "perturbed_passed": "false", "sql": "select 3"},
    ])
    assert [r["pair_id"] for r in rows] == ["keep"]
    assert [c.keep for c in checks] == [True, False, False]


def test_replay_mix_is_about_half_passes_and_half_fixes():
    fixes = [{"id": f"f{i}", "kind": "fix"} for i in range(40)]
    passes = [{"id": f"p{i}", "kind": "pass"} for i in range(40)]
    mix = mix_replay(fixes, passes, pass_share=0.5, seed=0)
    assert mix.n_fixes == 40
    assert mix.n_passes == 40
    assert mix.pass_share == 0.5
    assert len(mix.rows) == 80
    buf = ReplayBuffer()
    buf.extend_fixes(fixes)
    buf.extend_passes(passes[:10])
    short = buf.mix(pass_share=0.5, seed=1)
    assert short.n_passes == 10
    assert short.n_fixes == 40
    assert short.notes


def test_alpha_budget_is_a_quarter_for_four_looks():
    budget = AlphaBudget(alpha=0.05, max_looks=4)
    assert budget.per_look() == pytest.approx(0.0125)
    assert budget.alpha_for_attempt(1) == pytest.approx(0.0125)
    assert budget.remaining_looks(3) == 1
    with pytest.raises(ValueError, match="past"):
        budget.alpha_for_attempt(5)


def test_attempt_uses_spent_alpha_and_exhausted_budget_cannot_promote():
    rows = _promote_rows()
    loose = check(rows)
    assert loose.decision == "PROMOTE"
    first = check(rows, attempt=1)
    assert first.alpha_used == pytest.approx(0.0125)
    # 12 wins, 0 losses: p = 2/4096 ≈ 0.00049, still under 0.0125
    assert first.decision == "PROMOTE"
    spent = check(rows, attempt=5)
    assert spent.decision != "PROMOTE"
    assert any("alpha budget" in r for r in spent.reasons)

    thirds = check(rows, attempt=1, budget=AlphaBudget(alpha=0.05, max_looks=3))
    assert thirds.rules.alpha_fraction() == Fraction(1, 60)
    assert thirds.decision == "PROMOTE"


def test_family_floor_blocks_collapsed_family_despite_overall_mcnemar():
    rows = []
    # Lose all 13 right answers in one family.
    for i in range(13):
        rows.append(case(f"c{i}", "collapsed", True, False, split="heldout"))
    # Win 27 elsewhere.
    for i in range(27):
        rows.append(case(f"w{i}", "other", False, True, split="heldout"))
    # Remaining both-pass cases to n=94.
    for i in range(54):
        rows.append(case(f"p{i}", "other", True, True, split="heldout"))
    for i in range(20):
        rows.append(case(f"u{i}", "never", True, True, split="unseen"))
    # Old overall rules would promote: gain 14/94, 27 wins vs 13 losses.
    decision = check(rows, rules=GateRules(family_margin=1.0))
    assert decision.heldout.wins == 27
    assert decision.heldout.losses == 13
    assert decision.heldout.p_value < 0.05
    assert (decision.heldout.candidate_pass - decision.heldout.current_pass) / 94 >= 0.03
    assert decision.decision == "PROMOTE"
    blocked = check(rows)
    assert blocked.decision == "REJECT"
    assert "collapsed" in blocked.family_floor_failures
    assert any("per-family floor failed" in r for r in blocked.reasons)


def test_never_trained_control_regression_is_surfaced_when_pool_holds():
    rows = _promote_rows()
    # Replace the 20 unseen all-pass cases with a large stable family plus a
    # collapsed control family whose pooled drop stays within 5/100.
    rows = [r for r in rows if r.get("split") != "unseen"]
    for i in range(100):
        rows.append(case(f"d{i}", "distinct_products", True, True, split="unseen"))
    for i in range(5):
        rows.append(case(f"b{i}", "busiest_weekday", True, False, split="unseen"))
    decision = check(rows, never_trained_families=["distinct_products", "busiest_weekday"])
    assert decision.unseen is not None
    drop = (decision.unseen.current_pass - decision.unseen.candidate_pass) / decision.unseen.n
    assert drop < 0.05
    assert decision.decision == "REJECT"
    families = {row["family"] for row in decision.control_regressions}
    assert "busiest_weekday" in families
    assert any("never-trained control family busiest_weekday" in r for r in decision.reasons)


def test_same_wrong_answer_flags_inverted_policy():
    rows = []
    for i in range(8):
        rows.append({
            **case(f"m{i}", "category_mom", True, False, split="heldout"),
            "current_answer": f"gold-{i}",
            "candidate_answer": "SELECT 0",
            "candidate_reason": "wrong_result",
            "current_reason": "ok",
        })
    for i in range(8):
        rows.append({
            **case(f"b{i}", "category_mom", False, False, split="heldout"),
            "current_answer": f"diffuse-{i}",
            "candidate_answer": "SELECT 0",
            "candidate_reason": "wrong_result",
            "current_reason": "wrong_result",
        })
    for i in range(20):
        rows.append(case(f"o{i}", "other", True, True, split="heldout"))
    diag = diagnose(rows)
    mom = next(f for f in diag.families if f.family == "category_mom")
    assert mom.collapsed is True
    assert mom.same_wrong_answer is True
    assert mom.inverted_policy is True
    assert mom.pattern == "taught_contradiction"
    assert "category_mom" in diag.inverted_policies


def test_registry_links_rejected_candidate_to_training_rows(tmp_path):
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
    decision = check(rows, candidate_name="molt")
    assert decision.decision == "REJECT"
    registry = CandidateRegistry()
    row = registry.record(
        decision,
        candidate_id="run-1",
        training_row_ids=["m1", "m2", "m3"],
        run_id="34b03471",
        evaluator_version="0.2.0",
        exam_id="heldout-v1",
        attempt=1,
    )
    assert row.decision == "REJECT"
    assert registry.seen_training_set(["m3", "m1", "m2"]) is row
    comma = CandidateRegistry()
    comma.record(decision, candidate_id="comma", training_row_ids=["a,b", "c"])
    assert comma.seen_training_set(["a", "b,c"]) is None
    assert comma.seen_training_set(["c", "a,b"]) is not None
    path = tmp_path / "registry.json"
    registry.save(path)
    loaded = CandidateRegistry.load(path)
    assert loaded.rejected()[0].training_fingerprint == row.training_fingerprint
    assert loaded.rejected()[0].run_id == "34b03471"


def _split_promote(prefix):
    rows = []
    for i in range(12):
        rows.append(case(f"{prefix}w{i}", "held", False, True, split="heldout"))
    for i in range(50):
        rows.append(case(f"{prefix}p{i}", "held", True, True, split="heldout"))
    for i in range(20):
        rows.append(case(f"{prefix}u{i}", "never", True, True, split="unseen"))
    return rows


def test_dual_holdout_rejects_overfit_to_rotation():
    fresh = _split_promote("f")
    vintage = []
    i = 0
    for _ in range(13):
        vintage.append(case(f"v{i}", "held", True, True)); i += 1
    for _ in range(44):
        vintage.append(case(f"v{i}", "held", True, False)); i += 1
    for _ in range(12):
        vintage.append(case(f"v{i}", "held", False, True)); i += 1
    for _ in range(25):
        vintage.append(case(f"v{i}", "held", False, False)); i += 1
    dual = check_vintages(fresh, vintage, exam_id="fresh-2", vintage_id="vintage-1", vintage_size=94)
    assert dual.fresh.decision == "PROMOTE"
    assert dual.vintage.decision == "REJECT"
    assert dual.overfit_to_rotation is True
    assert dual.decision == "REJECT"
    assert "overfit to the rotation" in " ".join(dual.reasons)


def test_dual_holdout_requires_fixed_vintage_size():
    with pytest.raises(Exception, match="fixed size"):
        check_vintages(_split_promote("f"), _split_promote("v"), vintage_size=10)


def test_dual_holdout_promotes_when_vintage_is_inconclusive():
    vintage = []
    vintage.append(case("vw0", "held", False, True, split="heldout"))
    for i in range(60):
        vintage.append(case(f"vp{i}", "held", True, True, split="heldout"))
    for i in range(20):
        vintage.append(case(f"vu{i}", "never", True, True, split="unseen"))
    dual = check_vintages(_split_promote("f"), vintage)
    assert dual.fresh.decision == "PROMOTE"
    assert dual.vintage.decision == "INCONCLUSIVE"
    assert dual.decision == "PROMOTE"
    assert dual.overfit_to_rotation is False


def test_cli_family_margin_and_json_include_diagnostics(tmp_path, capsys):
    path = tmp_path / "results.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in _promote_rows()), encoding="utf-8")
    code = main(["check", str(path), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["decision"] == "PROMOTE"
    assert "failure_summary" in payload
    assert payload["rules"]["family_margin"] == 0.20
