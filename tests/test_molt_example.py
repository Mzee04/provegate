import json
from pathlib import Path

from examples.molt_real_gate import load_molt_real_cases
from provegate import check

ROOT = Path(__file__).resolve().parents[1]


def test_heldout_jsonl_matches_run_aggregates():
    path = ROOT / "examples" / "molt_real_20261229_heldout.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 94
    assert sum(1 for r in rows if r["current_passed"]) == 57
    assert sum(1 for r in rows if r["candidate_passed"]) == 25
    wins = sum(1 for r in rows if r["candidate_passed"] and not r["current_passed"])
    losses = sum(1 for r in rows if r["current_passed"] and not r["candidate_passed"])
    assert (wins, losses) == (12, 44)


def test_molt_real_gate_rejects():
    cases, meta = load_molt_real_cases()
    decision = check(
        cases,
        never_trained_families=["distinct_products", "busiest_weekday"],
        current_name=meta["incumbent"],
        candidate_name=meta["candidate"],
    )
    assert decision.decision == "REJECT"
    assert decision.heldout.n == 94
    assert decision.heldout.current_pass == 57
    assert decision.heldout.candidate_pass == 25
    assert decision.heldout.wins == 12
    assert decision.heldout.losses == 44
    assert decision.unseen is not None
    assert decision.unseen.current_pass == 45
    assert decision.unseen.candidate_pass == 40
    text = " ".join(decision.reasons)
    assert "25/94" in text and "57/94" in text
    assert "40/45" in text and "45/45" in text
    assert "12" in text and "44" in text
    families = {row.family: row for row in decision.per_family}
    assert families["category_mom"].current_pass == 13
    assert families["category_mom"].candidate_pass == 0
    assert families["mom_growth"].current_pass == 13
    assert families["mom_growth"].candidate_pass == 0
    assert families["top3_customer_share"].current_pass == 2
    assert families["top3_customer_share"].candidate_pass == 7
    assert families["busiest_weekday"].candidate_pass == 0
    assert families["distinct_products"].candidate_pass == 40
    assert "category_mom" in decision.family_floor_failures
    assert "mom_growth" in decision.family_floor_failures
    assert "busiest_weekday" in decision.family_floor_failures
    controls = {row["family"] for row in decision.control_regressions}
    assert "busiest_weekday" in controls
    assert decision.diagnostics is not None
    assert "category_mom" in decision.diagnostics["collapsed_families"]
    assert "mom_growth" in decision.diagnostics["collapsed_families"]
