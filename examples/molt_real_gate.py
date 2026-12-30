"""Reproduce Molt's live gate decision from runs/real-20261229.json.

Held-out rows are copied from last_report.per_case in that file (94 cases).
The run file does not store never-trained per-case rows. Those families are
recorded only as per_family aggregates:

- distinct_products: 40/40 current, 40/40 candidate
- busiest_weekday: 5/5 current, 0/5 candidate

Those aggregates uniquely determine every never-trained case: every
distinct_products case passed for both models, and every busiest_weekday case
passed for the current model and failed for the candidate. Case ids for that
split are placeholders, because the run file does not name them.

This script asserts REJECT. It does not invent pass/fail outcomes.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from provegate import check, load_jsonl

HERE = Path(__file__).resolve().parent
HELDOUT = HERE / "molt_real_20261229_heldout.jsonl"
META = HERE / "molt_real_20261229_meta.json"


def unseen_cases_from_aggregates(families: list[dict]) -> list[dict]:
    rows = []
    for fam in families:
        n = int(fam["n"])
        current_pass = int(fam["incumbent_pass"])
        candidate_pass = int(fam["candidate_pass"])
        wins = int(fam["b"])
        losses = int(fam["c"])
        family = fam["family"]
        if current_pass == n and candidate_pass == n and wins == 0 and losses == 0:
            current_flags = [True] * n
            candidate_flags = [True] * n
        elif current_pass == n and candidate_pass == 0 and wins == 0 and losses == n:
            current_flags = [True] * n
            candidate_flags = [False] * n
        elif current_pass == 0 and candidate_pass == n and wins == n and losses == 0:
            current_flags = [False] * n
            candidate_flags = [True] * n
        elif current_pass == 0 and candidate_pass == 0 and wins == 0 and losses == 0:
            current_flags = [False] * n
            candidate_flags = [False] * n
        else:
            raise SystemExit(
                f"aggregate for {family} does not uniquely determine per-case results; "
                "refusing to invent them"
            )
        for i, (cur, cand) in enumerate(zip(current_flags, candidate_flags), 1):
            rows.append({
                "case_id": f"reconstructed:{family}:{i:02d}",
                "family": family,
                "current_passed": cur,
                "candidate_passed": cand,
                "split": "unseen",
            })
    return rows


def load_molt_real_cases() -> tuple[list[dict], dict]:
    meta = json.loads(META.read_text(encoding="utf-8"))
    held = [case.to_dict() for case in load_jsonl(HELDOUT).cases]
    unseen = unseen_cases_from_aggregates(meta["unseen_families"])
    return held + unseen, meta


def main() -> int:
    cases, meta = load_molt_real_cases()
    decision = check(
        cases,
        never_trained_families=["distinct_products", "busiest_weekday"],
        current_name=meta["incumbent"],
        candidate_name=meta["candidate"],
    )
    print(decision.report)
    held = decision.heldout
    unseen = decision.unseen
    assert decision.decision == "REJECT", decision.decision
    assert held.n == 94
    assert held.current_pass == 57
    assert held.candidate_pass == 25
    assert held.wins == 12
    assert held.losses == 44
    assert abs(held.p_value - 2.0876568218419767e-05) < 1e-18
    assert unseen is not None
    assert unseen.n == 45
    assert unseen.current_pass == 45
    assert unseen.candidate_pass == 40
    print("REJECT", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
