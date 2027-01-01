"""Classify why a case failed: wrong rows, or the query never ran.

The gate itself still decides from pass/fail. These helpers keep the reason
next to that verdict so a later retrain can see whether a collapse is one
broken execution habit or a pile of wrong answers.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .io import parse_cases
from .types import CaseResult

# Reasons Molt's verifier already emits, plus the two library buckets.
NEVER_RAN_REASONS = frozenset({
    "no_sql",
    "unsafe",
    "sql_error",
    "timeout",
    "never_ran",
    "exec_error",
    "did_not_run",
    "error",
    "exception",
    "model_error",
    "api_error",
    "inference_error",
})
WRONG_ROWS_REASONS = frozenset({
    "wrong_result",
    "wrong_rows",
    "empty",
    "mismatch",
    "wrong",
    "wrong_answer",
})
OK_REASONS = frozenset({"ok", "pass", "passed", "success"})

FailureKind = str  # ok | never_ran | wrong_rows | unknown


def classify_reason(reason: str | None, *, passed: bool | None = None) -> FailureKind:
    """Map a free-text or verifier reason onto ok / never_ran / wrong_rows / unknown."""
    if passed is True:
        return "ok"
    if reason is None or str(reason).strip() == "":
        if passed is False:
            return "unknown"
        return "unknown"
    key = str(reason).strip().lower().replace("-", "_").replace(" ", "_")
    if key in OK_REASONS:
        return "ok"
    if key in NEVER_RAN_REASONS:
        return "never_ran"
    if key in WRONG_ROWS_REASONS:
        return "wrong_rows"
    if "never" in key and "ran" in key:
        return "never_ran"
    if "sql" in key and "error" in key:
        return "never_ran"
    if "timeout" in key or "unsafe" in key:
        return "never_ran"
    if "wrong" in key or "mismatch" in key or "empty" in key:
        return "wrong_rows"
    if passed is False:
        return "unknown"
    return "unknown"


@dataclass
class FailureSummary:
    """Per-split counts of never-ran vs wrong-rows failures."""

    n: int
    current_never_ran: int
    current_wrong_rows: int
    current_unknown: int
    candidate_never_ran: int
    candidate_wrong_rows: int
    candidate_unknown: int
    per_family: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "current_never_ran": self.current_never_ran,
            "current_wrong_rows": self.current_wrong_rows,
            "current_unknown": self.current_unknown,
            "candidate_never_ran": self.candidate_never_ran,
            "candidate_wrong_rows": self.candidate_wrong_rows,
            "candidate_unknown": self.candidate_unknown,
            "per_family": list(self.per_family),
        }


def _kind_counts(kinds: Sequence[str]) -> tuple[int, int, int]:
    never = sum(1 for k in kinds if k == "never_ran")
    wrong = sum(1 for k in kinds if k == "wrong_rows")
    unknown = sum(1 for k in kinds if k == "unknown")
    return never, wrong, unknown


def summarize_failures(
    results: Iterable[Mapping | CaseResult],
) -> FailureSummary:
    """Count candidate and current failures by never-ran vs wrong-rows."""
    cases = parse_cases(results)
    current_kinds = [
        classify_reason(c.current_reason, passed=c.current_passed) for c in cases
    ]
    candidate_kinds = [
        classify_reason(c.candidate_reason, passed=c.candidate_passed) for c in cases
    ]
    grouped: dict[str, list[CaseResult]] = defaultdict(list)
    for case in cases:
        grouped[case.family].append(case)
    per_family: list[dict[str, Any]] = []
    for family, members in grouped.items():
        cand_fail = [c for c in members if not c.candidate_passed]
        kinds = [classify_reason(c.candidate_reason, passed=False) for c in cand_fail]
        never, wrong, unknown = _kind_counts(kinds)
        reasons = Counter(
            (c.candidate_reason or "unspecified") for c in cand_fail
        )
        per_family.append({
            "family": family,
            "n": len(members),
            "candidate_failures": len(cand_fail),
            "never_ran": never,
            "wrong_rows": wrong,
            "unknown": unknown,
            "reasons": dict(reasons),
        })
    per_family.sort(key=lambda row: (-row["candidate_failures"], row["family"]))
    c_never, c_wrong, c_unknown = _kind_counts(
        [k for k, c in zip(current_kinds, cases) if not c.current_passed]
    )
    d_never, d_wrong, d_unknown = _kind_counts(
        [k for k, c in zip(candidate_kinds, cases) if not c.candidate_passed]
    )
    return FailureSummary(
        n=len(cases),
        current_never_ran=c_never,
        current_wrong_rows=c_wrong,
        current_unknown=c_unknown,
        candidate_never_ran=d_never,
        candidate_wrong_rows=d_wrong,
        candidate_unknown=d_unknown,
        per_family=per_family,
    )
