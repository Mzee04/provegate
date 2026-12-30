"""The promotion gate.

A candidate is promoted only if it beats the current model on held-out cases
it never trained on. The comparison is paired, so the test is McNemar's exact
test on the cases where the two disagree. A separate never-trained-family
check stops a candidate that got worse on families it never saw in training.
"""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from typing import Iterable, Mapping, Sequence

from .io import ResultsError, parse_cases
from .report import render_report
from .stats import mcnemar_exact_fraction, wilson
from .types import (
    CaseResult,
    Decision,
    FamilyStats,
    GateRules,
    PairedStats,
    threshold_str,
)


def _fraction_str(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def _count_delta(candidate_pass: int, current_pass: int, n: int) -> str:
    """Exact gain as a count difference over n, without reducing the fraction."""
    return f"{candidate_pass - current_pass}/{n}"


def pair(current: Sequence[bool], candidate: Sequence[bool]) -> PairedStats:
    if len(current) != len(candidate):
        raise ValueError("current and candidate result lists must be the same length")
    n = len(current)
    wins = sum(1 for i, c in zip(current, candidate) if c and not i)
    losses = sum(1 for i, c in zip(current, candidate) if i and not c)
    current_pass = sum(1 for x in current if x)
    candidate_pass = sum(1 for x in candidate if x)
    p_frac = mcnemar_exact_fraction(wins, losses)
    gain_frac = Fraction(candidate_pass - current_pass, n) if n else Fraction(0)
    return PairedStats(
        n=n,
        current_pass=current_pass,
        candidate_pass=candidate_pass,
        wins=wins,
        losses=losses,
        p_value=float(p_frac),
        p_exact=_fraction_str(p_frac),
        current_rate=(current_pass / n) if n else 0.0,
        candidate_rate=(candidate_pass / n) if n else 0.0,
        gain=float(gain_frac),
        gain_exact=_count_delta(candidate_pass, current_pass, n) if n else "0/0",
        current_ci=wilson(current_pass, n),
        candidate_ci=wilson(candidate_pass, n),
    )


def _is_unseen(case: CaseResult, never_trained: set[str]) -> bool:
    family_unseen = case.family in never_trained
    if case.split == "unseen":
        if never_trained and not family_unseen:
            raise ResultsError(
                f"case {case.case_id!r} is marked unseen but family {case.family!r} "
                "is not in never_trained_families"
            )
        return True
    if case.split == "heldout":
        if family_unseen:
            raise ResultsError(
                f"case {case.case_id!r} is marked heldout but family {case.family!r} "
                "is listed as never-trained"
            )
        return False
    return family_unseen


def _family_breakdown(cases: Sequence[CaseResult], *, unseen: bool) -> list[FamilyStats]:
    grouped: dict[str, list[CaseResult]] = defaultdict(list)
    for case in cases:
        grouped[case.family].append(case)
    rows: list[FamilyStats] = []
    split = "unseen" if unseen else "heldout"
    for family, members in grouped.items():
        n = len(members)
        current_pass = sum(1 for c in members if c.current_passed)
        candidate_pass = sum(1 for c in members if c.candidate_passed)
        wins = sum(1 for c in members if c.candidate_passed and not c.current_passed)
        losses = sum(1 for c in members if c.current_passed and not c.candidate_passed)
        delta = Fraction(candidate_pass - current_pass, n) if n else Fraction(0)
        rows.append(
            FamilyStats(
                family=family,
                split=split,
                n=n,
                current_pass=current_pass,
                candidate_pass=candidate_pass,
                wins=wins,
                losses=losses,
                current_rate=(current_pass / n) if n else 0.0,
                candidate_rate=(candidate_pass / n) if n else 0.0,
                delta=float(delta),
                delta_exact=_count_delta(candidate_pass, current_pass, n) if n else "0/0",
            )
        )
    rows.sort(key=lambda r: (-r.delta, r.family))
    return rows


def _heldout_gain(stats: PairedStats) -> Fraction:
    return Fraction(stats.candidate_pass - stats.current_pass, stats.n)


def decide(
    heldout: PairedStats,
    unseen: PairedStats | None,
    rules: GateRules,
    *,
    missing_never_trained_families: Sequence[str] = (),
    never_trained_requested: bool = False,
) -> tuple[str, list[str]]:
    """Return PROMOTE, REJECT, or INCONCLUSIVE and the exact reasons."""
    rules.validate()
    reasons: list[str] = []
    proven_worse = False
    proven_better = True

    gain = _heldout_gain(heldout)
    min_gain = rules.min_gain_fraction()
    alpha = rules.alpha_fraction()
    p = mcnemar_exact_fraction(heldout.wins, heldout.losses)
    margin = rules.unseen_margin_fraction()

    if gain < min_gain:
        proven_better = False
        reasons.append(
            f"held-out gain is {heldout.candidate_pass}/{heldout.n} - "
            f"{heldout.current_pass}/{heldout.n} = {_count_delta(heldout.candidate_pass, heldout.current_pass, heldout.n)}, "
            f"which is under the required {threshold_str(min_gain)}"
        )
    else:
        reasons.append(
            f"held-out gain is {heldout.candidate_pass}/{heldout.n} - "
            f"{heldout.current_pass}/{heldout.n} = {_count_delta(heldout.candidate_pass, heldout.current_pass, heldout.n)}, "
            f"which meets the required {threshold_str(min_gain)}"
        )

    p_text = f"{_fraction_str(p)} ({float(p)!r})"
    if p >= alpha:
        proven_better = False
        reasons.append(
            f"McNemar exact two-sided p = {p_text} on {heldout.disagreements} "
            f"disagreements (candidate won {heldout.wins}, current won {heldout.losses}) "
            f"is not under {threshold_str(alpha)}"
        )
    elif heldout.losses > heldout.wins:
        proven_better = False
        proven_worse = True
        reasons.append(
            f"McNemar exact two-sided p = {p_text} on {heldout.disagreements} "
            f"disagreements is under {threshold_str(alpha)}, but the candidate lost more "
            f"of them ({heldout.losses} to {heldout.wins})"
        )
    else:
        reasons.append(
            f"McNemar exact two-sided p = {p_text} on {heldout.disagreements} "
            f"disagreements (candidate won {heldout.wins}, current won {heldout.losses}) "
            f"is under {threshold_str(alpha)}"
        )

    if missing_never_trained_families:
        proven_better = False
        missing = ", ".join(missing_never_trained_families)
        reasons.append(
            f"never-trained families {missing} are missing from the results, "
            "so the no-regression check could not be run"
        )
    elif unseen is None:
        if never_trained_requested:
            proven_better = False
            reasons.append(
                "never-trained families were requested but no matching cases were found"
            )
        else:
            reasons.append(
                "no never-trained families were provided, so that check was not run"
            )
    else:
        drop = Fraction(unseen.current_pass - unseen.candidate_pass, unseen.n)
        if drop > margin:
            proven_better = False
            proven_worse = True
            reasons.append(
                f"never-trained families scored {unseen.candidate_pass}/{unseen.n} "
                f"against the current {unseen.current_pass}/{unseen.n}, a drop of "
                f"{unseen.current_pass - unseen.candidate_pass}/{unseen.n}, "
                f"which is past the {threshold_str(margin)} limit"
            )
        else:
            reasons.append(
                f"never-trained families scored {unseen.candidate_pass}/{unseen.n} "
                f"against the current {unseen.current_pass}/{unseen.n}, a change of "
                f"{_count_delta(unseen.candidate_pass, unseen.current_pass, unseen.n)}, "
                f"which is within the {threshold_str(margin)} limit"
            )

    if proven_better:
        return "PROMOTE", reasons
    if proven_worse:
        return "REJECT", reasons
    return "INCONCLUSIVE", reasons


def check(
    results: Iterable[Mapping | CaseResult],
    *,
    rules: GateRules | None = None,
    never_trained_families: Sequence[str] | None = None,
    current_name: str = "current",
    candidate_name: str = "candidate",
) -> Decision:
    """Decide whether a candidate should replace the current model.

    `results` is a sequence of per-case records with case id, family, current
    passed, and candidate passed. Mark never-trained cases with split='unseen'
    or pass their family names in `never_trained_families`.
    """
    rules = rules or GateRules()
    rules.validate()
    cases = parse_cases(results)
    if not cases:
        raise ResultsError("no cases to gate")

    requested = [str(f) for f in (never_trained_families or [])]
    requested_set = set(requested)
    present_families = {c.family for c in cases}

    held_cases: list[CaseResult] = []
    unseen_cases: list[CaseResult] = []
    for case in cases:
        if _is_unseen(case, requested_set):
            unseen_cases.append(case)
        else:
            held_cases.append(case)

    if not held_cases:
        raise ResultsError("no held-out cases to gate")

    missing = [f for f in requested if f not in present_families]
    heldout = pair(
        [c.current_passed for c in held_cases],
        [c.candidate_passed for c in held_cases],
    )
    unseen = None
    if unseen_cases:
        unseen = pair(
            [c.current_passed for c in unseen_cases],
            [c.candidate_passed for c in unseen_cases],
        )

    label, reasons = decide(
        heldout,
        unseen,
        rules,
        missing_never_trained_families=missing,
        never_trained_requested=bool(requested),
    )
    per_family = _family_breakdown(held_cases, unseen=False) + _family_breakdown(
        unseen_cases, unseen=True
    )
    decision = Decision(
        decision=label,  # type: ignore[arg-type]
        reasons=reasons,
        heldout=heldout,
        unseen=unseen,
        per_family=per_family,
        rules=rules,
        current_name=current_name,
        candidate_name=candidate_name,
        never_trained_families=requested or sorted({c.family for c in unseen_cases}),
        missing_never_trained_families=missing,
        n_cases=len(cases),
    )
    decision.report = render_report(decision)
    return decision
