"""The promotion gate.

A candidate is promoted only if it beats the current model on held-out cases
it never trained on. The comparison is paired, so the test is McNemar's exact
test on the cases where the two disagree. A separate never-trained-family
check stops a candidate that got worse on families it never saw in training.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Mapping, Sequence

from .budget import AlphaBudget
from .diagnose import control_regressions, diagnose, family_floor_failures
from .io import ResultsError, parse_cases
from .reasons import summarize_failures
from .report import render_report
from .stats import mcnemar_exact_fraction, wilson
from .types import (
    CaseResult,
    Decision,
    FamilyStats,
    GateRules,
    PairedStats,
    format_p_value,
    threshold_str,
)


def _fraction_str(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def _count_delta(candidate_pass: int, current_pass: int, n: int) -> str:
    """Exact gain as a count difference over n, without reducing the fraction."""
    return f"{candidate_pass - current_pass}/{n}"


def pair(current: Sequence[bool], candidate: Sequence[bool], *, errored: int = 0) -> PairedStats:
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
        errored=errored,
    )


def _scored(cases: Sequence[CaseResult]) -> list[CaseResult]:
    return [case for case in cases if not case.errored]


def _errored_count(cases: Sequence[CaseResult]) -> int:
    return sum(1 for case in cases if case.errored)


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
        scored = _scored(members)
        n = len(scored)
        current_pass = sum(1 for c in scored if c.current_passed)
        candidate_pass = sum(1 for c in scored if c.candidate_passed)
        wins = sum(1 for c in scored if c.candidate_passed and not c.current_passed)
        losses = sum(1 for c in scored if c.current_passed and not c.candidate_passed)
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
                errored=_errored_count(members),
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
    per_family: Sequence[FamilyStats] | None = None,
    budget_exhausted: bool = False,
    attempt: int | None = None,
    n_cases: int | None = None,
    n_errored: int = 0,
) -> tuple[str, list[str]]:
    """Return PROMOTE, REJECT, or INCONCLUSIVE and the exact reasons."""
    rules.validate()
    reasons: list[str] = []
    proven_worse = False
    proven_better = True

    gain = _heldout_gain(heldout) if heldout.n else Fraction(0)
    min_gain = rules.min_gain_fraction()
    alpha = rules.alpha_fraction()
    p = mcnemar_exact_fraction(heldout.wins, heldout.losses)
    family_margin = rules.family_margin_fraction()
    total_cases = n_cases if n_cases is not None else heldout.n + n_errored
    error_limit = rules.max_error_rate_fraction()

    if budget_exhausted:
        proven_better = False
        look = attempt if attempt is not None else rules.max_looks + 1
        reasons.append(
            f"attempt {look} is past the {rules.max_looks}-look alpha budget, "
            "so this exam cannot promote another candidate"
        )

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

    p_text = format_p_value(float(p))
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
    elif unseen.n == 0:
        proven_better = False
        reasons.append(
            "never-trained cases all errored, so the no-regression check could not be run"
        )
    else:
        drop = Fraction(unseen.current_pass - unseen.candidate_pass, unseen.n)
        limit = rules.unseen_limit_fraction(unseen.n)
        if drop > limit:
            proven_better = False
            proven_worse = True
            reasons.append(
                f"never-trained families scored {unseen.candidate_pass}/{unseen.n} "
                f"against the current {unseen.current_pass}/{unseen.n}, a drop of "
                f"{unseen.current_pass - unseen.candidate_pass}/{unseen.n}, "
                f"which is past the {threshold_str(limit)} limit"
            )
        else:
            reasons.append(
                f"never-trained families scored {unseen.candidate_pass}/{unseen.n} "
                f"against the current {unseen.current_pass}/{unseen.n}, a change of "
                f"{_count_delta(unseen.candidate_pass, unseen.current_pass, unseen.n)}, "
                f"which is within the {threshold_str(limit)} limit"
            )

    if per_family:
        floor_rows = family_floor_failures(
            per_family,
            margin=rules.family_margin,
            min_family_size=rules.min_family_size,
        )
        if floor_rows:
            proven_better = False
            proven_worse = True
            bits = []
            for row in floor_rows:
                bits.append(
                    f"{row.family} {row.candidate_pass}/{row.n} vs {row.current_pass}/{row.n} "
                    f"(drop {row.current_pass - row.candidate_pass}/{row.n})"
                )
            reasons.append(
                "per-family floor failed: "
                + "; ".join(bits)
                + f", past the {threshold_str(family_margin)} family drop limit"
            )
        else:
            reasons.append(
                f"no family of at least {rules.min_family_size} scored cases dropped "
                f"past the {threshold_str(family_margin)} per-family floor"
            )

    if n_errored:
        reasons.append(
            f"{n_errored}/{total_cases} cases errored and were left out of the win/loss counts"
        )
    error_share = Fraction(n_errored, total_cases) if total_cases else Fraction(0)
    if total_cases and error_share > error_limit:
        reasons.append(
            f"errored share {n_errored}/{total_cases} is above the "
            f"{threshold_str(error_limit)} limit, so the gate will not decide"
        )
        return "INCONCLUSIVE", reasons
    if heldout.n == 0:
        reasons.append("no scored held-out cases remained after dropping errors")
        return "INCONCLUSIVE", reasons

    if proven_better:
        return "PROMOTE", reasons
    if proven_worse:
        return "REJECT", reasons
    return "INCONCLUSIVE", reasons


def _rules_for_attempt(
    rules: GateRules,
    *,
    attempt: int | None,
    budget: AlphaBudget | None,
) -> tuple[GateRules, bool, float]:
    """Apply the per-look alpha when an attempt number is given.

    A one-off `check()` with no attempt keeps `rules.alpha`. Retrains pass
    `attempt=` so each look spends alpha / max_looks.
    """
    if attempt is None and budget is None:
        return rules, False, float(rules.alpha_fraction())
    look = 1 if attempt is None else attempt
    active = budget or AlphaBudget(alpha=rules.alpha, max_looks=rules.max_looks)
    active.validate()
    if look < 1:
        raise ValueError("attempt must be >= 1")
    exhausted = look > active.max_looks
    per_look = active.per_look_fraction()
    updated = GateRules(
        alpha=per_look,
        min_gain=rules.min_gain,
        unseen_margin=rules.unseen_margin,
        family_margin=rules.family_margin,
        max_looks=active.max_looks,
        min_family_size=rules.min_family_size,
        unseen_noise_cases=rules.unseen_noise_cases,
        max_error_rate=rules.max_error_rate,
    )
    return updated, exhausted, float(per_look)


def check(
    results: Iterable[Mapping | CaseResult],
    *,
    rules: GateRules | None = None,
    never_trained_families: Sequence[str] | None = None,
    current_name: str = "current",
    candidate_name: str = "candidate",
    attempt: int | None = None,
    budget: AlphaBudget | None = None,
    exam_id: str | None = None,
) -> Decision:
    """Decide whether a candidate should replace the current model.

    `results` is a sequence of per-case records with case id, family, current
    passed, and candidate passed. Mark never-trained cases with split='unseen'
    or pass their family names in `never_trained_families`. Optional
    `candidate_reason` / `candidate_answer` fields are kept for diagnostics.
    A case marked errored, or failed with an infrastructure / API error
    reason, is left out of win/loss counts. Model-side failures such as
    `sql_error` or `timeout` stay scored losses. If the errored share is
    above `rules.max_error_rate`, the gate returns INCONCLUSIVE.

    Pass `attempt` (1-indexed) on a retrain so the McNemar test uses the
    per-look alpha budget, default alpha/4 for four looks.
    """
    rules = rules or GateRules()
    rules.validate()
    rules, budget_exhausted, alpha_used = _rules_for_attempt(
        rules, attempt=attempt, budget=budget
    )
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
    held_scored = _scored(held_cases)
    unseen_scored = _scored(unseen_cases)
    n_errored = _errored_count(cases)
    heldout = pair(
        [c.current_passed for c in held_scored],
        [c.candidate_passed for c in held_scored],
        errored=_errored_count(held_cases),
    )
    unseen = None
    if unseen_cases:
        unseen = pair(
            [c.current_passed for c in unseen_scored],
            [c.candidate_passed for c in unseen_scored],
            errored=_errored_count(unseen_cases),
        )

    per_family = _family_breakdown(held_cases, unseen=False) + _family_breakdown(
        unseen_cases, unseen=True
    )
    label, reasons = decide(
        heldout,
        unseen,
        rules,
        missing_never_trained_families=missing,
        never_trained_requested=bool(requested),
        per_family=per_family,
        budget_exhausted=budget_exhausted,
        attempt=attempt,
        n_cases=len(cases),
        n_errored=n_errored,
    )
    floor_rows = family_floor_failures(
        per_family,
        margin=rules.family_margin,
        min_family_size=rules.min_family_size,
    )
    controls = control_regressions(
        cases,
        never_trained_families=requested or [c.family for c in unseen_cases],
    )
    for row in controls:
        sentence = (
            f"never-trained control family {row.family} scored "
            f"{row.candidate_pass}/{row.n} against the current {row.current_pass}/{row.n}, "
            f"a drop of {row.drop_exact}"
        )
        if sentence not in reasons:
            reasons.append(sentence)
    failure_summary = summarize_failures(cases)
    diagnostics = diagnose(
        cases,
        never_trained_families=requested or sorted({c.family for c in unseen_cases}),
        family_margin=rules.family_margin,
        min_family_size=rules.min_family_size,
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
        family_floor_failures=[row.family for row in floor_rows],
        control_regressions=[row.to_dict() for row in controls],
        failure_summary=failure_summary.to_dict(),
        diagnostics=diagnostics.to_dict(),
        alpha_used=alpha_used,
        attempt=attempt,
        exam_id=exam_id,
        n_errored=n_errored,
    )
    decision.report = render_report(decision)
    return decision


@dataclass
class DualDecision:
    """Fresh-exam decision reported beside a second-vintage holdout."""

    decision: str
    reasons: list[str]
    fresh: Decision
    vintage: Decision
    overfit_to_rotation: bool
    exam_id: str | None = None
    vintage_id: str | None = None
    report: str = ""

    def to_dict(self) -> dict:
        return {
            "decision": self.decision,
            "reasons": list(self.reasons),
            "fresh": self.fresh.to_dict(),
            "vintage": self.vintage.to_dict(),
            "overfit_to_rotation": self.overfit_to_rotation,
            "exam_id": self.exam_id,
            "vintage_id": self.vintage_id,
            "report": self.report,
        }


def check_vintages(
    fresh: Iterable[Mapping | CaseResult],
    vintage: Iterable[Mapping | CaseResult],
    *,
    rules: GateRules | None = None,
    never_trained_families: Sequence[str] | None = None,
    current_name: str = "current",
    candidate_name: str = "candidate",
    attempt: int | None = None,
    budget: AlphaBudget | None = None,
    exam_id: str | None = None,
    vintage_id: str | None = None,
    vintage_size: int | None = None,
) -> DualDecision:
    """Gate a candidate on a fresh exam and a second-vintage holdout.

    Promotion needs the fresh exam to PROMOTE and the vintage exam not to
    REJECT. A fresh pass with a vintage REJECT is treated as overfit to the
    rotation. A vintage INCONCLUSIVE does not by itself block a fresh
    PROMOTE. Give `vintage_size` to require the old exam to keep a fixed n
    so the two reports sit on the same footing.
    """
    fresh_cases = parse_cases(fresh)
    vintage_cases = parse_cases(vintage)
    if vintage_size is not None and len(vintage_cases) != vintage_size:
        raise ResultsError(
            f"second-vintage holdout has {len(vintage_cases)} cases, "
            f"expected fixed size {vintage_size}"
        )
    fresh_decision = check(
        fresh_cases,
        rules=rules,
        never_trained_families=never_trained_families,
        current_name=current_name,
        candidate_name=candidate_name,
        attempt=attempt,
        budget=budget,
        exam_id=exam_id,
    )
    vintage_decision = check(
        vintage_cases,
        rules=rules,
        never_trained_families=never_trained_families,
        current_name=current_name,
        candidate_name=candidate_name,
        attempt=attempt,
        budget=budget,
        exam_id=vintage_id,
    )
    reasons = [
        f"fresh exam {exam_id or 'fresh'}: {fresh_decision.decision} "
        f"({fresh_decision.heldout.candidate_pass}/{fresh_decision.heldout.n} vs "
        f"{fresh_decision.heldout.current_pass}/{fresh_decision.heldout.n})",
        f"second-vintage holdout {vintage_id or 'vintage'}: {vintage_decision.decision} "
        f"({vintage_decision.heldout.candidate_pass}/{vintage_decision.heldout.n} vs "
        f"{vintage_decision.heldout.current_pass}/{vintage_decision.heldout.n})",
    ]
    overfit = (
        fresh_decision.decision == "PROMOTE" and vintage_decision.decision == "REJECT"
    )
    if overfit:
        label = "REJECT"
        reasons.append(
            "fresh exam promoted the candidate but the second-vintage holdout "
            "rejected it, which is overfit to the rotation"
        )
    elif fresh_decision.decision == "REJECT" or vintage_decision.decision == "REJECT":
        label = "REJECT"
        reasons.append("at least one holdout rejected the candidate")
    elif fresh_decision.decision == "PROMOTE" and vintage_decision.decision != "REJECT":
        label = "PROMOTE"
        reasons.append(
            "fresh exam promoted the candidate and the second-vintage holdout "
            f"did not reject it ({vintage_decision.decision})"
        )
    else:
        label = "INCONCLUSIVE"
        reasons.append(
            f"fresh exam was {fresh_decision.decision} and the second-vintage "
            f"holdout was {vintage_decision.decision}"
        )
    dual = DualDecision(
        decision=label,
        reasons=reasons,
        fresh=fresh_decision,
        vintage=vintage_decision,
        overfit_to_rotation=overfit,
        exam_id=exam_id,
        vintage_id=vintage_id,
    )
    dual.report = render_dual_report(dual)
    return dual


def render_dual_report(dual: DualDecision) -> str:
    lines = [
        f"# provegate dual holdout: {dual.decision}",
        "",
        "## Combined reasons",
        "",
    ]
    for reason in dual.reasons:
        lines.append(f"- {reason}")
    lines.extend(["", "## Fresh exam", "", dual.fresh.report, "## Second-vintage holdout", "", dual.vintage.report])
    return "\n".join(lines)

