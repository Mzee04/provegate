"""Diagnostics for collapsed families and never-trained control regressions.

A drop from 13/17 to 0/17 can be forgetting or an inverted policy. If the
candidate's wrong answers are the same wrong answer every time, the training
taught a contradiction. Comparing that concentration with the current model's
errors separates a taught policy from a family that already had one attractor.
The gate stays a comparator: these helpers explain a rejection, they do not
change the pass/fail test.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Iterable, Mapping, Sequence

from .io import parse_cases
from .reasons import classify_reason
from .types import CaseResult, FamilyStats


def _answer_key(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _modal(answers: Sequence[str]) -> tuple[str | None, int, float]:
    if not answers:
        return None, 0, 0.0
    counts = Counter(answers)
    answer, n = counts.most_common(1)[0]
    return answer, n, n / len(answers)


@dataclass
class FamilyDiagnosis:
    family: str
    split: str
    n: int
    current_pass: int
    candidate_pass: int
    collapsed: bool
    drop_exact: str
    candidate_failures: int
    never_ran: int
    wrong_rows: int
    unknown_failures: int
    answers_recorded: bool
    modal_wrong_answer: str | None
    modal_wrong_count: int
    modal_wrong_share: float
    same_wrong_answer: bool | None
    inverted_policy: bool | None
    current_modal_wrong_share: float | None
    pattern: str
    note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "split": self.split,
            "n": self.n,
            "current_pass": self.current_pass,
            "candidate_pass": self.candidate_pass,
            "collapsed": self.collapsed,
            "drop_exact": self.drop_exact,
            "candidate_failures": self.candidate_failures,
            "never_ran": self.never_ran,
            "wrong_rows": self.wrong_rows,
            "unknown_failures": self.unknown_failures,
            "answers_recorded": self.answers_recorded,
            "modal_wrong_answer": self.modal_wrong_answer,
            "modal_wrong_count": self.modal_wrong_count,
            "modal_wrong_share": self.modal_wrong_share,
            "same_wrong_answer": self.same_wrong_answer,
            "inverted_policy": self.inverted_policy,
            "current_modal_wrong_share": self.current_modal_wrong_share,
            "pattern": self.pattern,
            "note": self.note,
        }


@dataclass
class ControlRegression:
    family: str
    n: int
    current_pass: int
    candidate_pass: int
    drop_exact: str
    collapsed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "n": self.n,
            "current_pass": self.current_pass,
            "candidate_pass": self.candidate_pass,
            "drop_exact": self.drop_exact,
            "collapsed": self.collapsed,
        }


@dataclass
class Diagnostics:
    families: list[FamilyDiagnosis] = field(default_factory=list)
    collapsed_families: list[str] = field(default_factory=list)
    inverted_policies: list[str] = field(default_factory=list)
    control_regressions: list[ControlRegression] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "families": [row.to_dict() for row in self.families],
            "collapsed_families": list(self.collapsed_families),
            "inverted_policies": list(self.inverted_policies),
            "control_regressions": [row.to_dict() for row in self.control_regressions],
            "notes": list(self.notes),
        }


def _family_cases(cases: Sequence[CaseResult]) -> dict[tuple[str, str], list[CaseResult]]:
    grouped: dict[tuple[str, str], list[CaseResult]] = defaultdict(list)
    for case in cases:
        split = case.split or "heldout"
        grouped[(case.family, split)].append(case)
    return grouped


def diagnose_family(
    members: Sequence[CaseResult],
    *,
    family: str,
    split: str,
    same_answer_share: float = 0.8,
    diffuse_share: float = 0.5,
) -> FamilyDiagnosis:
    scored = [c for c in members if not c.errored]
    n = len(scored)
    current_pass = sum(1 for c in scored if c.current_passed)
    candidate_pass = sum(1 for c in scored if c.candidate_passed)
    collapsed = current_pass > 0 and candidate_pass == 0
    drop = current_pass - candidate_pass
    drop_exact = f"{drop}/{n}" if n else "0/0"
    failures = [c for c in scored if not c.candidate_passed]
    kinds = [classify_reason(c.candidate_reason, passed=False) for c in failures]
    never_ran = sum(1 for k in kinds if k == "never_ran")
    wrong_rows = sum(1 for k in kinds if k == "wrong_rows")
    unknown = sum(1 for k in kinds if k == "unknown")

    cand_answers = [_answer_key(c.candidate_answer) for c in failures]
    recorded = [a for a in cand_answers if a is not None]
    answers_recorded = bool(failures) and len(recorded) == len(failures)
    modal, modal_n, modal_share = _modal(recorded) if recorded else (None, 0, 0.0)

    current_failures = [c for c in scored if not c.current_passed]
    current_answers = [_answer_key(c.current_answer) for c in current_failures]
    current_recorded = [a for a in current_answers if a is not None]
    current_share: float | None
    if current_failures and len(current_recorded) == len(current_failures):
        _, _, current_share = _modal(current_recorded)
    else:
        current_share = None

    same: bool | None
    inverted: bool | None
    if not failures:
        same = False
        inverted = False
        pattern = "no_candidate_failures"
        note = f"{family} had no candidate failures"
    elif not answers_recorded:
        same = None
        inverted = None
        pattern = "answers_not_recorded"
        note = (
            f"{family} candidate failed {len(failures)}/{n}; "
            "wrong answers were not recorded, so the same-wrong-answer test could not run"
        )
    else:
        same = modal_share >= same_answer_share and len(recorded) >= 2
        inverted = bool(collapsed and same)
        if inverted and current_share is not None and current_share < diffuse_share:
            pattern = "taught_contradiction"
            note = (
                f"{family} collapsed to 0/{n} and {modal_n}/{len(recorded)} failures "
                f"share one wrong answer; the current model's errors were diffuse "
                f"(modal share {current_share:.2f}), so this looks taught"
            )
        elif inverted and current_share is not None and current_share >= same_answer_share:
            pattern = "family_attractor"
            note = (
                f"{family} collapsed to 0/{n} on one wrong answer, and the current "
                f"model already concentrated on a wrong answer (modal share "
                f"{current_share:.2f}); the family has a trap shape the retrain amplified"
            )
        elif inverted:
            pattern = "same_wrong_answer"
            note = (
                f"{family} collapsed to 0/{n} and {modal_n}/{len(recorded)} failures "
                "share one wrong answer, which looks like a learned policy"
            )
        elif collapsed:
            pattern = "collapsed_diffuse"
            note = (
                f"{family} collapsed to 0/{n}, but the wrong answers are spread out, "
                "which looks more like forgetting than one inverted policy"
            )
        elif same:
            pattern = "concentrated_errors"
            note = (
                f"{family} did not collapse, but {modal_n}/{len(recorded)} candidate "
                "failures share one wrong answer"
            )
        else:
            pattern = "diffuse_errors"
            note = f"{family} candidate failures are spread across more than one answer"

    return FamilyDiagnosis(
        family=family,
        split=split,
        n=n,
        current_pass=current_pass,
        candidate_pass=candidate_pass,
        collapsed=collapsed,
        drop_exact=drop_exact,
        candidate_failures=len(failures),
        never_ran=never_ran,
        wrong_rows=wrong_rows,
        unknown_failures=unknown,
        answers_recorded=answers_recorded,
        modal_wrong_answer=modal,
        modal_wrong_count=modal_n,
        modal_wrong_share=modal_share,
        same_wrong_answer=same,
        inverted_policy=inverted,
        current_modal_wrong_share=current_share,
        pattern=pattern,
        note=note,
    )


def control_regressions(
    cases: Sequence[CaseResult],
    *,
    never_trained_families: Sequence[str] | None = None,
    margin: float = 0.0,
) -> list[ControlRegression]:
    """Never-trained families whose candidate pass count fell.

    These are the control condition. A drop here means training moved
    behaviour on families it never touched.
    """
    requested = set(never_trained_families or [])
    grouped: dict[str, list[CaseResult]] = defaultdict(list)
    for case in cases:
        unseen = case.split == "unseen" or case.family in requested
        if unseen:
            grouped[case.family].append(case)
    rows: list[ControlRegression] = []
    limit = Fraction(str(margin))
    for family, members in grouped.items():
        scored = [c for c in members if not c.errored]
        n = len(scored)
        current_pass = sum(1 for c in scored if c.current_passed)
        candidate_pass = sum(1 for c in scored if c.candidate_passed)
        drop = Fraction(current_pass - candidate_pass, n) if n else Fraction(0)
        if n and drop > limit:
            rows.append(
                ControlRegression(
                    family=family,
                    n=n,
                    current_pass=current_pass,
                    candidate_pass=candidate_pass,
                    drop_exact=f"{current_pass - candidate_pass}/{n}",
                    collapsed=current_pass > 0 and candidate_pass == 0,
                )
            )
    rows.sort(key=lambda r: (-(r.current_pass - r.candidate_pass) / r.n, r.family))
    return rows


def diagnose(
    results: Iterable[Mapping | CaseResult],
    *,
    never_trained_families: Sequence[str] | None = None,
    same_answer_share: float = 0.8,
    family_margin: float = 0.20,
    min_family_size: int = 5,
) -> Diagnostics:
    """Diagnose collapsed families, inverted policies, and control regressions."""
    cases = parse_cases(results)
    requested = set(never_trained_families or [])
    families: list[FamilyDiagnosis] = []
    grouped = _family_cases(cases)
    for (family, split), members in grouped.items():
        if family in requested:
            split = "unseen"
        families.append(
            diagnose_family(
                members,
                family=family,
                split=split,
                same_answer_share=same_answer_share,
            )
        )
    families.sort(key=lambda row: (row.split != "unseen", row.candidate_pass - row.current_pass, row.family))
    collapsed = [row.family for row in families if row.collapsed]
    inverted = [row.family for row in families if row.inverted_policy]
    controls = control_regressions(cases, never_trained_families=never_trained_families)
    notes = [row.note for row in families if row.collapsed or row.split == "unseen"]
    for row in controls:
        notes.append(
            f"never-trained family {row.family} scored {row.candidate_pass}/{row.n} "
            f"against the current {row.current_pass}/{row.n}, a drop of {row.drop_exact}"
        )
    limit = Fraction(str(family_margin))
    for row in families:
        drop = Fraction(row.current_pass - row.candidate_pass, row.n) if row.n else Fraction(0)
        if row.n >= min_family_size and drop > limit:
            notes.append(
                f"family {row.family} dropped {row.current_pass - row.candidate_pass}/{row.n}, "
                f"past the per-family floor"
            )
    return Diagnostics(
        families=families,
        collapsed_families=collapsed,
        inverted_policies=inverted,
        control_regressions=controls,
        notes=notes,
    )


def family_floor_failures(
    per_family: Sequence[FamilyStats],
    *,
    margin: float,
    min_family_size: int = 1,
) -> list[FamilyStats]:
    """Families whose pass-rate drop is past the per-family floor.

    Families smaller than `min_family_size` are reported but cannot veto.
    """
    limit = Fraction(str(margin))
    failed: list[FamilyStats] = []
    for row in per_family:
        if row.n < min_family_size:
            continue
        drop = Fraction(row.current_pass - row.candidate_pass, row.n)
        if drop > limit:
            failed.append(row)
    return failed
