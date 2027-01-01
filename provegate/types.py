"""Input and output types for the promotion gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from fractions import Fraction
from typing import Any, Literal

DecisionLabel = Literal["PROMOTE", "REJECT", "INCONCLUSIVE"]


def threshold_str(value: Fraction) -> str:
    """Show a rule threshold as hundredths when it is an exact number of points."""
    hundredths = value * 100
    if hundredths.denominator == 1:
        return f"{hundredths.numerator}/100"
    if value.denominator == 1:
        return str(value.numerator)
    return f"{value.numerator}/{value.denominator}"


def _rules_dict(rules: GateRules) -> dict[str, Any]:
    payload = asdict(rules)
    for key, value in list(payload.items()):
        if isinstance(value, Fraction):
            payload[key] = float(value)
    return payload


def as_fraction(value: float | int | str | Fraction) -> Fraction:
    """Convert a rule threshold to an exact fraction.

    Floats are read through their decimal string so 0.03 becomes 3/100, not the
    binary approximation of 0.03.
    """
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, str):
        return Fraction(value)
    return Fraction(str(value))


@dataclass(frozen=True)
class CaseResult:
    """One held-out or never-trained case, scored for both models."""

    case_id: str
    family: str
    current_passed: bool
    candidate_passed: bool
    split: str | None = None
    current_reason: str | None = None
    candidate_reason: str | None = None
    current_answer: str | None = None
    candidate_answer: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = {
            "case_id": self.case_id,
            "family": self.family,
            "current_passed": self.current_passed,
            "candidate_passed": self.candidate_passed,
        }
        if self.split is not None:
            d["split"] = self.split
        if self.current_reason is not None:
            d["current_reason"] = self.current_reason
        if self.candidate_reason is not None:
            d["candidate_reason"] = self.candidate_reason
        if self.current_answer is not None:
            d["current_answer"] = self.current_answer
        if self.candidate_answer is not None:
            d["candidate_answer"] = self.candidate_answer
        return d


@dataclass(frozen=True)
class GateRules:
    """Promotion rules. Defaults match Molt's live gate."""

    alpha: float | Fraction = 0.05
    min_gain: float = 0.03
    unseen_margin: float = 0.05
    family_margin: float = 0.25
    max_looks: int = 4

    def alpha_fraction(self) -> Fraction:
        return as_fraction(self.alpha)

    def min_gain_fraction(self) -> Fraction:
        return as_fraction(self.min_gain)

    def unseen_margin_fraction(self) -> Fraction:
        return as_fraction(self.unseen_margin)

    def family_margin_fraction(self) -> Fraction:
        return as_fraction(self.family_margin)

    def validate(self) -> None:
        alpha = self.alpha_fraction()
        if not (0 < alpha < 1):
            raise ValueError("alpha must be in (0, 1)")
        if self.min_gain < 0:
            raise ValueError("min_gain must be >= 0")
        if self.unseen_margin < 0:
            raise ValueError("unseen_margin must be >= 0")
        if self.family_margin < 0:
            raise ValueError("family_margin must be >= 0")
        if self.max_looks < 1:
            raise ValueError("max_looks must be >= 1")


@dataclass(frozen=True)
class PairedStats:
    """Paired pass/fail summary for one split."""

    n: int
    current_pass: int
    candidate_pass: int
    wins: int
    losses: int
    p_value: float
    p_exact: str
    current_rate: float
    candidate_rate: float
    gain: float
    gain_exact: str
    current_ci: tuple[float, float]
    candidate_ci: tuple[float, float]

    @property
    def disagreements(self) -> int:
        return self.wins + self.losses

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["disagreements"] = self.disagreements
        d["current_ci"] = list(self.current_ci)
        d["candidate_ci"] = list(self.candidate_ci)
        return d


@dataclass(frozen=True)
class FamilyStats:
    family: str
    split: str
    n: int
    current_pass: int
    candidate_pass: int
    wins: int
    losses: int
    current_rate: float
    candidate_rate: float
    delta: float
    delta_exact: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Decision:
    """Structured gate decision with every reason and the numbers behind it."""

    decision: DecisionLabel
    reasons: list[str]
    heldout: PairedStats
    unseen: PairedStats | None
    per_family: list[FamilyStats]
    rules: GateRules
    current_name: str = "current"
    candidate_name: str = "candidate"
    never_trained_families: list[str] = field(default_factory=list)
    missing_never_trained_families: list[str] = field(default_factory=list)
    n_cases: int = 0
    report: str = ""
    family_floor_failures: list[str] = field(default_factory=list)
    control_regressions: list[dict[str, Any]] = field(default_factory=list)
    failure_summary: dict[str, Any] | None = None
    diagnostics: dict[str, Any] | None = None
    alpha_used: float | None = None
    attempt: int | None = None
    exam_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "reasons": list(self.reasons),
            "heldout": self.heldout.to_dict(),
            "unseen": None if self.unseen is None else self.unseen.to_dict(),
            "per_family": [row.to_dict() for row in self.per_family],
            "rules": _rules_dict(self.rules),
            "current_name": self.current_name,
            "candidate_name": self.candidate_name,
            "never_trained_families": list(self.never_trained_families),
            "missing_never_trained_families": list(self.missing_never_trained_families),
            "n_cases": self.n_cases,
            "family_floor_failures": list(self.family_floor_failures),
            "control_regressions": list(self.control_regressions),
            "failure_summary": self.failure_summary,
            "diagnostics": self.diagnostics,
            "alpha_used": self.alpha_used,
            "attempt": self.attempt,
            "exam_id": self.exam_id,
            "report": self.report,
        }
