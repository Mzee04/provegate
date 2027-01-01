"""Split the gate's alpha across retrains.

A McNemar test at p < 0.05 on the same exam is one look. Each later retrain
is another look, so a worse model can eventually pass by luck. The default
budget is a fixed quarter of alpha for each of four tries: 0.05 / 4 = 0.0125.
A single `check()` with no attempt number still uses the caller's alpha, so
a one-off comparison does not silently become stricter.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .types import as_fraction, threshold_str


@dataclass(frozen=True)
class AlphaBudget:
    """Fixed alpha share per retrain look."""

    alpha: float = 0.05
    max_looks: int = 4

    def validate(self) -> None:
        if not (0 < self.alpha < 1):
            raise ValueError("alpha must be in (0, 1)")
        if self.max_looks < 1:
            raise ValueError("max_looks must be >= 1")

    def per_look_fraction(self) -> Fraction:
        self.validate()
        return as_fraction(self.alpha) / self.max_looks

    def per_look(self) -> float:
        return float(self.per_look_fraction())

    def alpha_for_attempt(self, attempt: int) -> float:
        """Alpha this attempt may spend. Attempts are 1-indexed."""
        self.validate()
        if attempt < 1:
            raise ValueError("attempt must be >= 1")
        if attempt > self.max_looks:
            raise ValueError(
                f"attempt {attempt} is past the {self.max_looks}-look alpha budget"
            )
        return self.per_look()

    def remaining_looks(self, used: int) -> int:
        self.validate()
        if used < 0:
            raise ValueError("used looks must be >= 0")
        return max(0, self.max_looks - used)

    def exhausted(self, used: int) -> bool:
        return self.remaining_looks(used) == 0

    def describe(self) -> str:
        share = self.per_look_fraction()
        return (
            f"alpha budget {threshold_str(as_fraction(self.alpha))} split across "
            f"{self.max_looks} looks, {threshold_str(share)} per look"
        )

    def to_dict(self) -> dict:
        return {
            "alpha": self.alpha,
            "max_looks": self.max_looks,
            "per_look": self.per_look(),
            "per_look_exact": threshold_str(self.per_look_fraction()),
        }
