"""Dependency-free statistics used by the gate and the rollback monitor.

McNemar's exact test, the Wilson score interval, and Wald's sequential
probability ratio test are the same procedures Molt used. The exact test is
computed with integer binomial coefficients so the p-value is a dyadic
rational, not a rounded float.
"""

from __future__ import annotations

import math
from fractions import Fraction


def binom_two_sided_fraction(k: int, n: int) -> Fraction:
    """Exact two-sided p-value for k successes in n trials at p = 1/2."""
    if n == 0:
        return Fraction(1)
    if k < 0 or k > n:
        raise ValueError("k must be between 0 and n")
    k = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(k + 1))
    p = Fraction(2 * tail, 2 ** n)
    return p if p < 1 else Fraction(1)


def binom_two_sided(k: int, n: int) -> float:
    """Two-sided binomial p-value at p = 0.5, as a float."""
    return float(binom_two_sided_fraction(k, n))


def mcnemar_exact_fraction(b: int, c: int) -> Fraction:
    """Exact McNemar p-value.

    b = candidate right and current wrong; c = the reverse.
    Ties carry no information.
    """
    if b < 0 or c < 0:
        raise ValueError("disagreement counts must be >= 0")
    return binom_two_sided_fraction(min(b, c), b + c)


def mcnemar_exact(b: int, c: int) -> float:
    """McNemar exact two-sided p-value as a float."""
    return float(mcnemar_exact_fraction(b, c))


def wilson(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a proportion."""
    if n < 0 or k < 0 or k > n:
        raise ValueError("need 0 <= k <= n")
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def _spent_alpha(alpha: float, round_index: int) -> float:
    """Alpha for restart `round_index` (0-based).

    Each restart is another look at the same live stream. Spending
    alpha / ((k+1)(k+2)) on look k keeps the infinite sum equal to alpha,
    so a model that stays at the promised rate is not rolled back just
    because the monitor kept watching.
    """
    k = max(0, int(round_index))
    return alpha / ((k + 1) * (k + 2))


class SPRT:
    """Wald's sequential probability ratio test on a live failure rate.

    H0: failure rate = p0 (what the gate measured). H1: failure rate = p1 (worse).
    Crossing the upper bound means the new model is failing more often than the
    gate promised, so the update should be rolled back. Crossing the lower bound
    means it is holding up; the test then restarts so it keeps watching.

    Restarts spend a shrinking share of alpha. Without that, a model failing at
    exactly the promised rate was rolled back in most long runs, because each
    restart was a fresh test at the original alpha.
    """

    def __init__(self, p0: float, p1: float, alpha: float = 0.05, beta: float = 0.10):
        if not (0 < p0 < p1 < 1):
            raise ValueError("need 0 < p0 < p1 < 1")
        if not (0 < alpha < 1 and 0 < beta < 1):
            raise ValueError("need 0 < alpha < 1 and 0 < beta < 1")
        self.p0, self.p1, self.alpha, self.beta = p0, p1, alpha, beta
        self.llr = 0.0
        self.n = 0
        self.failures = 0
        self.accepted_rounds = 0
        self.round_alpha = _spent_alpha(alpha, 0)
        self._set_bounds()

    def _set_bounds(self) -> None:
        self.round_alpha = _spent_alpha(self.alpha, self.accepted_rounds)
        self.upper = math.log((1 - self.beta) / self.round_alpha)
        self.lower = math.log(self.beta / (1 - self.round_alpha))

    def update(self, failed: bool) -> str:
        self.n += 1
        self.failures += int(bool(failed))
        if failed:
            self.llr += math.log(self.p1 / self.p0)
        else:
            self.llr += math.log((1 - self.p1) / (1 - self.p0))
        if self.llr >= self.upper:
            return "rollback"
        if self.llr <= self.lower:
            self.llr = 0.0
            self.accepted_rounds += 1
            self._set_bounds()
            return "holding"
        return "watching"

    def to_dict(self) -> dict:
        return {
            "p0": self.p0,
            "p1": self.p1,
            "alpha": self.alpha,
            "round_alpha": self.round_alpha,
            "beta": self.beta,
            "llr": self.llr,
            "upper": self.upper,
            "lower": self.lower,
            "n": self.n,
            "failures": self.failures,
            "accepted_rounds": self.accepted_rounds,
        }
