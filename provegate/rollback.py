"""Post-promotion rollback using Wald's SPRT, matching Molt's monitor."""

from __future__ import annotations

from .stats import SPRT
from .types import Decision


class RollbackMonitor:
    """Watch a promoted candidate's live failures and say when to roll back.

    H0 is the worst failure rate the gate's 95% Wilson interval still allows
    for the candidate on the held-out set. H1 is `slack` worse than that.
    Crossing the SPRT upper bound means the live failure rate has climbed
    past what the gate promised. Each time the test accepts H0 and restarts,
    the next look spends a smaller share of alpha, so watching for thousands
    of requests does not inflate the false-rollback rate.
    """

    def __init__(
        self,
        p0: float,
        p1: float,
        alpha: float = 0.02,
        beta: float = 0.10,
    ):
        self.sprt = SPRT(p0, p1, alpha=alpha, beta=beta)

    @classmethod
    def from_decision(
        cls,
        decision: Decision,
        *,
        slack: float = 0.10,
        alpha: float = 0.02,
        beta: float = 0.10,
    ) -> "RollbackMonitor":
        if decision.decision != "PROMOTE":
            raise ValueError("rollback monitoring starts only after a PROMOTE decision")
        if slack <= 0:
            raise ValueError("slack must be > 0")
        # Same bounds Molt used: a model is not rolled back just because the
        # held-out sample flattered it, and p1 stays inside (p0, 1).
        p0 = min(0.9, max(0.02, 1 - decision.heldout.candidate_ci[0]))
        p1 = min(0.97, p0 + slack)
        if not (p0 < p1):
            raise ValueError("could not form SPRT hypotheses from the gate interval")
        return cls(p0, p1, alpha=alpha, beta=beta)

    def update(self, failed: bool) -> str:
        """Record one live verdict. Returns watching, holding, or rollback."""
        return self.sprt.update(failed)

    def to_dict(self) -> dict:
        return self.sprt.to_dict()

    @property
    def n(self) -> int:
        return self.sprt.n

    @property
    def failures(self) -> int:
        return self.sprt.failures
