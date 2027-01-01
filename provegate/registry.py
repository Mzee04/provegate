"""Registry of gated candidates, especially rejected ones.

A REJECT should leave a row that links the candidate, the training-row ids,
the evaluator version, and the per-family scores. A later retrain can then
see that the same batch already collapsed.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from .types import Decision


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def training_fingerprint(row_ids: Iterable[str]) -> str:
    """Stable fingerprint of a training batch from its row ids."""
    ids = sorted({str(x) for x in row_ids})
    if not ids:
        return ""
    return json.dumps(ids, separators=(",", ":"), ensure_ascii=True)


@dataclass
class RegistryRow:
    candidate_id: str
    decision: str
    training_row_ids: list[str] = field(default_factory=list)
    training_fingerprint: str = ""
    run_id: str | None = None
    evaluator_version: str | None = None
    exam_id: str | None = None
    attempt: int | None = None
    current_name: str | None = None
    candidate_name: str | None = None
    reasons: list[str] = field(default_factory=list)
    per_family: list[dict[str, Any]] = field(default_factory=list)
    heldout: dict[str, Any] | None = None
    unseen: dict[str, Any] | None = None
    recorded_at: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RegistryRow":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        payload = {k: v for k, v in data.items() if k in known}
        payload.setdefault("training_row_ids", [])
        payload.setdefault("reasons", [])
        payload.setdefault("per_family", [])
        payload.setdefault("extra", {})
        payload["training_fingerprint"] = training_fingerprint(payload["training_row_ids"])
        return cls(**payload)


class CandidateRegistry:
    """In-memory registry with optional JSON save/load. The library does not
    write files unless the caller asks it to."""

    def __init__(self, rows: Sequence[RegistryRow] | None = None) -> None:
        self.rows: list[RegistryRow] = list(rows or [])

    def record(
        self,
        decision: Decision,
        *,
        candidate_id: str,
        training_row_ids: Sequence[str] = (),
        run_id: str | None = None,
        evaluator_version: str | None = None,
        exam_id: str | None = None,
        attempt: int | None = None,
        extra: dict[str, Any] | None = None,
    ) -> RegistryRow:
        ids = [str(x) for x in training_row_ids]
        row = RegistryRow(
            candidate_id=str(candidate_id),
            decision=decision.decision,
            training_row_ids=ids,
            training_fingerprint=training_fingerprint(ids),
            run_id=run_id,
            evaluator_version=evaluator_version,
            exam_id=exam_id if exam_id is not None else decision.exam_id,
            attempt=attempt if attempt is not None else decision.attempt,
            current_name=decision.current_name,
            candidate_name=decision.candidate_name,
            reasons=list(decision.reasons),
            per_family=[item.to_dict() for item in decision.per_family],
            heldout=decision.heldout.to_dict(),
            unseen=None if decision.unseen is None else decision.unseen.to_dict(),
            recorded_at=_now(),
            extra=dict(extra or {}),
        )
        self.rows.append(row)
        return row

    def rejected(self) -> list[RegistryRow]:
        return [row for row in self.rows if row.decision == "REJECT"]

    def seen_training_set(self, row_ids: Sequence[str]) -> RegistryRow | None:
        """Return the earliest rejected row trained on the same id set, if any."""
        fingerprint = training_fingerprint(row_ids)
        if not fingerprint:
            return None
        for row in self.rejected():
            stored = training_fingerprint(row.training_row_ids) or row.training_fingerprint
            if stored == fingerprint:
                return row
        return None

    def collapsed_families(self, row: RegistryRow) -> list[str]:
        names = []
        for family in row.per_family:
            n = int(family.get("n") or 0)
            current = int(family.get("current_pass") or 0)
            candidate = int(family.get("candidate_pass") or 0)
            if n and current > 0 and candidate == 0:
                names.append(str(family.get("family")))
        return names

    def to_dict(self) -> dict[str, Any]:
        return {"rows": [row.to_dict() for row in self.rows]}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CandidateRegistry":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        rows = raw["rows"] if isinstance(raw, dict) else raw
        return cls([RegistryRow.from_dict(item) for item in rows])
