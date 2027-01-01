"""Optional training-pair utility. This is not part of the promotion gate.

Keep a training pair only if the fix still holds after a one-row data change.

A query that matches gold on one database can still be a coincidence. Change
one row so two plausible queries diverge, then keep the fix only if it still
matches gold. This module does not open a database: the caller runs the
queries and passes the verdicts or the returned rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from .io import ResultsError, parse_bool


def _norm_cell(value: Any) -> Any:
    if isinstance(value, float):
        if value.is_integer():
            return int(value)
        return round(value, 2)
    if isinstance(value, str):
        return value.strip()
    return value


def normalise_rows(rows: Sequence[Sequence[Any]] | None, *, ordered: bool = False) -> list[tuple]:
    if rows is None:
        return []
    out = [tuple(_norm_cell(cell) for cell in row) for row in rows]
    return out if ordered else sorted(out, key=repr)


def rows_equal(
    left: Sequence[Sequence[Any]] | None,
    right: Sequence[Sequence[Any]] | None,
    *,
    ordered: bool = False,
) -> bool:
    """True when two result sets match after the same normalisation Molt uses."""
    if left is None or right is None:
        return False
    return normalise_rows(left, ordered=ordered) == normalise_rows(right, ordered=ordered)


@dataclass(frozen=True)
class OneRowCheck:
    """Whether a kept fix survived a one-row perturbation."""

    original_ok: bool
    perturbed_ok: bool
    keep: bool
    reason: str
    pair_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "original_ok": self.original_ok,
            "perturbed_ok": self.perturbed_ok,
            "keep": self.keep,
            "reason": self.reason,
        }


def _as_passed(value: Any, *, field: str) -> bool:
    if isinstance(value, bool):
        return value
    return parse_bool(value, field=field)


def keep_training_pair(*, original_passed: bool, perturbed_passed: bool) -> bool:
    """Keep a pair only when the fix passed on the original data and after one row changed."""
    return _as_passed(original_passed, field="original_passed") and _as_passed(
        perturbed_passed, field="perturbed_passed"
    )


def one_row_check(
    *,
    original_passed: Any = None,
    perturbed_passed: Any = None,
    original_rows: Sequence[Sequence[Any]] | None = None,
    original_gold: Sequence[Sequence[Any]] | None = None,
    perturbed_rows: Sequence[Sequence[Any]] | None = None,
    perturbed_gold: Sequence[Sequence[Any]] | None = None,
    ordered: bool = False,
    pair_id: str | None = None,
) -> OneRowCheck:
    """Decide whether a training fix is a real fix or a one-database coincidence.

    Pass either boolean verdicts or the result rows. Rows win when both the
    candidate rows and the gold rows are given.
    """
    if original_rows is not None and original_gold is not None:
        original_ok = rows_equal(original_rows, original_gold, ordered=ordered)
    elif original_passed is not None:
        original_ok = _as_passed(original_passed, field="original_passed")
    else:
        raise ValueError("one_row_check needs original_passed or original rows and gold")

    if perturbed_rows is not None and perturbed_gold is not None:
        perturbed_ok = rows_equal(perturbed_rows, perturbed_gold, ordered=ordered)
    elif perturbed_passed is not None:
        perturbed_ok = _as_passed(perturbed_passed, field="perturbed_passed")
    else:
        raise ValueError("one_row_check needs perturbed_passed or perturbed rows and gold")

    keep = keep_training_pair(original_passed=original_ok, perturbed_passed=perturbed_ok)
    if not original_ok:
        reason = "fix did not match gold on the original data"
    elif not perturbed_ok:
        reason = "fix matched gold on the original data but not after one row changed"
    else:
        reason = "fix matched gold on the original data and after one row changed"
    return OneRowCheck(
        original_ok=original_ok,
        perturbed_ok=perturbed_ok,
        keep=keep,
        reason=reason,
        pair_id=pair_id,
    )


def filter_training_pairs(
    pairs: Iterable[Mapping[str, Any]],
    *,
    original_key: str = "original_passed",
    perturbed_key: str = "perturbed_passed",
    id_key: str = "pair_id",
) -> tuple[list[dict[str, Any]], list[OneRowCheck]]:
    """Split candidate training pairs into kept rows and one-row check records.

    Each mapping needs the original and perturbed pass flags. Extra keys are
    copied onto kept rows.
    """
    kept: list[dict[str, Any]] = []
    checks: list[OneRowCheck] = []
    for i, pair in enumerate(pairs):
        pair_id = pair.get(id_key) or pair.get("id") or pair.get("case_id") or str(i)
        if original_key not in pair or perturbed_key not in pair:
            raise ResultsError(
                f"training pair {pair_id!r} needs {original_key} and {perturbed_key}"
            )
        check = one_row_check(
            original_passed=pair.get(original_key),
            perturbed_passed=pair.get(perturbed_key),
            pair_id=str(pair_id),
        )
        checks.append(check)
        if check.keep:
            kept.append(dict(pair))
    return kept, checks
