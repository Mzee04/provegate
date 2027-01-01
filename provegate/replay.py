"""Optional replay-mix utility. This is not part of the promotion gate.

Replay-buffer helpers: mix previously passing cases with corrected mistakes.

The default mix is about half passes and half fixes, so families the current
model already handled have rows protecting them. This module only builds the
mix. It does not train a model.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence, TypeVar

T = TypeVar("T")

Item = Mapping[str, Any] | Any


def _item_id(item: Item, index: int) -> str:
    if isinstance(item, Mapping):
        for key in ("id", "case_id", "pair_id", "row_id"):
            if item.get(key) not in (None, ""):
                return str(item[key])
    return str(index)


def _dedupe(items: Sequence[T]) -> list[T]:
    seen: set[str] = set()
    out: list[T] = []
    for i, item in enumerate(items):
        key = _item_id(item, i)
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


@dataclass
class ReplayMix:
    """A training mix of previously passing rows and corrected mistakes."""

    rows: list[Any]
    n_fixes: int
    n_passes: int
    pass_share: float
    target_pass_share: float
    dropped_duplicate_fixes: int = 0
    dropped_duplicate_passes: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n": len(self.rows),
            "n_fixes": self.n_fixes,
            "n_passes": self.n_passes,
            "pass_share": self.pass_share,
            "target_pass_share": self.target_pass_share,
            "dropped_duplicate_fixes": self.dropped_duplicate_fixes,
            "dropped_duplicate_passes": self.dropped_duplicate_passes,
            "notes": list(self.notes),
            "rows": list(self.rows),
        }


def mix_replay(
    fixes: Sequence[T],
    passes: Sequence[T],
    *,
    pass_share: float = 0.5,
    seed: int | None = 0,
    shuffle: bool = True,
) -> ReplayMix:
    """Mix corrected mistakes with previously passing rows.

    `pass_share=0.5` aims for half passes and half fixes. If there are not
    enough passing rows, every available pass is used and the share is
    reported as it actually landed.
    """
    if not (0 <= pass_share < 1):
        raise ValueError("pass_share must be in [0, 1)")
    unique_fixes = _dedupe(list(fixes))
    unique_passes = _dedupe(list(passes))
    dropped_fixes = len(fixes) - len(unique_fixes)
    dropped_passes = len(passes) - len(unique_passes)
    notes: list[str] = []

    n_fixes = len(unique_fixes)
    if n_fixes == 0:
        chosen_passes = list(unique_passes)
        notes.append("no fixes were provided, so the mix is passing rows only")
    elif pass_share == 0:
        chosen_passes = []
    else:
        # n_passes / (n_fixes + n_passes) ~= pass_share
        # n_passes ~= pass_share / (1 - pass_share) * n_fixes
        want = int(round(pass_share / (1.0 - pass_share) * n_fixes))
        if want < 1 and unique_passes:
            want = 1
        if want > len(unique_passes):
            notes.append(
                f"wanted {want} previously passing rows for a {pass_share:g} pass share, "
                f"but only {len(unique_passes)} were available"
            )
            want = len(unique_passes)
        rng = random.Random(seed)
        pool = list(unique_passes)
        rng.shuffle(pool)
        chosen_passes = pool[:want]

    rows: list[Any] = list(unique_fixes) + list(chosen_passes)
    if shuffle:
        random.Random(None if seed is None else seed + 1).shuffle(rows)
    n_passes = len(chosen_passes)
    total = n_fixes + n_passes
    actual = (n_passes / total) if total else 0.0
    return ReplayMix(
        rows=rows,
        n_fixes=n_fixes,
        n_passes=n_passes,
        pass_share=actual,
        target_pass_share=pass_share,
        dropped_duplicate_fixes=dropped_fixes,
        dropped_duplicate_passes=dropped_passes,
        notes=notes,
    )


class ReplayBuffer:
    """Collect previously passing rows and corrected mistakes, then mix them."""

    def __init__(self) -> None:
        self.passes: list[Any] = []
        self.fixes: list[Any] = []

    def add_pass(self, item: Any) -> None:
        self.passes.append(item)

    def add_fix(self, item: Any) -> None:
        self.fixes.append(item)

    def extend_passes(self, items: Iterable[Any]) -> None:
        self.passes.extend(items)

    def extend_fixes(self, items: Iterable[Any]) -> None:
        self.fixes.extend(items)

    def mix(
        self,
        *,
        pass_share: float = 0.5,
        seed: int | None = 0,
        shuffle: bool = True,
    ) -> ReplayMix:
        return mix_replay(
            self.fixes,
            self.passes,
            pass_share=pass_share,
            seed=seed,
            shuffle=shuffle,
        )

    def to_dict(self) -> dict[str, Any]:
        return {"n_passes": len(self.passes), "n_fixes": len(self.fixes)}
