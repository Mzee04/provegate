"""Optional utilities that sit beside the gate.

Replay mixing and training-pair filters help a trainer assemble a batch.
They do not decide whether a candidate is promoted. Import them from here
or from `provegate.replay` / `provegate.pairs`. The top-level package still
re-exports the same names so existing callers keep working.
"""

from .pairs import OneRowCheck, filter_training_pairs, keep_training_pair, one_row_check, rows_equal
from .replay import ReplayBuffer, ReplayMix, mix_replay

__all__ = [
    "OneRowCheck",
    "ReplayBuffer",
    "ReplayMix",
    "filter_training_pairs",
    "keep_training_pair",
    "mix_replay",
    "one_row_check",
    "rows_equal",
]
