"""provegate: promote a model or agent update only when it proves it is better.

The gate takes per-case pass/fail results for the current model and a
candidate, runs a paired exact McNemar test on held-out cases, checks that
never-trained families did not drop past a configurable limit, applies a
per-family floor, and can watch a promoted update with Wald's SPRT so a live
failure climb rolls it back.
"""

from .budget import AlphaBudget
from .diagnose import Diagnostics, diagnose
from .gate import DualDecision, check, check_vintages, decide, pair
from .io import ResultsBundle, ResultsError, load_csv, load_json, load_jsonl, load_results, parse_cases
from .pairs import OneRowCheck, filter_training_pairs, keep_training_pair, one_row_check, rows_equal
from .reasons import classify_reason, summarize_failures
from .registry import CandidateRegistry, RegistryRow, training_fingerprint
from .replay import ReplayBuffer, ReplayMix, mix_replay
from . import utils
from .rollback import RollbackMonitor
from .stats import SPRT, binom_two_sided, mcnemar_exact, mcnemar_exact_fraction, wilson
from .types import CaseResult, Decision, FamilyStats, GateRules, PairedStats, format_p_value

__version__ = "0.3.1"

__all__ = [
    "AlphaBudget",
    "CandidateRegistry",
    "CaseResult",
    "Decision",
    "Diagnostics",
    "DualDecision",
    "FamilyStats",
    "GateRules",
    "OneRowCheck",
    "PairedStats",
    "RegistryRow",
    "ReplayBuffer",
    "ReplayMix",
    "ResultsBundle",
    "ResultsError",
    "RollbackMonitor",
    "SPRT",
    "binom_two_sided",
    "check",
    "check_vintages",
    "classify_reason",
    "decide",
    "diagnose",
    "filter_training_pairs",
    "format_p_value",
    "keep_training_pair",
    "load_csv",
    "load_json",
    "load_jsonl",
    "load_results",
    "mcnemar_exact",
    "mcnemar_exact_fraction",
    "mix_replay",
    "one_row_check",
    "pair",
    "parse_cases",
    "rows_equal",
    "summarize_failures",
    "training_fingerprint",
    "wilson",
    "__version__",
]
