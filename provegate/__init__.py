"""provegate: promote a model or agent update only when it proves it is better.

The gate takes per-case pass/fail results for the current model and a
candidate, runs a paired exact McNemar test on held-out cases, checks that
never-trained families did not drop past a configurable limit, and can watch
a promoted update with Wald's SPRT so a live failure climb rolls it back.
"""

from .gate import check, decide, pair
from .io import ResultsBundle, ResultsError, load_csv, load_json, load_jsonl, load_results, parse_cases
from .rollback import RollbackMonitor
from .stats import SPRT, binom_two_sided, mcnemar_exact, mcnemar_exact_fraction, wilson
from .types import CaseResult, Decision, FamilyStats, GateRules, PairedStats

__version__ = "0.1.0"

__all__ = [
    "CaseResult",
    "Decision",
    "FamilyStats",
    "GateRules",
    "PairedStats",
    "ResultsBundle",
    "ResultsError",
    "RollbackMonitor",
    "SPRT",
    "binom_two_sided",
    "check",
    "decide",
    "load_csv",
    "load_json",
    "load_jsonl",
    "load_results",
    "mcnemar_exact",
    "mcnemar_exact_fraction",
    "pair",
    "parse_cases",
    "wilson",
    "__version__",
]
