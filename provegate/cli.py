"""Command line: provegate check results.jsonl"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .budget import AlphaBudget
from .gate import check, check_vintages
from .io import ResultsError, load_results
from .types import GateRules

_EXIT = {"PROMOTE": 0, "REJECT": 1, "INCONCLUSIVE": 2}


def _split_families(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="provegate",
        description="Promote a candidate only if it beats the current model on held-out cases.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    check_p = sub.add_parser("check", help="gate a results file (JSON, JSONL, or CSV)")
    check_p.add_argument("results", help="path to results.jsonl, results.json, or results.csv")
    check_p.add_argument(
        "--never-trained",
        default="",
        help="comma-separated family names that never appeared in training",
    )
    check_p.add_argument("--alpha", type=float, default=0.05)
    check_p.add_argument("--min-gain", type=float, default=0.03)
    check_p.add_argument("--unseen-margin", type=float, default=0.05)
    check_p.add_argument("--family-margin", type=float, default=0.20)
    check_p.add_argument("--min-family-size", type=int, default=5)
    check_p.add_argument("--unseen-noise-cases", type=int, default=3)
    check_p.add_argument("--max-error-rate", type=float, default=0.05)
    check_p.add_argument("--attempt", type=int, default=None, help="1-indexed retrain look; spends alpha/max-looks")
    check_p.add_argument("--max-looks", type=int, default=4)
    check_p.add_argument("--exam-id", default=None)
    check_p.add_argument("--vintage", default=None, help="second-vintage holdout results file")
    check_p.add_argument("--vintage-id", default=None)
    check_p.add_argument("--vintage-size", type=int, default=None)
    check_p.add_argument("--current-name", default=None)
    check_p.add_argument("--candidate-name", default=None)
    check_p.add_argument("--json", action="store_true", help="print the structured decision as JSON")
    check_p.add_argument("--report", default=None, help="also write the Markdown report to this path")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd != "check":
        parser.error("unknown command")
    try:
        bundle = load_results(args.results)
        families = _split_families(args.never_trained) or bundle.never_trained_families
        rules = GateRules(
            alpha=args.alpha,
            min_gain=args.min_gain,
            unseen_margin=args.unseen_margin,
            family_margin=args.family_margin,
            max_looks=args.max_looks,
            min_family_size=args.min_family_size,
            unseen_noise_cases=args.unseen_noise_cases,
            max_error_rate=args.max_error_rate,
        )
        budget = None
        if args.attempt is not None:
            budget = AlphaBudget(alpha=args.alpha, max_looks=args.max_looks)
        current_name = args.current_name or bundle.current_name
        candidate_name = args.candidate_name or bundle.candidate_name
        if args.vintage:
            vintage = load_results(args.vintage)
            decision = check_vintages(
                bundle.cases,
                vintage.cases,
                rules=rules,
                never_trained_families=families or None,
                current_name=current_name,
                candidate_name=candidate_name,
                attempt=args.attempt,
                budget=budget,
                exam_id=args.exam_id,
                vintage_id=args.vintage_id,
                vintage_size=args.vintage_size,
            )
        else:
            decision = check(
                bundle.cases,
                rules=rules,
                never_trained_families=families or None,
                current_name=current_name,
                candidate_name=candidate_name,
                attempt=args.attempt,
                budget=budget,
                exam_id=args.exam_id,
            )
    except (ResultsError, ValueError, OSError) as exc:
        print(f"provegate: {exc}", file=sys.stderr)
        return 3

    if args.report:
        Path(args.report).write_text(decision.report, encoding="utf-8")
    if args.json:
        payload = decision.to_dict()
        print(json.dumps(payload, indent=2))
    else:
        print(decision.report, end="")
    return _EXIT[decision.decision]


if __name__ == "__main__":
    raise SystemExit(main())
