"""Command line: provegate check results.jsonl"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .gate import check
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
        decision = check(
            bundle.cases,
            rules=GateRules(
                alpha=args.alpha,
                min_gain=args.min_gain,
                unseen_margin=args.unseen_margin,
            ),
            never_trained_families=families or None,
            current_name=args.current_name or bundle.current_name,
            candidate_name=args.candidate_name or bundle.candidate_name,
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
