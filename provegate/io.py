"""Pandas-free loaders for per-case gate results."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .types import CaseResult

_TRUE = {"1", "true", "t", "yes", "y", "pass", "passed", "ok", "success"}
_FALSE = {"0", "false", "f", "no", "n", "fail", "failed", "failure"}
_ERRORED = {"errored", "error", "errored_out"}

_CASE_KEYS = ("case_id", "case", "id")
_FAMILY_KEYS = ("family",)
_CURRENT_KEYS = ("current_passed", "current", "incumbent_passed", "incumbent")
_CANDIDATE_KEYS = ("candidate_passed", "candidate")
_CURRENT_OUTCOME_KEYS = ("current_outcome", "incumbent_outcome")
_CANDIDATE_OUTCOME_KEYS = ("candidate_outcome", "outcome")
_CURRENT_ERRORED_KEYS = ("current_errored", "incumbent_errored", "current_error")
_CANDIDATE_ERRORED_KEYS = ("candidate_errored", "candidate_error")
_SPLIT_KEYS = ("split",)
_UNSEEN_KEYS = ("unseen", "never_trained")
_CURRENT_REASON_KEYS = ("current_reason", "incumbent_reason", "current_fail_reason")
_CANDIDATE_REASON_KEYS = ("candidate_reason", "reason", "fail_reason", "failure_reason")
_CURRENT_ANSWER_KEYS = ("current_answer", "incumbent_answer", "current_sql", "incumbent_sql")
_CANDIDATE_ANSWER_KEYS = ("candidate_answer", "answer", "candidate_sql", "sql")


class ResultsError(ValueError):
    """Raised when a results file or record cannot be read."""


@dataclass
class ResultsBundle:
    cases: list[CaseResult]
    never_trained_families: list[str] = field(default_factory=list)
    current_name: str = "current"
    candidate_name: str = "candidate"


def parse_bool(value: Any, *, field: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1) and not isinstance(value, bool):
        return bool(value)
    if isinstance(value, float) and value in (0.0, 1.0):
        return bool(value)
    if isinstance(value, str):
        key = value.strip().lower()
        if key in _TRUE:
            return True
        if key in _FALSE:
            return False
    raise ResultsError(f"{field} must be a pass/fail value, got {value!r}")


def parse_outcome(value: Any, *, field: str) -> tuple[bool, bool]:
    """Return (passed, errored). Errored is a third outcome, not a fail."""
    if isinstance(value, str) and value.strip().lower() in _ERRORED:
        return False, True
    return parse_bool(value, field=field), False


def _optional_bool(record: Mapping[str, Any], keys: Sequence[str], *, field: str) -> bool | None:
    raw = _first(record, keys)
    if raw is None:
        return None
    return parse_bool(raw, field=field)


def _first(record: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in record and record[key] is not None and record[key] != "":
            return record[key]
    return None


def _parse_split(record: Mapping[str, Any]) -> str | None:
    raw = _first(record, _SPLIT_KEYS)
    if raw is not None:
        split = str(raw).strip().lower()
        if split in {"heldout", "held-out", "held_out", "exam"}:
            return "heldout"
        if split in {"unseen", "never_trained", "never-trained", "nevertrained"}:
            return "unseen"
        raise ResultsError(f"split must be heldout or unseen, got {raw!r}")
    flag = _first(record, _UNSEEN_KEYS)
    if flag is None:
        return None
    return "unseen" if parse_bool(flag, field="unseen") else "heldout"


# Only infrastructure / provider failures are errored. Model-side outcomes
# such as sql_error, timeout, no_sql, and unsafe stay scored losses.
_INFRA_ERROR_REASONS = {
    "api_error",
    "inference_error",
    "model_error",
    "provider_error",
    "provider_timeout",
    "rate_limit",
    "rate_limited",
    "http_error",
    "server_error",
    "internal_error",
    "connection_error",
    "network_error",
    "unavailable",
    "service_unavailable",
    "bad_gateway",
    "gateway_timeout",
    "call_failed",
    "no_response",
}


def _reason_is_error(reason: str | None) -> bool:
    if reason is None or str(reason).strip() == "":
        return False
    key = str(reason).strip().lower().replace("-", "_").replace(" ", "_")
    if key in _INFRA_ERROR_REASONS:
        return True
    if "rate_limit" in key or "provider" in key:
        return True
    if key.endswith("_5xx") or key in {"5xx", "502", "503", "504"}:
        return True
    if "api" in key and "error" in key:
        return True
    return False


def _optional_text(record: Mapping[str, Any], keys: Sequence[str]) -> str | None:
    raw = _first(record, keys)
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


def parse_case(record: Mapping[str, Any] | CaseResult, *, index: int | None = None) -> CaseResult:
    if isinstance(record, CaseResult):
        return record
    if not isinstance(record, Mapping):
        where = f" at index {index}" if index is not None else ""
        raise ResultsError(f"each result must be a mapping{where}")
    case_id = _first(record, _CASE_KEYS)
    family = _first(record, _FAMILY_KEYS)
    current = _first(record, _CURRENT_KEYS)
    candidate = _first(record, _CANDIDATE_KEYS)
    current_outcome = _first(record, _CURRENT_OUTCOME_KEYS)
    candidate_outcome = _first(record, _CANDIDATE_OUTCOME_KEYS)
    current_errored_flag = _optional_bool(record, _CURRENT_ERRORED_KEYS, field="current_errored")
    candidate_errored_flag = _optional_bool(record, _CANDIDATE_ERRORED_KEYS, field="candidate_errored")
    where = f" for case {case_id!r}" if case_id is not None else (
        f" at index {index}" if index is not None else ""
    )
    if case_id is None:
        raise ResultsError(f"missing case id{where}")
    if family is None:
        raise ResultsError(f"missing family{where}")
    if current is None and current_outcome is None and not current_errored_flag:
        raise ResultsError(f"missing current pass/fail{where}")
    if candidate is None and candidate_outcome is None and not candidate_errored_flag:
        raise ResultsError(f"missing candidate pass/fail{where}")

    current_passed, current_errored = False, bool(current_errored_flag)
    candidate_passed, candidate_errored = False, bool(candidate_errored_flag)
    if current_outcome is not None:
        current_passed, outcome_errored = parse_outcome(current_outcome, field=f"current_outcome{where}")
        current_errored = current_errored or outcome_errored
    elif current is not None:
        current_passed, outcome_errored = parse_outcome(current, field=f"current_passed{where}")
        current_errored = current_errored or outcome_errored
    if candidate_outcome is not None:
        candidate_passed, outcome_errored = parse_outcome(
            candidate_outcome, field=f"candidate_outcome{where}"
        )
        candidate_errored = candidate_errored or outcome_errored
    elif candidate is not None:
        candidate_passed, outcome_errored = parse_outcome(candidate, field=f"candidate_passed{where}")
        candidate_errored = candidate_errored or outcome_errored

    current_reason = _optional_text(record, _CURRENT_REASON_KEYS)
    candidate_reason = _optional_text(record, _CANDIDATE_REASON_KEYS)
    # A lone `reason` field is the candidate verdict in Molt traces. Do not
    # treat it as the current model's reason as well.
    if current_reason is None and "reason" in record and "candidate_reason" not in record:
        if not candidate_passed and current_passed:
            candidate_reason = candidate_reason or _optional_text(record, ("reason",))
    # Infrastructure / API failures are errored. A model-side fail such as
    # sql_error, timeout, no_sql, or unsafe stays a scored loss.
    if not current_passed and _reason_is_error(current_reason):
        current_errored = True
    if not candidate_passed and _reason_is_error(candidate_reason):
        candidate_errored = True
    return CaseResult(
        case_id=str(case_id),
        family=str(family),
        current_passed=current_passed,
        candidate_passed=candidate_passed,
        split=_parse_split(record),
        current_reason=current_reason,
        candidate_reason=candidate_reason,
        current_answer=_optional_text(record, _CURRENT_ANSWER_KEYS),
        candidate_answer=_optional_text(record, _CANDIDATE_ANSWER_KEYS),
        current_errored=current_errored,
        candidate_errored=candidate_errored,
    )


def parse_cases(records: Iterable[Mapping[str, Any] | CaseResult]) -> list[CaseResult]:
    cases = [parse_case(record, index=i) for i, record in enumerate(records)]
    seen: set[str] = set()
    for case in cases:
        if case.case_id in seen:
            raise ResultsError(f"duplicate case id {case.case_id!r}")
        seen.add(case.case_id)
    return cases


def _bundle_from_obj(obj: Any) -> ResultsBundle:
    if isinstance(obj, list):
        return ResultsBundle(cases=parse_cases(obj))
    if isinstance(obj, dict):
        records = obj.get("cases", obj.get("results", obj.get("per_case")))
        if records is None:
            raise ResultsError("JSON object must contain a cases, results, or per_case list")
        families = obj.get("never_trained_families") or obj.get("unseen_families") or []
        if isinstance(families, str):
            families = [part.strip() for part in families.split(",") if part.strip()]
        return ResultsBundle(
            cases=parse_cases(records),
            never_trained_families=[str(f) for f in families],
            current_name=str(obj.get("current_name") or obj.get("incumbent") or "current"),
            candidate_name=str(obj.get("candidate_name") or obj.get("candidate") or "candidate"),
        )
    raise ResultsError("JSON results must be a list or an object with a cases list")


def load_json(path: str | Path) -> ResultsBundle:
    text = Path(path).read_text(encoding="utf-8")
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ResultsError(f"invalid JSON in {path}: {exc}") from exc
    return _bundle_from_obj(obj)


def load_jsonl(path: str | Path) -> ResultsBundle:
    cases: list[Any] = []
    with Path(path).open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                cases.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ResultsError(f"invalid JSONL at {path}:{lineno}: {exc}") from exc
    return ResultsBundle(cases=parse_cases(cases))


def load_csv(path: str | Path) -> ResultsBundle:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ResultsError(f"CSV {path} has no header row")
        rows = list(reader)
    return ResultsBundle(cases=parse_cases(rows))


def load_results(path: str | Path) -> ResultsBundle:
    """Load per-case results from JSON, JSONL, or CSV."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".jsonl":
        return load_jsonl(p)
    if suffix == ".json":
        return load_json(p)
    if suffix == ".csv":
        return load_csv(p)
    # Sniff: JSONL if the first non-empty line is an object and the file is not one JSON value.
    text = p.read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("["):
        return _bundle_from_obj(json.loads(text))
    if stripped.startswith("{"):
        try:
            return _bundle_from_obj(json.loads(text))
        except json.JSONDecodeError:
            return load_jsonl(p)
    if "," in (stripped.splitlines()[0] if stripped else ""):
        return load_csv(p)
    raise ResultsError(f"cannot tell whether {path} is JSON, JSONL, or CSV")
