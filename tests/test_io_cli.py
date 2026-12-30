import json
from pathlib import Path

import pytest

from provegate.cli import main
from provegate.io import ResultsError, load_results, parse_bool


def _write_jsonl(path: Path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_parse_bool_aliases():
    assert parse_bool("PASS", field="x") is True
    assert parse_bool("failed", field="x") is False
    assert parse_bool(1, field="x") is True
    with pytest.raises(ResultsError):
        parse_bool("maybe", field="x")


def test_load_jsonl_csv_and_json(tmp_path):
    rows = [
        {"case_id": "a", "family": "f", "current_passed": True, "candidate_passed": False},
        {"case": "b", "family": "f", "incumbent": False, "candidate": True},
    ]
    jsonl = tmp_path / "r.jsonl"
    _write_jsonl(jsonl, rows)
    loaded = load_results(jsonl)
    assert [c.case_id for c in loaded.cases] == ["a", "b"]
    assert loaded.cases[1].current_passed is False

    csv_path = tmp_path / "r.csv"
    csv_path.write_text(
        "case_id,family,current_passed,candidate_passed\n"
        "a,f,true,false\n"
        "b,f,0,1\n",
        encoding="utf-8",
    )
    loaded = load_results(csv_path)
    assert loaded.cases[0].candidate_passed is False
    assert loaded.cases[1].candidate_passed is True

    js = tmp_path / "r.json"
    js.write_text(json.dumps({
        "cases": rows,
        "never_trained_families": ["never"],
        "current_name": "old",
        "candidate_name": "new",
    }), encoding="utf-8")
    loaded = load_results(js)
    assert loaded.never_trained_families == ["never"]
    assert loaded.current_name == "old"


def test_cli_check_jsonl(tmp_path, capsys):
    rows = []
    for i in range(12):
        rows.append({"case_id": f"w{i}", "family": "held", "current_passed": False, "candidate_passed": True, "split": "heldout"})
    for i in range(50):
        rows.append({"case_id": f"p{i}", "family": "held", "current_passed": True, "candidate_passed": True, "split": "heldout"})
    for i in range(20):
        rows.append({"case_id": f"u{i}", "family": "never", "current_passed": True, "candidate_passed": True, "split": "unseen"})
    path = tmp_path / "results.jsonl"
    _write_jsonl(path, rows)
    code = main(["check", str(path)])
    out = capsys.readouterr().out
    assert code == 0
    assert "PROMOTE" in out


def test_cli_reject_exit_code(tmp_path, capsys):
    rows = []
    i = 0
    for _ in range(13):
        rows.append({"case_id": f"c{i}", "family": "held", "current_passed": True, "candidate_passed": True}); i += 1
    for _ in range(44):
        rows.append({"case_id": f"c{i}", "family": "held", "current_passed": True, "candidate_passed": False}); i += 1
    for _ in range(12):
        rows.append({"case_id": f"c{i}", "family": "held", "current_passed": False, "candidate_passed": True}); i += 1
    for _ in range(25):
        rows.append({"case_id": f"c{i}", "family": "held", "current_passed": False, "candidate_passed": False}); i += 1
    path = tmp_path / "results.jsonl"
    _write_jsonl(path, rows)
    code = main(["check", str(path), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert payload["decision"] == "REJECT"
    assert payload["heldout"]["wins"] == 12
    assert payload["heldout"]["losses"] == 44


def test_cli_bad_file_returns_3(tmp_path, capsys):
    path = tmp_path / "bad.jsonl"
    path.write_text("{not json\n", encoding="utf-8")
    code = main(["check", str(path)])
    assert code == 3
    assert "provegate:" in capsys.readouterr().err
