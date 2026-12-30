# provegate

```python
from provegate import check, load_results
decision = check(load_results("results.jsonl").cases, never_trained_families=["never_seen"])
print(decision.decision, decision.reasons)
```

`provegate` answers one question: should a candidate model or agent update be promoted over the current one? It promotes only when the candidate proves it is better on held-out cases it never saw, and it can roll a promoted update back if the live failure rate climbs.

## The Molt rejection

The gate, the statistics, and the rollback rule come from [Molt](https://github.com/Mzee04/molt), an agent that trained a cheaper model from its own mistakes and refused to switch until that model won on cases it never trained on.

The one live run is recorded in [`runs/real-20261229.json`](https://github.com/Mzee04/molt/blob/main/runs/real-20261229.json). AutoScientist finished with its own best win rate of 0.4097. Molt ignored that number and ran its gate:

| Exam | Current (`gemma-4-26b-a4b-it`) | Trained candidate |
|---|---|---|
| Held-out questions (94) | 57/94 | 25/94 |
| Never-trained families (45) | 45/45 | 40/45 |

On the held-out questions the candidate won 12 disagreements and lost 44. McNemar's exact two-sided p-value is `2.0876568218419767e-05` (Molt printed `2.09e-05`). On the never-trained families the candidate fell from 45/45 to 40/45, a drop of 5/45, past the 5/100 limit. The gate rejected the update, and `gemma-4-26b-a4b-it` stayed in place.

`python examples/molt_real_gate.py` rebuilds that decision from the run file and asserts `REJECT`. The 94 held-out rows are copied from `last_report.per_case`. The run file does not store never-trained per-case rows, only family aggregates: `distinct_products` 40/40 vs 40/40, and `busiest_weekday` 5/5 vs 0/5. Those aggregates uniquely determine every never-trained pass/fail. The example uses placeholder case ids for that split and does not invent outcomes.

## Install

```bash
pip install provegate
```

Python 3.10+. No runtime dependencies. The library makes no network calls.

From a checkout:

```bash
pip install -e ".[dev]"
python -m pytest -q
```

## CLI

```bash
provegate check results.jsonl
provegate check results.csv --never-trained distinct_products,busiest_weekday
provegate check results.json --json
```

Exit codes: `0` PROMOTE, `1` REJECT, `2` INCONCLUSIVE, `3` input error.

Each input row needs a case id, a family, and pass/fail for the current model and the candidate. JSONL and CSV use those columns. A JSON file may be a list of rows, or an object with a `cases` list and optional `never_trained_families`.

Accepted field names:

- case id: `case_id`, `case`, `id`
- current result: `current_passed`, `current`, `incumbent_passed`, `incumbent`
- candidate result: `candidate_passed`, `candidate`
- optional split: `split` = `heldout` or `unseen`

## API

### `check(results, *, rules=None, never_trained_families=None, current_name="current", candidate_name="candidate") -> Decision`

`results` is a sequence of dicts or `CaseResult` objects. Cases whose family is in `never_trained_families`, or whose `split` is `unseen`, are held out of the McNemar test and used only for the no-regression check.

### `Decision`

- `decision`: `PROMOTE`, `REJECT`, or `INCONCLUSIVE`
- `reasons`: plain sentences with exact counts and the exact McNemar p-value
- `heldout`, `unseen`: `PairedStats` with `n`, pass counts, wins, losses, p-value, rates, gain, and Wilson 95% intervals
- `per_family`: per-family counts
- `report`: Markdown report
- `to_dict()`: the same fields as JSON-ready data

### Decision rules

Defaults match Molt: `alpha=0.05`, `min_gain=0.03`, `unseen_margin=0.05`.

- **PROMOTE** only if the held-out gain is at least `min_gain`, McNemar p is under `alpha`, the candidate won more disagreements than it lost, and never-trained families did not drop by more than `unseen_margin`.
- **REJECT** if McNemar is significant and the candidate lost more disagreements, or if never-trained families dropped past the limit.
- **INCONCLUSIVE** if the candidate is not proven better and not proven worse. Ties, zero disagreements, tiny samples, and all-pass exams land here unless the never-trained check already failed.

If you name never-trained families and those families are missing, the gate will not promote.

Comparisons use exact fractions. `0.03` is treated as `3/100`. Reasons print counts such as `25/94`, not rounded percents.

### Loaders

- `load_results(path)` reads `.json`, `.jsonl`, or `.csv` and returns a `ResultsBundle`
- `load_json`, `load_jsonl`, `load_csv`, `parse_cases`

### Rollback

```python
from provegate import RollbackMonitor

monitor = RollbackMonitor.from_decision(decision)  # only after PROMOTE
state = monitor.update(failed=True)  # "watching", "holding", or "rollback"
```

H0 is the worst held-out failure rate the candidate's Wilson 95% interval still allows, clamped the way Molt clamped it: `p0 = min(0.9, max(0.02, 1 - candidate_ci_low))`. H1 is 10 points worse, capped at 0.97. SPRT alpha is 0.02 and beta is 0.10. Crossing the upper bound means roll back. Crossing the lower bound means the candidate is holding; the test restarts and keeps watching.

### Statistics

- `mcnemar_exact(b, c)` / `mcnemar_exact_fraction(b, c)`
- `wilson(k, n)`
- `SPRT(p0, p1, alpha=0.05, beta=0.10)`
- `pair(current_flags, candidate_flags)`

## When to use it

Use the gate when you are about to replace a working model or agent and you can score both versions on the same held-out cases:

- **Fine-tunes.** Score the base model and the fine-tune on questions that were not in the training set. A training-set win is not enough.
- **Prompt changes.** A new system prompt can lift one family and sink another. Pair the two prompts on the same cases.
- **Agent upgrades.** New tools, planners, or cheaper models go live only if they beat the current agent on cases they were not tuned on.

Keep a never-trained family split if the update was fit to a known set of task types. That is the check that caught Molt's `busiest_weekday` collapse.

After a promotion, feed live pass/fail into `RollbackMonitor`. If the failure rate climbs past what the gate's interval allowed, roll back.

## Limits

- The gate needs paired binary outcomes. It does not score free-text quality, latency, or cost.
- McNemar uses only disagreements. If the two versions almost never disagree, the result is inconclusive even on a large exam.
- A small held-out set often cannot prove a 3-point gain. Inconclusive means keep the current model.
- The never-trained check is a drop limit on the pooled never-trained pass rate, not a per-family significance test.
- Wilson intervals describe the exam sample. They are not a guarantee about live traffic.
- SPRT assumes independent live trials and a stable failure rate. It is a monitor, not a second exam.
- The library does not run models, call APIs, or store results. You bring the per-case verdicts.

## License

MIT
