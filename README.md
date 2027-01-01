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
provegate check fresh.jsonl --attempt 2 --vintage vintage.jsonl --vintage-size 94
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
- `family_floor_failures`, `control_regressions`, `failure_summary`, `diagnostics`
- `report`: Markdown report
- `to_dict()`: the same fields as JSON-ready data

### Decision rules

Defaults: `alpha=0.05`, `min_gain=0.03`, `unseen_margin=0.05`, `family_margin=0.25`, `max_looks=4`.

- **PROMOTE** only if the held-out gain is at least `min_gain`, McNemar p is under `alpha`, the candidate won more disagreements than it lost, never-trained families did not drop by more than `unseen_margin`, and no family dropped by more than `family_margin`.
- **REJECT** if McNemar is significant and the candidate lost more disagreements, if never-trained families dropped past the limit, or if any family dropped past the per-family floor.
- **INCONCLUSIVE** if the candidate is not proven better and not proven worse. Ties, zero disagreements, tiny samples, and all-pass exams land here unless a reject rule already failed.

A one-off `check()` still uses `alpha=0.05`. On a retrain, pass `attempt=` so each look spends a fixed share of that alpha: default `0.05 / 4 = 0.0125` for four looks. A fifth look cannot promote. That budget is why a later candidate cannot keep rolling the same exam at p < 0.05 until luck lands.

The per-family floor is there so a model can win overall McNemar, wipe out one family, and still be stopped. Set `family_margin=1.0` to turn the floor off.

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

### Follow-up helpers

These sit beside the gate. They do not train a model, call Adaption, or open a network connection.

Failure reasons, wrong rows vs never ran:

```python
from provegate import classify_reason, summarize_failures
classify_reason("sql_error", passed=False)   # "never_ran"
classify_reason("wrong_result", passed=False)  # "wrong_rows"
summarize_failures(cases)
```

Optional result fields: `current_reason`, `candidate_reason`, `current_answer`, `candidate_answer`. Aliases include `reason` for the candidate verdict.

One-row data check before keeping a training pair:

```python
from provegate import one_row_check, filter_training_pairs
check = one_row_check(original_passed=True, perturbed_passed=False)
# keep is False: the fix matched once, then failed after one row changed
kept, checks = filter_training_pairs(pairs)
```

Replay mix, default half previously passing rows and half fixes:

```python
from provegate import mix_replay, ReplayBuffer
mix = mix_replay(fixes, passes, pass_share=0.5)
```

Alpha budget, rejected-candidate registry, dual holdout:

```python
from provegate import AlphaBudget, CandidateRegistry, check, check_vintages

budget = AlphaBudget()  # 0.05 split across 4 looks
decision = check(cases, attempt=1, budget=budget, exam_id="fresh-2")
registry = CandidateRegistry()
registry.record(decision, candidate_id="run-1", training_row_ids=row_ids, run_id=run_id)
registry.seen_training_set(row_ids)  # earlier REJECT on the same batch, if any

dual = check_vintages(fresh_cases, vintage_cases, vintage_size=94, exam_id="fresh-2", vintage_id="vintage-1")
# PROMOTE only if the fresh exam promotes and the second-vintage holdout does not reject
```

Collapse diagnostics:

```python
from provegate import diagnose
report = diagnose(cases, never_trained_families=["busiest_weekday"])
print(report.collapsed_families, report.inverted_policies, report.control_regressions)
```

`check()` already attaches `failure_summary`, `diagnostics`, `family_floor_failures`, and `control_regressions` to the `Decision`.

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
- The never-trained check is a drop limit on the pooled never-trained pass rate. The per-family floor is a separate drop limit on each family, including never-trained control families.
- A one-off gate uses alpha 0.05. Retrains should pass `attempt=` so the exam's alpha is spent across looks. The library does not rotate the exam for you; `check_vintages` reports a fresh set beside a second-vintage holdout.
- Wilson intervals describe the exam sample. They are not a guarantee about live traffic.
- SPRT assumes independent live trials and a stable failure rate. It is a monitor, not a second exam.
- The library does not run models, call APIs, or store results. You bring the per-case verdicts.

## License

MIT
