# My agent's gate rejected its own update, and that was the win

Molt is an agent that trains a cheaper model from its own mistakes. After one live training run, the trained model looked finished. AutoScientist, the trainer, reported a best win rate of 0.4097 against its base model. That number is easy to trust. Molt did not use it.

The live run is recorded in [runs/real-20261229.json](https://github.com/Mzee04/molt/blob/main/runs/real-20261229.json). Mode is `live`. The AutoScientist run id is `34b03471-9498-416e-96f1-2345ada3d6ef`. The dataset id is `ddb636b4-f868-46c6-9910-5d0f561201e3`. Molt had kept 40 checked mistakes from `gemma-4-26b-a4b-it`. None of those mistakes was an exam question. The training batch had 40 rows and 1667 effective rows after augmentation.

Then Molt ran its own exam. Both the current model and the trained model answered the same held-out questions, and the same never-trained families.

| Exam | Current model | Trained model |
|---|---|---|
| Held-out questions | 57/94 | 25/94 |
| Never-trained families | 45/45 | 40/45 |

The comparison is paired. On the 94 held-out questions the trained model won 12 disagreements and lost 44. McNemar's exact two-sided test on those 56 disagreements gives p = 2.0876568218419767e-05. That is a significant difference in the wrong direction. The held-out gain is 25/94 − 57/94 = −32/94, under the 3/100 gain the gate required.

The never-trained families made the rejection harder to argue with. The current model scored 45/45. The trained model scored 40/45, a drop of 5/45, past the 5/100 limit. `distinct_products` stayed 40/40. `busiest_weekday` fell from 5/5 to 0/5.

The trained model was not uniformly worse. On held-out families it went from 2/7 to 7/7 on `top3_customer_share`, and from 8/14 to 12/14 on `category_rank_in_store`. It collapsed on `category_mom` (13/17 to 0/17) and `mom_growth` (13/16 to 0/16). A single trainer score would have hidden that split.

The gate rejected the update. `gemma-4-26b-a4b-it` stayed in place. Because nothing was promoted, the rollback monitor never started.

That is the useful result. An update goes live only if it proves itself on cases it never trained on. This one did not. I extracted that gate into [provegate](https://github.com/Mzee04/provegate): the same paired McNemar test, Wilson intervals, never-trained drop limit, and Wald SPRT rollback, with per-case pass/fail as the only input.

Two notes from the recording, so the numbers stay attached to the right pass. The baseline taken before training scored the cheap model at 58/94 held-out and 42/45 on the never-trained families, and the big model (`qwen3.5-397b`) at 90/94 and 45/45. The gate's own pass scored the cheap model at 57/94 and 45/45. Those are different passes of the same exam, and the gate used the second one.
