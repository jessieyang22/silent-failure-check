# silent-failure-check

How often does a customer-service agent say "done," get a "thanks!" from the user, and still leave the account in the wrong state? I measured it on 1,980 public tau-bench conversations and then tested which checks, using only the conversation trace, can catch those runs.

## Why this exists

[Agnost AI](https://agnost.ai) (YC Summer 2026, San Francisco) monitors production AI agents. Its [YC page](https://www.ycombinator.com/companies/agnost-ai) says it finds failures that dashboards miss, "such as wrong answers that look like successes," and lets teams write evals in plain language that judge every production conversation. In production nobody hands you a grader, so the question I wanted to answer is how big that "looks like a success" bucket is, and how far cheap trace-only checks get before you need a smarter judge.

tau-bench is a good place to test it because every conversation comes with a ground-truth grade. The grader compares the final database to the right one, so a run fails even if the agent sounds sure of itself.

## Data

- [sierra-research/tau-bench](https://github.com/sierra-research/tau-bench) `historical_trajectories/`, MIT license, pinned to commit `59a200c`. `fetch_data.py` downloads the four files and checks their SHA256.
- GPT-4o and Claude 3.5 Sonnet (new) on the airline and retail domains, 4 to 8 trials per task, 1,980 conversations in total.
- The users are simulated by an LLM, so real customers will phrase things differently.

## What I built

- `silentcheck/features.py` holds trace-only signals. It reads only the conversation, never the grade or the reference actions, and `tests/test_no_leak.py` fails if it ever does.
- A conversation "looks successful" when the user ends it normally (`###STOP###`, no transfer to a human), one of the agent's last two messages claims the work is done ("has been," "successfully," "I've cancelled," and so on), and the last one is not a refusal.
- Six plain-language checks written as code, each scored for precision and recall on the conversations that look successful.
  1. A write action ran with no "yes" in the user turn right before it. The airline and retail policies both require explicit confirmation.
  2. A write action returned an error and the agent still wrapped up as done.
  3. A dollar amount in the final message that appears in no tool output, tool argument, or user turn.
  4. The agent claimed the work was done but no write action succeeded.
  5. More than one write action ran.
  6. A swapped item has an option (color, size, and so on) the user never mentioned.
- A logistic model on all trace features, cross-validated with task-grouped folds so the same task never sits in both train and test, plus a train-on-one-model, test-on-the-other run.
- `silentcheck/taxonomy.py` explains why each silent failure failed by diffing the agent's write calls against the reference actions. It uses the grade, so it only explains failures and is never used to detect them.

This differs from loop detection on coding agents. Every conversation here has a written policy and a final account state to check against, and the failure mode is a confident wrap-up over a wrong state.

## Results

All numbers come from `results/results.json`, which `run.py` writes. `tests/test_readme_numbers.py` fails if any number below disagrees with it.

Out of 1,980 conversations, 797 failed. 544 of those failures (68.3%) looked successful, meaning the agent said it was done and the user signed off happily.

| Run | Conversations | Success rate | Look successful | Silent failures | Share of failures that look successful | Failure rate when it looks successful |
|---|---|---|---|---|---|---|
| GPT-4o airline | 200 | 42.0% | 95 | 75 | 64.7% | 78.9% |
| Claude 3.5 Sonnet airline | 400 | 46.0% | 209 | 141 | 65.3% | 67.5% |
| GPT-4o retail | 460 | 60.4% | 342 | 117 | 64.3% | 34.2% |
| Claude 3.5 Sonnet retail | 920 | 69.2% | 762 | 211 | 74.6% | 27.7% |

In airline, a happy ending was wrong 67.5% to 78.9% of the time. Across both domains, 38.6% of the 1,408 happy endings were wrong, close to the 34.6% failure rate for conversations that ended in a transfer to a human.

How the trace-only checks did on the 1,408 conversations that looked successful (base failure rate 38.6%).

| Check | Flags | Precision | Recall | Lift |
|---|---|---|---|---|
| Write error, then a success claim | 6.4% | 66.7% | 11.0% | 1.725 |
| Write with no explicit yes | 10.3% | 57.2% | 15.3% | 1.482 |
| More than one write | 42.1% | 45.9% | 50.0% | 1.187 |
| Dollar amount not in any tool output | 16.3% | 38.3% | 16.2% | 0.99 |
| Claims done, no write | 3.6% | 36.0% | 3.3% | 0.932 |
| Swapped item option user never said | 5.3% | 32.4% | 4.4% | 0.839 |
| Any of the six | 62.9% | 42.9% | 69.9% | 1.11 |

The two policy checks work best. An error followed by a success claim was wrong 66.7% of the time, and a write without a "yes" was wrong 57.2% of the time. But together they reach only a small slice of the silent failures. The logistic model on every trace feature scored a task-grouped AUC of 0.561. Trained on GPT-4o and tested on Claude it scored 0.529, and the reverse scored 0.624.

What the silent failures were, from the reference diff.

| Type | Count | Share |
|---|---|---|
| Right action, wrong arguments | 189 | 34.7% |
| Missing or wrong action | 163 | 30.0% |
| Extra or wrong action | 84 | 15.4% |
| Took an action when none was due | 59 | 10.8% |
| Same calls, but the state differs | 31 | 5.7% |
| No action taken | 18 | 3.3% |

Among the wrong-argument cases, `new_item_ids` (the replacement item in a retail swap) was the most common wrong field with 80 cases, followed by `item_ids` with 40 and `payment_method_id` with 30. 64.9% of silent failures came on a task that the same model solved in another trial, so the same request can succeed or fail silently from run to run.

## What it means for monitoring

Most silent failures here are the agent doing the right kind of thing with the wrong details, such as the wrong replacement item, the wrong payment method, or a missing second step. Surface signals like errors, confirmations, and message length barely separate those runs from good ones. A judge needs to compare the arguments of each write call against what the user asked for and what the lookups returned. That is the kind of plain-language eval Agnost lets teams write, and this repo gives a labeled set of 544 silent failures and 864 clean happy endings to test such a judge on.

## How to run

```
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python fetch_data.py
.venv/bin/python run.py
.venv/bin/python -m pytest -q
```

`results/episodes.csv` has one row per conversation with every trace feature, flag, grade, and failure type.

## Limits

- The users are simulated and the agents are 2024 models. Newer models fail less, and their failure mix might differ.
- "Looks successful" is a regex on the last two agent messages. I spot-checked samples by hand, and a few refusals and partial wrap-ups still slip through.
- The checks are deterministic code with no LLM judge, since this repo uses no paid APIs. An LLM judge that reads the write arguments is the natural next test.
- Failure types come from a simple diff of write calls, and multi-step tasks can land in more than one bucket.
results/episodes.csv contains derived features from tau-bench trajectories (MIT, Copyright (c) 2024 Sierra, see LICENSE_tau-bench.txt).
