# From Eval Results to a Leaderboard You Can Trust

A leaderboard sorted by average score says that the first model is the best. With a few hundred items, the first few models are often within noise of each other. This guide turns raw eval results into a leaderboard that says which differences are real. The examples are in Python; [Rust and JavaScript](languages.md) have the same functions with the same options.

## 1. Get One Score per Model and Item

Evalica reads no files. Export your harness's per-item results into a pandas table with the columns `model`, `item`, and `score`: one row per model and item, with 1 for a correct answer and 0 for a wrong one, or any other number.

- **Inspect:** `samples_df(logs)` of `inspect_ai.analysis` gives one row per sample, with its `id` and `epoch`, and `prepare` with `score_to_float` turns its grades into numbers; the model is in `evals_df(logs)`.
- **lm-evaluation-harness:** run with `--log_samples` and read the per-sample JSONL files.
- **HELM:** read `per_instance_stats.json`.

Rename the columns with `rename`, and turn a table with one column per model into rows with `melt`. `leaderboard` also takes a table of Polars or PyArrow, and the functions that take columns, such as `bradley_terry`, take any sequence. Polars needs PyArrow installed to convert its tables.

The example below simulates four models on 400 items.

```pycon
>>> import numpy as np
>>> import pandas as pd
>>> import evalica
>>> rng = np.random.default_rng(0)
>>> models = ["model-a", "model-b", "model-c", "model-d"]
>>> accuracy = [0.62, 0.60, 0.55, 0.40]
>>> scores = pd.DataFrame(
...     [(m, i, float(rng.random() < a)) for m, a in zip(models, accuracy) for i in range(400)],
...     columns=["model", "item", "score"],
... )

```

## 2. Rank with Intervals

[`lint.scores(scores)`](check-data.md) tells first whether the table can support a ranking. Here it finds nothing, so rank:

```pycon
>>> evalica.lint.scores(scores)
()
>>> board = evalica.leaderboard(scores)
>>> board.to_frame().round(3)
         score    low   high  rank_low  rank_high  tied_with_leader  missing
model-b  0.602  0.554  0.649         1          3              True      0.0
model-a  0.578  0.529  0.625         1          3              True      0.0
model-c  0.535  0.486  0.583         1          3              True      0.0
model-d  0.425  0.377  0.474         4          4             False      0.0

```

Read the table by rows:

- `low` and `high` bound the score.
- `rank_low` and `rank_high` bound the rank. Here, any of the top three models could be first; only model-d is clearly last.
- `tied_with_leader` marks the models that cannot be told apart from the first one. Report them together.

The rank intervals hold for all the models at once, so reading the whole table is safe. Pass `simultaneous=False` when you care about one model only. [Reading a Leaderboard](uncertainty.md) explains the intervals and [what they assume](uncertainty.md#what-the-intervals-assume); the [SWE-bench case study](case-studies/swe-bench.ipynb) does this on real results.

## 3. Tell Evalica How the Items Depend on Each Other

The intervals assume independent items, and Evalica cannot see when they are not. Two common cases break this:

- **Several questions about one passage, image, or repository.** Add a `cluster` column with the passage; the intervals then account for the shared passage.
- **Several runs of one model on one item.** Add a `sample` column with the run number; the runs are averaged per item first.

For ratios of sums, such as word error rate, pass `numerator` and `denominator` columns instead of `score`.

## 4. Rank from Pairwise Comparisons

Arena-style data has no per-item scores, only which of two models won. `covariance` fits Bradley–Terry and gives its log-scores with their covariance in closed form; `rank_intervals` turns them into the same leaderboard.

```pycon
>>> xs = ["a", "a", "b", "b", "c", "a", "c", "b"] * 30
>>> ys = ["b", "c", "c", "a", "a", "b", "b", "c"] * 30
>>> w = [
...     evalica.Winner.X,
...     evalica.Winner.Y,
...     evalica.Winner.X,
...     evalica.Winner.Y,
...     evalica.Winner.Y,
...     evalica.Winner.X,
...     evalica.Winner.Draw,
...     evalica.Winner.X,
... ] * 30
>>> fit = evalica.covariance(evalica.bradley_terry, xs, ys, w)
>>> evalica.rank_intervals(fit).to_frame().round(3)
   score    low   high  rank_low  rank_high  tied_with_leader  missing
a  0.962  0.655  1.269         1          1              True      0.0
b -0.265 -0.399 -0.130         2          2             False      0.0
c -0.697 -0.985 -0.410         3          3             False      0.0

```

The outcomes are `Winner.X`, `Winner.Y` and `Winner.Draw`. Data that names the winner needs a mapping first:

```pycon
>>> votes = pd.DataFrame(
...     {
...         "model_a": ["a", "a", "b", "c"],
...         "model_b": ["b", "c", "c", "a"],
...         "winner": ["model_a", "tie", "model_b", "model_b"],
...     }
... )
>>> outcomes = {"model_a": evalica.Winner.X, "model_b": evalica.Winner.Y, "tie": evalica.Winner.Draw}
>>> evalica.counting(votes["model_a"], votes["model_b"], votes["winner"].map(outcomes)).scores
a    2.5
c    1.5
b    0.0
Name: counting, dtype: float64

```

A name that the mapping lacks becomes NaN, which raises `UnknownWinnerError`, so no vote is lost unnoticed. Votes between a model and itself say nothing about its rank: every method leaves them out and says how many with a `SelfComparisonWarning`.

With a million votes, matching the names takes most of the time. Categorical columns make it much faster, and the scores stay the same: `votes = votes.astype({"model_a": "category", "model_b": "category"})`.

When many comparisons share a prompt or a user, pass `clusters=` to `covariance`. It also takes `newman`, which models the ties, and [any other method](methods.md#getting-intervals-for-any-method) except `average_win_rate` and `elo`. `bootstrap(..., clusters=...)` takes these too, and its result goes into `rank_intervals` the same way. The [WebDev Arena case study](case-studies/webdev-arena.ipynb) compares the two on 6,124 votes.

## 5. Combine Benchmarks

To rank models across benchmarks that not every model ran, turn the table into pairwise comparisons with `table_pairs` and fit any pairwise method. Check with `scipy.stats.kendalltau` whether another weighting of the benchmarks changes the order. To list the pairs that flip between two leaderboards `a` and `b`, take `a.better & b.better.T`: only the pairs that are clearly apart in both count. The [Agent Arena case study](case-studies/agent-arena.ipynb) ranks 32 AI agents on nine signals this way.

## 6. Check the Judge

When an LLM judge produces the scores:

- `alpha` shows whether the human annotators agree beyond chance in the first place, and `alpha_confidence_interval` how certain that is; statsmodels has Cohen's and Fleiss' kappa.
- `judge_check` tests whether the judge can replace them; it needs items labelled by at least two humans.
- `leaderboard(judge_scores, human=human_scores)` corrects the judge with human scores on a random subset of the items. The subset must be random: labelling only hard or disputed items breaks the correction.

The [Same Words, Different Judgments case study](case-studies/same-words.ipynb) runs all three on people and AI raters.
