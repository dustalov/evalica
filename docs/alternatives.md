# Evalica and Other Libraries

Evalica does a few things: it ranks from pairwise comparisons and from scores, says which ranks are settled, and checks annotators and judges. The same methods run in Python, Rust and JavaScript. Other libraries do more in their own areas; use them when they fit better. If you use one of them now, [Moving to Evalica](migration.md) shows the code before and after.

| Library | Licence | Languages | Choose it when you need |
|---|---|---|---|
| [Arena-Rank](https://github.com/Arena-OSS/arena-rank) | Apache-2.0 | Python | LMArena's own pipeline, including its style-controlled leaderboard |
| [choix](https://github.com/lucasmaystre/choix) | MIT | Python | Plackett–Luce models for rankings of more than two items, or choices from sets |
| [OpenSkill](https://github.com/vivekjoshy/openskill.py), [TrueSkill](https://trueskill.org/) | MIT, BSD | Python | matchmaking, teams, and players whose skill changes |
| [Crowd-Kit](https://github.com/Toloka/crowd-kit) | Apache-2.0 | Python | true labels from noisy crowd answers: Dawid–Skene, GLAD, MACE and others |
| [krippendorff](https://github.com/pln-fing-udelar/fast-krippendorff) | GPL-3.0 | Python | Krippendorff's alpha alone |
| [ppi-python](https://github.com/aangelopoulos/ppi_py) | MIT | Python | human corrections of quantiles and regressions, not only means |
| [statsmodels](https://www.statsmodels.org/) | BSD-3-Clause | Python | Cohen's and Fleiss' kappa, or regression with covariates |
| Evalica | Apache-2.0 | Python, Rust, JavaScript | the features below |

## What Evalica Adds

- **One implementation for several languages.** A Python notebook, a Rust service and a web page give the same scores and the same errors. See [Rust and JavaScript](languages.md).
- **Rank intervals for any method.** `rank_intervals` takes a covariance or bootstrap draws from any pairwise method, or per-item scores through `leaderboard`, and says which ranks hold for all models at once ([Mogstad et al., 2024](https://doi.org/10.1093/restud/rdad006); [Bazylik et al., 2024](https://arxiv.org/abs/2402.00192)).
- **Judges with humans.** `judge_check` tests whether an LLM judge can replace the annotators, and `leaderboard(..., human=...)` corrects a judge with a few human labels. See [Reading a Leaderboard](uncertainty.md).
- **Checks before computing.** Invalid input fails at once with a named error; a method never returns NaN scores. See [Errors](handling-errors.md).

## What Evalica Does Not Do

- **Covariates.** There is no style control or other contextual Bradley–Terry. Fit a logistic regression with statsmodels, as in the [Style Control](case-studies/style-control.ipynb) case study, or use Arena-Rank. A model in JAX or PyTorch works as well: `rank_intervals` needs only the scores and their covariance, and takes the arrays of both libraries as `cov`. Fit it until it converges, in 64-bit numbers.
- **Separating the model from its harness.** If every model ran in every harness on the same tasks, `leaderboard` can rank either one, as in the [SWE-bench](case-studies/swe-bench.ipynb) case study. If not, fit a regression in the same way and pass its scores and covariance to `rank_intervals`, or use Arena-Rank.
- **Rankings of more than two items.** Use choix.
- **Label aggregation.** Evalica measures how well annotators agree, but does not infer the true labels. Use Crowd-Kit.
- **Running models or reading logs.** Evalica takes tables in memory. Export the per-item results of your evaluation harness first, as in the [how-to guide](guide.md).
