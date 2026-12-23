# Command Line and Web App

## Command Line

The `evalica` command ranks a CSV file of comparisons, so shell scripts can use the methods without Python code.

```console
$ evalica -i food.csv pairwise bradley-terry
item,score,rank
Tacos,2.509025136024378,1
Sushi,1.1011561298265815,2
Burger,0.8549063627182466,3
Pasta,0.7403814336665869,4
Pizza,0.5718366915548537,5
```

The input has the columns `left`, `right` and `winner`, where the winner is `left`, `right` or `tie`; see [food.csv](https://github.com/dustalov/evalica/blob/master/data/food.csv). The other methods are `counting`, `average-win-rate`, `elo`, `eigen`, `pagerank` and `newman`.

Input that cannot be ranked gives no output: the command prints the reason and exits with the code 1. It does not skip rows, so a typo in `winner` cannot change the ranking unnoticed:

```console
$ evalica -i typo.csv pairwise bradley-terry
evalica: error: invalid winner 'rigth' in comparison 2; use left, right or tie
```

When an item never loses, its Bradley–Terry score does not exist; `bradley-terry --smoothing 1` adds a small prior, as `smoothing` does in Python.

Krippendorff's alpha takes a matrix with one row per rater and one column per unit; see [codings.csv](https://github.com/dustalov/evalica/blob/master/data/codings.csv).

```console
$ evalica -i codings.csv alpha --distance=nominal
metric,value
alpha,0.743421052631579
observed,7.999999999999997
expected,31.17948717948718
```

## Web App

Evalica has a [Gradio](https://www.gradio.app/) app for uploading a CSV file of comparisons and viewing the rankings:

```console
$ pip install 'evalica[gradio]'
$ python3 -m evalica.gradio
```
