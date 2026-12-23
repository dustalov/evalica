#!/usr/bin/env python3

# Copyright 2024-2026 Dmitry Ustalov
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The command line of Evalica."""

from __future__ import annotations

__author__ = "Dmitry Ustalov"
__license__ = "Apache-2.0"

import argparse
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import IO

import numpy as np
import pandas as pd

import evalica
from evalica import AlphaResult, Winner

WINNERS = {
    "left": Winner.X,
    "right": Winner.Y,
    "tie": Winner.Draw,
}
"""The names of the outcomes in the input."""


def read_csv(f: IO[str]) -> tuple[list[str], list[str], list[Winner]]:
    """Read the comparisons from the columns left, right and winner."""
    df_input = pd.read_csv(f, dtype=str)

    if missing := [column for column in ("left", "right", "winner") if column not in df_input.columns]:
        msg = f"the input has no columns {missing}; it needs left, right and winner"
        raise ValueError(msg)

    winners = df_input["winner"].str.lower().map(WINNERS)

    if winners.isna().any():
        row = int(np.argmax(winners.isna()))
        msg = f"invalid winner {df_input['winner'].iloc[row]!r} in comparison {row + 1}; use left, right or tie"
        raise ValueError(msg)

    return df_input["left"].tolist(), df_input["right"].tolist(), [Winner(winner) for winner in winners.astype(int)]


def read_alpha_csv(f: IO[str]) -> pd.DataFrame:
    """Read ratings as numbers if every rating in the file is numeric, otherwise as strings."""
    df_input = pd.read_csv(f, header=None, dtype=str)

    try:
        df_numeric: pd.DataFrame = df_input.apply(pd.to_numeric)
    except (ValueError, TypeError):
        return df_input

    return df_numeric


def write_csv(f: IO[str], scores: pd.Series[float]) -> pd.DataFrame:
    """Write the items with their scores and ranks, best first."""
    df_output = pd.DataFrame(scores.rename("score"))
    df_output.index.name = "item"
    df_output = df_output.sort_values(by="score", ascending=False)
    df_output["rank"] = df_output["score"].rank(method="min", na_option="bottom", ascending=False).astype(int)
    df_output[["score", "rank"]].to_csv(f, lineterminator="\n")
    return df_output


def write_alpha_csv(f: IO[str], result: AlphaResult) -> None:
    """Write alpha with its disagreements."""
    df_output = pd.DataFrame(
        {
            "metric": ["alpha", "observed", "expected"],
            "value": [result.alpha, result.observed, result.expected],
        },
    )
    df_output.to_csv(f, index=False, lineterminator="\n")


def invoke(args: argparse.Namespace, f_in: IO[str]) -> pd.Series[float]:
    """Rank the items of the input with the chosen method."""
    algorithm: evalica.RankingMethod[str] = args.algorithm
    options = {"smoothing": args.smoothing} if "smoothing" in args else {}
    return algorithm(*read_csv(f_in), **options).scores


def invoke_alpha(args: argparse.Namespace, f_in: IO[str]) -> AlphaResult:
    """Compute alpha of the ratings in the input."""
    data = read_alpha_csv(f_in)
    return evalica.alpha(data, distance=args.distance)


ALGORITHMS = {
    "counting": evalica.counting,
    "average-win-rate": evalica.average_win_rate,
    "bradley-terry": evalica.bradley_terry,
    "elo": evalica.elo,
    "eigen": evalica.eigen,
    "pagerank": evalica.pagerank,
    "newman": evalica.newman,
}
"""The ranking methods by their names on the command line."""


def main(argv: list[str] | None = None) -> None:
    """Run the command line."""
    parser = argparse.ArgumentParser(prog="evalica", description="Evalica v" + evalica.__version__)
    parser.add_argument("-i", "--input", help="input.csv", required=True, type=Path)
    parser.add_argument("-o", "--output", help="output.csv", type=Path)
    parser.add_argument("--version", action="version", version="Evalica v" + evalica.__version__)

    subparsers = parser.add_subparsers(required=True, dest="command")

    pairwise_parser = subparsers.add_parser("pairwise", help="pairwise ranking methods")
    pairwise_subparsers = pairwise_parser.add_subparsers(required=True, dest="algorithm_name")

    for name, algorithm in ALGORITHMS.items():
        subparser = pairwise_subparsers.add_parser(name)
        subparser.set_defaults(algorithm=algorithm)

        if algorithm is evalica.bradley_terry:
            subparser.add_argument(
                "--smoothing",
                type=float,
                default=0.0,
                help="pseudo-count added to every item, so that the scores always exist (default: 0)",
            )

    alpha_parser = subparsers.add_parser("alpha", help="Krippendorff's alpha")
    alpha_parser.add_argument(
        "-d",
        "--distance",
        choices=["nominal", "ordinal", "interval", "ratio"],
        default="nominal",
        help="distance metric (default: nominal)",
    )

    args = parser.parse_args(argv)

    try:
        with args.input.open(encoding="UTF-8") as f_in:
            result = invoke_alpha(args, f_in) if args.command == "alpha" else invoke(args, f_in)
    except (OSError, TypeError, ValueError) as e:
        parser.exit(1, f"evalica: error: {e}\n")

    with args.output.open("w", encoding="UTF-8") if args.output else nullcontext(sys.stdout) as f_out:
        if isinstance(result, AlphaResult):
            write_alpha_csv(f_out, result)
        else:
            write_csv(f_out, result)


if __name__ == "__main__":
    main()
