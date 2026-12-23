from __future__ import annotations

from pathlib import Path

import pytest

import evalica
from evalica.__main__ import ALGORITHMS, main

DATA = Path(__file__).resolve().parents[2] / "data"


@pytest.mark.parametrize("name", ALGORITHMS)
def test_pairwise(name: str, capsys: pytest.CaptureFixture[str]) -> None:
    main(["-i", str(DATA / "food.csv"), "pairwise", name])
    header, *rows = capsys.readouterr().out.splitlines()

    assert header == "item,score,rank"
    assert len(rows) == 5
    assert rows[0].endswith(",1")


def test_smoothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "input.csv"
    path.write_text("left,right,winner\na,b,left\n", encoding="UTF-8")
    main(["-i", str(path), "pairwise", "bradley-terry", "--smoothing", "1"])

    assert [row.split(",")[0] for row in capsys.readouterr().out.splitlines()] == ["item", "a", "b"]


@pytest.mark.parametrize("distance", ["nominal", "interval"])
def test_alpha(distance: str, tmp_path: Path) -> None:
    output = tmp_path / "alpha.csv"
    main(["-i", str(DATA / "codings.csv"), "-o", str(output), "alpha", "--distance", distance])

    assert output.read_text(encoding="UTF-8").startswith("metric,value\nalpha,0.")


def test_alpha_of_labels(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "ratings.csv"
    path.write_text("yes,no,yes\nyes,no,no\n", encoding="UTF-8")
    main(["-i", str(path), "alpha"])

    ratings = [["yes", "no", "yes"], ["yes", "no", "no"]]
    assert f"alpha,{evalica.alpha(ratings).alpha}" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("left,right,winner\na,b,left\nb,a,rigth\n", "invalid winner 'rigth' in comparison 2; use left, right or tie"),
        ("left,right,winner\na,b,\n", "invalid winner nan in comparison 1; use left, right or tie"),
        ("left,right\na,b\n", "the input has no columns ['winner']; it needs left, right and winner"),
        ("left,right,winner\na,b,left\n", "the scores do not exist"),
        ("left,right,winner\n,b,left\n", "elements must not be missing"),
        (None, "No such file"),
    ],
)
def test_errors(content: str | None, message: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "input.csv"

    if content is not None:
        path.write_text(content, encoding="UTF-8")

    with pytest.raises(SystemExit) as info:
        main(["-i", str(path), "pairwise", "bradley-terry"])

    captured = capsys.readouterr()
    assert info.value.code == 1
    assert captured.err.startswith("evalica: error: ")
    assert message in captured.err
    assert not captured.out
