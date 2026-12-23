from __future__ import annotations

import ast
import os
import pickle
import subprocess
import sys
import unittest.mock
import warnings
from functools import partial
from itertools import zip_longest
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

import evalica

if TYPE_CHECKING:
    from collections.abc import Iterator


def test_rust_extension_warning() -> None:
    with unittest.mock.patch.dict(sys.modules, {"evalica._brzo": None}):
        sys.modules.pop("evalica", None)

        with pytest.warns() as record:
            import evalica  # noqa: PLC0415

        assert any(isinstance(w.message, evalica.RustExtensionWarning) for w in record)

        assert not evalica.PYO3_AVAILABLE
        assert evalica.SOLVER == "naive"

        with pytest.raises(evalica.SolverError):
            evalica.counting([], [], [], solver="pyo3")


def test_import_is_light() -> None:
    code = "import sys, evalica; print('scipy.stats' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, check=True, text=True)  # noqa: S603

    assert result.stdout.strip() == "False"


def test_version() -> None:
    assert isinstance(evalica.__version__, str)
    assert len(evalica.__version__) > 0


@pytest.mark.parametrize(
    "algorithm",
    ["counting", "average_win_rate", "bradley_terry", "newman", "elo", "eigen", "pagerank"],
)
def test_solver_errors_all_functions(algorithm: str) -> None:
    with unittest.mock.patch.dict(sys.modules, {"evalica._brzo": None}):
        sys.modules.pop("evalica", None)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            import evalica  # noqa: PLC0415

        assert not evalica.PYO3_AVAILABLE

        func = partial(
            getattr(evalica, algorithm),
            ["a", "b", "c"],
            ["b", "c", "a"],
            [evalica.Winner.X, evalica.Winner.Y, evalica.Winner.Draw],
            solver="pyo3",
        )

        with pytest.raises(evalica.SolverError):
            func()


@pytest.mark.skipif(not evalica.PYO3_AVAILABLE, reason="Rust extension is not available")
def test_brzo_has_version() -> None:
    assert hasattr(evalica._brzo, "__version__")  # noqa: SLF001
    assert isinstance(evalica._brzo.__version__, str)  # noqa: SLF001


def _undocumented(body: list[ast.stmt], attributes: str, prefix: str) -> Iterator[str]:
    for node, following in zip_longest(body, body[1:]):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names, documented = [node.name], ast.get_docstring(node) is not None

            if isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
                yield from _undocumented(node.body, ast.get_docstring(node) or "", f"{prefix}{node.name}.")
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [target.id for target in targets if isinstance(target, ast.Name)]
            documented = (
                isinstance(following, ast.Expr)
                and isinstance(following.value, ast.Constant)
                and isinstance(following.value.value, str)
            ) or all(f"\n    {name}: " in attributes for name in names)
        else:
            continue

        if not documented:
            yield from (f"{prefix}{name}" for name in names if not name.startswith("_"))


@pytest.mark.parametrize(
    "path",
    [path for path in Path(evalica.__file__).parent.rglob("*.py") if not path.name.startswith("test_")],
    ids=lambda path: path.stem,
)
def test_public_names_have_docstrings(path: Path) -> None:
    module = ast.parse(path.read_text(encoding="UTF-8"))

    assert ast.get_docstring(module)
    assert list(_undocumented(module.body, "", "")) == []


@pytest.mark.skipif(not evalica.PYO3_AVAILABLE, reason="Rust extension is not available")
def test_brzo_has_docstrings() -> None:
    from evalica import _brzo  # noqa: PLC0415

    assert _brzo.__doc__
    assert [name for name in _brzo.__all__ if not getattr(_brzo, name).__doc__] == []


def test_exports() -> None:
    for attr in evalica.__all__:
        assert hasattr(evalica, attr), f"missing attribute: {attr}"


def test_winner_hashable() -> None:
    assert len(evalica.WINNERS) == len(set(evalica.WINNERS))


def test_winner_pickle() -> None:
    for w in evalica.WINNERS:
        dumped = pickle.dumps(w)
        loaded = pickle.loads(dumped)  # noqa: S301
        assert w == loaded


def test_envvar_disable_pyo3() -> None:
    original_evalica = sys.modules.get("evalica")
    original_brzo = sys.modules.get("evalica._brzo")

    try:
        with unittest.mock.patch.dict(os.environ, {"EVALICA_NIJE_BRZO": "1"}):
            sys.modules.pop("evalica", None)
            sys.modules.pop("evalica._brzo", None)

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                import evalica  # noqa: PLC0415

            assert not evalica.PYO3_AVAILABLE
            assert evalica.SOLVER == "naive"
    finally:
        if original_evalica is not None:
            sys.modules["evalica"] = original_evalica
        if original_brzo is not None:
            sys.modules["evalica._brzo"] = original_brzo


def test_has_blas_deprecated() -> None:
    with pytest.warns(DeprecationWarning, match="HAS_BLAS"):
        assert evalica.HAS_BLAS is False


def test_missing_attribute() -> None:
    name = "nonexistent"
    with pytest.raises(AttributeError, match=f"no attribute {name!r}"):
        getattr(evalica, name)


@pytest.mark.skipif(not evalica.PYO3_AVAILABLE, reason="Rust extension is not available")
def test_matrices_solver_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evalica, "PYO3_AVAILABLE", False)
    xs_indexed, ys_indexed, index = [0], [1], pd.Index(["a", "b"])
    with pytest.raises(evalica.SolverError):
        evalica.matrices(xs_indexed, ys_indexed, [evalica.Winner.X], index, solver="pyo3")


@pytest.mark.skipif(not evalica.PYO3_AVAILABLE, reason="Rust extension is not available")
def test_pairwise_scores_solver_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evalica, "PYO3_AVAILABLE", False)
    with pytest.raises(evalica.SolverError):
        evalica.pairwise_scores(np.array([1.0, 2.0, 3.0]), solver="pyo3")


def test_covariance_solver_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(evalica, "PYO3_AVAILABLE", False)
    with pytest.raises(evalica.SolverError):
        evalica.covariance(evalica.bradley_terry, ["a", "b"], ["b", "a"], [evalica.Winner.X] * 2, solver="pyo3")


def test_version_without_brzo() -> None:
    with unittest.mock.patch.dict(sys.modules, {"evalica._brzo": None}):
        sys.modules.pop("evalica", None)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            import evalica  # noqa: PLC0415

        assert not evalica.PYO3_AVAILABLE
        assert isinstance(evalica.__version__, str)
        assert len(evalica.__version__) > 0
