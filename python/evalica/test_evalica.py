from __future__ import annotations

import ast
import importlib.util
import pickle
import subprocess
import sys
import sysconfig
from itertools import zip_longest
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

import evalica

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.mark.parametrize("disabled", [False, True])
def test_rust_extension_warning(monkeypatch: pytest.MonkeyPatch, *, disabled: bool) -> None:
    if disabled:
        monkeypatch.setenv("EVALICA_NIJE_BRZO", "1")
    else:
        monkeypatch.delenv("EVALICA_NIJE_BRZO", raising=False)
        monkeypatch.delattr(evalica, "_brzo", raising=False)
        monkeypatch.setitem(sys.modules, "evalica._brzo", None)

    spec = importlib.util.spec_from_file_location(
        "evalica._solver_without_brzo", Path(evalica.__file__).with_name("_solver.py")
    )
    assert spec is not None
    assert spec.loader is not None
    solver = importlib.util.module_from_spec(spec)

    with pytest.warns(evalica.RustExtensionWarning):
        spec.loader.exec_module(solver)

    assert not solver.PYO3_AVAILABLE
    assert solver.SOLVER == "naive"


def test_import_is_light() -> None:
    code = "import sys, evalica; print('scipy.stats' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, check=True, text=True)  # noqa: S603

    assert result.stdout.strip() == "False"


def test_import_leaves_the_gil_disabled() -> None:
    code = "import sys, evalica; print(getattr(sys, '_is_gil_enabled', lambda: True)())"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, check=True, text=True)  # noqa: S603

    assert result.stdout.strip() == str(not sysconfig.get_config_var("Py_GIL_DISABLED"))


def test_version() -> None:
    assert isinstance(evalica.__version__, str)
    assert len(evalica.__version__) > 0


@pytest.mark.parametrize(
    "algorithm",
    ["counting", "average_win_rate", "bradley_terry", "newman", "elo", "eigen", "pagerank"],
)
def test_solver_errors_all_functions(monkeypatch: pytest.MonkeyPatch, algorithm: str) -> None:
    monkeypatch.setattr("evalica._solver.PYO3_AVAILABLE", False)

    with pytest.raises(evalica.SolverError, match="the 'pyo3' solver is not available; use 'naive'"):
        getattr(evalica, algorithm)(
            ["a", "b", "c"],
            ["b", "c", "a"],
            [evalica.Winner.X, evalica.Winner.Y, evalica.Winner.Draw],
            solver="pyo3",
        )


@pytest.mark.skipif(not evalica.PYO3_AVAILABLE, reason="Rust extension is not available")
def test_brzo_has_version() -> None:
    from evalica import _brzo  # noqa: PLC0415

    assert isinstance(_brzo.__version__, str)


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


def test_has_blas_deprecated() -> None:
    with pytest.warns(DeprecationWarning, match="HAS_BLAS"):
        assert evalica.HAS_BLAS is False


def test_missing_attribute() -> None:
    name = "nonexistent"
    with pytest.raises(AttributeError, match=f"no attribute {name!r}"):
        getattr(evalica, name)


@pytest.mark.skipif(not evalica.PYO3_AVAILABLE, reason="Rust extension is not available")
def test_matrices_solver_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("evalica._solver.PYO3_AVAILABLE", False)
    xs_indexed, ys_indexed, index = [0], [1], pd.Index(["a", "b"])
    with pytest.raises(evalica.SolverError):
        evalica.matrices(xs_indexed, ys_indexed, [evalica.Winner.X], index, solver="pyo3")


@pytest.mark.skipif(not evalica.PYO3_AVAILABLE, reason="Rust extension is not available")
def test_pairwise_scores_solver_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("evalica._solver.PYO3_AVAILABLE", False)
    with pytest.raises(evalica.SolverError):
        evalica.pairwise_scores(np.array([1.0, 2.0, 3.0]), solver="pyo3")


def test_covariance_solver_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("evalica._solver.PYO3_AVAILABLE", False)
    with pytest.raises(evalica.SolverError):
        evalica.covariance(evalica.bradley_terry, ["a", "b"], ["b", "a"], [evalica.Winner.X] * 2, solver="pyo3")
