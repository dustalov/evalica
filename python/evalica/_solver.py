"""The choice between the Rust core and the Python reference."""

from __future__ import annotations

import os
import warnings
from typing import TYPE_CHECKING, Literal

from ._errors import RustExtensionWarning

try:
    if os.environ.get("EVALICA_NIJE_BRZO"):
        raise ImportError  # noqa: TRY301

    from . import _brzo

    PYO3_AVAILABLE = True
    """
    The Rust extension is available and can be used for performance-critical operations.

    Please set the environment variable EVALICA_NIJE_BRZO to disable it.
    """
except ImportError:
    warnings.warn(
        "The Rust extension could not be imported; falling back to the naive implementations.",
        RustExtensionWarning,
        stacklevel=1,
    )

    if not TYPE_CHECKING:
        _brzo = None

    PYO3_AVAILABLE = False


SolverName = Literal["naive", "pyo3"]
"""The Python reference or the Rust core."""

SOLVER: SolverName = "pyo3" if PYO3_AVAILABLE else "naive"
"""The default solver."""


class SolverError(RuntimeError):
    """The requested solver is unknown or not available."""

    def __init__(self, solver: str) -> None:
        """
        Create and return a new object.

        Args:
            solver: The solver name.

        """
        super().__init__(solver)
        self.solver = solver

    def __str__(self) -> str:
        """Return the message."""
        return f"The '{self.solver}' solver is not available; use {' or '.join(map(repr, _available_solvers()))}"


def _available_solvers() -> list[SolverName]:
    return ["pyo3", "naive"] if PYO3_AVAILABLE else ["naive"]


def _check_solver(solver: str) -> None:
    if solver not in _available_solvers():
        raise SolverError(solver)


__all__ = ["PYO3_AVAILABLE", "SOLVER", "SolverError", "SolverName", "_brzo", "_check_solver"]
