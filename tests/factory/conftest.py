"""Factory test fixtures: Pyright discovery for the Python adapter (same order as production, never a skip)."""

from __future__ import annotations

from pathlib import Path

import pytest

from rung.factory.adapters import AdapterUnavailable
from rung.factory.adapters.pyright_lsp import resolve_pyright_langserver


@pytest.fixture(scope="session")
def pyright_langserver() -> tuple[Path, str]:
    """Locate `pyright-langserver` via `$RUNG_PYRIGHT`, `.venv`, `node_modules`, PATH, then the tool cache.

    Fails the test run (not a skip) when Pyright is missing, so the Python gate can never pass vacuously.
    """
    try:
        return resolve_pyright_langserver(Path.cwd())
    except AdapterUnavailable as exc:
        pytest.fail(f"Pyright is required for tests/factory: {exc}", pytrace=False)
