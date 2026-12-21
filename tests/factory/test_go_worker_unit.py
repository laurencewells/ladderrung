"""Runs the Go worker's own unit tests (`go test` in `src/rung/factory/adapters/go_worker`)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(shutil.which("go") is None, reason="the Go toolchain is required for the Go worker")

_WORKER_SRC = Path(__file__).resolve().parents[2] / "src" / "rung" / "factory" / "adapters" / "go_worker"


def test_go_worker_unit_tests_pass() -> None:
    env = {**os.environ, "GOWORK": "off", "GOTOOLCHAIN": "local", "GOFLAGS": "-mod=readonly"}
    proc = subprocess.run(
        ["go", "test", "-count=1", "."],
        cwd=_WORKER_SRC,
        capture_output=True,
        text=True,
        env=env,
        timeout=600,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
