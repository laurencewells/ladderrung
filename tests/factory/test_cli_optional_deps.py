"""`rung factory plan|gate|land` need only `.[graph]`: the Ladder client and server load only for serve/submit/worker,
and a missing Ladder dependency there is one plain line and exit 2, not a traceback."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

# Run `rung` in a child Python where the Ladder's dependencies can't be imported, as after `uv tool install ".[graph]"`.
_BLOCKED = ("httpx", "fastapi", "starlette", "uvicorn")
_CHILD = """
import importlib.abc, json, sys
BLOCKED = {blocked!r}
class _Blocker(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in BLOCKED:
            raise ModuleNotFoundError(f"No module named {{name!r}}", name=name)
        return None
sys.meta_path.insert(0, _Blocker())
sys.argv = ["rung", *json.loads(sys.argv[1])]
from rung import cli
try:
    cli.main()
finally:
    loaded = sorted(m for m in sys.modules if m.split(".")[0] in BLOCKED)
    print("LOADED=" + json.dumps(loaded), file=sys.stderr)
"""


def _rung_without_ladder_deps(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", _CHILD.format(blocked=_BLOCKED), json.dumps(args)],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "core.hooksPath",
             "GIT_CONFIG_VALUE_0": "/dev/null"},
    )


def _loaded(proc: subprocess.CompletedProcess[str]) -> list[str]:
    line = next(ln for ln in proc.stderr.splitlines() if ln.startswith("LOADED="))
    return list(json.loads(line.removeprefix("LOADED=")))


def _git(root: Path, *args: str) -> None:
    env = {**os.environ, "GIT_AUTHOR_NAME": "T", "GIT_AUTHOR_EMAIL": "t@example.com",
           "GIT_COMMITTER_NAME": "T", "GIT_COMMITTER_EMAIL": "t@example.com"}
    subprocess.run(["git", "-c", "core.hooksPath=/dev/null", *args], cwd=root, env=env, check=True,
                   capture_output=True)


@pytest.fixture
def plain_repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q", "-b", "main")
    (root / "README.md").write_text("hello\n", encoding="utf-8")
    _git(root, "add", "README.md")
    _git(root, "commit", "-q", "-m", "base")
    _git(root, "checkout", "-q", "-b", "work/a")
    (root / "NOTES.md").write_text("a note\n", encoding="utf-8")
    _git(root, "add", "NOTES.md")
    _git(root, "commit", "-q", "-m", "a")
    _git(root, "checkout", "-q", "main")
    return root


@pytest.mark.parametrize("sub", ["plan", "gate", "land", "serve", "submit", "worker"])
def test_every_subcommand_help_needs_no_ladder_dependency(sub: str, tmp_path: Path) -> None:
    proc = _rung_without_ladder_deps(["factory", sub, "--help"], tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert "Traceback" not in proc.stderr
    assert _loaded(proc) == []


def test_plan_and_land_dry_run_work_without_ladder_dependencies(plain_repo: Path) -> None:
    plan = _rung_without_ladder_deps(["factory", "plan", str(plain_repo), "--refs", "work/*", "--json"], plain_repo)
    assert plan.returncode == 0, plan.stderr
    assert "work/a" in plan.stdout
    land = _rung_without_ladder_deps(
        ["factory", "land", str(plain_repo), "--refs", "work/*", "--dry-run", "--json"], plain_repo
    )
    assert land.returncode == 0, land.stderr
    assert _loaded(plan) == [] and _loaded(land) == []


@pytest.mark.parametrize(
    ("args", "missing"),
    [
        (["factory", "serve", "--port", "8799"], ("fastapi", "uvicorn")),
        (["factory", "submit", ".", "--ladder", "http://127.0.0.1:9", "--project", "p"], ("httpx",)),
        (["factory", "worker", "--ladder", "http://127.0.0.1:9", "--project", "p", "--once"], ("httpx",)),
    ],
)
def test_ladder_subcommands_name_the_missing_dependency_in_one_line(
    args: list[str], missing: tuple[str, ...], plain_repo: Path
) -> None:
    proc = _rung_without_ladder_deps(args, plain_repo)
    assert proc.returncode == 2
    assert "Traceback" not in proc.stderr
    error = [ln for ln in proc.stderr.splitlines() if ln.startswith(f"rung factory {args[1]}:")]
    assert len(error) == 1, proc.stderr
    assert any(name in error[0] for name in missing) and "ladder" in error[0]
