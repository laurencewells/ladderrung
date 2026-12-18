"""Indirect meetings route to serialized verification (docs/evidence/2026-12-14-graph-routing/PLAN.md).

A changes how `x` behaves; `z` calls `y`, which calls `x`; B adds code calling `z`. No static rule can be certain the
merge breaks, so it is never a hold: the candidate goes to serialized verification, and the interaction names the
path. B calling an unrelated function stays in the parallel wave.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from rung.factory.adapters.registry import CompositeAdapter
from rung.factory.cache import GraphCache
from rung.factory.ir import WavePlan
from rung.factory.planner import build_plan

_TSCONFIG = """{
  "compilerOptions": {"target": "ESNext", "module": "ESNext", "moduleResolution": "Bundler", "strict": true,
                      "noEmit": true},
  "include": ["src"]
}
"""
_LIB = (
    "export function x(n: number): number {\n  return n * 2;\n}\n\n"
    "export function y(n: number): number {\n  return x(n) + 1;\n}\n\n"
    "export function z(n: number): number {\n  return y(n) * 10;\n}\n\n"
    "export function w(n: number): number {\n  return n - 1;\n}\n"
)
_A_LIB = _LIB.replace("return n * 2;", "return n * 3;")  # behaviour only: the type is unchanged


@pytest.fixture(autouse=True)
def _ts_lib() -> None:
    lib = os.environ.get("RUNG_TS_LIB", "")
    if not lib or not Path(lib).expanduser().is_dir():
        pytest.skip("set RUNG_TS_LIB to a TypeScript package for the graph routing tests")


def _git(root: Path, *args: str, env: dict[str, str] | None = None) -> str:
    merged = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
              "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com", **(env or {})}
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True,
                          env=merged).stdout.strip()


def _commit(root: Path, files: dict[str, str], message: str, ts: int) -> str:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    _git(root, "add", "--", *sorted(files))
    stamp = {"GIT_AUTHOR_DATE": f"{ts} +0000", "GIT_COMMITTER_DATE": f"{ts} +0000"}
    _git(root, "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false", "commit", "-qm", message, env=stamp)
    return _git(root, "rev-parse", "HEAD")


def _plan(tmp_path: Path, b_use: str, *, a_on_main: bool, a_lib: str = _A_LIB) -> WavePlan:
    root = tmp_path / "repo"
    root.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    base = _commit(root, {"package.json": '{"name": "x", "private": true}\n', "tsconfig.json": _TSCONFIG,
                          "src/lib.ts": _LIB}, "base", 1_700_000_000)
    _git(root, "checkout", "-q", "-b", "work/a", base)
    _commit(root, {"src/lib.ts": a_lib}, "a", 1_700_000_100)
    _git(root, "checkout", "-q", "-b", "work/b", base)
    _commit(root, {"src/show.ts": b_use}, "b", 1_700_000_200)
    _git(root, "checkout", "-q", "main")
    if a_on_main:
        _git(root, "merge", "-q", "--ff-only", "work/a")
        _git(root, "branch", "-q", "-D", "work/a")
    with CompositeAdapter(root) as adapter:
        return build_plan(root, base="main", pattern="work/*", adapter=adapter,
                          cache=GraphCache(tmp_path / "cache" / "factory"))


_DEEP = "import { z } from './lib';\n\nexport function show(): string {\n  return `total ${z(1)}`;\n}\n"
_UNRELATED = "import { w } from './lib';\n\nexport function show(): string {\n  return `total ${w(1)}`;\n}\n"


@pytest.mark.parametrize("a_on_main", [True, False], ids=["stale-check", "pair"])
def test_three_step_behaviour_meeting_is_serialized_with_its_path(tmp_path: Path, a_on_main: bool) -> None:
    plan = _plan(tmp_path, _DEEP, a_on_main=a_on_main)
    assert plan.held == ()
    unc = [ix for ix in plan.interactions if ix.kind == "uncertain" and ix.target == "ts:src/lib.ts#x"]
    assert len(unc) == 1
    assert "ts:src/show.ts#show -> ts:src/lib.ts#z -> ts:src/lib.ts#y -> ts:src/lib.ts#x" in unc[0].detail
    serialized = [w for w in plan.waves if w.mode == "serialized_verify"]
    assert any("work/b" in w.refs for w in serialized)


@pytest.mark.parametrize("a_on_main", [True, False], ids=["stale-check", "pair"])
def test_unrelated_use_stays_in_the_parallel_wave(tmp_path: Path, a_on_main: bool) -> None:
    plan = _plan(tmp_path, _UNRELATED, a_on_main=a_on_main)
    assert plan.held == ()
    assert [ix for ix in plan.interactions if ix.kind == "uncertain"] == []
    assert all(w.mode == "parallel_batch" for w in plan.waves if "work/b" in w.refs)


_DIRECT = "import { x } from './lib';\n\nexport function show(): string {\n  return `total ${x(1)}`;\n}\n"


@pytest.mark.parametrize("a_on_main", [True, False], ids=["stale-check", "pair"])
def test_a_direct_call_to_a_function_whose_body_changed_is_serialized_not_held(tmp_path: Path, a_on_main: bool) -> None:
    # Policy (b), Larry 2026-12-17: "the function's insides changed" is not proof. In the replays of 104 real factory
    # attempts it held 2 real clashes and 2 harmless merges. The meeting keeps its kind and goes to serialized
    # verification, like an indirect one.
    plan = _plan(tmp_path, _DIRECT, a_on_main=a_on_main)
    assert plan.held == ()
    assert [ix.kind for ix in plan.interactions if ix.target == "ts:src/lib.ts#x"] == ["behaviour"]
    assert any("work/b" in w.refs for w in plan.waves if w.mode == "serialized_verify")


@pytest.mark.parametrize("a_on_main", [True, False], ids=["stale-check", "pair"])
def test_a_direct_call_to_a_function_whose_signature_changed_still_holds(tmp_path: Path, a_on_main: bool) -> None:
    root_lib = _LIB.replace("export function x(n: number): number", "export function x(n: number, m: number): number")
    plan = _plan(tmp_path, _DIRECT, a_on_main=a_on_main, a_lib=root_lib)
    assert plan.held == ("work/b",)

