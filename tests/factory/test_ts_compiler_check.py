"""The planner confirms TypeScript `interface` collisions by type-checking the speculative merge.

A signature change the other branch's new code still compiles against (a widened parameter type) is not held:
it becomes a scoped `uncertain` interaction and goes to serialized verification. A change that breaks the merge
(a parameter retyped) stays held, and the RepairTicket carries the compiler's diagnostic.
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

_MATH = "export function scale(n: number): number {\n  return n * 2;\n}\n"


@pytest.fixture(autouse=True)
def _ts_lib() -> None:
    lib = os.environ.get("RUNG_TS_LIB", "")
    if not lib or not Path(lib).expanduser().is_dir():
        pytest.skip("set RUNG_TS_LIB to a TypeScript package for the compiler-check tests")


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


def _plan(
    tmp_path: Path,
    a_math: str,
    *,
    a_on_main: bool = False,
    base_extra: dict[str, str] | None = None,
    b_use: str = "import { scale } from './math';\nexport const six = scale(3);\n",
) -> WavePlan:
    root = tmp_path / "repo"
    root.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    base = _commit(root, {"package.json": '{"name": "x", "private": true}\n', "tsconfig.json": _TSCONFIG,
                          "src/math.ts": _MATH, **(base_extra or {})}, "base", 1_700_000_000)
    _git(root, "checkout", "-q", "-b", "work/a", base)
    _commit(root, {"src/math.ts": a_math}, "a", 1_700_000_100)
    _git(root, "checkout", "-q", "-b", "work/b", base)
    _commit(root, {"src/use.ts": b_use}, "b", 1_700_000_200)
    _git(root, "checkout", "-q", "main")
    if a_on_main:  # the stale-branch check: B against what main gained since B's fork
        _git(root, "merge", "-q", "--ff-only", "work/a")
        _git(root, "branch", "-q", "-D", "work/a")
    with CompositeAdapter(root) as adapter:
        return build_plan(root, base="main", pattern="work/*", adapter=adapter,
                          cache=GraphCache(tmp_path / "cache" / "factory"))


def test_compatible_signature_change_is_not_held_and_goes_to_serialized_verification(tmp_path: Path) -> None:
    # The parameter type widens: the interface changed, but the other branch's call still compiles.
    plan = _plan(tmp_path, "export function scale(n: number | bigint): number {\n  return Number(n) * 2;\n}\n")
    assert plan.held == ()
    kinds = {(ix.kind, ix.target) for ix in plan.interactions}
    assert ("interface", "ts:src/math.ts#scale") not in kinds
    assert any(ix.kind == "uncertain" and "type-checks after merge" in ix.detail for ix in plan.interactions)
    assert any(w.mode == "serialized_verify" for w in plan.waves)


def test_breaking_signature_change_stays_held_with_the_compiler_diagnostic(tmp_path: Path) -> None:
    plan = _plan(tmp_path, "export function scale(n: string): string {\n  return n + n;\n}\n")
    assert len(plan.held) == 1
    ticket = plan.repair_tickets[0]
    assert ticket.reason_kind == "interface"
    assert ticket.diagnostics is not None
    assert "src/use.ts" in ticket.diagnostics
    assert "TS2345" in ticket.diagnostics


def test_stale_branch_check_confirms_and_releases_the_same_way(tmp_path: Path) -> None:
    widened = "export function scale(n: number | bigint): number {\n  return Number(n) * 2;\n}\n"
    released = _plan(tmp_path / "ok", widened, a_on_main=True)
    assert released.held == ()
    assert any(ix.kind == "uncertain" and "type-checks after merge" in ix.detail for ix in released.interactions)

    broken = _plan(tmp_path / "bad", "export function scale(n: string): string {\n  return n + n;\n}\n", a_on_main=True)
    assert broken.held == ("work/b",)
    assert broken.repair_tickets[0].blocked_by == ("main",)
    assert "TS2345" in (broken.repair_tickets[0].diagnostics or "")


def test_a_sides_own_error_in_a_third_file_is_left_to_its_ci_and_never_batched(tmp_path: Path) -> None:
    # Review gate probe 1: work/a's own head already breaks src/other.ts. That error is work/a's, not the merge's,
    # so the pair is not held as a collision; it goes to serialized verification (work/a's CI fails it), never into
    # the parallel batch together with work/b.
    plan = _plan(
        tmp_path,
        "export function scale(n: number): string {\n  return String(n * 2);\n}\n",
        base_extra={"src/other.ts": "import { scale } from './math';\nexport const n: number = scale(2);\n"},
        b_use="import { scale } from './math';\nexport const shown = `${scale(3)}`;\n",
    )
    assert plan.held == ()
    parallel = [set(w.refs) for w in plan.waves if w.mode == "parallel_batch"]
    assert not any({"work/a", "work/b"} <= refs for refs in parallel)
    assert any(ix.kind == "uncertain" and "type-checks after merge" in ix.detail for ix in plan.interactions)


def test_a_new_file_with_its_own_missing_types_does_not_mask_or_cause_a_hold(tmp_path: Path) -> None:
    # Replay finding: a branch's new test file reports missing runner types on its own; that is not a collision.
    plan = _plan(
        tmp_path,
        "export function scale(n: number | bigint): number {\n  return Number(n) * 2;\n}\n",
        b_use="import { scale } from './math';\ntest('x', () => { expect(scale(3)).toBe(6); });\n",
    )
    assert plan.held == ()


def test_a_new_error_with_the_same_message_as_an_existing_one_is_not_masked(tmp_path: Path) -> None:
    # Review gate: the base already has one TS2322 with this message in use.ts; the merge adds a second one.
    plan = _plan(
        tmp_path,
        "export function scale(n: number): string {\n  return String(n * 2);\n}\n",
        base_extra={"src/use.ts": "export const own: number = 'x';\n"},
        b_use=(
            "import { scale } from './math';\nexport const own: number = 'x';\n"
            "export const six: number = scale(3);\n"
        ),
    )
    assert len(plan.held) == 1
    assert "TS2322" in (plan.repair_tickets[0].diagnostics or "")
