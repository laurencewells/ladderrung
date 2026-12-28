"""The planner confirms TypeScript `interface` collisions by type-checking the speculative merge.

A change that breaks the merge (a parameter retyped) is held, and the RepairTicket carries the compiler's diagnostic.
A signature change the other branch's new code still compiles against (a widened parameter type) is
`interface_unconfirmed`: never held, it goes to serialized verification (policy, 2026-12-19: zero false holds; the
2026-12-18 replays had 4 such meetings break the merge and 1 not, and no static rule separates them).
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


def test_compatible_signature_change_is_unconfirmed_and_serialized_never_held(tmp_path: Path) -> None:
    # The parameter type widens: the interface changed, and the other branch's call still compiles.
    plan = _plan(tmp_path, "export function scale(n: number | bigint): number {\n  return Number(n) * 2;\n}\n")
    assert plan.held == () and plan.repair_tickets == ()
    kinds = {(ix.kind, ix.target) for ix in plan.interactions}
    assert ("interface_unconfirmed", "ts:src/math.ts#scale") in kinds
    assert ("interface", "ts:src/math.ts#scale") not in kinds
    assert any("type-checks after merge" in ix.detail for ix in plan.interactions if ix.kind == "interface_unconfirmed")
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
    unconfirmed = _plan(tmp_path / "ok", widened, a_on_main=True)
    assert unconfirmed.held == ()
    assert any(ix.kind == "interface_unconfirmed" for ix in unconfirmed.interactions)

    broken = _plan(tmp_path / "bad", "export function scale(n: string): string {\n  return n + n;\n}\n", a_on_main=True)
    assert broken.held == ("work/b",)
    assert broken.repair_tickets[0].blocked_by == ("main",)
    assert "TS2345" in (broken.repair_tickets[0].diagnostics or "")


def test_a_sides_own_error_in_a_third_file_is_left_to_its_ci_and_never_batched(tmp_path: Path) -> None:
    # Review gate probe 1: work/a's own head already breaks src/other.ts. That error is work/a's, not the merge's,
    # so it doesn't confirm a hold (work/a's CI fails it): the pair is `interface_unconfirmed`, serialized, never
    # batched together.
    plan = _plan(
        tmp_path,
        "export function scale(n: number): string {\n  return String(n * 2);\n}\n",
        base_extra={"src/other.ts": "import { scale } from './math';\nexport const n: number = scale(2);\n"},
        b_use="import { scale } from './math';\nexport const shown = `${scale(3)}`;\n",
    )
    assert plan.held == ()
    parallel = [set(w.refs) for w in plan.waves if w.mode == "parallel_batch"]
    assert not any({"work/a", "work/b"} <= refs for refs in parallel)
    assert any(ix.kind == "interface_unconfirmed" for ix in plan.interactions)


def test_a_new_file_with_its_own_missing_types_does_not_mask_or_cause_a_hold(tmp_path: Path) -> None:
    # Replay finding: a branch's new test file reports missing runner types on its own; that is not a collision.
    plan = _plan(
        tmp_path,
        "export function scale(n: number | bigint): number {\n  return Number(n) * 2;\n}\n",
        b_use="import { scale } from './math';\ntest('x', () => { expect(scale(3)).toBe(6); });\n",
    )
    assert plan.held == ()  # the test file's own missing runner types are not merge errors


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


def _gate_repo(tmp_path: Path, a_math: str, *, a_ts: int = 1_700_000_100, b_ts: int = 1_700_000_200,
              ) -> tuple[Path, str, str, str]:
    root = tmp_path / "repo"
    root.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    base = _commit(root, {"package.json": '{"name": "x", "private": true}\n', "tsconfig.json": _TSCONFIG,
                          "src/math.ts": _MATH}, "base", 1_700_000_000)
    _git(root, "checkout", "-q", "-b", "work/a", base)
    a = _commit(root, {"src/math.ts": a_math}, "a", a_ts)
    _git(root, "checkout", "-q", "-b", "work/b", base)
    b = _commit(root, {"src/use.ts": "import { scale } from './math';\nexport const six = scale(3);\n"}, "b",
                b_ts)
    _git(root, "checkout", "-q", "main")
    return root, base, a, b


def test_the_gate_never_holds_or_defers_an_unconfirmed_interface_and_still_blocks_a_confirmed_one(
    tmp_path: Path,
) -> None:
    """2026-12-19 (policy: zero false holds; uncertain is ok): an `interface_unconfirmed` meeting, with an earlier task
    in flight or once it is on main, is allow / `incomplete` with a note, never a block or a defer. A break the
    compiler confirms is still a block."""
    from rung.factory.gate import GatePeer, GateRequest, run_gate

    widened = "export function scale(n: number | bigint): number {\n  return Number(n) * 2;\n}\n"
    root, base, a, b = _gate_repo(tmp_path / "w", widened)
    state = tmp_path / "w" / "gate-state"
    assert run_gate(root, GateRequest(main_ref=base, candidate_id="a", candidate_ref=a), state_dir=state).pr == 1
    in_flight = run_gate(root, GateRequest(main_ref=base, candidate_id="b", candidate_ref=b,
                                           peers=(GatePeer("a", a, "submitted"),)), state_dir=state)
    assert (in_flight.decision, in_flight.status) == ("allow", "incomplete")
    assert in_flight.note is not None and "scale" in in_flight.note
    _git(root, "merge", "-q", "--ff-only", "work/a")
    on_main = run_gate(root, GateRequest(main_ref=_git(root, "rev-parse", "main"), candidate_id="b", candidate_ref=b,
                                         attempt=2), state_dir=state,
                       value_changes="off")
    assert (on_main.decision, on_main.status) == ("allow", "incomplete")

    retyped = "export function scale(n: string): string {\n  return n + n;\n}\n"
    root2, base2, a2, b2 = _gate_repo(tmp_path / "r", retyped)
    state2 = tmp_path / "r" / "gate-state"
    assert run_gate(root2, GateRequest(main_ref=base2, candidate_id="a", candidate_ref=a2), state_dir=state2).pr == 1
    confirmed = run_gate(root2, GateRequest(main_ref=base2, candidate_id="b", candidate_ref=b2,
                                            peers=(GatePeer("a", a2, "submitted"),)), state_dir=state2)
    assert (confirmed.decision, confirmed.held_by) == ("block", ("PR 1",))


def test_an_older_candidate_meeting_an_earlier_task_on_an_unconfirmed_interface_is_allowed_with_a_note(
    tmp_path: Path,
) -> None:
    """b's head is the older commit; the unconfirmed meeting with the earlier a (PR 1) holds neither side, so b is
    allowed, `incomplete` (no defer)."""
    from rung.factory.gate import GatePeer, GateRequest, run_gate

    widened = "export function scale(n: number | bigint): number {\n  return Number(n) * 2;\n}\n"
    root, base, a, b = _gate_repo(tmp_path, widened, a_ts=1_700_000_200, b_ts=1_700_000_100)
    state = tmp_path / "gate-state"
    assert run_gate(root, GateRequest(main_ref=base, candidate_id="a", candidate_ref=a), state_dir=state).pr == 1
    older = run_gate(root, GateRequest(main_ref=base, candidate_id="b", candidate_ref=b,
                                       peers=(GatePeer("a", a, "submitted"),)), state_dir=state)
    assert (older.decision, older.status) == ("allow", "incomplete")


def test_a_hold_mixing_unconfirmed_and_confirmed_proof_blocks_only_on_the_confirmed_one(tmp_path: Path) -> None:
    """b meets a (PR 1) on an unconfirmed interface and c (PR 2) on one the compiler confirms: block, held by PR 2
    only (the unconfirmed meeting is never proof)."""
    from rung.factory.gate import GatePeer, GateRequest, run_gate

    root = tmp_path / "repo"
    root.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    twice = "export function twice(n: number): number {\n  return n * 2;\n}\n"
    base = _commit(root, {"package.json": '{"name": "x", "private": true}\n', "tsconfig.json": _TSCONFIG,
                          "src/math.ts": _MATH, "src/twice.ts": twice}, "base", 1_700_000_000)
    _git(root, "checkout", "-q", "-b", "work/a", base)
    a = _commit(root, {"src/math.ts": "export function scale(n: number | bigint): number {\n"
                                      "  return Number(n) * 2;\n}\n"}, "a", 1_700_000_100)
    _git(root, "checkout", "-q", "-b", "work/c", base)
    c = _commit(root, {"src/twice.ts": "export function twice(n: string): string {\n  return n + n;\n}\n"}, "c",
                1_700_000_150)
    _git(root, "checkout", "-q", "-b", "work/b", base)
    b = _commit(root, {"src/use.ts": "import { scale } from './math';\nimport { twice } from './twice';\n"
                                     "export const six = scale(3) + twice(3);\n"}, "b", 1_700_000_200)
    _git(root, "checkout", "-q", "main")
    state = tmp_path / "gate-state"
    assert run_gate(root, GateRequest(main_ref=base, candidate_id="a", candidate_ref=a), state_dir=state).pr == 1
    assert run_gate(root, GateRequest(main_ref=base, candidate_id="c", candidate_ref=c,
                                      peers=(GatePeer("a", a, "submitted"),)), state_dir=state).pr == 2
    mixed = run_gate(root, GateRequest(main_ref=base, candidate_id="b", candidate_ref=b,
                                       peers=(GatePeer("a", a, "submitted"), GatePeer("c", c, "submitted"))),
                     state_dir=state)
    assert mixed.decision == "block" and mixed.held_by == ("PR 2",)


def test_environment_diagnostics_never_confirm_an_interface_hold() -> None:
    """Run G live (2026-12-18) seq 56: an interface hold was "confirmed" by `TS2307: Cannot find module
    'react-router'`, the analysis environment failing to resolve a package, not the two branches disagreeing; the
    attempt was safe. Module-resolution and missing-type-package diagnostics never confirm a hold."""
    from rung.factory.planner import _confirms_a_hold

    for code in (2307, 2792, 7016, 2688):
        assert _confirms_a_hold({"code": code, "message": "Cannot find module 'react-router'"}) is False
    for code in (2339, 2345, 2322, 2554, 2741):  # a missing property, wrong argument, wrong type, arity, field
        assert _confirms_a_hold({"code": code, "message": "x"}) is True
