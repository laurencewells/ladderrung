"""Rapid two-speed Rung scorecard runner (`python -m tests.factory.grounding.runner`)."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import shutil
import stat
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rung.factory.adapters import SemanticAdapter
from rung.factory.adapters.registry import CompositeAdapter
from rung.factory.cache import GraphCache, default_cache_dir
from rung.factory.gate import GatePeer, GateRequest, run_gate
from rung.factory.git_ops import GitOpError, git_environment, rev_parse
from rung.factory.ir import Interaction, WavePlan
from rung.factory.planner import PROVEN_KINDS, build_plan
from tests.factory.grounding.schema import (
    GateScenario,
    OracleCase,
    QueueScenario,
    StackGaps,
    StackOracle,
    file_sha256,
    load_stack_gaps,
    load_stack_oracle,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_GROUNDING_ROOT = _REPO_ROOT / "tests" / "fixtures" / "grounding"
_SCRATCH_TS_LIB = _REPO_ROOT / ".superpowers" / "ts-test-pkg" / "node_modules" / "typescript"
_REPO_LOCK_WAIT_S = 600.0

AdapterFactory = Callable[[Path], SemanticAdapter]


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    category: str
    expected_outcome: str
    actual_outcome: str
    passed: bool
    known_gap: str | None
    duration_ms: float
    detail: str
    interactions: tuple[str, ...]
    ground_truth: str = ""  # what the merge really does; without it, a case expected to clear is a safe one

    @property
    def breaks(self) -> bool:
        return self.ground_truth == "breaks_merged" or (not self.ground_truth and self.expected_outcome != "clear")


@dataclass(frozen=True)
class QueueResult:
    scenario_id: str
    passed: bool
    known_gap: str | None
    duration_ms: float
    held: tuple[str, ...]
    parallel_refs: tuple[str, ...]
    serialized_refs: tuple[str, ...]
    detail: str


@dataclass(frozen=True)
class GateResult:
    scenario_id: str
    passed: bool
    known_gap: str | None
    duration_ms: float
    expected_decision: str
    actual_decision: str
    held_by: tuple[str, ...]
    wait_for: tuple[int, ...]
    detail: str


@dataclass(frozen=True)
class StackScorecard:
    stack: str
    base_sha: str
    total_duration_ms: float
    warm_duration_ms: float
    p50_ms: float
    p95_ms: float
    repo_clean: bool
    cases: tuple[CaseResult, ...]
    queues: tuple[QueueResult, ...]
    gates: tuple[GateResult, ...]

    @property
    def collisions_caught(self) -> int:
        return sum(1 for c in self.cases if c.expected_outcome == "hold" and c.passed)

    @property
    def collisions_total(self) -> int:
        return sum(1 for c in self.cases if c.expected_outcome == "hold")

    @property
    def indirect_passed(self) -> int:
        return sum(1 for c in self.cases if c.category == "behaviour_indirect" and c.passed)

    @property
    def indirect_total(self) -> int:
        return sum(1 for c in self.cases if c.category == "behaviour_indirect")

    @property
    def uncertain_passed(self) -> int:
        return sum(1 for c in self.cases if c.category == "scoped_uncertain" and c.passed)

    @property
    def uncertain_total(self) -> int:
        return sum(1 for c in self.cases if c.category == "scoped_uncertain")

    @property
    def false_holds(self) -> int:
        return sum(1 for c in self.cases if c.expected_outcome == "clear" and not c.passed)

    @property
    def controls_total(self) -> int:
        return sum(1 for c in self.cases if c.expected_outcome == "clear")

    @property
    def queues_passed(self) -> int:
        return sum(1 for q in self.queues if q.passed)

    @property
    def queues_total(self) -> int:
        return len(self.queues)

    @property
    def gates_passed(self) -> int:
        return sum(1 for g in self.gates if g.passed)

    @property
    def gates_total(self) -> int:
        return len(self.gates)

    @property
    def known_gaps_hit(self) -> int:
        return (
            sum(1 for c in self.cases if not c.passed and c.known_gap is not None)
            + sum(1 for q in self.queues if not q.passed and q.known_gap is not None)
            + sum(1 for g in self.gates if not g.passed and g.known_gap is not None)
        )


@dataclass(frozen=True)
class FullScorecard:
    stacks: tuple[StackScorecard, ...]
    total_duration_ms: float
    schema_version: str = "grounding-scorecard/1"


def resolve_ts_lib(ts_lib: Path | None = None) -> Path | None:
    """Resolve TypeScript package: explicit arg > `$RUNG_TS_LIB` > repo `.superpowers/ts-test-pkg`."""
    if ts_lib is not None:
        return ts_lib
    env_lib = os.environ.get("RUNG_TS_LIB", "").strip()
    if env_lib:
        return Path(env_lib).expanduser()
    if (_SCRATCH_TS_LIB / "lib" / "typescript.js").is_file():
        return _SCRATCH_TS_LIB
    return None


def _rmtree(path: Path) -> None:
    def _handle_readonly(func: Callable[[str], Any], target: str, _exc: BaseException) -> None:
        os.chmod(target, stat.S_IWRITE)
        func(target)

    shutil.rmtree(path, onexc=_handle_readonly)


def _run_git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=git_environment(),
    )


def _git_clean_status(repo: Path) -> str:
    proc = _run_git(repo, "status", "--porcelain", "--ignored")
    if proc.returncode != 0:
        raise GitOpError(f"git status failed in {repo}: {proc.stderr.strip()}")
    return proc.stdout.strip()


def _bundle_heads(bundle_path: Path) -> dict[str, str]:
    proc = subprocess.run(
        ["git", "bundle", "list-heads", str(bundle_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=git_environment(),
    )
    if proc.returncode != 0:
        raise GitOpError(f"git bundle list-heads failed for {bundle_path}: {proc.stderr.strip()}")
    heads: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        sha_val, ref_name = line.split(None, 1)
        heads[ref_name.strip()] = sha_val.strip()
    return heads


def _repo_matches_bundle(repo_dir: Path, oracle: StackOracle, bundle_heads: dict[str, str]) -> bool:
    if not (repo_dir / ".git").exists():
        return False
    try:
        if _git_clean_status(repo_dir) != "":
            return False
        if rev_parse(repo_dir, "main") != oracle.base_sha:
            return False
        for branch_name in oracle.branches:
            full_ref = f"refs/heads/{branch_name}"
            actual = rev_parse(repo_dir, full_ref)
            expected = bundle_heads.get(full_ref)
            if expected is None or actual != expected:
                return False
    except GitOpError:
        return False
    return True


@contextlib.contextmanager
def _locked_repo_extract(path: Path) -> Iterator[None]:
    """Acquire an exclusive lock around repo extraction across POSIX (`fcntl`) and Windows (`msvcrt`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as fh:
        try:
            import fcntl
        except ImportError:
            import msvcrt

            locking = getattr(msvcrt, "locking")  # noqa: B009 (Windows-only API, absent from other stubs)
            lk_nblck = getattr(msvcrt, "LK_NBLCK")  # noqa: B009
            lk_unlck = getattr(msvcrt, "LK_UNLCK")  # noqa: B009
            deadline = time.monotonic() + _REPO_LOCK_WAIT_S
            while True:
                try:
                    fh.seek(0)
                    locking(fh.fileno(), lk_nblck, 1)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError(
                            f"waited {_REPO_LOCK_WAIT_S} s for grounding repo lock {path}"
                        ) from None
                    time.sleep(0.05)
            try:
                yield
            finally:
                fh.seek(0)
                locking(fh.fileno(), lk_unlck, 1)
        else:
            flock = getattr(fcntl, "flock")  # noqa: B009 (POSIX-only API, absent from Windows stubs)
            lock_ex = getattr(fcntl, "LOCK_EX")  # noqa: B009
            lock_un = getattr(fcntl, "LOCK_UN")  # noqa: B009
            flock(fh, lock_ex)
            try:
                yield
            finally:
                flock(fh, lock_un)


def _ensure_extracted_repo(stack_dir: Path, oracle: StackOracle, cache_root: Path) -> Path:
    bundle_path = stack_dir / "application.bundle"
    if not bundle_path.is_file():
        raise FileNotFoundError(f"missing bundle for stack {oracle.stack}: {bundle_path}")

    bundle_sha12 = file_sha256(bundle_path)[:12]
    repos_root = cache_root / "grounding-repos"
    repo_dir = repos_root / f"{oracle.stack}-{bundle_sha12}"
    lock_path = cache_root / "grounding-locks" / f"{oracle.stack}-{bundle_sha12}.lock"
    bundle_heads = _bundle_heads(bundle_path)

    with _locked_repo_extract(lock_path):
        if _repo_matches_bundle(repo_dir, oracle, bundle_heads):
            return repo_dir

        repos_root.mkdir(parents=True, exist_ok=True)
        staging_dir = Path(
            tempfile.mkdtemp(prefix=f".staging-{oracle.stack}-{bundle_sha12}-", dir=repos_root)
        )
        stale_backup: Path | None = None
        try:
            init_proc = subprocess.run(
                ["git", "init", "-q", "-b", "main", str(staging_dir)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                env=git_environment(),
            )
            if init_proc.returncode != 0:
                raise GitOpError(f"git init failed at {staging_dir}: {init_proc.stderr.strip()}")

            fetch_proc = _run_git(
                staging_dir, "fetch", "-q", "--update-head-ok", str(bundle_path), "refs/heads/*:refs/heads/*"
            )
            if fetch_proc.returncode != 0:
                raise GitOpError(f"git fetch from {bundle_path} failed: {fetch_proc.stderr.strip()}")

            co_proc = _run_git(staging_dir, "checkout", "-q", "-f", "main")
            if co_proc.returncode != 0:
                raise GitOpError(f"git checkout main failed at {staging_dir}: {co_proc.stderr.strip()}")

            if not _repo_matches_bundle(staging_dir, oracle, bundle_heads):
                raise GitOpError(
                    f"extracted repo {staging_dir} failed validation against oracle base_sha {oracle.base_sha}"
                )

            if repo_dir.is_symlink() or repo_dir.is_file():
                repo_dir.unlink()
            elif hasattr(repo_dir, "is_junction") and repo_dir.is_junction():
                repo_dir.rmdir()
            elif repo_dir.exists():
                stale_backup = repos_root / f".stale-{oracle.stack}-{bundle_sha12}-{uuid.uuid4().hex[:8]}"
                os.replace(repo_dir, stale_backup)

            os.replace(staging_dir, repo_dir)
        finally:
            if staging_dir.exists():
                _rmtree(staging_dir)
            if stale_backup is not None and stale_backup.exists():
                _rmtree(stale_backup)

    return repo_dir


def _load_gaps_if_present(stack_dir: Path) -> dict[str, str]:
    gaps_path = stack_dir / "known_gaps.json"
    if not gaps_path.is_file():
        return {}
    gaps: StackGaps = load_stack_gaps(stack_dir)
    return {item_id: gap.reason for item_id, gap in gaps.by_item_id().items()}


def _format_ix(ix: Interaction) -> str:
    path_note = f" path={len(ix.path)}" if ix.path else ""
    return f"{ix.kind}:{ix.target} ({ix.left}<->{ix.right}{path_note})"


def _wave_ref_sets(plan: WavePlan) -> tuple[set[str], set[str]]:
    parallel_refs = {ref for w in plan.waves if w.mode == "parallel_batch" for ref in w.refs}
    serial_refs = {ref for w in plan.waves if w.mode == "serialized_verify" for ref in w.refs}
    return parallel_refs, serial_refs


def _evaluate_case(
    repo: Path,
    oracle: StackOracle,
    case: OracleCase,
    adapter: SemanticAdapter,
    cache: GraphCache,
    known_gaps: dict[str, str],
) -> CaseResult:
    t0 = time.perf_counter()
    refs = (
        [case.left, case.right, case.unrelated_branch]
        if case.expected_outcome == "serialize" and case.unrelated_branch is not None
        else [case.left, case.right]
    )
    if case.expected_outcome == "ask":  # the left side is on main; the agent behind the right one is asked
        plan = build_plan(repo, base=case.left, refs=[case.right], adapter=adapter, cache=cache, value_changes="ask")
    elif case.expected_outcome == "clear":  # planned as `gate` and `land` do by default
        plan = build_plan(repo, base="main", refs=refs, adapter=adapter, cache=cache, value_changes="ask")
    else:
        plan = build_plan(repo, base="main", refs=refs, adapter=adapter, cache=cache)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    parallel_refs, serial_refs = _wave_ref_sets(plan)
    ix_summaries = tuple(_format_ix(ix) for ix in plan.interactions)
    gap_reason = known_gaps.get(f"case:{case.id}")

    if plan.held:
        actual_outcome = "hold"
    elif plan.questions:
        actual_outcome = "ask"
    elif serial_refs:
        actual_outcome = "serialize"
    else:
        actual_outcome = "clear"

    passed = False
    reasons: list[str] = []

    if case.expected_outcome == "hold":
        held_pair = [r for r in plan.held if r in (case.left, case.right)]
        if len(held_pair) != 1 or len(plan.held) != 1:
            reasons.append(f"expected 1 side held, got held={list(plan.held)}")
        else:
            held_ref = held_pair[0]
            ticket = next((t for t in plan.repair_tickets if t.ref == held_ref), None)
            if ticket is None:
                reasons.append(f"missing RepairTicket for held ref {held_ref}")
            elif ticket.base_sha != oracle.base_sha:
                reasons.append(f"RepairTicket base_sha {ticket.base_sha} != {oracle.base_sha}")
            else:
                matching = [
                    ix
                    for ix in ticket.interactions
                    if ix.kind == case.expected_kind
                    and (not case.expected_target_substring or case.expected_target_substring in ix.target)
                    and ix.left_spans
                    and ix.right_spans
                ]
                if not matching:
                    reasons.append(
                        f"no ticket interaction matched kind={case.expected_kind!r} "
                        f"target~={case.expected_target_substring!r} with non-empty spans"
                    )
                else:
                    passed = True

    elif case.expected_outcome == "serialize":
        if case.left in plan.held or case.right in plan.held:
            reasons.append(f"expected serialize, not hold ({list(plan.held)})")
        if not ({case.left, case.right} & serial_refs):
            reasons.append("neither left nor right landed in serialized_verify wave")
        if case.unrelated_branch is not None:
            if case.unrelated_branch in plan.held:
                reasons.append(f"unrelated_branch {case.unrelated_branch!r} was held")
            elif case.unrelated_branch in serial_refs or case.unrelated_branch not in parallel_refs:
                reasons.append(
                    f"unrelated_branch {case.unrelated_branch!r} left parallel_batch "
                    f"(parallel={sorted(parallel_refs)}, serialized={sorted(serial_refs)})"
                )
            elif any(case.unrelated_branch in (ix.left, ix.right) for ix in plan.interactions):
                reasons.append(
                    f"unrelated_branch {case.unrelated_branch!r} had spurious interactions"
                )
        pair_ixs = [
            ix
            for ix in plan.interactions
            if {ix.left, ix.right} == {case.left, case.right}
            and ix.kind == case.expected_kind
            and (not case.expected_target_substring or case.expected_target_substring in ix.target)
        ]
        if not pair_ixs:
            reasons.append(
                f"no interaction matched kind={case.expected_kind!r} target~={case.expected_target_substring!r}"
            )
        elif case.category == "behaviour_indirect" and not any(len(ix.path) >= 2 for ix in pair_ixs):
            reasons.append("behaviour_indirect interaction missing dependency path (len >= 2)")
        if not reasons:
            passed = True

    elif case.expected_outcome == "ask":
        if plan.held:
            reasons.append(f"expected a question, not hold ({list(plan.held)})")
        if len(plan.questions) != 1:
            reasons.append(f"expected one question, got {[q.text for q in plan.questions]}")
        for change in (q.change for q in plan.questions):
            if case.expected_target_substring not in change.changed_id:
                reasons.append(f"asked about {change.changed_id}, not {case.expected_target_substring!r}")
            values = (("old", case.expected_old, change.old), ("new", case.expected_new, change.new))
            for name, expected, actual in values:
                if expected is not None and actual != expected:
                    reasons.append(f"{name} value is {actual!r}, expected {expected!r}")
            if case.category == "behaviour_indirect" and len(change.path) < 3:
                reasons.append(f"behaviour_indirect question has no path through another function: {change.path}")
        passed = not reasons

    else:  # "clear"
        asked = build_plan(repo, base=case.left, refs=[case.right], adapter=adapter, cache=cache, value_changes="ask")
        if asked.questions:
            actual_outcome = "hold" if plan.held else "ask"
            reasons.append(f"unexpected question: {[q.text for q in asked.questions]}")
        if plan.held:
            reasons.append(f"false hold: held={list(plan.held)}")
        proven = [ix for ix in plan.interactions if ix.kind in PROVEN_KINDS]
        if proven:
            reasons.append(f"unexpected proven interactions: {[ _format_ix(ix) for ix in proven ]}")
        together_parallel = any(
            w.mode == "parallel_batch" and {case.left, case.right} <= set(w.refs) for w in plan.waves
        )
        if not together_parallel:
            reasons.append(
                f"pair did not batch together in parallel_batch "
                f"(parallel={sorted(parallel_refs)}, serialized={sorted(serial_refs)})"
            )
        if not reasons:
            passed = True

    detail = "ok" if passed else "; ".join(reasons)
    return CaseResult(
        case_id=case.id,
        category=case.category,
        expected_outcome=case.expected_outcome,
        actual_outcome=actual_outcome,
        passed=passed,
        known_gap=gap_reason,
        duration_ms=elapsed_ms,
        detail=detail,
        interactions=ix_summaries,
        ground_truth=case.ground_truth,
    )


def _evaluate_queue(
    repo: Path,
    oracle: StackOracle,
    scenario: QueueScenario,
    adapter: SemanticAdapter,
    cache: GraphCache,
    known_gaps: dict[str, str],
) -> QueueResult:
    t0 = time.perf_counter()
    plan = build_plan(repo, base="main", refs=list(scenario.refs), adapter=adapter, cache=cache)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    parallel_refs, serial_refs = _wave_ref_sets(plan)
    gap_reason = known_gaps.get(f"queue:{scenario.id}")
    reasons: list[str] = []

    if set(plan.held) != set(scenario.expected_held):
        reasons.append(f"held mismatch: expected {list(scenario.expected_held)}, got {list(plan.held)}")

    tickets_by_ref = {t.ref: t for t in plan.repair_tickets}
    for ref in plan.held:
        ticket = tickets_by_ref.get(ref)
        if ticket is None or not ticket.interactions or ticket.base_sha != oracle.base_sha:
            reasons.append(f"missing or invalid RepairTicket for held ref {ref!r}")

    missing_parallel = sorted(set(scenario.expected_parallel_refs) - parallel_refs)
    if missing_parallel:
        reasons.append(f"missing from parallel_batch: {missing_parallel}")
    elif scenario.expected_parallel_refs and not any(
        w.mode == "parallel_batch" and set(scenario.expected_parallel_refs) <= set(w.refs)
        for w in plan.waves
    ):
        reasons.append(
            f"expected_parallel_refs did not batch together in a single parallel_batch wave: "
            f"{list(scenario.expected_parallel_refs)}"
        )

    if scenario.expected_serialized_refs:
        missing_serial = sorted(set(scenario.expected_serialized_refs) - serial_refs)
        if missing_serial:
            reasons.append(f"missing from serialized_verify: {missing_serial}")

    passed = not reasons
    return QueueResult(
        scenario_id=scenario.id,
        passed=passed,
        known_gap=gap_reason,
        duration_ms=elapsed_ms,
        held=tuple(plan.held),
        parallel_refs=tuple(sorted(parallel_refs)),
        serialized_refs=tuple(sorted(serial_refs)),
        detail="ok" if passed else "; ".join(reasons),
    )


def _resolve_repo_ref(repo: Path, oracle: StackOracle, ref_name: str) -> str:
    if ref_name in oracle.branches:
        return rev_parse(repo, f"refs/heads/{ref_name}")
    return rev_parse(repo, ref_name)


def _evaluate_gate(
    repo: Path,
    oracle: StackOracle,
    scenario: GateScenario,
    cache: GraphCache,
    known_gaps: dict[str, str],
    *,
    ts_lib: Path | None,
    pyright_bin: str | None,
    go_bin: str | None,
) -> GateResult:
    t0 = time.perf_counter()
    gap_reason = known_gaps.get(f"gate:{scenario.id}")
    main_sha = oracle.base_sha if scenario.main_ref == "main" else _resolve_repo_ref(repo, oracle, scenario.main_ref)
    cand_sha = _resolve_repo_ref(repo, oracle, scenario.candidate_ref)

    with tempfile.TemporaryDirectory(prefix="rung-grounding-gate-") as gate_tmp:
        state_dir = Path(gate_tmp) / "state"
        gate_peers: list[GatePeer] = []
        for peer in scenario.peers:
            peer_sha = _resolve_repo_ref(repo, oracle, peer.ref) if peer.ref is not None else None
            if peer_sha is not None:
                run_gate(
                    repo,
                    GateRequest(main_ref=oracle.base_sha, candidate_id=peer.id, candidate_ref=peer_sha),
                    state_dir=state_dir,
                    ts_lib=ts_lib,
                    pyright_bin=pyright_bin,
                    go_bin=go_bin,
                    cache=cache,
                    pair_holds=scenario.pair_holds,
                )
            gate_peers.append(GatePeer(id=peer.id, ref=peer_sha, status=peer.status))

        answer = run_gate(
            repo,
            GateRequest(
                main_ref=main_sha,
                candidate_id=scenario.candidate_id or scenario.candidate_ref,
                candidate_ref=cand_sha,
                peers=tuple(gate_peers),
            ),
            state_dir=state_dir,
            ts_lib=ts_lib,
            pyright_bin=pyright_bin,
            go_bin=go_bin,
            cache=cache,
            pair_holds=scenario.pair_holds,
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    reasons: list[str] = []

    if answer.decision != scenario.expected_decision:
        reasons.append(f"decision mismatch: expected {scenario.expected_decision!r}, got {answer.decision!r}")
    if (scenario.expected_held_by or scenario.expected_decision == "allow") and (
        answer.held_by != scenario.expected_held_by
    ):
        reasons.append(f"held_by mismatch: expected {scenario.expected_held_by}, got {answer.held_by}")
    if answer.wait_for != scenario.expected_wait_for:
        reasons.append(f"wait_for mismatch: expected {scenario.expected_wait_for}, got {answer.wait_for}")
    if scenario.expected_decision == "block":
        if not (answer.reason and answer.reason.strip()):
            reasons.append("expected non-empty ticket reason on block decision")
        elif scenario.kind == "stale_block" and main_sha not in answer.reason:
            reasons.append(f"stale_block ticket reason missing rebase target {main_sha}")
        if scenario.expected_reason_substring and (
            not answer.reason or scenario.expected_reason_substring not in answer.reason
        ):
            reasons.append(f"reason missing substring {scenario.expected_reason_substring!r}")

    passed = not reasons
    return GateResult(
        scenario_id=scenario.id,
        passed=passed,
        known_gap=gap_reason,
        duration_ms=elapsed_ms,
        expected_decision=scenario.expected_decision,
        actual_decision=answer.decision,
        held_by=answer.held_by,
        wait_for=answer.wait_for,
        detail="ok" if passed else "; ".join(reasons),
    )


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct * len(ordered)) - 1))
    return ordered[idx]


def _warm_refs_for_run(
    oracle: StackOracle,
    cases_to_run: Sequence[OracleCase],
    *,
    include_queues_and_gates: bool,
) -> list[str]:
    refs: list[str] = []
    for case in cases_to_run:
        refs.extend((case.left, case.right))
        if case.expected_outcome == "serialize" and case.unrelated_branch is not None:
            refs.append(case.unrelated_branch)
    if include_queues_and_gates:
        for q_scenario in oracle.queue_scenarios:
            refs.extend(q_scenario.refs)
        for g_scenario in oracle.gate_scenarios:
            if g_scenario.main_ref not in ("main", oracle.base_sha):
                refs.append(g_scenario.main_ref)
            refs.append(g_scenario.candidate_ref)
            for peer in g_scenario.peers:
                if peer.ref is not None and peer.ref not in ("main", oracle.base_sha):
                    refs.append(peer.ref)
    return list(dict.fromkeys(refs))


def evaluate_stack(
    stack_dir: Path,
    *,
    cache_root: Path | None = None,
    ts_lib: Path | None = None,
    pyright_bin: str | None = None,
    go_bin: str | None = None,
    categories: Sequence[str] | None = None,
    strict_matrix: bool = True,
    adapter_factory: AdapterFactory | None = None,
) -> StackScorecard:
    """Evaluate one stack fixture in rapid mode with an isolated per-invocation GraphCache."""
    t_total_start = time.perf_counter()
    oracle = load_stack_oracle(stack_dir, strict_matrix=strict_matrix)
    known_gaps = _load_gaps_if_present(stack_dir)
    resolved_cache_root = cache_root if cache_root is not None else default_cache_dir()
    resolved_ts_lib = resolve_ts_lib(ts_lib)
    repo = _ensure_extracted_repo(stack_dir, oracle, resolved_cache_root)

    if _git_clean_status(repo) != "":
        raise GitOpError(f"extracted grounding repo is dirty before evaluation: {repo}")

    category_filter = set(categories) if categories else None
    cases_to_run = [c for c in oracle.cases if category_filter is None or c.category in category_filter]

    case_results: list[CaseResult] = []
    queue_results: list[QueueResult] = []
    gate_results: list[GateResult] = []

    with tempfile.TemporaryDirectory(prefix="rung-grounding-ir-") as ir_tmp:
        per_run_cache = GraphCache(Path(ir_tmp))
        adapter: SemanticAdapter = (
            adapter_factory(repo)
            if adapter_factory is not None
            else CompositeAdapter(
                repo,
                ts_lib=resolved_ts_lib,
                pyright_bin=pyright_bin,
                go_bin=go_bin,
            )
        )
        with contextlib.closing(adapter):
            t_warm_start = time.perf_counter()
            _ = adapter.env_hash(repo, oracle.base_sha)
            seen_shas: set[str] = set()
            warm_refs = _warm_refs_for_run(
                oracle, cases_to_run, include_queues_and_gates=category_filter is None
            )
            warm_shas = [oracle.base_sha] + [
                _resolve_repo_ref(repo, oracle, ref_name) for ref_name in warm_refs
            ]
            for sha_val in warm_shas:
                if sha_val in seen_shas:
                    continue
                seen_shas.add(sha_val)
                per_run_cache.put(adapter.extract(repo, sha_val))
            warm_duration_ms = (time.perf_counter() - t_warm_start) * 1000.0

            for case in cases_to_run:
                case_results.append(
                    _evaluate_case(repo, oracle, case, adapter, per_run_cache, known_gaps)
                )

            if category_filter is None:
                for q_scenario in oracle.queue_scenarios:
                    queue_results.append(
                        _evaluate_queue(repo, oracle, q_scenario, adapter, per_run_cache, known_gaps)
                    )
                for g_scenario in oracle.gate_scenarios:
                    gate_results.append(
                        _evaluate_gate(
                            repo,
                            oracle,
                            g_scenario,
                            per_run_cache,
                            known_gaps,
                            ts_lib=resolved_ts_lib,
                            pyright_bin=pyright_bin,
                            go_bin=go_bin,
                        )
                    )

    repo_clean = _git_clean_status(repo) == ""
    durations = (
        [c.duration_ms for c in case_results]
        + [q.duration_ms for q in queue_results]
        + [g.duration_ms for g in gate_results]
    )
    total_duration_ms = (time.perf_counter() - t_total_start) * 1000.0
    return StackScorecard(
        stack=oracle.stack,
        base_sha=oracle.base_sha,
        total_duration_ms=total_duration_ms,
        warm_duration_ms=warm_duration_ms,
        p50_ms=_percentile(durations, 0.50),
        p95_ms=_percentile(durations, 0.95),
        repo_clean=repo_clean,
        cases=tuple(case_results),
        queues=tuple(queue_results),
        gates=tuple(gate_results),
    )


def evaluate_all(
    grounding_root: Path = _DEFAULT_GROUNDING_ROOT,
    *,
    stacks: Sequence[str] | None = None,
    cache_root: Path | None = None,
    ts_lib: Path | None = None,
    pyright_bin: str | None = None,
    go_bin: str | None = None,
    categories: Sequence[str] | None = None,
    strict_matrix: bool = True,
    adapter_factory: AdapterFactory | None = None,
) -> FullScorecard:
    """Evaluate all (or selected) stacks under `grounding_root`."""
    t0 = time.perf_counter()
    if stacks:
        stack_dirs = [grounding_root / name for name in stacks]
        for s_dir in stack_dirs:
            if not (s_dir / "oracle.json").is_file():
                raise FileNotFoundError(f"stack oracle not found: {s_dir / 'oracle.json'}")
    else:
        stack_dirs = sorted(
            (p for p in grounding_root.iterdir() if p.is_dir() and (p / "oracle.json").is_file()),
            key=lambda p: p.name,
        )
        if not stack_dirs:
            raise FileNotFoundError(f"no grounding stacks found under {grounding_root}")

    results = tuple(
        evaluate_stack(
            s_dir,
            cache_root=cache_root,
            ts_lib=ts_lib,
            pyright_bin=pyright_bin,
            go_bin=go_bin,
            categories=categories,
            strict_matrix=strict_matrix,
            adapter_factory=adapter_factory,
        )
        for s_dir in stack_dirs
    )
    return FullScorecard(stacks=results, total_duration_ms=(time.perf_counter() - t0) * 1000.0)


def scorecard_to_dict(scorecard: FullScorecard) -> dict[str, Any]:
    """Convert `FullScorecard` into a JSON-serializable report dictionary."""
    stacks_out: list[dict[str, Any]] = []
    for s in scorecard.stacks:
        stacks_out.append(
            {
                "stack": s.stack,
                "base_sha": s.base_sha,
                "total_duration_ms": round(s.total_duration_ms, 2),
                "warm_duration_ms": round(s.warm_duration_ms, 2),
                "p50_ms": round(s.p50_ms, 2),
                "p95_ms": round(s.p95_ms, 2),
                "repo_clean": s.repo_clean,
                "summary": {
                    "collisions_caught": s.collisions_caught,
                    "collisions_total": s.collisions_total,
                    "indirect_passed": s.indirect_passed,
                    "indirect_total": s.indirect_total,
                    "uncertain_passed": s.uncertain_passed,
                    "uncertain_total": s.uncertain_total,
                    "false_holds": s.false_holds,
                    "controls_total": s.controls_total,
                    "queues_passed": s.queues_passed,
                    "queues_total": s.queues_total,
                    "gates_passed": s.gates_passed,
                    "gates_total": s.gates_total,
                    "known_gaps_hit": s.known_gaps_hit,
                },
                "cases": [asdict(c) for c in s.cases],
                "queues": [asdict(q) for q in s.queues],
                "gates": [asdict(g) for g in s.gates],
            }
        )
    return {
        "schema_version": scorecard.schema_version,
        "total_duration_ms": round(scorecard.total_duration_ms, 2),
        "stacks": stacks_out,
    }


def _baseline_pass_map(baseline: Mapping[str, Any]) -> dict[tuple[str, str], bool]:
    out: dict[tuple[str, str], bool] = {}
    for s in baseline.get("stacks", []):
        if not isinstance(s, Mapping):
            continue
        stack_name = str(s.get("stack", ""))
        for c in s.get("cases", []):
            if isinstance(c, Mapping) and "case_id" in c and "passed" in c:
                out[(stack_name, f"case:{c['case_id']}")] = bool(c["passed"])
        for q in s.get("queues", []):
            if isinstance(q, Mapping) and "scenario_id" in q and "passed" in q:
                out[(stack_name, f"queue:{q['scenario_id']}")] = bool(q["passed"])
        for g in s.get("gates", []):
            if isinstance(g, Mapping) and "scenario_id" in g and "passed" in g:
                out[(stack_name, f"gate:{g['scenario_id']}")] = bool(g["passed"])
    return out


def _current_pass_items(scorecard: FullScorecard) -> list[tuple[str, str, bool, str]]:
    items: list[tuple[str, str, bool, str]] = []
    for s in scorecard.stacks:
        for c in s.cases:
            items.append((s.stack, f"case:{c.case_id}", c.passed, c.detail))
        for q in s.queues:
            items.append((s.stack, f"queue:{q.scenario_id}", q.passed, q.detail))
        for g in s.gates:
            items.append((s.stack, f"gate:{g.scenario_id}", g.passed, g.detail))
    return items


_LABEL_WIDTH = 34
# What Rung did with a planted merge, in words: (a merge that breaks, a safe merge). Capitals are the bad ones.
_CELLS: dict[str, tuple[str, str]] = {
    "hold": ("held", "HELD"),
    "ask": ("asked", "ASKED"),
    "serialize": ("verify", "verify"),
    "clear": ("MISSED", "let through"),
}


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _headline(scorecard: FullScorecard) -> list[str]:
    cases = [c for s in scorecard.stacks for c in s.cases]
    as_expected = sum(1 for c in cases if c.passed)
    gaps = sum(1 for c in cases if not c.passed and c.known_gap is not None)
    surprises = len(cases) - as_expected - gaps
    return [
        f"{_plural(len(cases), 'planted merge')} on {_plural(len(scorecard.stacks), 'app')}: "
        f"{as_expected} as expected, {_plural(gaps, 'known gap')}, {_plural(surprises, 'surprise')}"
    ]


def _table(rows: Sequence[tuple[str, Sequence[str]]]) -> list[str]:
    """Rows of a label and one cell per column, each column as wide as its widest cell."""
    columns = max((len(cells) for _, cells in rows), default=0)
    widths = [max((len(cells[i]) for _, cells in rows if i < len(cells)), default=0) for i in range(columns)]
    return [
        (label.ljust(_LABEL_WIDTH) + "".join("  " + cell.rjust(widths[i]) for i, cell in enumerate(cells))).rstrip()
        for label, cells in rows
    ]


def _count_table(scorecard: FullScorecard) -> list[str]:
    stacks = scorecard.stacks

    def counts(label: str, count: Callable[[StackScorecard], int]) -> tuple[str, list[str]]:
        values = [count(s) for s in stacks]
        return label, [*(str(v) for v in values), str(sum(values))]

    def got(breaks: bool, *outcomes: str) -> Callable[[StackScorecard], int]:
        return lambda s: sum(1 for c in s.cases if c.breaks is breaks and c.actual_outcome in outcomes)

    def right(label: str, pairs: Sequence[tuple[int, int]]) -> tuple[str, list[str]]:
        total = (sum(p for p, _ in pairs), sum(n for _, n in pairs))
        return label, [f"{p}/{n}" for p, n in [*pairs, total]]

    slowest = [s.p95_ms / 1000.0 for s in stacks]
    wall = [s.total_duration_ms / 1000.0 for s in stacks]
    return _table(
        [
            ("", [*(s.stack for s in stacks), "TOTAL"]),
            counts("Merges that break", lambda s: sum(1 for c in s.cases if c.breaks)),
            counts("  stopped for certain", got(True, "hold")),
            counts("  agent asked", got(True, "ask")),
            counts("  sent to verification", got(True, "serialize")),
            counts("  MISSED, nothing said", got(True, "clear")),
            counts("Merges that are safe", lambda s: sum(1 for c in s.cases if not c.breaks)),
            counts("  let through", got(False, "clear")),
            counts("  sent to verification (slower)", got(False, "serialize")),
            counts("  FALSE ALARM, held or asked", got(False, "hold", "ask")),
            right("Queue scenarios right", [(s.queues_passed, s.queues_total) for s in stacks]),
            right("Gate scenarios right", [(s.gates_passed, s.gates_total) for s in stacks]),
            ("Check time, p95", [f"{v:.1f}s" for v in [*slowest, max(slowest, default=0.0)]]),
            ("Whole run", [f"{v:.0f}s" for v in [*wall, scorecard.total_duration_ms / 1000.0]]),
        ]
    )


def _case_grid(scorecard: FullScorecard) -> list[str]:
    """One row per kind of planted merge, one column per app, with what each one got."""
    stacks = scorecard.stacks
    rows: list[tuple[str, list[str]]] = []
    for breaks, title in ((True, "What each breaking merge got"), (False, "What each safe merge got")):
        ids = list(dict.fromkeys(c.case_id for s in stacks for c in s.cases if c.breaks is breaks))
        if not ids:
            continue
        rows.append((title, [s.stack for s in stacks]))
        for case_id in ids:
            cells: list[str] = []
            for s in stacks:
                case = next((c for c in s.cases if c.case_id == case_id and c.breaks is breaks), None)
                if case is None:
                    cells.append("-")
                    continue
                word = _CELLS[case.actual_outcome][0 if breaks else 1]
                cells.append(word if case.passed else word + ("*" if case.known_gap is not None else "!"))
            rows.append(("  " + case_id.removeprefix("control_").replace("_", " "), cells))
    if not rows:
        return []
    return [*_table(rows), "  * known gap   ! surprise   - not planted on that app"]


def _misses(scorecard: FullScorecard) -> tuple[list[str], list[str]]:
    """Every result that isn't as expected, one line each: the surprises, then the known gaps with their reason."""
    surprises: list[str] = []
    gaps: list[str] = []

    def add(line: str, detail: str, gap: str | None) -> None:
        if gap is None:
            surprises.append(f"  {line} ({detail})")
        else:
            gaps.append(f"  {line}. {gap}")

    for s in scorecard.stacks:
        for c in s.cases:
            if not c.passed:
                met = f"; met: {', '.join(c.interactions)}" if c.interactions else ""
                line = f"{s.stack} {c.case_id}: wanted {c.expected_outcome}, got {c.actual_outcome}"
                add(line, c.detail + met, c.known_gap)
        for q in s.queues:
            if not q.passed:
                add(f"{s.stack} queue {q.scenario_id}", q.detail, q.known_gap)
        for g in s.gates:
            if not g.passed:
                line = f"{s.stack} gate {g.scenario_id}: wanted {g.expected_decision}, got {g.actual_decision}"
                add(line, g.detail, g.known_gap)
        if not s.repo_clean:
            surprises.append(f"  {s.stack}: the extracted repo was left dirty")
    return surprises, gaps


def format_scorecard(scorecard: FullScorecard, *, baseline: dict[str, Any] | None = None) -> str:
    """The scorecard in plain words: counts, what each planted merge got, a baseline diff, and every miss explained."""
    lines = _headline(scorecard)
    lines += ["", *_count_table(scorecard)]
    grid = _case_grid(scorecard)
    if grid:
        lines += ["", *grid]

    if baseline is not None:
        base_map = _baseline_pass_map(baseline)
        diff_lines: list[str] = []
        for stack_name, item_id, passed_now, detail in _current_pass_items(scorecard):
            prev = base_map.get((stack_name, item_id))
            if prev is False and passed_now:
                diff_lines.append(f"  +FIXED     [{stack_name}] {item_id}")
            elif prev is True and not passed_now:
                diff_lines.append(f"  -REGRESSED [{stack_name}] {item_id}: {detail}")
        if diff_lines:
            lines.append("")
            lines.append("Baseline diff:")
            lines.extend(diff_lines)

    surprises, gaps = _misses(scorecard)
    if surprises:
        lines += ["", "Surprises (not in known_gaps.json):", *surprises]
    if gaps:
        lines += ["", "Known gaps (known_gaps.json):", *gaps]
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tests.factory.grounding.runner",
        description="Run the rapid deterministic grounding scorecard across stacks.",
    )
    parser.add_argument("--root", type=Path, default=_DEFAULT_GROUNDING_ROOT, help="Grounding fixtures root.")
    parser.add_argument("--stack", action="append", default=None, help="Stack name to run (repeatable).")
    parser.add_argument("--category", action="append", default=None, help="Case category filter (repeatable).")
    parser.add_argument("--json", type=Path, default=None, metavar="OUT", help="Write JSON scorecard to OUT.")
    parser.add_argument(
        "--compare", type=Path, default=None, metavar="BASELINE", help="Compare against baseline JSON file."
    )
    parser.add_argument("--ts-lib", type=Path, default=None, metavar="PATH", help="Path to TypeScript package.")
    parser.add_argument("--pyright-bin", default=None, metavar="PATH", help="Path to pyright-langserver.")
    parser.add_argument("--go-bin", default=None, metavar="PATH", help="Path to go toolchain.")
    parser.add_argument(
        "--check", action="store_true", help="Exit 1 when any case, queue or gate misses its oracle (known gaps aside)."
    )
    parser.add_argument("--cache-root", type=Path, default=None, metavar="DIR", help="External repo cache root.")
    return parser


def scorecard_failures(scorecard: FullScorecard) -> list[str]:
    """Every result that misses its oracle, as one line each. A miss recorded in `known_gaps.json` is expected; a
    known gap that now passes is a failure too, so the file is kept true."""
    out: list[str] = []
    for st in scorecard.stacks:
        results: list[tuple[str, str, bool, str | None, str]] = [
            ("case", c.case_id, c.passed, c.known_gap, f"expected {c.expected_outcome}, got {c.actual_outcome}")
            for c in st.cases
        ]
        results += [("queue", q.scenario_id, q.passed, q.known_gap, "missed its oracle") for q in st.queues]
        results += [
            ("gate", g.scenario_id, g.passed, g.known_gap, f"expected {g.expected_decision}, got {g.actual_decision}")
            for g in st.gates
        ]
        for kind, item_id, passed, gap, miss in results:
            if not passed and gap is None:
                out.append(f"{st.stack} {kind} {item_id}: {miss}")
            elif passed and gap is not None:
                out.append(f"{st.stack} {kind} {item_id}: passes, remove its known gap")
        if not st.repo_clean:
            out.append(f"{st.stack}: left the extracted repo dirty")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    ns = parser.parse_args(list(argv) if argv is not None else None)
    baseline: dict[str, Any] | None = None
    if ns.compare is not None:
        baseline = json.loads(ns.compare.read_text(encoding="utf-8"))

    scorecard = evaluate_all(
        ns.root,
        stacks=ns.stack,
        cache_root=ns.cache_root,
        ts_lib=ns.ts_lib,
        pyright_bin=ns.pyright_bin,
        go_bin=ns.go_bin,
        categories=ns.category,
    )
    if ns.json is not None:
        ns.json.parent.mkdir(parents=True, exist_ok=True)
        ns.json.write_text(json.dumps(scorecard_to_dict(scorecard), indent=2) + "\n", encoding="utf-8", newline="\n")
    print(format_scorecard(scorecard, baseline=baseline))
    if ns.check:
        failures = scorecard_failures(scorecard)
        for line in failures:
            print(f"MISS {line}")
        return 1 if failures else 0
    return 0


__all__ = [
    "AdapterFactory",
    "CaseResult",
    "FullScorecard",
    "GateResult",
    "QueueResult",
    "StackScorecard",
    "evaluate_all",
    "evaluate_stack",
    "format_scorecard",
    "main",
    "resolve_ts_lib",
    "scorecard_failures",
    "scorecard_to_dict",
]

if __name__ == "__main__":
    raise SystemExit(main())
