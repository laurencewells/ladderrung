"""Speculative merge-train verification runner, binary bisection, and local attestation."""

from __future__ import annotations

import hashlib
import hmac
import math
import os
import signal
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from rung.factory.canon import enc, truncate
from rung.factory.git_ops import cas_advance, scratch_worktree, speculative_merge
from rung.factory.ir import Interaction, Question, RepairTicket, Wave, WavePlan
from rung.factory.planner import PROVEN_KINDS

# Plans one branch (a commit) against a base commit, to see what a landing gave it to answer.
Replan = Callable[[str, str], WavePlan]


@dataclass(frozen=True)
class Attestation:
    """Cryptographically signed verification verdict for a speculative candidate commit."""

    candidate_sha: str
    plan_hash: str
    env_hash: str
    verdict: Literal["pass", "fail"]
    signature: str


@dataclass(frozen=True)
class WaveOutcome:
    """Execution outcome for a single planned wave."""

    wave_index: int
    landed: tuple[str, ...]
    failed: tuple[str, ...]
    new_base_sha: str
    bisected: bool
    repair_tickets: tuple[RepairTicket, ...]
    attestation: Attestation | None


@dataclass(frozen=True)
class LandResult:
    """Aggregate result of executing a `WavePlan` against a repository base ref."""

    base_ref: str
    start_sha: str
    end_sha: str
    landed: tuple[str, ...]
    held: tuple[str, ...]
    failed: tuple[str, ...]
    outcomes: tuple[WaveOutcome, ...]
    repair_tickets: tuple[RepairTicket, ...]
    questions: tuple[Question, ...] = ()  # of the branches left out until these are answered


def _attestation_signature(
    candidate_sha: str,
    plan_hash: str,
    env_hash: str,
    verdict: Literal["pass", "fail"],
    secret: bytes,
) -> str:
    payload = enc("attest/1", candidate_sha, plan_hash, env_hash, verdict)
    digest = hmac.new(secret, payload, hashlib.sha256).hexdigest()
    return f"hmac-sha256:{digest}"


def sign_attestation(
    candidate_sha: str,
    plan_hash: str,
    env_hash: str,
    verdict: Literal["pass", "fail"],
    secret: bytes,
) -> Attestation:
    """Sign a verification verdict with HMAC-SHA256 over canonical `attest/1` bytes."""
    if verdict not in ("pass", "fail"):
        raise ValueError(f"invalid attestation verdict {verdict!r}; expected 'pass' or 'fail'")
    signature = _attestation_signature(candidate_sha, plan_hash, env_hash, verdict, secret)
    return Attestation(
        candidate_sha=candidate_sha,
        plan_hash=plan_hash,
        env_hash=env_hash,
        verdict=verdict,
        signature=signature,
    )


def verify_attestation(attestation: Attestation, secret: bytes) -> bool:
    """Verify an `Attestation` signature in constant time."""
    if attestation.verdict not in ("pass", "fail"):
        return False
    expected = _attestation_signature(
        attestation.candidate_sha,
        attestation.plan_hash,
        attestation.env_hash,
        attestation.verdict,
        secret,
    )
    return hmac.compare_digest(attestation.signature.encode("utf-8"), expected.encode("ascii"))


def _terminate_process_tree(proc: subprocess.Popen[str]) -> None:
    """Kill `proc` and any descendant shell processes so worktree locks are released immediately."""
    if sys.platform == "win32":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                check=False,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            pass
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            pass
    if proc.poll() is None:
        try:
            proc.kill()
        except OSError:
            pass


def _close_pipes(proc: subprocess.Popen[str]) -> None:
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def _combine_output(stdout: str | None, stderr: str | None) -> str:
    parts = [part.rstrip() for part in (stdout, stderr) if part and part.strip()]
    return "\n".join(parts).strip()


def verify_candidate(
    root: Path,
    candidate_sha: str,
    verify_cmd: str | None,
    timeout_s: float = 300.0,
) -> tuple[bool, str]:
    """Verify `candidate_sha` in an isolated scratch worktree using `verify_cmd`."""
    if isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError(f"timeout_s must be a positive finite number, got {timeout_s!r}")
    return _verify_candidate(root, candidate_sha, verify_cmd, timeout_s)


def _verify_candidate(
    root: Path,
    candidate_sha: str,
    verify_cmd: str | None,
    timeout_s: float,
) -> tuple[bool, str]:
    """Run `verify_cmd` against `candidate_sha` in an isolated scratch worktree."""
    if verify_cmd is None:
        return True, ""

    with scratch_worktree(root, candidate_sha) as worktree:
        try:
            proc = subprocess.Popen(
                verify_cmd,
                cwd=worktree,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                start_new_session=sys.platform != "win32",
            )
        except OSError as exc:
            return False, truncate(f"verification command failed to start: {exc}")

        try:
            stdout, stderr = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            _terminate_process_tree(proc)
            try:
                stdout, stderr = proc.communicate(timeout=5.0)
            except (subprocess.TimeoutExpired, OSError):
                stdout, stderr = "", ""
                _close_pipes(proc)
            output = _combine_output(stdout, stderr)
            msg = f"verification timed out after {timeout_s}s"
            if output:
                msg = f"{msg}\n{output}"
            return False, truncate(msg)
        except BaseException:
            _terminate_process_tree(proc)
            try:
                proc.wait(timeout=5.0)
            except (subprocess.TimeoutExpired, OSError):
                pass
            _close_pipes(proc)
            raise

        if proc.returncode == 0:
            return True, ""

        output = _combine_output(stdout, stderr)
        if not output:
            output = f"verification command exited with status {proc.returncode}"
        return False, truncate(output)


@dataclass
class _RunnerState:
    root: Path
    plan: WavePlan
    sha_by_ref: dict[str, str]
    verify_cmd: str | None
    dry_run: bool
    timeout_s: float
    signing_secret: bytes
    actual_base: str
    speculative_base: str
    replan: Replan | None = None
    cas_halted: bool = False
    landed: set[str] = field(default_factory=set)
    held: list[str] = field(default_factory=list)
    questions: list[Question] = field(default_factory=list)


@dataclass
class _WaveAcc:
    landed: list[str]
    failed: list[str]
    tickets: list[RepairTicket]
    bisected: bool = False
    last_pass_att: Attestation | None = None
    last_fail_att: Attestation | None = None


def _cas_conflict_ticket(state: _RunnerState, ref: str) -> RepairTicket:
    return RepairTicket(
        ref=ref,
        base_sha=state.actual_base,
        blocked_by=(state.plan.base_ref,),
        reason_kind="cas_conflict",
        interactions=(),
        diagnostics=truncate(
            f"CAS advance failed for {state.plan.base_ref} at expected {state.actual_base}: ref moved concurrently"
        ),
    )


def _fail_cas_conflict(state: _RunnerState, refs: Sequence[str], acc: _WaveAcc) -> None:
    for ref in refs:
        acc.tickets.append(_cas_conflict_ticket(state, ref))
        acc.failed.append(ref)


def _try_land_refs(state: _RunnerState, refs: Sequence[str], acc: _WaveAcc) -> bool:
    if state.cas_halted:
        _fail_cas_conflict(state, refs, acc)
        return False

    cand, conflict = speculative_merge(
        state.root,
        state.speculative_base,
        [state.sha_by_ref[ref] for ref in refs],
    )
    if cand is None:
        if len(refs) == 1:
            acc.tickets.append(
                RepairTicket(
                    ref=refs[0],
                    base_sha=state.actual_base,
                    blocked_by=(),
                    reason_kind="merge_conflict",
                    interactions=(),
                    diagnostics=truncate(conflict or "merge conflict"),
                )
            )
            acc.failed.append(refs[0])
        return False

    ok, diag = _verify_candidate(state.root, cand, state.verify_cmd, state.timeout_s)
    if not ok:
        acc.last_fail_att = sign_attestation(
            cand,
            state.plan.plan_hash,
            state.plan.env_hash,
            "fail",
            state.signing_secret,
        )
        if len(refs) == 1:
            acc.tickets.append(
                RepairTicket(
                    ref=refs[0],
                    base_sha=state.actual_base,
                    blocked_by=(),
                    reason_kind="verify_failed",
                    interactions=(),
                    diagnostics=diag,
                )
            )
            acc.failed.append(refs[0])
        return False

    pass_att = sign_attestation(
        cand,
        state.plan.plan_hash,
        state.plan.env_hash,
        "pass",
        state.signing_secret,
    )
    if not state.dry_run:
        if not cas_advance(state.root, state.plan.base_ref, cand, state.actual_base):
            state.cas_halted = True
            _fail_cas_conflict(state, refs, acc)
            return False
        state.actual_base = cand

    state.speculative_base = cand
    acc.landed.extend(refs)
    state.landed.update(refs)
    acc.last_pass_att = pass_att
    return True


def _run_parallel_batch(state: _RunnerState, refs: tuple[str, ...], acc: _WaveAcc) -> None:
    if not refs:
        return
    if _try_land_refs(state, refs, acc):
        return
    if state.cas_halted or len(refs) == 1:
        return
    acc.bisected = True
    mid = len(refs) // 2
    _run_parallel_batch(state, refs[:mid], acc)
    _run_parallel_batch(state, refs[mid:], acc)


def _stopped_by_a_landing(state: _RunnerState, ref: str, acc: _WaveAcc) -> bool:
    """Whether a branch that landed in this run changed a value `ref` relies on (or the reverse), so `ref` now has a
    question, or in `strict` a hold, that it didn't have when the plan was made."""
    if state.replan is None or state.cas_halted or not any(
        ix.value is not None and ref in (ix.left, ix.right) and state.landed & {ix.left, ix.right}
        for ix in state.plan.interactions
    ):
        return False
    base, head = state.speculative_base, state.sha_by_ref[ref]
    try:
        again = state.replan(base, head)
    except Exception as exc:  # whatever went wrong, others have landed: leave this one out and report them
        acc.tickets.append(RepairTicket(
            ref=ref, base_sha=base, blocked_by=(state.plan.base_ref,), reason_kind="replan_failed", interactions=(),
            diagnostics=truncate(f"could not be planned again after another branch landed: {exc}"),
        ))
        state.held.append(ref)
        return True
    names = {base: state.plan.base_ref, head: ref}  # it planned commits: say the branches' names

    def named(ix: Interaction) -> Interaction:
        detail = ix.detail
        for commit, name in names.items():
            detail = detail.replace(commit, name)
        value = ix.value and replace(ix.value, changed_by=names[ix.value.changed_by])
        return replace(ix, left=names[ix.left], right=names[ix.right], detail=detail, value=value)

    for ticket in again.repair_tickets:
        if ticket.reason_kind not in PROVEN_KINDS:
            acc.tickets.append(replace(ticket, ref=ref, blocked_by=(state.plan.base_ref,),
                                       interactions=tuple(named(ix) for ix in ticket.interactions)))
            state.held.append(ref)
            return True
    for q in again.questions:
        state.questions.append(replace(q, ref=ref, change=replace(q.change, changed_by=names[q.change.changed_by])))
    return bool(again.questions)


def _run_serialized_verify(state: _RunnerState, refs: tuple[str, ...], acc: _WaveAcc) -> None:
    for ref in refs:
        if not _stopped_by_a_landing(state, ref, acc):
            _try_land_refs(state, (ref,), acc)


def _execute_wave(state: _RunnerState, wave: Wave) -> WaveOutcome:
    acc = _WaveAcc(landed=[], failed=[], tickets=[])
    if wave.mode == "parallel_batch":
        _run_parallel_batch(state, wave.refs, acc)
    elif wave.mode == "serialized_verify":
        _run_serialized_verify(state, wave.refs, acc)
    else:
        raise ValueError(f"unsupported wave mode: {wave.mode!r}")

    attestation = acc.last_pass_att if acc.landed else acc.last_fail_att
    return WaveOutcome(
        wave_index=wave.index,
        landed=tuple(acc.landed),
        failed=tuple(acc.failed),
        new_base_sha=state.actual_base,
        bisected=acc.bisected,
        repair_tickets=tuple(acc.tickets),
        attestation=attestation,
    )


def execute_plan(
    root: Path,
    plan: WavePlan,
    *,
    verify_cmd: str | None = None,
    dry_run: bool = False,
    timeout_s: float = 300.0,
    secret: bytes | None = None,
    replan: Replan | None = None,
) -> LandResult:
    """Execute a `WavePlan` via speculative merges, isolated verification, bisection, and CAS advance.

    With `replan`, a branch whose pair meeting carries a changed value is planned again once the other one landed, and
    is left out when that gives it a question."""
    if timeout_s <= 0:
        raise ValueError(f"timeout_s must be positive, got {timeout_s}")

    sha_by_ref = dict(plan.mrs)
    for wave in plan.waves:
        for ref in wave.refs:
            if ref not in sha_by_ref:
                raise ValueError(f"wave {wave.index} references unknown MR {ref!r}")

    signing_secret = secret if secret is not None else os.urandom(32)
    state = _RunnerState(
        root=root,
        plan=plan,
        sha_by_ref=sha_by_ref,
        verify_cmd=verify_cmd,
        dry_run=dry_run,
        timeout_s=timeout_s,
        signing_secret=signing_secret,
        actual_base=plan.base_sha,
        speculative_base=plan.base_sha,
        replan=replan,
    )

    landed: list[str] = []
    failed: list[str] = []
    outcomes: list[WaveOutcome] = []
    tickets: list[RepairTicket] = list(plan.repair_tickets)

    for wave in plan.waves:
        outcome = _execute_wave(state, wave)
        outcomes.append(outcome)
        landed.extend(outcome.landed)
        failed.extend(outcome.failed)
        tickets.extend(outcome.repair_tickets)

    return LandResult(
        base_ref=plan.base_ref,
        start_sha=plan.base_sha,
        end_sha=state.actual_base,
        landed=tuple(landed),
        held=(*plan.held, *state.held),
        failed=tuple(failed),
        outcomes=tuple(outcomes),
        repair_tickets=tuple(tickets),
        questions=(*plan.questions, *state.questions),
    )
