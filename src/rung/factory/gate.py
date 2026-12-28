"""The pre-merge gate with Ladder's queue order: one merge attempt in, one decision out.

A factory calls it before each merge with its current main, the candidate and the other tasks in flight. Each task
gets a PR number at its first gate, kept across its retries, so a factory that integrates the lowest number first
keeps a retry in its place. The decision:
- the plan holds the candidate (a proven collision with what main gained, or with an earlier unlanded task the plan
  placed first): `block`, with the RepairTicket in plain words for the task's retry. A hold whose only proof is git
  text conflicts, all with earlier unlanded tasks, is a `defer` on them instead, in either `pair_holds` mode;
- the candidate meets an earlier unlanded task that the plan held instead (the candidate's head is the older
  commit): `defer`, waiting for those PR numbers, so the earlier lands first;
- the candidate relies on a value main changed, or changes one main's new code relies on: `allow`, with a note that
  says how each value changed (policy, 2026-12-23: a changed value stops nothing by default). With
  `value_changes="ask"` it is `ask`, with one question per changed value: the factory gates the same commit again with
  the ids its agent accepts, or a new commit. With `"strict"` it is a `block` when both values are known. `"off"`
  doesn't look at values;
- otherwise `allow` (with a note when it goes to serialized verification).
Any decision's note also carries the adapter's warnings, such as Rust files skipped without rust-analyzer; with a
warning, an `allow` is `incomplete`, never `clear`, since the skipped files were not compared.
This is the decision Run E's trial observer made (docs/evidence/2026-12-14-factory-gate), except that a hold on
text conflicts alone with earlier work now waits (2026-12-19).

Which side of a pair the plan holds follows the heads' commit time (then the branch name), not the PR number. An
earlier task counts as settled once the factory gates the waiting task again while the earlier one is still absent
(a count of re-gates, not a clock: `recheck_after_s` is the factory's to honour); the later check against main keeps
the merge safe either way.

The check runs `build_plan` on a scratch snapshot (a bare repository under the state directory that borrows the
project's objects), deleted after the call: nothing is written into the project. State lives in
`<state-dir>/order.json`, file-locked, outside the project.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from rung.factory.adapters.registry import CompositeAdapter
from rung.factory.cache import GraphCache, default_cache_dir
from rung.factory.git_ops import git_environment
from rung.factory.ir import Interaction, Question, Span, WavePlan
from rung.factory.meetings import question, short_name
from rung.factory.planner import PROVEN_KINDS, SERIALIZED_KINDS, ValueMode, build_plan

GATE_STATE_VERSION = "gate-order/1"
REBUILD = ("Rebuild this task on the current main (rebase or merge main into your branch), adapt your change to "
           "what main now does, keep your acceptance criteria, and make sure the tests, type check, lint and build "
           "pass.")
REASON_BUDGET = 6000
WAITING = frozenset({"submitted", "verifying"})  # a peer waiting to land: the gate checks the candidate against it
# Peer statuses that mean "not waiting to land": this ref will not be merged without calling the gate again (it is then
# `submitted`, with the candidate on its main). Only words a real factory sends: landed, still being worked, or given
# up. Any other status on a peer with a head is refused (GateRequestError), never silently treated as not waiting:
# that hid real clashes (2026-12-18). Add a word here only once a factory's meaning for it is known.
NOT_WAITING = frozenset({"done", "integrated", "merged", "running", "failed", "blocked"})


class GateRequestError(ValueError):
    """The factory's gate request is malformed: the factory must fix its call, an agent's retry cannot."""

Decision = Literal["allow", "block", "defer", "ask"]
Status = Literal["clear", "incomplete", "collision", "not_compared", "value_changed"]


@dataclass(frozen=True)
class GatePeer:
    id: str
    ref: str | None
    status: str


@dataclass(frozen=True)
class GateRequest:
    main_ref: str
    candidate_id: str
    candidate_ref: str
    attempt: int = 1
    peers: tuple[GatePeer, ...] = ()
    max_attempts: int = 2
    accepted: tuple[str, ...] = ()  # ids of questions the task's agent answered with "that's fine"


@dataclass(frozen=True)
class GateAnswer:
    decision: Decision
    status: Status
    pr: int
    wait_for: tuple[int, ...] = ()
    retry_after_s: int = 0
    recheck_after_s: int = 0
    reason: str | None = None
    note: str | None = None
    plan_hash: str | None = None
    earlier: tuple[int, ...] = field(default=())
    questions: tuple[Question, ...] = ()
    held_by: tuple[str, ...] = ()  # a hold's blockers: "main", or "PR N" for an earlier unlanded task


def _check_peers(peers: Sequence[GatePeer]) -> None:
    for peer in peers:
        if peer.ref and peer.status not in WAITING | NOT_WAITING:
            raise GateRequestError(
                f"peer {peer.id[:40]!r} has status {peer.status[:40]!r}, which the gate does not know; send "
                f"{' or '.join(sorted(WAITING))} for a task waiting to land, or one of {', '.join(sorted(NOT_WAITING))}"
            )


def request_from_json(raw: Mapping[str, Any]) -> GateRequest:
    """The typed request from its JSON form (`main_ref`, `candidate {id, ref, attempt}`, `peers`, `max_attempts`,
    `accepted`)."""
    accepted = raw.get("accepted") if isinstance(raw, Mapping) else None
    if accepted is not None and not (isinstance(accepted, list) and all(isinstance(i, str) for i in accepted)):
        raise GateRequestError("accepted must be a list of question ids (strings)")
    try:
        cand = raw["candidate"]
        peers = tuple(
            GatePeer(id=str(p["id"]), ref=(str(p["ref"]) if p.get("ref") else None), status=str(p.get("status") or ""))
            for p in raw.get("peers", [])
            if isinstance(p, Mapping) and p.get("id")
        )
        request = GateRequest(main_ref=str(raw["main_ref"]), candidate_id=str(cand["id"]),
                              candidate_ref=str(cand["ref"]), attempt=int(cand.get("attempt") or 1), peers=peers,
                              max_attempts=int(raw.get("max_attempts") or 2),
                              accepted=tuple(accepted or ()))
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise GateRequestError(f"malformed request ({type(exc).__name__}: {str(exc)[:200]}): it needs main_ref, "
                               "candidate {id, ref[, attempt]} and optional peers [{id, ref, status}]") from exc
    _check_peers(peers)
    return request


def _question_to_json(q: Question) -> dict[str, Any]:
    c = q.change
    return {"id": q.id, "text": q.text, "old": c.old, "new": c.new,
            "changed_by": "main" if c.changed_by == "main" else "your branch",
            "changed_at": f"{c.changed_at.file}:{c.changed_at.line}", "used_at": f"{c.used_at.file}:{c.used_at.line}",
            "path": [short_name(s) for s in c.path]}


def answer_to_json(answer: GateAnswer) -> dict[str, Any]:
    out: dict[str, Any] = {"decision": answer.decision, "status": answer.status, "pr": answer.pr}
    if answer.decision == "defer":
        out.update(wait_for=list(answer.wait_for), retry_after_s=answer.retry_after_s,
                   recheck_after_s=answer.recheck_after_s)
    if answer.questions:
        out["questions"] = [_question_to_json(q) for q in answer.questions]
    if answer.held_by:
        out["held_by"] = list(answer.held_by)
    for key in ("reason", "note", "plan_hash"):
        value = getattr(answer, key)
        if value is not None:
            out[key] = value
    return out


LOCK_WAIT_S = 1800  # how long a gate waits for another worker's gate to finish before failing closed
STALE_SNAPSHOT_S = 3600


def _common_dir(repo: Path) -> Path:
    common = Path(_git(repo, "rev-parse", "--git-common-dir"))
    return (common if common.is_absolute() else (repo / common)).resolve()


def default_state_dir(repo: Path) -> Path:
    """Under Rung's cache, keyed by the repository's git common dir (a worktree shares its main checkout's order)."""
    key = hashlib.sha256(str(_common_dir(repo)).encode("utf-8")).hexdigest()[:16]
    return default_cache_dir().parent / "gate" / key


def _refuse_inside(repo: Path, state_dir: Path) -> None:
    """Principle 8: the gate never keeps anything inside the analysed repository."""
    roots = [_common_dir(repo)]
    top = subprocess.run(["git", "-C", str(repo), "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                         env=git_environment())
    if top.returncode == 0 and top.stdout.strip():
        roots.append(Path(top.stdout.strip()).resolve())
    where = state_dir.resolve()
    for root in roots:
        if where == root or root in where.parents:
            raise ValueError(f"the gate's state directory {where} is inside the repository ({root}); "
                             "choose one outside it")


@contextlib.contextmanager
def _locked(path: Path) -> Iterator[None]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as fh:
        try:
            import fcntl
        except ImportError:  # Windows: poll a non-blocking lock until the deadline
            import msvcrt

            locking = getattr(msvcrt, "locking")  # noqa: B009 (Windows-only API, absent from other stubs)
            lk_nblck = getattr(msvcrt, "LK_NBLCK")  # noqa: B009
            lk_unlck = getattr(msvcrt, "LK_UNLCK")  # noqa: B009
            deadline = time.monotonic() + LOCK_WAIT_S
            while True:
                try:
                    fh.seek(0)
                    locking(fh.fileno(), lk_nblck, 1)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"waited {LOCK_WAIT_S} s for the gate lock {path}") from None
                    time.sleep(0.2)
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


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, env=git_environment())
    if done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed in {cwd}: {done.stderr.strip()[:500]}")
    return done.stdout.strip()


def _resolve_refs(repo: Path, request: GateRequest) -> GateRequest:
    """The request with every ref as a commit SHA, checked in one `git cat-file --batch-check` (names, short or full
    SHAs alike; nothing goes through option parsing). A ref of main, the candidate or a peer waiting to land that is
    not a commit is the factory's mistake (GateRequestError naming it), raised before any state is written. A peer
    that isn't waiting to land (`done`, ...) and whose ref no longer resolves (a branch deleted after its merge) is
    kept with no ref, so it is ignored as before."""
    strict = [request.main_ref, request.candidate_ref, *(p.ref for p in request.peers if p.ref and p.status in WAITING)]
    lenient = [p.ref for p in request.peers if p.ref and p.status not in WAITING]
    refs = sorted({r for r in (*strict, *lenient) if r})
    for ref in refs:
        if "\n" in ref or "\r" in ref or ref.startswith("-"):
            raise GateRequestError(f"ref {ref[:120]!r} is not a commit SHA or a branch name")
    done = subprocess.run(["git", "-C", str(repo), "cat-file", "--batch-check=%(objectname) %(objecttype)"],
                          input="".join(f"{r}^{{commit}}\n" for r in refs), capture_output=True, text=True,
                          env=git_environment())
    lines = done.stdout.splitlines()
    if done.returncode != 0 or len(lines) != len(refs):
        raise RuntimeError(f"git cat-file failed in {repo}: {done.stderr.strip()[:500]}")
    sha_of: dict[str, str | None] = {}
    for ref, line in zip(refs, lines, strict=True):
        parts = line.split()
        sha_of[ref] = parts[0] if len(parts) == 2 and parts[1] == "commit" and len(parts[0]) == 40 else None
    for ref in strict:
        if sha_of.get(ref) is None:
            raise GateRequestError(f"ref {ref[:120]!r} is not a commit in the repository; send a commit SHA or a "
                                   "branch name it has")

    def strict_sha(ref: str) -> str:
        sha = sha_of[ref]
        if sha is None:  # checked above; never reached
            raise GateRequestError(f"ref {ref[:120]!r} is not a commit in the repository")
        return sha

    return replace(request, main_ref=strict_sha(request.main_ref), candidate_ref=strict_sha(request.candidate_ref),
                   peers=tuple(replace(p, ref=sha_of.get(p.ref)) if p.ref else p for p in request.peers))


def _objects_dir(repo: Path) -> Path:
    return _common_dir(repo) / "objects"


def _rmtree(path: Path) -> None:
    def writable(func: Any, target: str, _exc: Any) -> None:  # Windows: git objects are read-only
        os.chmod(target, stat.S_IWRITE)
        func(target)

    shutil.rmtree(path, onerror=writable)


def _clear_stale_snapshots(snaps: Path) -> None:
    if not snaps.is_dir():
        return
    cutoff = time.time() - STALE_SNAPSHOT_S
    for old in snaps.glob("snap-*"):
        with contextlib.suppress(OSError):
            if old.stat().st_mtime < cutoff:
                _rmtree(old)


def _load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"version": GATE_STATE_VERSION, "next": 1, "tasks": {}}
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"the gate's state file {path} cannot be read ({exc}); move it aside to start a new "
                         "queue order") from exc
    if not isinstance(state, dict) or state.get("version") != GATE_STATE_VERSION:
        raise ValueError(f"the gate's state file {path} is not {GATE_STATE_VERSION}; move it aside to start a new "
                         "queue order")
    return state


def _save_state(path: Path, state: Mapping[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(json.dumps(state, indent=1, sort_keys=True) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _branch_of(pr: int) -> str:
    """A snapshot branch per task; zero-padded so names sort in PR order."""
    return f"cand/p{pr:06d}"


def _earlier_unlanded(state: dict[str, Any], me: str, attempt: int, peers: Mapping[str, GatePeer],
                      max_attempts: int) -> list[dict[str, Any]]:
    mine = state["tasks"][me]
    out = []
    for tid, t in state["tasks"].items():
        if tid == me or t["pr"] >= mine["pr"]:
            continue
        peer = peers.get(tid)
        if peer is not None:
            if peer.status not in WAITING or not peer.ref:
                continue  # landed, or not waiting to land
            out.append({"id": tid, "pr": t["pr"], "ref": peer.ref})
            continue
        if (t.get("attempt", 1) >= max_attempts and t.get("decision") != "ask") or not t.get("ref"):
            continue  # failed for good, or never had a head (a question uses up no attempt, so an asked task stays)
        if t["pr"] in mine.get("deferred_on", {}).get(str(attempt), []):
            continue  # gated again while it is still absent: the factory has settled it
        out.append({"id": tid, "pr": t["pr"], "ref": t["ref"]})
    return sorted(out, key=lambda e: int(e["pr"]))


def _spans(spans: Sequence[Span]) -> str:
    return ", ".join(f"{s.file}:{s.line}" for s in spans[:6]) or "(no location)"


def _hold_reason(plan: WavePlan, branch: str) -> str:
    return _plain_names(_hold_text(plan, branch))[:REASON_BUDGET]


def _plain_names(text: str) -> str:
    """The snapshot's branch names in words: `cand/p000007` is "the earlier task with PR 7". (A path that happens to
    start with such a name is rewritten too; snapshot branch names never appear in file paths.)"""
    import re

    return re.sub(r"\bcand/p(\d+)\b", lambda m: f"the earlier task with PR {int(m.group(1))}", text)


def _hold_text(plan: WavePlan, branch: str) -> str:
    lines = []
    tickets = [t for t in plan.repair_tickets if t.ref == branch]
    proof: list[str] = []
    for t in tickets:
        for ix in t.interactions:
            mine, theirs = (ix.right_spans, ix.left_spans) if ix.right == branch else (ix.left_spans, ix.right_spans)
            other = ix.left if ix.right == branch else ix.right
            who = "main (work merged since your branch started)" if other == "main" else other
            if ix.value is not None:
                at = ix.value.changed_at
                lines.append(f"- changed value: {question(ix.value, 'main', branch).text} Changed at "
                             f"{at.file}:{at.line}.")
                continue
            if ix.kind in PROVEN_KINDS:
                proof.append(ix.kind)
            if ix.kind == "text_conflict":
                # git refused the merge: name who it conflicts with and the files (the target is a branch name, often
                # this task's own snapshot branch, and git gives no line spans)
                lines.append(f"- text conflict with {who} in {ix.detail}.")
                continue
            # only proof is a collision; a meeting the check could not prove is named, and verified on its own
            what = f"{ix.kind} collision" if ix.kind in PROVEN_KINDS else f"also meets ({ix.kind}, not proof)"
            lines.append(f"- {what} on {ix.target}: {ix.detail}. Your side: {_spans(mine)}. "
                         f"{who}: {_spans(theirs)}.")
        if t.diagnostics:
            lines.append(f"- diagnostics: {t.diagnostics[:1500]}")
    body = "\n".join(lines) or "- (the check named no collision detail)"
    target = tickets[0].base_sha if tickets else plan.base_sha
    # Who the hold is against, said the same way in every intro: main, or earlier work the plan lands first.
    against_main = all(b == "main" for t in tickets for b in t.blocked_by)
    where = "what main gained since your branch started" if against_main else "earlier work that lands before it"
    if proof and all(k == "text_conflict" for k in proof):
        head = f"Git can't merge your branch with {where}:"
    elif "text_conflict" in proof:
        head = f"A semantic merge check compared your branch with {where}, and git can't merge them cleanly either:"
    else:
        head = f"A semantic merge check compared your branch with {where}. Git merges them cleanly, but they disagree:"
    return f"This task's merge was held before merging. {head}\n{body}\nRebase target: {target}. {REBUILD}"


def _serialized_note(plan: WavePlan, branch: str) -> str:
    parts = []
    for ix in plan.interactions:
        if ix.kind not in SERIALIZED_KINDS or branch not in (ix.left, ix.right):
            continue
        if ix.kind == "value":
            parts.append(f"{' -> '.join(ix.path)} ({ix.detail})")
        elif ix.path:
            parts.append(" -> ".join(ix.path))
        elif ix.kind == "behaviour" and ix.target.startswith("route:"):
            # a route one side answers differently, read by the other: the detail says what changed and who reads it
            parts.append(f"{ix.target} ({ix.detail})")
        elif ix.kind == "behaviour":
            # a changed body met by a direct call: name the function, who changed it and where it is called
            other = ix.left if ix.right == branch else ix.right
            definer_spans, call_spans = (
                (ix.left_spans, ix.right_spans) if ix.right == branch else (ix.right_spans, ix.left_spans)
            )
            target_file = ix.target.split(":", 1)[-1].split("#", 1)[0]
            in_target = [any(s.file == target_file for s in side) for side in (definer_spans, call_spans)]
            if all(in_target):  # both ends in the function's own file: which side changed it is not known
                parts.append(f"{ix.target} ({ix.detail}, met with {other})")
                continue
            if not in_target[0]:
                definer_spans, call_spans = call_spans, definer_spans
            parts.append(f"{ix.target} (its body changed, met with {other}; called at {_spans(call_spans)})")
        else:
            parts.append(f"{ix.target} ({ix.detail})")
    values = "".join(f"{q.text} " for q in plan.value_notes if q.ref == branch)
    where = "; ".join(parts[:8]) or "a meeting with other work the check could not name (for example a text " \
        "conflict among the branches it batched together)"
    return _plain_names("A semantic merge check could not prove this change safe with what main or earlier work "
                        "gained; CI verifies it on its own. " + values + "Where: " + where)[:REASON_BUDGET]


def _meetings(plan: WavePlan, branch: str, earlier: Mapping[str, int]) -> dict[int, list[Interaction]]:
    met: dict[int, list[Interaction]] = {}
    for ix in plan.interactions:
        if ix.kind not in PROVEN_KINDS:
            continue
        other = ix.right if ix.left == branch else ix.left if ix.right == branch else None
        if other is not None and other in earlier:
            met.setdefault(earlier[other], []).append(ix)
    return met


def run_gate(
    repo: Path,
    request: GateRequest,
    *,
    state_dir: Path | None = None,
    ts_lib: Path | None = None,
    pyright_bin: str | None = None,
    go_bin: str | None = None,
    cache: GraphCache | None = None,
    defer_s: int = 30,
    pending_cap_s: int = 1200,
    pair_holds: Literal["block", "wait"] = "block",
    value_changes: ValueMode = "note",
) -> GateAnswer:
    """Decide one merge attempt (see the module docstring). Raises on a plumbing failure; callers fail closed.

    `pair_holds="wait"`: a hold whose blockers are all earlier unlanded tasks (none is main) becomes `defer` on
    those PR numbers (`held_by` names them too), so the task's retry is spent once that work has landed. A wait on a
    task still in flight ends when it lands or fails, or when the factory honours `recheck_after_s`; one on an
    absent task ends at the next re-gate. The default (`block`) is Run E's, but in either mode, a hold whose only proof
    is git text conflicts defers the same way when all its blockers are earlier unlanded tasks."""
    _check_peers(request.peers)
    request = _resolve_refs(repo, request)
    state_dir = state_dir or default_state_dir(repo)
    _refuse_inside(repo, state_dir)
    state_path = state_dir / "order.json"
    with _locked(state_dir / ".lock"):
        _clear_stale_snapshots(state_dir / "snaps")
        state = _load_state(state_path)
        me = state["tasks"].setdefault(request.candidate_id, {})
        if "pr" not in me:
            me["pr"] = state["next"]
            state["next"] += 1
        if request.accepted:
            me["accepted"] = sorted({*me.get("accepted", []), *request.accepted})
        peers = {p.id: p for p in request.peers}
        for tid, peer in peers.items():
            if tid in state["tasks"] and peer.ref:
                state["tasks"][tid]["ref"] = peer.ref
        earlier = _earlier_unlanded(state, request.candidate_id, request.attempt, peers, request.max_attempts)
        branch = _branch_of(int(me["pr"]))
        names = {_branch_of(int(e["pr"])): e for e in earlier}

        (state_dir / "snaps").mkdir(parents=True, exist_ok=True)
        snap = Path(tempfile.mkdtemp(prefix="snap-", dir=state_dir / "snaps"))
        try:
            subprocess.run(["git", "init", "-q", "--bare", "--initial-branch=main", str(snap)], check=True,
                           capture_output=True, env=git_environment())
            (snap / "objects" / "info" / "alternates").write_text(
                f"{_objects_dir(repo)}\n", encoding="utf-8", newline="\n"
            )
            _git(snap, "config", "gc.auto", "0")
            _git(snap, "update-ref", "refs/heads/main", request.main_ref)
            _git(snap, "update-ref", f"refs/heads/{branch}", request.candidate_ref)
            for name, e in names.items():
                _git(snap, "update-ref", f"refs/heads/{name}", e["ref"])
            with CompositeAdapter(snap, ts_lib=ts_lib, pyright_bin=pyright_bin, go_bin=go_bin) as adapter:
                plan = build_plan(snap, base="main", pattern="cand/*", adapter=adapter,
                                  cache=cache if cache is not None else GraphCache(), value_changes=value_changes,
                                  value_refs={branch}, accepted=frozenset(me.get("accepted", [])))
                warnings = tuple(getattr(adapter, "warnings", ()))
        finally:
            with contextlib.suppress(OSError):
                _rmtree(snap)

        pr = int(me["pr"])
        earlier_prs = {name: int(e["pr"]) for name, e in names.items()}
        if branch in plan.held:
            ticket = next(t for t in plan.repair_tickets if t.ref == branch)
            unknown = [b for b in ticket.blocked_by if b != "main" and b not in earlier_prs]
            if unknown:  # cannot happen (the snapshot holds only main, the candidate and earlier tasks)
                raise RuntimeError(f"the plan held {branch} against unknown branches {unknown}")
            held_by = tuple("main" if b == "main" else f"PR {earlier_prs[b]}" for b in ticket.blocked_by)
            # A hold whose only proof is git text conflicts waits on earlier work in either mode (2026-12-19): a
            # block would send the retry to rebase on a main that doesn't have that work yet, a wasted retry. Once
            # it lands, the re-gate against main blocks with a conflict the retry can fix.
            proof = [ix for ix in ticket.interactions if ix.kind in PROVEN_KINDS]
            text_only = bool(proof) and all(ix.kind == "text_conflict" for ix in proof)
            if ((pair_holds == "wait" or text_only) and ticket.blocked_by
                    and all(b in earlier_prs for b in ticket.blocked_by)):
                waits = tuple(sorted(earlier_prs[b] for b in ticket.blocked_by))
                me.setdefault("deferred_on", {})
                me["deferred_on"][str(request.attempt)] = sorted(
                    set(me["deferred_on"].get(str(request.attempt), [])) | set(waits))
                answer = GateAnswer(decision="defer", status="not_compared", pr=pr, wait_for=waits,
                                    retry_after_s=defer_s, recheck_after_s=pending_cap_s, held_by=held_by,
                                    reason=("Waiting for earlier work to land first: this branch has a git text "
                                            "conflict with it." if text_only else
                                            "Waiting for earlier work this branch meets to land first."),
                                    plan_hash=plan.plan_hash)
            else:
                answer = GateAnswer(decision="block", status="collision", pr=pr, held_by=held_by,
                                    reason=_hold_reason(plan, branch), plan_hash=plan.plan_hash)
        else:
            met = _meetings(plan, branch, earlier_prs)
            if met:
                waits = tuple(sorted(met))
                me.setdefault("deferred_on", {})
                me["deferred_on"][str(request.attempt)] = sorted(
                    set(me["deferred_on"].get(str(request.attempt), [])) | set(waits))
                answer = GateAnswer(decision="defer", status="not_compared", pr=pr, wait_for=waits,
                                    retry_after_s=defer_s, recheck_after_s=pending_cap_s,
                                    reason="Waiting for earlier work this branch meets to land first.",
                                    plan_hash=plan.plan_hash)
            elif plan.questions:
                answer = GateAnswer(decision="ask", status="value_changed", pr=pr, questions=plan.questions,
                                    plan_hash=plan.plan_hash)
            else:
                wave = next((w for w in plan.waves if branch in w.refs), None)
                if wave is None:  # neither held nor placed (e.g. already contained in main): fail closed
                    answer = GateAnswer(decision="block", status="incomplete", pr=pr, plan_hash=plan.plan_hash,
                                        reason=("The semantic merge check did not place this branch in any wave "
                                                "(it may already be contained in main); held (fail closed). "
                                                + REBUILD))
                elif wave.mode == "serialized_verify" or any(
                    ix.kind in SERIALIZED_KINDS and branch in (ix.left, ix.right) for ix in plan.interactions
                ):
                    # The plan serializes one side of a meeting it can't prove and may batch the other: either
                    # side's answer names it (2026-12-18, Python replay seq 22 was `clear` against earlier work).
                    answer = GateAnswer(decision="allow", status="incomplete", pr=pr,
                                        note=_serialized_note(plan, branch), plan_hash=plan.plan_hash)
                else:
                    answer = GateAnswer(decision="allow", status="clear", pr=pr, plan_hash=plan.plan_hash)
        me.update(attempt=request.attempt, ref=request.candidate_ref, decision=answer.decision)
        _save_state(state_path, state)
        # Adapter warnings (e.g. Rust files skipped) ride on the answer's note, whatever the decision. Files skipped
        # were never compared, so the answer is never `clear` (P2, 2026-12-18): an allow says `incomplete`.
        note = " ".join(p for p in (answer.note, *warnings) if p) or None
        status = "incomplete" if warnings and answer.status == "clear" else answer.status
        return GateAnswer(**{**answer.__dict__, "status": status, "note": note,
                             "earlier": tuple(int(e["pr"]) for e in earlier)})
