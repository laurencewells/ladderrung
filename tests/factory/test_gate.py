"""`rung factory gate`: the pre-merge gate with Ladder's queue order (docs/evidence/2026-12-14-factory-gate/PLAN.md)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from rung.factory.gate import GatePeer, GateRequest, run_gate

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
    "export function scale(n: number): number {\n  return n * 2;\n}\n\n"
    "export function w(n: number): number {\n  return n - 1;\n}\n"
)


@pytest.fixture(autouse=True)
def _ts_lib() -> None:
    lib = os.environ.get("RUNG_TS_LIB", "")
    if not lib or not Path(lib).expanduser().is_dir():
        pytest.skip("set RUNG_TS_LIB to a TypeScript package for the gate tests")


def _git(root: Path, *args: str, ts: int = 1_700_000_000) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@example.com", "GIT_AUTHOR_DATE": f"{ts} +0000",
           "GIT_COMMITTER_DATE": f"{ts} +0000"}
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True,
                          env=env).stdout.strip()


def _branch(root: Path, name: str, base: str, files: dict[str, str], ts: int = 1_700_000_100) -> str:
    _git(root, "checkout", "-q", "-b", name, base)
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    _git(root, "add", "--", *sorted(files))
    _git(root, "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false", "commit", "-qm", name, ts=ts)
    sha = _git(root, "rev-parse", "HEAD")
    _git(root, "checkout", "-q", "main")
    return sha


@pytest.fixture()
def repo(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    for rel, text in {"package.json": '{"name": "x", "private": true}\n', "tsconfig.json": _TSCONFIG,
                      "src/lib.ts": _LIB}.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false", "commit", "-qm", "base")
    return root, _git(root, "rev-parse", "HEAD")


_BREAK_SCALE = {"src/lib.ts": _LIB.replace("scale(n: number): number {\n  return n * 2;",
                                           "scale(n: string): string {\n  return n + n;")}
_USE_SCALE = {"src/use.ts": "import { scale } from './lib';\n\nexport const six = scale(3);\n"}
_USE_W = {"src/w.ts": "import { w } from './lib';\n\nexport const two = w(3);\n"}


def _gate(repo_root: Path, tmp: Path, main: str, cid: str, ref: str, attempt: int = 1,
          peers: tuple[GatePeer, ...] = (), pair_holds: str = "block",
          value_changes: str = "ask"):  # noqa: ANN202
    return run_gate(repo_root, GateRequest(main_ref=main, candidate_id=cid, candidate_ref=ref, attempt=attempt,
                                           peers=peers), state_dir=tmp / "gate-state",
                    pair_holds=pair_holds, value_changes=value_changes)  # type: ignore[arg-type]


def test_pr_numbers_follow_first_gates_and_retries_keep_them(repo: tuple[Path, str], tmp_path: Path) -> None:
    root, base = repo
    t1 = _branch(root, "t1", base, _USE_W)
    t2 = _branch(root, "t2", base, {"src/w2.ts": "export const k = 1;\n"})
    a1 = _gate(root, tmp_path, base, "t1", t1)
    a2 = _gate(root, tmp_path, base, "t2", t2, peers=(GatePeer("t1", t1, "submitted"),))
    assert (a1.decision, a1.pr, a2.decision, a2.pr) == ("allow", 1, "allow", 2)
    assert _gate(root, tmp_path, base, "t1", t1, attempt=2).pr == 1


def test_a_stale_collision_is_held_with_the_ticket_in_plain_words(repo: tuple[Path, str], tmp_path: Path) -> None:
    root, base = repo
    main = _branch(root, "landed", base, _BREAK_SCALE)
    b = _branch(root, "b", base, _USE_SCALE)
    ans = _gate(root, tmp_path, main, "b", b)
    assert ans.decision == "block"
    assert ans.reason is not None and "scale" in ans.reason and f"Rebase target: {main}" in ans.reason
    assert ("compared your branch with what main gained since your branch started. Git merges them cleanly, but they "
            "disagree:") in ans.reason


def test_meeting_an_earlier_unlanded_task_holds_the_newer_head(repo: tuple[Path, str], tmp_path: Path) -> None:
    # The plan places the older head first, so the newer candidate is held against the earlier task (Run E).
    root, base = repo
    a = _branch(root, "a", base, _BREAK_SCALE, ts=1_700_000_100)
    b = _branch(root, "b", base, _USE_SCALE, ts=1_700_000_200)
    assert _gate(root, tmp_path, base, "a", a).pr == 1
    held = _gate(root, tmp_path, base, "b", b, peers=(GatePeer("a", a, "submitted"),))
    assert (held.decision, held.pr) == ("block", 2)
    assert held.reason is not None and "the earlier task with PR 1" in held.reason and "cand/p" not in held.reason
    # the hold is against earlier work, not main: the intro says so
    assert "compared your branch with earlier work that lands before it. Git merges them cleanly" in held.reason
    assert "what main gained" not in held.reason


def test_an_older_candidate_head_waits_for_the_earlier_task_until_it_settles(
    repo: tuple[Path, str], tmp_path: Path
) -> None:
    # The candidate's head is the older commit, so the plan holds the earlier task instead: the candidate waits.
    root, base = repo
    b = _branch(root, "b", base, _USE_SCALE, ts=1_700_000_100)
    a = _branch(root, "a", base, _BREAK_SCALE, ts=1_700_000_200)
    assert _gate(root, tmp_path, base, "a", a).pr == 1
    wait = _gate(root, tmp_path, base, "b", b, peers=(GatePeer("a", a, "submitted"),))
    assert (wait.decision, wait.pr, wait.wait_for) == ("defer", 2, (1,))
    # Gated again while a is absent (the factory settled it): b no longer waits for it.
    assert _gate(root, tmp_path, base, "b", b).decision == "allow"


def test_an_indirect_meeting_with_main_is_allowed_with_its_path(repo: tuple[Path, str], tmp_path: Path) -> None:
    root, base = repo
    main = _branch(root, "landed", base, {"src/lib.ts": _LIB.replace("return n * 2;\n}\n\nexport function y",
                                                                      "return n * 3;\n}\n\nexport function y")})
    b = _branch(root, "b", base, {"src/show.ts": "import { z } from './lib';\n\nexport const s = () => z(1);\n"})
    ans = _gate(root, tmp_path, main, "b", b, value_changes="off")
    assert ans.decision == "allow" and ans.status == "incomplete"
    assert ans.note is not None and "ts:src/lib.ts#z -> ts:src/lib.ts#y -> ts:src/lib.ts#x" in ans.note


def test_the_repository_is_left_untouched(repo: tuple[Path, str], tmp_path: Path) -> None:
    root, base = repo
    b = _branch(root, "b", base, _USE_W)
    refs_before = _git(root, "for-each-ref")
    _gate(root, tmp_path, base, "b", b)
    assert _git(root, "status", "--porcelain", "--ignored") == ""
    assert _git(root, "for-each-ref") == refs_before
    assert not any(p.name.startswith(".rung") for p in root.iterdir())


def test_the_cli_answers_json_and_fails_closed(repo: tuple[Path, str], tmp_path: Path,
                                               capsys: pytest.CaptureFixture[str]) -> None:
    import json

    from rung.factory.cli import main

    root, base = repo
    b = _branch(root, "b", base, _USE_W)
    req = tmp_path / "req.json"
    req.write_text(json.dumps({"main_ref": base, "candidate": {"id": "b", "ref": b, "attempt": 1}, "peers": []}))
    assert main(["gate", str(root), "--request", str(req), "--state-dir", str(tmp_path / "st")]) == 0
    assert json.loads(capsys.readouterr().out) | {"plan_hash": None} == {"decision": "allow", "status": "clear",
                                                                         "pr": 1, "plan_hash": None}
    req.write_text(json.dumps({"main_ref": "0" * 40, "candidate": {"id": "c", "ref": b}, "peers": []}))
    assert main(["gate", str(root), "--request", str(req), "--state-dir", str(tmp_path / "st")]) == 2
    out = json.loads(capsys.readouterr().out)
    assert out["decision"] == "block" and "fail closed" in out["reason"]


def test_a_hook_environment_cannot_redirect_writes_into_the_repo(repo: tuple[Path, str], tmp_path: Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    # Review gate 1, blocking 1: inside a git hook GIT_DIR points at the repo; `git -C` does not override it.
    root, base = repo
    b = _branch(root, "b", base, _USE_W)
    refs_before = _git(root, "for-each-ref")
    monkeypatch.setenv("GIT_DIR", str(root / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(root))
    ans = _gate(root, tmp_path, b, "b", b)  # main = the candidate commit, so a leak would move refs/heads/main
    monkeypatch.delenv("GIT_DIR")
    monkeypatch.delenv("GIT_WORK_TREE")
    assert _git(root, "for-each-ref") == refs_before
    assert _git(root, "status", "--porcelain", "--ignored") == ""
    assert ans.decision == "block" and ans.status == "incomplete"  # already in main: placed nowhere


def test_a_candidate_placed_nowhere_fails_closed(repo: tuple[Path, str], tmp_path: Path) -> None:
    # Review gate 1, blocking 2: a candidate already contained in main is neither held nor in a wave.
    root, base = repo
    b = _branch(root, "b", base, _USE_W)
    ans = _gate(root, tmp_path, b, "b", b)
    assert ans.decision == "block" and ans.reason is not None and "fail closed" in ans.reason


def test_state_problems_are_plain_and_inside_the_repo_is_refused(repo: tuple[Path, str], tmp_path: Path) -> None:
    root, base = repo
    b = _branch(root, "b", base, _USE_W)
    bad = tmp_path / "bad-state"
    bad.mkdir()
    (bad / "order.json").write_text("")
    with pytest.raises(ValueError, match="cannot be read"):
        run_gate(root, GateRequest(main_ref=base, candidate_id="b", candidate_ref=b), state_dir=bad)
    (bad / "order.json").write_text('{"version": "gate-order/0", "next": 1, "tasks": {}}')
    with pytest.raises(ValueError, match="is not gate-order/1"):
        run_gate(root, GateRequest(main_ref=base, candidate_id="b", candidate_ref=b), state_dir=bad)
    with pytest.raises(ValueError, match="inside the repository"):
        run_gate(root, GateRequest(main_ref=base, candidate_id="b", candidate_ref=b), state_dir=root / "st")
    assert not (root / "st").exists()


def test_plain_names_keep_the_reason_within_budget() -> None:
    from rung.factory.gate import REASON_BUDGET, _plain_names

    text = "cand/p000001 " * 600
    assert _plain_names(text).startswith("the earlier task with PR 1 ")
    assert len(_plain_names(text)[:REASON_BUDGET]) <= REASON_BUDGET


# --- Pair holds as waits (`pair_holds="wait"`, docs/evidence/2026-12-14-factory-gate/PLAN.md) ---------------------


def test_in_wait_mode_a_pair_held_newer_head_waits_then_meets_main(repo: tuple[Path, str], tmp_path: Path) -> None:
    root, base = repo
    a = _branch(root, "a", base, _BREAK_SCALE, ts=1_700_000_100)
    b = _branch(root, "b", base, _USE_SCALE, ts=1_700_000_200)
    assert _gate(root, tmp_path, base, "a", a, pair_holds="wait").pr == 1
    wait = _gate(root, tmp_path, base, "b", b, peers=(GatePeer("a", a, "submitted"),), pair_holds="wait")
    assert (wait.decision, wait.pr, wait.wait_for, wait.held_by) == ("defer", 2, (1,), ("PR 1",))
    # a lands (main is now a); b is gated again and meets main: held, with the ticket, its retry rebuilds on a.
    held = _gate(root, tmp_path, a, "b", b, peers=(GatePeer("a", a, "integrated"),), pair_holds="wait")
    assert (held.decision, held.held_by) == ("block", ("main",))
    assert held.reason is not None and f"Rebase target: {a}" in held.reason


def test_in_wait_mode_a_settled_earlier_task_releases_the_wait(repo: tuple[Path, str], tmp_path: Path) -> None:
    root, base = repo
    a = _branch(root, "a", base, _BREAK_SCALE, ts=1_700_000_100)
    b = _branch(root, "b", base, _USE_SCALE, ts=1_700_000_200)
    _gate(root, tmp_path, base, "a", a, pair_holds="wait")
    assert _gate(root, tmp_path, base, "b", b, peers=(GatePeer("a", a, "submitted"),),
                 pair_holds="wait").decision == "defer"
    # Gated again while a is absent (failed for good, or the wait cap passed): b goes ahead.
    assert _gate(root, tmp_path, base, "b", b, pair_holds="wait").decision == "allow"


def test_in_wait_mode_a_hold_against_main_is_still_a_block(repo: tuple[Path, str], tmp_path: Path) -> None:
    root, base = repo
    main = _branch(root, "landed", base, _BREAK_SCALE)
    b = _branch(root, "b", base, _USE_SCALE)
    ans = _gate(root, tmp_path, main, "b", b, pair_holds="wait")
    assert (ans.decision, ans.held_by) == ("block", ("main",))


# --- Text conflicts with earlier unlanded work wait, in either mode (2026-12-19) ---------------------------------
# A block sends the task to rebase on main, but the work it conflicts with isn't on main yet, so that retry is wasted.
# Waiting lets the earlier task land; the re-gate against main then gives a conflict the retry can fix.

_W_MINUS_2 = {"src/lib.ts": _LIB.replace("return n - 1;", "return n - 2;")}
_W_MINUS_3 = {"src/lib.ts": _LIB.replace("return n - 1;", "return n - 3;")}


@pytest.mark.parametrize("pair_holds", ["block", "wait"])
def test_a_text_conflict_with_an_earlier_task_waits_then_blocks_against_main(
    repo: tuple[Path, str], tmp_path: Path, pair_holds: str
) -> None:
    root, base = repo
    a = _branch(root, "a", base, _W_MINUS_2, ts=1_700_000_100)
    b = _branch(root, "b", base, _W_MINUS_3, ts=1_700_000_200)
    assert _gate(root, tmp_path, base, "a", a, pair_holds=pair_holds).decision == "allow"
    wait = _gate(root, tmp_path, base, "b", b, peers=(GatePeer("a", a, "submitted"),), pair_holds=pair_holds)
    assert (wait.decision, wait.pr, wait.wait_for, wait.held_by) == ("defer", 2, (1,), ("PR 1",))
    # a lands; b is gated again and now conflicts with main: a block its retry can fix by rebasing on a.
    held = _gate(root, tmp_path, a, "b", b, peers=(GatePeer("a", a, "integrated"),), pair_holds=pair_holds)
    assert (held.decision, held.held_by) == ("block", ("main",))
    assert held.reason is not None and "text conflict" in held.reason and f"Rebase target: {a}" in held.reason


def test_a_text_conflict_wait_lasts_while_the_earlier_task_is_in_flight_and_ends_when_it_settles(
    repo: tuple[Path, str], tmp_path: Path
) -> None:
    root, base = repo
    a = _branch(root, "a", base, _W_MINUS_2, ts=1_700_000_100)
    b = _branch(root, "b", base, _W_MINUS_3, ts=1_700_000_200)
    _gate(root, tmp_path, base, "a", a)
    # Still in flight: each re-gate waits again (the factory honours `recheck_after_s`; waits point to lower PRs).
    for attempt in (1, 2):
        ans = _gate(root, tmp_path, base, "b", b, attempt=attempt, peers=(GatePeer("a", a, "submitted"),))
        assert (ans.decision, ans.wait_for, ans.recheck_after_s) == ("defer", (1,), 1200)
    # Gated again with a absent (failed for good): b is checked against main alone, which it merges with cleanly.
    # If a comes back, a's own gate meets the conflict against main.
    assert _gate(root, tmp_path, base, "b", b, attempt=2).decision == "allow"


def test_a_text_conflict_with_main_and_an_earlier_task_blocks_on_main(repo: tuple[Path, str], tmp_path: Path) -> None:
    root, base = repo
    main = _branch(root, "landed", base, {"src/lib.ts": _LIB.replace("return n - 1;", "return n - 4;")})
    a = _branch(root, "a", main, _W_MINUS_2, ts=1_700_000_100)
    b = _branch(root, "b", base, _W_MINUS_3, ts=1_700_000_200)
    _gate(root, tmp_path, main, "a", a)
    ans = _gate(root, tmp_path, main, "b", b, peers=(GatePeer("a", a, "submitted"),))
    assert (ans.decision, ans.held_by) == ("block", ("main",))


def test_a_text_conflict_with_main_is_still_a_block(repo: tuple[Path, str], tmp_path: Path) -> None:
    root, base = repo
    main = _branch(root, "landed", base, _W_MINUS_2)
    b = _branch(root, "b", base, _W_MINUS_3)
    ans = _gate(root, tmp_path, main, "b", b)
    assert (ans.decision, ans.held_by) == ("block", ("main",))
    assert ans.reason is not None and "text conflict" in ans.reason


def test_a_text_conflict_hold_says_git_cannot_merge_and_names_the_files(repo: tuple[Path, str], tmp_path: Path) -> None:
    # Plain words (principle 6, 2026-12-21 Rust trial): not "Git merges them cleanly", no raw merge-tree stage lines,
    # and the conflict is with main, never "the earlier task with PR <n>" for the task's own snapshot branch.
    root, base = repo
    main = _branch(root, "landed", base, _W_MINUS_2)
    b = _branch(root, "b", base, _W_MINUS_3)
    ans = _gate(root, tmp_path, main, "b", b)
    assert ans.decision == "block" and ans.reason is not None
    assert "Git can't merge your branch with what main gained since your branch started" in ans.reason
    assert "- text conflict with main (work merged since your branch started) in src/lib.ts." in ans.reason
    for wrong in ("Git merges them cleanly", "100644", "the earlier task with PR", "(no location)"):
        assert wrong not in ans.reason, wrong


def test_a_text_conflict_with_other_proof_against_an_earlier_task_still_blocks(
    repo: tuple[Path, str], tmp_path: Path
) -> None:
    # Only a hold whose every proof is a text conflict waits: an interface break alongside it keeps the block.
    root, base = repo
    a_files = {"src/lib.ts": _BREAK_SCALE["src/lib.ts"].replace("return n - 1;", "return n - 2;")}
    a = _branch(root, "a", base, a_files, ts=1_700_000_100)
    b = _branch(root, "b", base, {**_W_MINUS_3, **_USE_SCALE}, ts=1_700_000_200)
    assert _gate(root, tmp_path, base, "a", a).decision == "allow"
    held = _gate(root, tmp_path, base, "b", b, peers=(GatePeer("a", a, "submitted"),))
    assert (held.decision, held.held_by) == ("block", ("PR 1",))
    assert held.reason is not None and "interface collision" in held.reason
    assert "- text conflict with the earlier task with PR 1 in src/lib.ts." in held.reason
    assert ("compared your branch with earlier work that lands before it, and git can't merge them cleanly either:"
            in held.reason)
    assert "what main gained" not in held.reason
    for wrong in ("Git merges them cleanly", "100644", "(no location)"):
        assert wrong not in held.reason, wrong


_REBODY_SCALE = {"src/lib.ts": _LIB.replace("scale(n: number): number {\n  return n * 2;",
                                            "scale(n: number): number {\n  return n * 4;")}


def test_a_changed_body_met_by_a_direct_call_is_allowed_with_a_note_never_held(
    repo: tuple[Path, str], tmp_path: Path
) -> None:
    # Policy (b), 2026-12-17: not proof. Against main: allowed for serialized verification, the note names the function
    # and where the candidate calls it.
    root, base = repo
    main = _branch(root, "landed", base, _REBODY_SCALE)
    b = _branch(root, "b", base, _USE_SCALE)
    ans = _gate(root, tmp_path, main, "b", b, value_changes="off")
    assert (ans.decision, ans.status) == ("allow", "incomplete")
    assert ans.note is not None and "ts:src/lib.ts#scale (its body changed" in ans.note and "src/use.ts:3" in ans.note


@pytest.mark.parametrize("pair_holds", ["block", "wait"])
def test_a_changed_body_met_by_an_earlier_task_is_never_a_defer_or_a_block(
    repo: tuple[Path, str], tmp_path: Path, pair_holds: str
) -> None:
    root, base = repo
    # Each side gated first, and the candidate's head either newer or older than the earlier task's (an older
    # candidate head is where a proven meeting would defer).
    for first, second, older in (("a", "b", "a"), ("a", "b", "b"), ("b", "a", "a"), ("b", "a", "b")):
        state = tmp_path / f"{first}{second}{older}-{pair_holds}"
        ts = {name: 1_700_000_100 if name == older else 1_700_000_200 for name in ("a", "b")}
        heads = {"a": _branch(root, f"a-{first}{older}{pair_holds}", base, _REBODY_SCALE, ts=ts["a"]),
                 "b": _branch(root, f"b-{first}{older}{pair_holds}", base, _USE_SCALE, ts=ts["b"])}
        assert _gate(root, state, base, first, heads[first], pair_holds=pair_holds).decision == "allow"
        ans = _gate(root, state, base, second, heads[second], pair_holds=pair_holds,
                    peers=(GatePeer(first, heads[first], "submitted"),))
        assert ans.decision == "allow", (first, second, older, ans)
        # Never silent (2026-12-18, Python replay seq 22): the plan serializes one side of a behaviour meeting and
        # puts the other in a parallel batch, but either side's answer says it meets the earlier task and needs
        # verification on its own.
        assert ans.status == "incomplete", (first, second, older, ans)
        assert ans.note is not None and "scale" in ans.note, (first, second, older, ans)


def test_a_peer_status_the_gate_does_not_know_fails_loud_not_silently_ignored(
    repo: tuple[Path, str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """2026-12-18: a peer with a head and a status the gate doesn't know (a factory that says "open") was silently not
    counted, so its clashes went unchecked. Now the request is refused: held (fail closed), exit 2, with a reason that
    names the status and the accepted ones, and says the factory's request is at fault, not the agent's change."""
    import json

    from rung.factory.cli import main
    from rung.factory.gate import GateRequestError, request_from_json

    root, base = repo
    a = _branch(root, "a", base, _BREAK_SCALE, ts=1_700_000_100)
    b = _branch(root, "b", base, _USE_SCALE, ts=1_700_000_200)

    def req(status: str | None, ref: str | None = a) -> dict[str, object]:
        peer: dict[str, object] = {"id": "a", "ref": ref}
        if status is not None:
            peer["status"] = status
        return {"main_ref": base, "candidate": {"id": "b", "ref": b}, "peers": [peer]}

    for bad in ("open", "", None, "pending", "claimed"):  # guessed words a real factory never sent are refused too
        with pytest.raises(GateRequestError) as exc:
            request_from_json(req(bad))
        assert "submitted" in str(exc.value) and "done" in str(exc.value)
    # Known statuses, waiting or not, are accepted; a peer with no head yet is not checked (it can't meet anything).
    for good in ("submitted", "verifying", "done", "integrated", "merged", "running", "failed", "blocked"):
        assert request_from_json(req(good)).peers[0].status == good
    assert request_from_json(req("open", ref=None)).peers[0].ref is None
    with pytest.raises(GateRequestError):  # a library caller that builds the request itself is checked too
        run_gate(root, GateRequest(main_ref=base, candidate_id="b", candidate_ref=b,
                                   peers=(GatePeer("a", a, "open"),)), state_dir=tmp_path / "lib")
    assert not (tmp_path / "lib").exists()  # refused before any state (or PR number) is written
    with pytest.raises(GateRequestError) as long_exc:  # a factory's runaway status is echoed short
        request_from_json(req("x" * 5000))
    assert len(str(long_exc.value)) < 600
    for broken in ({"candidate": {"id": "b", "ref": b}}, {"main_ref": base, "candidate": "b"}):
        with pytest.raises(GateRequestError):  # a missing or malformed field is the factory's mistake too
            request_from_json(broken)

    path = tmp_path / "req.json"
    path.write_text(json.dumps(req("open")))
    assert main(["gate", str(root), "--request", str(path), "--state-dir", str(tmp_path / "st")]) == 2
    out = json.loads(capsys.readouterr().out)
    assert (out["decision"], out["status"]) == ("block", "incomplete")
    assert "'open'" in out["reason"] and "request" in out["reason"] and "Rebuild this task" not in out["reason"]


def test_a_running_or_blocked_peer_is_not_waiting_so_the_candidate_is_not_checked_against_it(
    repo: tuple[Path, str], tmp_path: Path
) -> None:
    """A not-waiting status means the peer's ref will not be merged without calling the gate again (it is then
    `submitted`, and the candidate is on its main). So the clashing a, still `running` or given up (`blocked`), does
    not hold b; the same a `submitted` does."""
    root, base = repo
    a = _branch(root, "a", base, _BREAK_SCALE, ts=1_700_000_100)
    b = _branch(root, "b", base, _USE_SCALE, ts=1_700_000_200)
    for status in ("running", "blocked"):
        state = tmp_path / status
        assert _gate(root, state, base, "a", a).pr == 1
        answer = _gate(root, state, base, "b", b, peers=(GatePeer("a", a, status),))
        assert answer.decision == "allow", status
    state = tmp_path / "submitted"
    assert _gate(root, state, base, "a", a).pr == 1
    assert _gate(root, state, base, "b", b, peers=(GatePeer("a", a, "submitted"),)).decision == "block"


def test_refs_may_be_branch_names_and_an_unknown_ref_is_the_requests_fault(
    repo: tuple[Path, str], tmp_path: Path
) -> None:
    """2026-12-18 (the v0.3.0 smoke test): `main_ref` had to be a commit SHA; a branch name failed closed with git's
    "not a valid SHA1". Refs are now resolved once, by name or SHA; one that doesn't resolve is a GateRequestError
    that names it, before any state is written."""
    import subprocess as sp

    from rung.factory.gate import GateRequestError

    root, base = repo
    a = _branch(root, "named-a", base, _BREAK_SCALE, ts=1_700_000_100)
    b = _branch(root, "named-b", base, _USE_SCALE, ts=1_700_000_200)
    sp.run(["git", "-C", str(root), "branch", "-f", "trunk", base], check=True)
    by_name = tmp_path / "by-name"
    first = run_gate(root, GateRequest(main_ref="trunk", candidate_id="a", candidate_ref="named-a"), state_dir=by_name)
    assert (first.decision, first.pr) == ("allow", 1)
    held = run_gate(root, GateRequest(main_ref="trunk", candidate_id="b", candidate_ref="named-b",
                                      peers=(GatePeer("a", "named-a", "submitted"),)), state_dir=by_name)
    by_sha = tmp_path / "by-sha"
    assert _gate(root, by_sha, base, "a", a).pr == 1
    assert (held.decision, held.held_by) == (_gate(root, by_sha, base, "b", b, peers=(GatePeer("a", a, "submitted"),)
                                                   ).decision, ("PR 1",))
    for bad in (GateRequest(main_ref="no-such-branch", candidate_id="c", candidate_ref=b),
                GateRequest(main_ref=base, candidate_id="c", candidate_ref="no-such-branch"),
                GateRequest(main_ref=base, candidate_id="c", candidate_ref=b,
                            peers=(GatePeer("a", "no-such-branch", "submitted"),))):
        with pytest.raises(GateRequestError) as exc:
            run_gate(root, bad, state_dir=tmp_path / "bad")
        assert "no-such-branch" in str(exc.value)
    # A short SHA and uppercase hex resolve too, and the state keeps SHAs, never names (a branch that moves later
    # can't change an absent task's re-gate).
    import json as _json
    short = run_gate(root, GateRequest(main_ref=base[:12].upper(), candidate_id="s", candidate_ref=b[:10]),
                     state_dir=by_name)
    assert short.decision in ("allow", "block", "defer")
    stored = _json.loads((by_name / "order.json").read_text())["tasks"]
    assert {t["ref"] for t in stored.values()} <= {a, b}
    # A peer that isn't waiting to land and whose branch is gone (deleted after its merge) is ignored, not refused.
    after = run_gate(root, GateRequest(main_ref=base, candidate_id="d", candidate_ref=b,
                                       peers=(GatePeer("x", "deleted-after-merge", "done"),)),
                     state_dir=tmp_path / "gone")
    assert after.decision == "allow"
    with pytest.raises(GateRequestError):  # ... but a waiting peer's ref must resolve
        run_gate(root, GateRequest(main_ref=base, candidate_id="d", candidate_ref=b,
                                   peers=(GatePeer("x", "deleted-after-merge", "submitted"),)),
                 state_dir=tmp_path / "bad")
    with pytest.raises(GateRequestError):  # a missing full SHA is the request's fault too, not a plumbing failure
        run_gate(root, GateRequest(main_ref="f" * 40, candidate_id="c", candidate_ref=b), state_dir=tmp_path / "bad")
    with pytest.raises(GateRequestError):  # an option-looking ref is never handed to git
        run_gate(root, GateRequest(main_ref="--output=/tmp/x", candidate_id="c", candidate_ref=b),
                 state_dir=tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_a_candidate_meeting_no_one_stays_clear_with_earlier_work_in_flight(repo: tuple[Path, str], tmp_path: Path
                                                                            ) -> None:
    """Negative control for the never-silent rule: an earlier task in flight that the candidate doesn't meet leaves
    the candidate `clear` (only a meeting the plan can't prove makes it `incomplete`)."""
    root, base = repo
    a = _branch(root, "nc-a", base, _REBODY_SCALE, ts=1_700_000_100)
    w = _branch(root, "nc-w", base, _USE_W, ts=1_700_000_200)
    assert _gate(root, tmp_path, base, "a", a).pr == 1
    ans = _gate(root, tmp_path, base, "w", w, peers=(GatePeer("a", a, "submitted"),))
    assert (ans.decision, ans.status) == ("allow", "clear")
