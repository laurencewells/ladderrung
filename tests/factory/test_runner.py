"""Tests for the speculative verification runner, bisection, worktree cleanup, and attestation."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest

from rung.factory.git_ops import read_blobs, rev_parse
from rung.factory.ir import RepairTicket, Wave, WavePlan
from rung.factory.runner import (
    Attestation,
    LandResult,
    WaveOutcome,
    execute_plan,
    sign_attestation,
    verify_attestation,
)


def _git(root: Path, *args: str, env: dict[str, str] | None = None) -> str:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    merged_env.setdefault("GIT_AUTHOR_NAME", "Test Author")
    merged_env.setdefault("GIT_AUTHOR_EMAIL", "test@example.com")
    merged_env.setdefault("GIT_COMMITTER_NAME", "Test Committer")
    merged_env.setdefault("GIT_COMMITTER_EMAIL", "test@example.com")
    proc = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=merged_env,
        check=True,
    )
    return proc.stdout.strip()


def _commit(root: Path, message: str, timestamp: int) -> str:
    env = {
        "GIT_AUTHOR_DATE": f"{timestamp} +0000",
        "GIT_COMMITTER_DATE": f"{timestamp} +0000",
    }
    _git(
        root,
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-m",
        message,
        env=env,
    )
    return _git(root, "rev-parse", "HEAD")


def _init_repo(tmp_path: Path, name: str = "repo") -> Path:
    root = tmp_path / name
    root.mkdir()
    subprocess.run(["git", "init", "-b", "main", str(root)], check=True, capture_output=True)
    return root


def _add_branch(root: Path, base_sha: str, branch: str, files: dict[str, str], timestamp: int) -> str:
    _git(root, "checkout", "-b", branch, base_sha)
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        _git(root, "add", rel)
    sha_val = _commit(root, f"branch {branch}", timestamp)
    _git(root, "checkout", "main")
    return sha_val


def _worktree_count(root: Path) -> int:
    porcelain = _git(root, "worktree", "list", "--porcelain")
    return sum(1 for line in porcelain.splitlines() if line.startswith("worktree "))


def _repo_files(root: Path) -> list[str]:
    return sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if ".git" not in p.relative_to(root).parts
    )


def _make_plan(
    base_sha: str,
    mrs: tuple[tuple[str, str], ...],
    waves: tuple[Wave, ...],
    *,
    held: tuple[str, ...] = (),
    repair_tickets: tuple[RepairTicket, ...] = (),
) -> WavePlan:
    return WavePlan(
        base_ref="main",
        base_sha=base_sha,
        env_hash="sha256:test-env",
        plan_hash="sha256:test-plan",
        mrs=mrs,
        interactions=(),
        waves=waves,
        held=held,
        repair_tickets=repair_tickets,
    )


def test_parallel_wave_lands_atomically_inside_agent_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RUNG_AGENT", "alice")
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("AI_AGENT", "1")

    root = _init_repo(tmp_path)
    (root / "base.txt").write_text("base\n", encoding="utf-8")
    _git(root, "add", "base.txt")
    main_sha = _commit(root, "base", 1_700_000_000)

    a_sha = _add_branch(root, main_sha, "a", {"a.txt": "from a\n"}, 1_700_000_100)
    b_sha = _add_branch(root, main_sha, "b", {"b.txt": "from b\n"}, 1_700_000_200)

    plan = _make_plan(
        main_sha,
        (("a", a_sha), ("b", b_sha)),
        (Wave(index=1, refs=("a", "b"), mode="parallel_batch"),),
    )

    verify_cmd = (
        f'"{sys.executable}" -c '
        '"import pathlib, sys; '
        "sys.exit(0 if pathlib.Path('a.txt').exists() and pathlib.Path('b.txt').exists() else 1)\""
    )
    before_files = _repo_files(root)
    result = execute_plan(root, plan, verify_cmd=verify_cmd, secret=b"test-secret")

    assert isinstance(result, LandResult)
    assert result.base_ref == "main"
    assert result.start_sha == main_sha
    assert result.end_sha != main_sha
    assert result.landed == ("a", "b")
    assert result.held == ()
    assert result.failed == ()
    assert result.repair_tickets == ()
    assert len(result.outcomes) == 1

    outcome = result.outcomes[0]
    assert isinstance(outcome, WaveOutcome)
    assert outcome.wave_index == 1
    assert outcome.landed == ("a", "b")
    assert outcome.failed == ()
    assert outcome.new_base_sha == result.end_sha
    assert outcome.bisected is False
    assert outcome.repair_tickets == ()
    assert outcome.attestation is not None
    assert outcome.attestation.verdict == "pass"
    assert outcome.attestation.candidate_sha == result.end_sha
    assert outcome.attestation.plan_hash == plan.plan_hash
    assert outcome.attestation.env_hash == plan.env_hash
    assert verify_attestation(outcome.attestation, b"test-secret") is True
    assert verify_attestation(outcome.attestation, b"wrong-secret") is False

    assert rev_parse(root, "main") == result.end_sha
    blobs = read_blobs(root, result.end_sha)
    assert set(blobs) == {"base.txt", "a.txt", "b.txt"}
    assert _worktree_count(root) == 1
    assert _repo_files(root) == before_files
    assert _git(root, "ls-files", "--others", "--exclude-standard") == ""


def test_batch_failure_bisects_isolates_bad_mr_and_lands_healthy_ones(tmp_path: Path) -> None:
    root = _init_repo(tmp_path)
    (root / "base.txt").write_text("base\n", encoding="utf-8")
    _git(root, "add", "base.txt")
    main_sha = _commit(root, "base", 1_700_000_000)

    g1_sha = _add_branch(root, main_sha, "good1", {"good1.txt": "g1\n"}, 1_700_000_100)
    bad_sha = _add_branch(root, main_sha, "bad", {"bad.txt": "bad\n"}, 1_700_000_200)
    g2_sha = _add_branch(root, main_sha, "good2", {"good2.txt": "g2\n"}, 1_700_000_300)

    plan = _make_plan(
        main_sha,
        (("good1", g1_sha), ("bad", bad_sha), ("good2", g2_sha)),
        (Wave(index=1, refs=("good1", "bad", "good2"), mode="parallel_batch"),),
    )

    verify_cmd = (
        f'"{sys.executable}" -c '
        '"import pathlib, sys; '
        "bad = pathlib.Path('bad.txt').exists(); "
        "sys.stderr.write('found bad.txt\\n') if bad else None; "
        'sys.exit(1 if bad else 0)"'
    )
    result = execute_plan(root, plan, verify_cmd=verify_cmd, secret=b"bisect-secret")

    assert result.landed == ("good1", "good2")
    assert result.failed == ("bad",)
    assert result.held == ()
    assert result.end_sha != main_sha
    assert rev_parse(root, "main") == result.end_sha

    assert len(result.outcomes) == 1
    outcome = result.outcomes[0]
    assert outcome.bisected is True
    assert outcome.landed == ("good1", "good2")
    assert outcome.failed == ("bad",)
    assert outcome.new_base_sha == result.end_sha
    assert outcome.attestation is not None
    assert outcome.attestation.verdict == "pass"
    assert outcome.attestation.candidate_sha == result.end_sha
    assert verify_attestation(outcome.attestation, b"bisect-secret") is True

    blobs = read_blobs(root, result.end_sha)
    assert "good1.txt" in blobs
    assert "good2.txt" in blobs
    assert "bad.txt" not in blobs

    assert len(result.repair_tickets) == 1
    ticket = result.repair_tickets[0]
    assert ticket.ref == "bad"
    assert ticket.reason_kind == "verify_failed"
    assert ticket.diagnostics is not None and "bad.txt" in ticket.diagnostics
    assert _worktree_count(root) == 1


def test_verify_timeout_cleans_worktree_and_leaves_main_unchanged(tmp_path: Path) -> None:
    root = _init_repo(tmp_path)
    (root / "base.txt").write_text("base\n", encoding="utf-8")
    _git(root, "add", "base.txt")
    main_sha = _commit(root, "base", 1_700_000_000)

    slow_sha = _add_branch(root, main_sha, "slow", {"slow.txt": "slow\n"}, 1_700_000_100)
    plan = _make_plan(
        main_sha,
        (("slow", slow_sha),),
        (Wave(index=1, refs=("slow",), mode="parallel_batch"),),
    )

    verify_cmd = f'"{sys.executable}" -c "import time; time.sleep(5)"'
    t0 = time.monotonic()
    result = execute_plan(root, plan, verify_cmd=verify_cmd, timeout_s=0.5, secret=b"timeout-secret")
    elapsed = time.monotonic() - t0

    assert elapsed < 4.0
    assert result.landed == ()
    assert result.failed == ("slow",)
    assert result.start_sha == main_sha
    assert result.end_sha == main_sha
    assert rev_parse(root, "main") == main_sha

    assert len(result.repair_tickets) == 1
    ticket = result.repair_tickets[0]
    assert ticket.ref == "slow"
    assert ticket.reason_kind == "verify_failed"
    assert ticket.base_sha == main_sha
    assert ticket.diagnostics is not None
    assert "timed out" in ticket.diagnostics.lower()

    assert len(result.outcomes) == 1
    outcome = result.outcomes[0]
    assert outcome.attestation is not None
    assert outcome.attestation.verdict == "fail"
    assert verify_attestation(outcome.attestation, b"timeout-secret") is True
    assert _worktree_count(root) == 1
    assert _git(root, "status", "--porcelain") == ""


def test_dry_run_never_moves_main(tmp_path: Path) -> None:
    root = _init_repo(tmp_path)
    (root / "base.txt").write_text("base\n", encoding="utf-8")
    _git(root, "add", "base.txt")
    main_sha = _commit(root, "base", 1_700_000_000)

    a_sha = _add_branch(root, main_sha, "a", {"a.txt": "a\n"}, 1_700_000_100)
    b_sha = _add_branch(root, main_sha, "b", {"b.txt": "b\n"}, 1_700_000_200)
    plan = _make_plan(
        main_sha,
        (("a", a_sha), ("b", b_sha)),
        (
            Wave(index=1, refs=("a",), mode="parallel_batch"),
            Wave(index=2, refs=("b",), mode="serialized_verify"),
        ),
    )

    verify_cmd = f'"{sys.executable}" -c "import sys; sys.exit(0)"'
    result = execute_plan(root, plan, verify_cmd=verify_cmd, dry_run=True, secret=b"dry-secret")

    assert result.landed == ("a", "b")
    assert result.failed == ()
    assert result.start_sha == main_sha
    assert result.end_sha == main_sha
    assert rev_parse(root, "main") == main_sha

    assert len(result.outcomes) == 2
    for outcome in result.outcomes:
        assert outcome.new_base_sha == main_sha
        assert outcome.attestation is not None
        assert outcome.attestation.verdict == "pass"
        assert outcome.attestation.candidate_sha != main_sha
        assert verify_attestation(outcome.attestation, b"dry-secret") is True

    # Wave 2 dry-run speculatively stacked on Wave 1 without advancing main.
    wave2_att = result.outcomes[1].attestation
    assert wave2_att is not None
    assert set(read_blobs(root, wave2_att.candidate_sha)) == {"base.txt", "a.txt", "b.txt"}
    assert _worktree_count(root) == 1
    assert _git(root, "status", "--porcelain") == ""


def test_serialized_verify_wave_lands_individually_and_preserves_held_tickets(tmp_path: Path) -> None:
    root = _init_repo(tmp_path)
    (root / "base.txt").write_text("base\n", encoding="utf-8")
    _git(root, "add", "base.txt")
    main_sha = _commit(root, "base", 1_700_000_000)

    a_sha = _add_branch(root, main_sha, "a", {"a.txt": "a\n"}, 1_700_000_100)
    b_sha = _add_branch(root, main_sha, "b", {"b.txt": "b\n"}, 1_700_000_200)
    d_sha = _add_branch(root, main_sha, "d", {"d.txt": "d\n"}, 1_700_000_300)
    d_bad_sha = _add_branch(root, main_sha, "d_bad", {"d_bad.txt": "bad\n"}, 1_700_000_400)

    held_ticket = RepairTicket(
        ref="b",
        base_sha=main_sha,
        blocked_by=("a",),
        reason_kind="default",
        interactions=(),
    )
    plan = _make_plan(
        main_sha,
        (("a", a_sha), ("b", b_sha), ("d", d_sha), ("d_bad", d_bad_sha)),
        (
            Wave(index=1, refs=("a",), mode="parallel_batch"),
            Wave(index=2, refs=("d", "d_bad"), mode="serialized_verify"),
        ),
        held=("b",),
        repair_tickets=(held_ticket,),
    )

    verify_cmd = (
        f'"{sys.executable}" -c '
        '"import pathlib, sys; sys.exit(1 if pathlib.Path(\'d_bad.txt\').exists() else 0)"'
    )
    result = execute_plan(root, plan, verify_cmd=verify_cmd, secret=b"serial-secret")

    assert result.landed == ("a", "d")
    assert result.held == ("b",)
    assert result.failed == ("d_bad",)
    assert rev_parse(root, "main") == result.end_sha

    blobs = read_blobs(root, result.end_sha)
    assert set(blobs) == {"base.txt", "a.txt", "d.txt"}

    assert result.outcomes[0].landed == ("a",)
    assert result.outcomes[1].landed == ("d",)
    assert result.outcomes[1].failed == ("d_bad",)
    assert result.outcomes[1].bisected is False

    assert len(result.repair_tickets) == 2
    assert result.repair_tickets[0] == held_ticket
    d_bad_ticket = result.repair_tickets[1]
    assert d_bad_ticket.ref == "d_bad"
    assert d_bad_ticket.reason_kind == "verify_failed"
    assert d_bad_ticket.base_sha == result.end_sha
    assert d_bad_ticket.diagnostics
    assert _worktree_count(root) == 1


def test_cas_conflict_stops_advancing_and_emits_ticket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _init_repo(tmp_path)
    (root / "base.txt").write_text("base\n", encoding="utf-8")
    _git(root, "add", "base.txt")
    main_sha = _commit(root, "base", 1_700_000_000)

    a_sha = _add_branch(root, main_sha, "a", {"a.txt": "a\n"}, 1_700_000_100)
    b_sha = _add_branch(root, main_sha, "b", {"b.txt": "b\n"}, 1_700_000_200)
    plan = _make_plan(
        main_sha,
        (("a", a_sha), ("b", b_sha)),
        (
            Wave(index=1, refs=("a",), mode="parallel_batch"),
            Wave(index=2, refs=("b",), mode="serialized_verify"),
        ),
    )

    monkeypatch.setattr("rung.factory.runner.cas_advance", lambda *_args, **_kwargs: False)

    result = execute_plan(root, plan, verify_cmd=None)

    assert result.landed == ()
    assert result.failed == ("a", "b")
    assert result.end_sha == main_sha
    assert rev_parse(root, "main") == main_sha
    assert len(result.repair_tickets) == 2
    assert all(t.reason_kind == "cas_conflict" for t in result.repair_tickets)
    assert all(t.blocked_by == ("main",) for t in result.repair_tickets)


def test_merge_conflict_truncation_and_attestation_verification(tmp_path: Path) -> None:
    root = _init_repo(tmp_path)
    (root / "shared.txt").write_text("line1\n", encoding="utf-8")
    _git(root, "add", "shared.txt")
    fork_sha = _commit(root, "fork", 1_700_000_000)

    c_sha = _add_branch(root, fork_sha, "conflict", {"shared.txt": "branch\n"}, 1_700_000_100)
    noisy_sha = _add_branch(root, fork_sha, "noisy", {"noisy.txt": "ok\n"}, 1_700_000_200)

    _git(root, "checkout", "main")
    (root / "shared.txt").write_text("main-moved\n", encoding="utf-8")
    _git(root, "add", "shared.txt")
    main_sha = _commit(root, "main moves", 1_700_000_300)

    plan = _make_plan(
        main_sha,
        (("conflict", c_sha), ("noisy", noisy_sha)),
        (
            Wave(index=1, refs=("conflict",), mode="parallel_batch"),
            Wave(index=2, refs=("noisy",), mode="serialized_verify"),
        ),
    )

    verify_cmd = (
        f'"{sys.executable}" -c '
        '"import sys; sys.stdout.write(\'X\' * 12000); sys.stderr.write(\'Y\' * 6000); sys.exit(2)"'
    )
    result = execute_plan(root, plan, verify_cmd=verify_cmd, secret=b"att-secret")

    assert result.landed == ()
    assert result.failed == ("conflict", "noisy")
    assert result.end_sha == main_sha
    assert result.outcomes[0].attestation is None
    assert result.outcomes[1].attestation is not None
    assert result.outcomes[1].attestation.verdict == "fail"

    assert len(result.repair_tickets) == 2
    assert result.repair_tickets[0].reason_kind == "merge_conflict"
    assert result.repair_tickets[1].reason_kind == "verify_failed"
    noisy_diag = result.repair_tickets[1].diagnostics
    assert noisy_diag is not None
    assert len(noisy_diag.encode("utf-8")) <= 8192
    assert "[rung:" in noisy_diag

    # Also test silent non-zero failure produces non-empty diagnostics.
    silent_plan = _make_plan(
        main_sha,
        (("noisy", noisy_sha),),
        (Wave(index=1, refs=("noisy",), mode="parallel_batch"),),
    )
    silent_cmd = f'"{sys.executable}" -c "import sys; sys.exit(3)"'
    silent_res = execute_plan(root, silent_plan, verify_cmd=silent_cmd)
    assert silent_res.failed == ("noisy",)
    assert len(silent_res.repair_tickets) == 1
    assert silent_res.repair_tickets[0].reason_kind == "verify_failed"
    assert silent_res.repair_tickets[0].diagnostics
    assert "3" in silent_res.repair_tickets[0].diagnostics

    # Attestation tamper checks (including non-ASCII signature handling)
    att = sign_attestation(main_sha, plan.plan_hash, plan.env_hash, "pass", b"k")
    assert isinstance(att, Attestation)
    assert att.signature.startswith("hmac-sha256:")
    assert verify_attestation(att, b"k") is True
    assert verify_attestation(replace(att, candidate_sha="deadbeef"), b"k") is False
    assert verify_attestation(replace(att, plan_hash="sha256:other"), b"k") is False
    assert verify_attestation(replace(att, env_hash="sha256:other"), b"k") is False
    assert verify_attestation(replace(att, verdict="fail"), b"k") is False
    assert verify_attestation(replace(att, signature="hmac-sha256:£££"), b"k") is False


def test_empty_plan_and_verify_none_merge_only(tmp_path: Path) -> None:
    root = _init_repo(tmp_path)
    (root / "base.txt").write_text("base\n", encoding="utf-8")
    _git(root, "add", "base.txt")
    main_sha = _commit(root, "base", 1_700_000_000)

    empty_plan = _make_plan(main_sha, (), ())
    empty_res = execute_plan(root, empty_plan, verify_cmd=None)
    assert empty_res.start_sha == main_sha
    assert empty_res.end_sha == main_sha
    assert empty_res.landed == ()
    assert empty_res.failed == ()
    assert empty_res.outcomes == ()

    a_sha = _add_branch(root, main_sha, "a", {"a.txt": "a\n"}, 1_700_000_100)
    plan = _make_plan(
        main_sha,
        (("a", a_sha),),
        (Wave(index=1, refs=("a",), mode="parallel_batch"),),
    )
    res = execute_plan(root, plan, verify_cmd=None)
    assert res.landed == ("a",)
    assert res.end_sha != main_sha
    assert rev_parse(root, "main") == res.end_sha
    assert "a.txt" in read_blobs(root, res.end_sha)
    assert res.outcomes[0].attestation is not None
    assert res.outcomes[0].attestation.signature.startswith("hmac-sha256:")
    assert _worktree_count(root) == 1
