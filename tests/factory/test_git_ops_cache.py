"""Tests for local git operations and external content-addressed IR cache."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

from rung.factory.cache import GraphCache, default_cache_dir
from rung.factory.git_ops import (
    BranchRef,
    GitOpError,
    cas_advance,
    changed_lines,
    changed_paths,
    discover_branches,
    merge_base,
    read_blobs,
    rev_parse,
    scratch_worktree,
    speculative_merge,
)
from rung.factory.ir import SCHEMA_VERSION, CommitGraph, FileFacts, Span, Symbol


@dataclass(frozen=True)
class RepoFixture:
    root: Path
    main_sha: str
    b1_sha: str
    b2_sha: str
    b3_sha: str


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
    _git(root, "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false", "commit", "-m", message, env=env)
    return _git(root, "rev-parse", "HEAD")


def _make_repo(tmp_path: Path) -> RepoFixture:
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-b", "main", str(root)], check=True, capture_output=True)

    (root / "README.md").write_text("base\n", encoding="utf-8")
    (root / "shared.txt").write_text("line1\nline2\n", encoding="utf-8")
    _git(root, "add", "README.md", "shared.txt")
    main_sha = _commit(root, "initial", 1_700_000_000)

    # b1: modifies shared.txt and adds nested/dir/b1.py
    _git(root, "checkout", "-b", "b1", main_sha)
    (root / "shared.txt").write_text("from b1\nline2\n", encoding="utf-8")
    nested = root / "nested" / "dir"
    nested.mkdir(parents=True)
    (nested / "b1.py").write_text("def alpha() -> int:\n    return 1\n", encoding="utf-8")
    _git(root, "add", "shared.txt", "nested/dir/b1.py")
    b1_sha = _commit(root, "b1 changes", 1_700_000_100)

    # b2: disjoint from b1
    _git(root, "checkout", "-b", "b2", main_sha)
    (root / "disjoint").mkdir()
    (root / "disjoint" / "b2.txt").write_text("hello from b2\n", encoding="utf-8")
    _git(root, "add", "disjoint/b2.txt")
    b2_sha = _commit(root, "b2 changes", 1_700_000_200)

    # b3: conflicts with b1 on shared.txt
    _git(root, "checkout", "-b", "b3", main_sha)
    (root / "shared.txt").write_text("from b3\nline2\n", encoding="utf-8")
    _git(root, "add", "shared.txt")
    b3_sha = _commit(root, "b3 conflicting", 1_700_000_300)

    _git(root, "checkout", "main")
    return RepoFixture(root=root, main_sha=main_sha, b1_sha=b1_sha, b2_sha=b2_sha, b3_sha=b3_sha)


def test_discover_branches_local_git_init(tmp_path: Path) -> None:
    fx = _make_repo(tmp_path)

    # Add a branch pointing at main_sha (already ancestor -> excluded)
    _git(fx.root, "branch", "already-merged", fx.main_sha)
    # Add a duplicate ref pointing at b1_sha -> deduplicated deterministically (b1 < zzz-dup)
    _git(fx.root, "branch", "zzz-dup", fx.b1_sha)

    base_sha, branches = discover_branches(fx.root, base="main")
    assert base_sha == fx.main_sha
    assert [b.name for b in branches] == ["b1", "b2", "b3"]
    assert branches == [
        BranchRef(name="b1", ref="refs/heads/b1", sha=fx.b1_sha, committed_at=1_700_000_100),
        BranchRef(name="b2", ref="refs/heads/b2", sha=fx.b2_sha, committed_at=1_700_000_200),
        BranchRef(name="b3", ref="refs/heads/b3", sha=fx.b3_sha, committed_at=1_700_000_300),
    ]

    # Pattern filtering
    _, filtered = discover_branches(fx.root, base="main", pattern="refs/heads/b[12]")
    assert [b.name for b in filtered] == ["b1", "b2"]

    # Remote branch handling: same SHA as local is excluded; novel remote branch is included; */HEAD excluded
    _git(fx.root, "update-ref", "refs/remotes/origin/b1", fx.b1_sha)
    _git(fx.root, "checkout", "-b", "temp-remote", fx.main_sha)
    (fx.root / "remote_only.txt").write_text("remote\n", encoding="utf-8")
    _git(fx.root, "add", "remote_only.txt")
    remote_sha = _commit(fx.root, "remote only", 1_700_000_400)
    _git(fx.root, "checkout", "main")
    _git(fx.root, "branch", "-D", "temp-remote")
    _git(fx.root, "update-ref", "refs/remotes/origin/feature-r", remote_sha)
    _git(fx.root, "symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main")

    _, with_remotes = discover_branches(fx.root, base="main")
    assert [b.name for b in with_remotes] == ["b1", "b2", "b3", "origin/feature-r"]
    assert with_remotes[-1].ref == "refs/remotes/origin/feature-r"
    assert with_remotes[-1].sha == remote_sha


def test_read_blobs_batched_and_changed_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fx = _make_repo(tmp_path)

    # Add a commit with UTF-8 + binary content (including embedded newlines and NUL bytes)
    _git(fx.root, "checkout", "-b", "feat/bin", fx.b1_sha)
    utf8_path = fx.root / "nested" / "dir" / "café.txt"
    utf8_bytes = "héllo — world\nline2\n".encode()
    utf8_path.write_bytes(utf8_bytes)
    bin_path = fx.root / "nested" / "data.bin"
    bin_bytes = b"\x00\x01\xff\n\r\n123456\x00end"
    bin_path.write_bytes(bin_bytes)
    _git(fx.root, "add", "nested/dir/café.txt", "nested/data.bin")
    bin_sha = _commit(fx.root, "add utf8 and binary", 1_700_000_500)
    _git(fx.root, "checkout", "main")

    assert merge_base(fx.root, fx.b1_sha, fx.b2_sha) == fx.main_sha
    assert rev_parse(fx.root, "b1") == fx.b1_sha
    with pytest.raises(GitOpError):
        rev_parse(fx.root, "refs/heads/does-not-exist")

    diff_paths = changed_paths(fx.root, fx.main_sha, bin_sha)
    assert diff_paths == [
        "nested/data.bin",
        "nested/dir/b1.py",
        "nested/dir/café.txt",
        "shared.txt",
    ]

    # Verify cat-file --batch is invoked at most once even for multiple blobs
    cat_file_calls = 0
    orig_run = subprocess.run

    def spy_run(cmd: list[str], *args: object, **kwargs: object) -> subprocess.CompletedProcess[object]:
        nonlocal cat_file_calls
        if "cat-file" in cmd:
            cat_file_calls += 1
        return orig_run(cmd, *args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(subprocess, "run", spy_run)

    blobs = read_blobs(
        fx.root,
        bin_sha,
        paths=[r"nested\dir\café.txt", "nested/data.bin", "missing/file.txt"],
    )
    assert cat_file_calls == 1
    assert blobs == {
        "nested/dir/café.txt": utf8_bytes,
        "nested/data.bin": bin_bytes,
    }

    all_blobs = read_blobs(fx.root, bin_sha)
    assert set(all_blobs) == {
        "README.md",
        "shared.txt",
        "nested/dir/b1.py",
        "nested/dir/café.txt",
        "nested/data.bin",
    }


def test_changed_lines_names_each_file_s_added_or_edited_head_lines(tmp_path: Path) -> None:
    root = tmp_path / "lines_repo"
    root.mkdir()
    subprocess.run(["git", "init", "-b", "main", str(root)], check=True, capture_output=True)
    (root / "a.ts").write_text("one\ntwo\nthree\nfour\n", encoding="utf-8")
    (root / "gone.ts").write_text("x\n", encoding="utf-8")
    (root / "img.bin").write_bytes(b"\x00\x01")
    _git(root, "add", "a.ts", "gone.ts", "img.bin")
    base_sha = _commit(root, "base", 1_700_000_000)
    _git(root, "checkout", "-b", "b", base_sha)
    (root / "a.ts").write_text("one\nTWO\nthree\nfour\nfive\nsix\n", encoding="utf-8")  # edit 2, add 5-6
    (root / "new dir").mkdir()
    (root / "new dir" / "n.ts").write_text("n1\nn2\n", encoding="utf-8")
    (root / "gone.ts").unlink()
    (root / "img.bin").write_bytes(b"\x00\x02")
    _git(root, "add", "-A")
    head_sha = _commit(root, "edits", 1_700_000_100)

    lines = changed_lines(root, base_sha, head_sha)
    assert lines == {"a.ts": frozenset({2, 5, 6}), "new dir/n.ts": frozenset({1, 2})}
    # a deletion-only hunk leaves no head line; a deleted file and a binary file name no lines
    assert changed_lines(root, head_sha, base_sha) == {"a.ts": frozenset({2}), "gone.ts": frozenset({1})}
    # the user's git config never widens or renames them: fused hunks' context, no prefixes, another algorithm
    for key, value in (("diff.interHunkContext", "10"), ("diff.noprefix", "true"), ("diff.mnemonicPrefix", "true"),
                       ("diff.algorithm", "histogram"), ("diff.external", "false")):
        _git(root, "config", key, value)
    assert changed_lines(root, base_sha, head_sha) == lines


def test_changed_lines_is_not_fooled_by_content_that_looks_like_a_header(tmp_path: Path) -> None:
    root = tmp_path / "hdr_repo"
    root.mkdir()
    subprocess.run(["git", "init", "-b", "main", str(root)], check=True, capture_output=True)
    (root / "x.md").write_text("a\nb\n", encoding="utf-8")
    (root / "y.md").write_text("c\n", encoding="utf-8")
    _git(root, "add", "x.md", "y.md")
    base_sha = _commit(root, "base", 1_700_000_000)
    (root / "x.md").write_text("a\n++ b/y.md\nb\n@@ -1 +40,3 @@\n", encoding="utf-8")
    _git(root, "add", "x.md")
    head_sha = _commit(root, "content", 1_700_000_100)
    assert changed_lines(root, base_sha, head_sha) == {"x.md": frozenset({2, 4})}


def test_changed_paths_includes_both_sides_of_renamed_file(tmp_path: Path) -> None:
    root = tmp_path / "rename_repo"
    root.mkdir()
    subprocess.run(["git", "init", "-b", "main", str(root)], check=True, capture_output=True)

    (root / "old.ts").write_text(
        "export function helper(): number {\n  return 42;\n}\n",
        encoding="utf-8",
    )
    _git(root, "add", "old.ts")
    base_sha = _commit(root, "add old.ts", 1_700_000_000)

    _git(root, "checkout", "-b", "rename-branch", base_sha)
    _git(root, "mv", "old.ts", "new.ts")
    renamed_sha = _commit(root, "rename old.ts to new.ts", 1_700_000_100)

    diff_paths = changed_paths(root, base_sha, renamed_sha)
    assert diff_paths == ["new.ts", "old.ts"]


def test_speculative_merge_clean_nway_and_conflict(tmp_path: Path) -> None:
    fx = _make_repo(tmp_path)

    # Empty merge returns base_sha
    empty_sha, empty_err = speculative_merge(fx.root, fx.main_sha, [])
    assert empty_sha == fx.main_sha
    assert empty_err is None

    # Clean N-way merge of b1 and b2
    merged_sha, conflict = speculative_merge(fx.root, fx.main_sha, [fx.b1_sha, fx.b2_sha])
    assert conflict is None
    assert merged_sha is not None

    # main ref and working tree remain untouched
    assert rev_parse(fx.root, "main") == fx.main_sha
    assert not (fx.root / "disjoint").exists()
    assert not (fx.root / "nested").exists()
    assert (fx.root / "shared.txt").read_text(encoding="utf-8") == "line1\nline2\n"

    # Candidate commit contains both b1 and b2 files
    merged_blobs = read_blobs(fx.root, merged_sha)
    assert "nested/dir/b1.py" in merged_blobs
    assert "disjoint/b2.txt" in merged_blobs
    assert merged_blobs["shared.txt"] == b"from b1\nline2\n"

    # Conflict between b1 and b3
    bad_sha, conflict_text = speculative_merge(fx.root, fx.main_sha, [fx.b1_sha, fx.b3_sha])
    assert bad_sha is None
    assert conflict_text is not None
    assert "shared.txt" in conflict_text
    assert rev_parse(fx.root, "main") == fx.main_sha


def test_speculative_merge_works_without_git_user_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fx = _make_repo(tmp_path)
    for var in ("GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", os.devnull)

    merged_sha, conflict = speculative_merge(fx.root, fx.main_sha, [fx.b1_sha, fx.b2_sha])
    assert conflict is None
    assert merged_sha is not None


def test_scratch_worktree_cleans_up_on_success_and_error(tmp_path: Path) -> None:
    fx = _make_repo(tmp_path)
    merged_sha, _ = speculative_merge(fx.root, fx.main_sha, [fx.b1_sha, fx.b2_sha])
    assert merged_sha is not None

    with scratch_worktree(fx.root, merged_sha) as wt:
        assert wt.is_dir()
        assert fx.root not in wt.parents
        assert (wt / "nested" / "dir" / "b1.py").is_file()
        assert (wt / "disjoint" / "b2.txt").is_file()

    assert not wt.exists()
    wt_list = _git(fx.root, "worktree", "list", "--porcelain")
    assert wt_list.count("worktree ") == 1

    captured_wt: Path | None = None
    with pytest.raises(RuntimeError, match="boom"):
        with scratch_worktree(fx.root, fx.b1_sha) as wt_err:
            captured_wt = wt_err
            assert wt_err.is_dir()
            raise RuntimeError("boom")

    assert captured_wt is not None
    assert not captured_wt.exists()
    wt_list_after = _git(fx.root, "worktree", "list", "--porcelain")
    assert wt_list_after.count("worktree ") == 1


def test_cas_advance_succeeds_and_rejects_stale_old_sha(tmp_path: Path) -> None:
    fx = _make_repo(tmp_path)
    merged_sha, _ = speculative_merge(fx.root, fx.main_sha, [fx.b1_sha, fx.b2_sha])
    assert merged_sha is not None

    # Stale old_sha is rejected
    assert cas_advance(fx.root, "main", merged_sha, fx.b1_sha) is False
    assert rev_parse(fx.root, "main") == fx.main_sha

    # Matching old_sha advances main
    assert cas_advance(fx.root, "main", merged_sha, fx.main_sha) is True
    assert rev_parse(fx.root, "refs/heads/main") == merged_sha

    # Repeating with previous old_sha now fails
    assert cas_advance(fx.root, "refs/heads/main", fx.b2_sha, fx.main_sha) is False
    assert rev_parse(fx.root, "main") == merged_sha

    # Invalid object raises GitOpError
    with pytest.raises(GitOpError):
        cas_advance(fx.root, "main", "not-a-sha", merged_sha)


def test_graph_cache_outside_repo_and_keyed_by_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fx = _make_repo(tmp_path)
    external_cache = tmp_path / "external_cache"
    monkeypatch.setenv("RUNG_CACHE_DIR", str(external_cache))

    resolved_dir = default_cache_dir()
    assert resolved_dir == external_cache / "factory"
    assert fx.root not in resolved_dir.parents and resolved_dir != fx.root

    # Fallback without RUNG_CACHE_DIR stays external
    monkeypatch.delenv("RUNG_CACHE_DIR", raising=False)
    fallback_dir = default_cache_dir()
    assert fallback_dir.parts[-2:] == ("rung", "factory")
    assert fx.root not in fallback_dir.parents and fallback_dir != fx.root
    monkeypatch.setenv("RUNG_CACHE_DIR", str(external_cache))

    cache = GraphCache()
    span = Span(file="nested/dir/b1.py", line=1, col=0, end_line=2, end_col=12)
    sym = Symbol(
        id="sym:alpha",
        kind="fn",
        name="alpha",
        span=span,
        signature="() -> int",
        defaults=(),
        body_hash="sha256:abc",
        exports=("alpha",),
    )
    graph = CommitGraph(
        commit_sha=fx.b1_sha,
        env_hash="sha256:env1",
        adapter="python",
        schema_version=SCHEMA_VERSION,
        files={
            "nested/dir/b1.py": FileFacts(
                path="nested/dir/b1.py",
                blob_sha="blob1",
                symbols=(sym,),
                references=(),
                contracts=(),
                uncertainties=(),
            )
        },
    )

    before_repo_entries = sorted(p.relative_to(fx.root).as_posix() for p in fx.root.rglob("*"))
    written_path = cache.put(graph)
    assert written_path.is_file()
    assert external_cache in written_path.parents

    # Zero files written inside target repository
    after_repo_entries = sorted(p.relative_to(fx.root).as_posix() for p in fx.root.rglob("*"))
    assert after_repo_entries == before_repo_entries

    # Round-trip hit
    loaded = cache.get(fx.b1_sha, "sha256:env1")
    assert loaded == graph

    # Miss on changed env_hash
    assert cache.get(fx.b1_sha, "sha256:env2") is None

    # Corrupt JSON returns None
    written_path.write_text("{corrupt json", encoding="utf-8")
    assert cache.get(fx.b1_sha, "sha256:env1") is None

    # Incompatible schema version returns None
    bad_schema = {
        "commit_sha": fx.b1_sha,
        "env_hash": "sha256:env1",
        "adapter": "python",
        "schema_version": SCHEMA_VERSION + 999,
        "files": {},
    }
    written_path.write_text(json.dumps(bad_schema), encoding="utf-8")
    assert cache.get(fx.b1_sha, "sha256:env1") is None
