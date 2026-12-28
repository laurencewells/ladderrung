"""A text conflict's detail is the conflicting paths, exactly as named (2026-12-21: repair tickets in plain words)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from rung.factory.git_ops import _extract_conflict_summary, speculative_merge

_ENV = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.com"}
_ODD = ['quote"name.txt', "tab\tname.txt", "trail ", "src/lib é.ts"]


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false",
                           *args], capture_output=True, text=True, check=True, env=_ENV).stdout.strip()


def _commit(root: Path, files: dict[str, str], msg: str) -> str:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", msg)
    return _git(root, "rev-parse", "HEAD")


def test_conflicting_paths_are_listed_exactly_and_a_clean_merge_still_commits(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    base = _commit(root, {**{p: "base\n" for p in _ODD}, "clean.txt": "x\n"}, "base")
    _git(root, "checkout", "-q", "-b", "a")
    a = _commit(root, {p: "a\n" for p in _ODD}, "a")
    _git(root, "checkout", "-q", "-b", "b", base)
    b = _commit(root, {p: "b\n" for p in _ODD}, "b")
    _git(root, "checkout", "-q", "-b", "c", base)
    c = _commit(root, {"clean.txt": "y\n"}, "c")

    merged, conflict = speculative_merge(root, base, [a, b])
    assert merged is None and conflict == ", ".join(sorted(_ODD))

    merged, conflict = speculative_merge(root, base, [a, c])
    assert conflict is None and merged is not None
    assert _git(root, "show", f"{merged}:clean.txt") == "y" and _git(root, "show", f"{merged}:trail ") == "a"


def test_the_summary_caps_the_list_and_never_returns_an_empty_detail() -> None:
    oid = "0" * 40
    many = "\0".join(f"f{i:02d}.rs" for i in range(13))
    assert _extract_conflict_summary(f"{oid}\0{many}\0".encode(), b"") == (
        ", ".join(f"f{i:02d}.rs" for i in range(10)) + " and 3 more")
    assert _extract_conflict_summary(f"{oid}\0".encode(), b"") == "a file git did not name"
    assert _extract_conflict_summary(b"", b"fatal: something\n") == "fatal: something"
