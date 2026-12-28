"""Local Git operations for branch discovery, batched blob reads, and in-memory speculative merges."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path

from rung.factory.canon import normalize_posix_path

_HEX_OID_RE = re.compile(r"\A[0-9a-f]{40}(?:[0-9a-f]{24})?\Z")


class GitOpError(RuntimeError):
    """Raised when a local Git command fails unexpectedly."""


@dataclass(frozen=True)
class BranchRef:
    """A discovered Git branch or ref targeted for speculative planning."""

    name: str
    ref: str
    sha: str
    committed_at: int


# Variables that point git at another repository, index, object store or ref namespace. A caller's environment can
# carry them (a git hook sets GIT_DIR, GIT_QUARANTINE_PATH, GIT_OBJECT_DIRECTORY), and `git -C` does not override
# them: every git call here runs without them, so it reads and writes only the repository named by its path.
_REPO_LOCATING_GIT_VARS = frozenset({
    "GIT_DIR", "GIT_COMMON_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_QUARANTINE_PATH", "GIT_NAMESPACE", "GIT_PREFIX",
    "GIT_IMPLICIT_WORK_TREE", "GIT_SHALLOW_FILE", "GIT_GRAFT_FILE", "GIT_REPLACE_REF_BASE",
})


def git_environment(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment for a git call: the caller's, without the variables that redirect git elsewhere."""
    env = {k: v for k, v in os.environ.items() if k not in _REPO_LOCATING_GIT_VARS}
    if extra is not None:
        env.update(extra)
    return env


def _run_git(
    root: Path,
    args: Sequence[str],
    *,
    input_bytes: bytes | None = None,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[bytes]:
    merged_env = git_environment()
    if env is not None:
        merged_env.update(env)
    try:
        return subprocess.run(
            ["git", "-C", str(root), *args],
            input=input_bytes,
            capture_output=True,
            env=merged_env,
        )
    except OSError as exc:
        raise GitOpError(f"failed to invoke git in {root}: {exc}") from exc


def _decode_err(proc: subprocess.CompletedProcess[bytes]) -> str:
    return proc.stderr.decode("utf-8", errors="replace").strip()


def rev_parse(root: Path, ref: str) -> str:
    """Resolve `ref` to a commit SHA or raise `GitOpError`."""
    proc = _run_git(root, ["rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}"])
    if proc.returncode != 0:
        raise GitOpError(f"failed to resolve ref {ref!r}: {_decode_err(proc)}")
    return proc.stdout.decode("ascii").strip()


def _short_ref_name(full_ref: str, default_short: str) -> str:
    if full_ref.startswith("refs/heads/"):
        return full_ref[len("refs/heads/") :]
    if full_ref.startswith("refs/remotes/"):
        return full_ref[len("refs/remotes/") :]
    return default_short


def _is_ancestor(root: Path, ancestor_sha: str, descendant_sha: str) -> bool:
    if ancestor_sha == descendant_sha:
        return True
    proc = _run_git(root, ["merge-base", "--is-ancestor", ancestor_sha, descendant_sha])
    if proc.returncode == 0:
        return True
    if proc.returncode == 1:
        return False
    raise GitOpError(
        f"git merge-base --is-ancestor failed for {ancestor_sha}..{descendant_sha}: {_decode_err(proc)}"
    )


def discover_branches(
    root: Path,
    base: str = "main",
    pattern: str | None = None,
    refs: Sequence[str] | None = None,
) -> tuple[str, list[BranchRef]]:
    """Discover non-merged candidate branches relative to `base`, sorted by `(committed_at, name)`."""
    if pattern is not None and refs is not None:
        raise ValueError("pass either pattern or refs, not both")

    base_sha = rev_parse(root, base)

    candidates: list[BranchRef] = []
    if refs is not None:
        if not refs:
            return base_sha, []
        # Resolve all refs and their committer timestamps in two batched git calls instead of 2*K subprocesses.
        rev_proc = _run_git(root, ["rev-parse", "--end-of-options", *(f"{r}^{{commit}}" for r in refs)])
        if rev_proc.returncode == 0:
            resolved_shas = [line.strip() for line in rev_proc.stdout.decode("ascii").splitlines() if line.strip()]
        else:
            resolved_shas = [rev_parse(root, r) for r in refs]
        if len(resolved_shas) != len(refs):
            resolved_shas = [rev_parse(root, r) for r in refs]
        unique_shas = list(dict.fromkeys(resolved_shas))
        ts_by_sha: dict[str, int] = {}
        show_proc = _run_git(root, ["show", "-s", "--format=%H%x00%ct", *unique_shas])
        if show_proc.returncode != 0:
            raise GitOpError(f"git show failed for refs: {_decode_err(show_proc)}")
        for line in show_proc.stdout.decode("ascii").splitlines():
            if not line:
                continue
            sha_part, _, ts_raw = line.partition("\x00")
            ts_by_sha[sha_part.strip()] = int(ts_raw.strip()) if ts_raw.strip() else 0
        for r, obj_sha in zip(refs, resolved_shas, strict=True):
            candidates.append(
                BranchRef(
                    name=r,
                    ref=r if r.startswith("refs/") else f"refs/heads/{r}",
                    sha=obj_sha,
                    committed_at=ts_by_sha.get(obj_sha, 0),
                )
            )
    else:
        if pattern is not None:
            ref_patterns = [pattern] if pattern.startswith("refs/") else [pattern, f"refs/heads/{pattern}"]
        else:
            ref_patterns = ["refs/heads", "refs/remotes"]

        fmt = "%(refname)%00%(refname:short)%00%(objecttype)%00%(objectname)%00%(committerdate:unix)%00%(symref)"
        proc = _run_git(root, ["for-each-ref", f"--format={fmt}", *ref_patterns])
        if proc.returncode != 0:
            raise GitOpError(f"git for-each-ref failed: {_decode_err(proc)}")

        for raw_line in proc.stdout.decode("utf-8", errors="strict").splitlines():
            if not raw_line:
                continue
            parts = raw_line.split("\x00")
            if len(parts) != 6:
                raise GitOpError(f"unexpected for-each-ref record: {raw_line!r}")
            full_ref, short_ref, obj_type, obj_sha, ts_raw, symref = parts
            if symref or full_ref.endswith("/HEAD"):
                continue
            if obj_type != "commit":
                continue
            committed_at = int(ts_raw) if ts_raw else 0
            candidates.append(
                BranchRef(
                    name=_short_ref_name(full_ref, short_ref),
                    ref=full_ref,
                    sha=obj_sha,
                    committed_at=committed_at,
                )
            )

    # Prefer local refs/heads over remotes, then lexicographical ref order for deterministic SHA dedup.
    candidates.sort(key=lambda item: (0 if item.ref.startswith("refs/heads/") else 1, item.ref))

    seen_shas: set[str] = set()
    discovered: list[BranchRef] = []
    for candidate in candidates:
        if candidate.sha in seen_shas:
            continue
        seen_shas.add(candidate.sha)
        if _is_ancestor(root, candidate.sha, base_sha):
            continue
        discovered.append(candidate)

    discovered.sort(key=lambda item: (item.committed_at, item.name, item.ref))
    return base_sha, discovered


def merge_base(root: Path, a: str, b: str) -> str:
    """Return the merge-base commit SHA of `a` and `b`, or raise `GitOpError`."""
    proc = _run_git(root, ["merge-base", "--", a, b])
    if proc.returncode != 0:
        raise GitOpError(f"git merge-base failed for {a!r} and {b!r}: {_decode_err(proc)}")
    out = proc.stdout.decode("ascii").strip()
    if not out:
        raise GitOpError(f"empty merge-base output for {a!r} and {b!r}")
    return out


def changed_paths(root: Path, base_sha: str, head_sha: str) -> list[str]:
    """Return sorted POSIX-normalized changed file paths between `base_sha` and `head_sha`."""
    proc = _run_git(
        root,
        [
            "-c",
            "core.quotePath=false",
            "-c",
            "diff.renames=false",
            "diff",
            "--no-renames",
            "--name-only",
            "-z",
            base_sha,
            head_sha,
        ],
    )
    if proc.returncode != 0:
        raise GitOpError(f"git diff --name-only failed for {base_sha}..{head_sha}: {_decode_err(proc)}")
    paths = [
        normalize_posix_path(raw.decode("utf-8"))
        for raw in proc.stdout.split(b"\x00")
        if raw
    ]
    return sorted(paths)


def changed_lines(root: Path, base_sha: str, head_sha: str) -> dict[str, frozenset[int]]:
    """Each changed file's head-side lines that `base_sha..head_sha` added or edited (one `git diff -U0`).

    A file with no such line (deleted, binary, or only lines removed) is absent. Paths are POSIX-normalized, as
    `changed_paths` gives them; a name git quotes (a tab, quote or newline in it) is left out, so its references
    count as unchanged. The diff options are pinned (no context between hunks, a fixed algorithm and prefixes, no
    external tools) so the user's git config cannot change the lines, and each hunk body is walked line by line, so
    file content that looks like a header is never read as one. Lines are counted as git counts them (by newline)."""
    proc = _run_git(
        root,
        ["-c", "core.quotePath=false", "-c", "diff.renames=false", "diff", "--no-renames", "--no-color",
         "--no-ext-diff", "--no-textconv", "-U0", "--inter-hunk-context=0", "--diff-algorithm=myers",
         "--indent-heuristic", "--src-prefix=a/", "--dst-prefix=b/", base_sha, head_sha],
    )
    if proc.returncode != 0:
        raise GitOpError(f"git diff -U0 failed for {base_sha}..{head_sha}: {_decode_err(proc)}")
    out: dict[str, set[int]] = {}
    current: str | None = None
    old_left = new_left = new_line = 0  # what is still to read in the current hunk body
    lines = proc.stdout.split(b"\n")
    i = 0
    while i < len(lines):
        raw = lines[i]
        i += 1
        if old_left > 0 or new_left > 0:  # inside a hunk body: content, never a header
            tag = raw[:1]
            if tag == b"+":
                if current is not None:
                    out.setdefault(current, set()).add(new_line)
                new_line += 1
                new_left -= 1
            elif tag == b"-":
                old_left -= 1
            elif tag == b" ":
                new_line += 1
                old_left -= 1
                new_left -= 1
            continue  # `\ No newline at end of file` names no line
        if raw.startswith(b"--- ") and i < len(lines) and lines[i].startswith(b"+++ "):
            name = lines[i][4:].decode("utf-8", errors="replace").removesuffix("\t")  # git tabs a name with spaces
            current = normalize_posix_path(name[2:]) if name.startswith("b/") else None
            i += 1
        elif raw.startswith(b"@@ "):
            parts = raw.split(b" ")
            _, _, o_count = parts[1][1:].partition(b",")
            n_start, _, n_count = parts[2][1:].partition(b",")
            old_left = int(o_count) if o_count else 1
            new_left = int(n_count) if n_count else 1
            new_line = int(n_start)
    return {path: frozenset(found) for path, found in out.items() if found}


def list_tree_paths(root: Path, sha: str) -> list[str]:
    """Return every blob path at `sha` (POSIX, sorted) without reading file contents."""
    proc = _run_git(
        root,
        ["-c", "core.quotePath=false", "ls-tree", "-r", "-z", "--name-only", sha],
    )
    if proc.returncode != 0:
        raise GitOpError(f"git ls-tree failed for {sha!r}: {_decode_err(proc)}")
    return sorted(
        normalize_posix_path(raw.decode("utf-8"))
        for raw in proc.stdout.split(b"\x00")
        if raw
    )


def read_blobs(root: Path, sha: str, paths: Sequence[str] | None = None) -> dict[str, bytes]:
    """Read file blobs at `sha` using a single `git cat-file --batch` subprocess."""
    ls_proc = _run_git(root, ["-c", "core.quotePath=false", "ls-tree", "-r", "-z", sha])
    if ls_proc.returncode != 0:
        raise GitOpError(f"git ls-tree failed for {sha!r}: {_decode_err(ls_proc)}")

    wanted = {normalize_posix_path(p) for p in paths} if paths is not None else None
    if wanted is not None and not wanted:
        return {}

    selected: list[tuple[str, str]] = []
    for entry in ls_proc.stdout.split(b"\x00"):
        if not entry:
            continue
        meta, sep, raw_path = entry.partition(b"\t")
        if not sep:
            raise GitOpError(f"unexpected ls-tree entry: {entry!r}")
        meta_parts = meta.decode("ascii").split(" ")
        if len(meta_parts) != 3:
            raise GitOpError(f"unexpected ls-tree metadata: {meta!r}")
        _mode, obj_type, blob_sha = meta_parts
        if obj_type != "blob":
            continue
        posix_path = normalize_posix_path(raw_path.decode("utf-8"))
        if wanted is not None and posix_path not in wanted:
            continue
        selected.append((posix_path, blob_sha))

    if not selected:
        return {}

    unique_shas = list(dict.fromkeys(blob_sha for _, blob_sha in selected))
    batch_input = ("\n".join(unique_shas) + "\n").encode("ascii")
    cat_proc = _run_git(root, ["cat-file", "--batch"], input_bytes=batch_input)
    if cat_proc.returncode != 0:
        raise GitOpError(f"git cat-file --batch failed: {_decode_err(cat_proc)}")

    raw_out = cat_proc.stdout
    pos = 0
    blobs_by_sha: dict[str, bytes] = {}
    for expected_sha in unique_shas:
        nl = raw_out.find(b"\n", pos)
        if nl == -1:
            raise GitOpError(f"truncated cat-file --batch header for {expected_sha}")
        header = raw_out[pos:nl].decode("ascii")
        parts = header.split(" ")
        if len(parts) != 3 or parts[1] == "missing":
            raise GitOpError(f"unexpected cat-file --batch header {header!r}")
        obj_sha, _obj_type, size_str = parts
        size = int(size_str)
        pos = nl + 1
        end = pos + size
        if end > len(raw_out):
            raise GitOpError(f"truncated cat-file --batch payload for {obj_sha}")
        blobs_by_sha[obj_sha] = raw_out[pos:end]
        pos = end
        if raw_out[pos : pos + 1] != b"\n":
            raise GitOpError(f"missing trailing newline after cat-file blob {obj_sha}")
        pos += 1

    return {posix_path: blobs_by_sha[blob_sha] for posix_path, blob_sha in selected}


_CONFLICT_FILES_SHOWN = 10


def _extract_conflict_summary(stdout_bytes: bytes, stderr_bytes: bytes) -> str:
    """The conflicting paths, comma-separated (`merge-tree -z --name-only --no-messages` prints the tree oid, then each
    conflicted path once, every record NUL-terminated and unquoted). Plain words for a repair ticket, not git's stage
    listing (2026-12-21)."""
    records = stdout_bytes.decode("utf-8", errors="replace").split("\0")
    if records and _HEX_OID_RE.match(records[0].strip()):
        records = records[1:]
    paths = sorted({r for r in records if r})
    if paths:
        shown = ", ".join(paths[:_CONFLICT_FILES_SHOWN])
        more = len(paths) - _CONFLICT_FILES_SHOWN
        return shown + (f" and {more} more" if more > 0 else "")
    err_text = stderr_bytes.decode("utf-8", errors="replace").strip()
    return err_text or "a file git did not name"


def speculative_merge(
    root: Path,
    base_sha: str,
    branch_shas: Sequence[str],
    message: str = "rung speculative merge",
) -> tuple[str | None, str | None]:
    """Chain in-memory `merge-tree --write-tree` + `commit-tree` without touching refs or working tree."""
    if not branch_shas:
        return base_sha, None

    commit_env = {
        "GIT_AUTHOR_NAME": os.environ.get("GIT_AUTHOR_NAME") or "Rung",
        "GIT_AUTHOR_EMAIL": os.environ.get("GIT_AUTHOR_EMAIL") or "rung@local",
        "GIT_COMMITTER_NAME": os.environ.get("GIT_COMMITTER_NAME") or "Rung",
        "GIT_COMMITTER_EMAIL": os.environ.get("GIT_COMMITTER_EMAIL") or "rung@local",
    }

    current = base_sha
    for b_sha in branch_shas:
        merge_proc = _run_git(
            root,
            ["-c", "core.quotePath=false", "merge-tree", "--write-tree", "-z", "--name-only", "--no-messages",
             current, b_sha],
        )
        if merge_proc.returncode == 1:
            return None, _extract_conflict_summary(merge_proc.stdout, merge_proc.stderr)
        if merge_proc.returncode != 0:
            raise GitOpError(
                f"git merge-tree failed for {current} + {b_sha} (exit {merge_proc.returncode}): "
                f"{_decode_err(merge_proc)}"
            )
        tree_sha = merge_proc.stdout.decode("utf-8", errors="replace").split("\0")[0].strip()  # -z: "<oid>\0"
        if not tree_sha:
            raise GitOpError(f"git merge-tree produced empty output for {current} + {b_sha}")

        commit_proc = _run_git(
            root,
            ["-c", "commit.gpgsign=false", "commit-tree", tree_sha, "-p", current, "-p", b_sha, "-m", message],
            env=commit_env,
        )
        if commit_proc.returncode != 0:
            raise GitOpError(f"git commit-tree failed: {_decode_err(commit_proc)}")
        current = commit_proc.stdout.decode("ascii").strip()

    return current, None


@contextmanager
def _scratch_worktree_cm(root: Path, commit_sha: str) -> Iterator[Path]:
    staging = Path(tempfile.mkdtemp(prefix="rung-wt-"))
    dest = staging / "worktree"
    try:
        proc = _run_git(root, ["worktree", "add", "--detach", str(dest), commit_sha])
        if proc.returncode != 0:
            raise GitOpError(f"git worktree add failed for {commit_sha}: {_decode_err(proc)}")
        yield dest
    finally:
        _run_git(root, ["worktree", "remove", "--force", str(dest)])
        shutil.rmtree(staging, ignore_errors=True)
        _run_git(root, ["worktree", "prune"])


def scratch_worktree(root: Path, commit_sha: str) -> AbstractContextManager[Path]:
    """Create a temporary detached worktree outside `root` and always clean it up on exit."""
    return _scratch_worktree_cm(root, commit_sha)


def cas_advance(root: Path, ref: str, new_sha: str, old_sha: str) -> bool:
    """Atomically advance `ref` from `old_sha` to `new_sha` via compare-and-swap."""
    full_ref = ref if ref.startswith("refs/") else f"refs/heads/{ref}"
    proc = _run_git(root, ["update-ref", full_ref, new_sha, old_sha])
    if proc.returncode == 0:
        return True
    err = _decode_err(proc)
    if "cannot lock ref" in err or "but expected" in err or "reference already exists" in err:
        return False
    raise GitOpError(f"git update-ref failed for {full_ref}: {err}")
