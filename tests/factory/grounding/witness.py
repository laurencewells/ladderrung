"""Two-speed witness verifier: proves clean git merge + real test ground truth."""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import stat
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from rung.factory.adapters.rust_analyzer_lsp import resolve_cargo
from rung.factory.cache import default_cache_dir
from rung.factory.git_ops import GitOpError, git_environment, rev_parse
from tests.factory.grounding.schema import (
    WITNESS_SCHEMA_VERSION,
    OracleCase,
    StackOracle,
    WitnessCaseRecord,
    WitnessSummary,
    file_sha256,
    load_stack_oracle,
    save_witness_summary,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_GROUNDING_ROOT = _REPO_ROOT / "tests" / "fixtures" / "grounding"

CommandRunner = Callable[[Sequence[str], Path, Mapping[str, str]], subprocess.CompletedProcess[str]]


def _rmtree(path: Path) -> None:
    def _handle_readonly(func: Callable[[str], Any], target: str, _exc: BaseException) -> None:
        os.chmod(target, stat.S_IWRITE)
        func(target)

    shutil.rmtree(path, onexc=_handle_readonly)


def _git_env() -> dict[str, str]:
    env = git_environment()
    env.setdefault("GIT_AUTHOR_NAME", "Rung Witness")
    env.setdefault("GIT_AUTHOR_EMAIL", "witness@rung.local")
    env.setdefault("GIT_COMMITTER_NAME", "Rung Witness")
    env.setdefault("GIT_COMMITTER_EMAIL", "witness@rung.local")
    return env


def _run_git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_git_env(),
    )


def _link_dir(src: Path, dst: Path) -> None:
    if os.name == "nt":
        try:
            dst.symlink_to(src, target_is_directory=True)
            return
        except OSError:
            import _winapi

            create_junction = getattr(_winapi, "CreateJunction", None)
            if create_junction is not None:
                create_junction(str(src), str(dst))
                return
            subprocess.run(["cmd", "/c", "mklink", "/J", str(dst), str(src)], check=True, capture_output=True)
            return
    dst.symlink_to(src, target_is_directory=True)


def _unlink_dir(dst: Path) -> None:
    is_junction = hasattr(dst, "is_junction") and dst.is_junction()
    if not dst.exists() and not dst.is_symlink() and not is_junction:
        return
    if dst.is_symlink():
        dst.unlink()
    elif is_junction:
        dst.rmdir()


def _prepare_witness_repo(stack_dir: Path, oracle: StackOracle, stack_wt_root: Path) -> Path:
    bundle_path = stack_dir / "application.bundle"
    if not bundle_path.is_file():
        raise FileNotFoundError(f"missing bundle for stack {oracle.stack}: {bundle_path}")

    if stack_wt_root.exists():
        # Unlink any leftover junctions before wiping scratch worktrees so deps_root is never touched.
        for child in stack_wt_root.rglob("node_modules"):
            _unlink_dir(child)
        _rmtree(stack_wt_root)
    stack_wt_root.mkdir(parents=True, exist_ok=True)

    repo_dir = stack_wt_root / "repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    init_proc = subprocess.run(
        ["git", "init", "-q", "-b", "main", str(repo_dir)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_git_env(),
    )
    if init_proc.returncode != 0:
        raise GitOpError(f"git init failed in {repo_dir}: {init_proc.stderr.strip()}")

    fetch_proc = _run_git(
        repo_dir, "fetch", "-q", "--update-head-ok", str(bundle_path), "refs/heads/*:refs/heads/*"
    )
    if fetch_proc.returncode != 0:
        raise GitOpError(f"git fetch from {bundle_path} failed: {fetch_proc.stderr.strip()}")

    co_proc = _run_git(repo_dir, "checkout", "-q", "-f", "main")
    if co_proc.returncode != 0:
        raise GitOpError(f"git checkout main failed: {co_proc.stderr.strip()}")

    actual_base = rev_parse(repo_dir, "main")
    if actual_base != oracle.base_sha:
        raise GitOpError(f"bundle main SHA {actual_base} != oracle.base_sha {oracle.base_sha}")
    return repo_dir


@contextlib.contextmanager
def _checkout_worktree(repo_dir: Path, wt_dir: Path, sha: str) -> Iterator[Path]:
    if wt_dir.exists():
        for child in wt_dir.rglob("node_modules"):
            _unlink_dir(child)
        _rmtree(wt_dir)
    proc = _run_git(repo_dir, "worktree", "add", "--detach", str(wt_dir), sha)
    if proc.returncode != 0:
        raise GitOpError(f"git worktree add failed for {sha}: {proc.stderr.strip()}")
    try:
        yield wt_dir
    finally:
        for child in wt_dir.rglob("node_modules"):
            _unlink_dir(child)
        _run_git(repo_dir, "worktree", "remove", "--force", str(wt_dir))
        if wt_dir.exists():
            _rmtree(wt_dir)
        _run_git(repo_dir, "worktree", "prune")


def _prepare_stack_env(
    stack: str,
    worktree: Path,
    deps_root: Path,
    *,
    link_deps: bool,
) -> tuple[Path, dict[str, str], list[Path]]:
    deps_dir = deps_root / stack
    env = dict(os.environ)
    created_links: list[Path] = []

    if stack == "ts-react":
        test_cwd = (
            worktree / "apps" / "react-vite"
            if (worktree / "apps" / "react-vite" / "package.json").is_file()
            else worktree
        )
        env_example = test_cwd / ".env.example"
        if env_example.is_file():
            for raw_line in env_example.read_text(encoding="utf-8").splitlines():
                stripped = raw_line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                key, value = stripped.split("=", 1)
                env.setdefault(key.strip(), value.strip())
        if link_deps:
            src_nm = deps_dir / "node_modules"
            dst_nm = test_cwd / "node_modules"
            if src_nm.is_dir() and not dst_nm.exists():
                _link_dir(src_nm, dst_nm)
                created_links.append(dst_nm)
            root_nm = deps_dir / "root_node_modules"
            if test_cwd != worktree and root_nm.is_dir() and not (worktree / "node_modules").exists():
                _link_dir(root_nm, worktree / "node_modules")
                created_links.append(worktree / "node_modules")
        return test_cwd, env, created_links

    if stack == "ts-express":
        if link_deps:
            src_nm = deps_dir / "node_modules"
            dst_nm = worktree / "node_modules"
            if src_nm.is_dir() and not dst_nm.exists():
                _link_dir(src_nm, dst_nm)
                created_links.append(dst_nm)
        return worktree, env, created_links

    if stack == "go-gin":
        env["GOWORK"] = "off"
        env["GOTOOLCHAIN"] = "local"
        if (deps_dir / "gomodcache").is_dir():
            env["GOMODCACHE"] = str(deps_dir / "gomodcache")
        if (deps_dir / "gocache").is_dir():
            env["GOCACHE"] = str(deps_dir / "gocache")
        return worktree, env, created_links

    if stack == "rust-axum":
        env["CARGO_TARGET_DIR"] = str(deps_dir / "target")
        # The witnesses call a real loopback server with reqwest, which honours proxy variables. Exempt loopback
        # (keeping any proxy for cargo's own registry traffic) so a configured proxy never sees those requests.
        for key in ("NO_PROXY", "no_proxy"):
            existing = [part.strip() for part in env.get(key, "").split(",") if part.strip()]
            env[key] = ",".join([*existing, *(h for h in ("127.0.0.1", "localhost") if h not in existing)])
        return worktree, env, created_links

    if stack == "py-fastapi":
        test_cwd = (
            worktree / "backend"
            if (worktree / "backend" / "pyproject.toml").is_file()
            else worktree
        )
        return test_cwd, env, created_links

    return worktree, env, created_links


def _find_vitest_mjs(test_cwd: Path, worktree: Path) -> Path | None:
    for base in (test_cwd, worktree):
        candidate = base / "node_modules" / "vitest" / "vitest.mjs"
        if candidate.is_file():
            return candidate
    return None


def _build_test_command(stack: str, test_cwd: Path, worktree: Path, witness_test: str, deps_root: Path) -> list[str]:
    if stack in ("ts-react", "ts-express"):
        vitest_mjs = _find_vitest_mjs(test_cwd, worktree)
        if vitest_mjs is not None:
            node_bin = shutil.which("node") or "node"
            return [node_bin, str(vitest_mjs), "run", witness_test]
        if stack == "ts-react":
            npx_bin = shutil.which("npx") or "npx"
            return [npx_bin, "vitest", "run", witness_test]
        npm_bin = shutil.which("npm") or "npm"
        return [npm_bin, "test", "--", witness_test]

    if stack == "go-gin":
        go_bin = os.environ.get("RUNG_GO", "").strip() or shutil.which("go") or "go"
        if "::" in witness_test:
            pkg, regex = witness_test.split("::", 1)
            return [go_bin, "test", "-count=1", "-run", regex, pkg]
        return [go_bin, "test", "-count=1", "-run", witness_test, "./..."]

    if stack == "rust-axum":
        cargo = resolve_cargo()
        cargo_bin = str(cargo) if cargo is not None else "cargo"
        if "::" in witness_test:
            target, name = witness_test.split("::", 1)
            if target == "lib":
                return [cargo_bin, "test", "--lib", name, "--", "--exact"]
            return [cargo_bin, "test", "--test", target, name, "--", "--exact"]
        return [cargo_bin, "test", witness_test, "--", "--exact"]

    if stack == "py-fastapi":
        deps_dir = deps_root / stack
        win_py = deps_dir / ".venv" / "Scripts" / "python.exe"
        posix_py = deps_dir / ".venv" / "bin" / "python"
        py_bin = str(win_py) if win_py.is_file() else str(posix_py) if posix_py.is_file() else sys.executable
        return [py_bin, "-m", "pytest", "-q", witness_test]

    return [sys.executable, "-m", "pytest", "-q", witness_test]


def _default_command_runner(
    cmd: Sequence[str], cwd: Path, env: Mapping[str, str], timeout_s: float
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        cwd=str(cwd),
        env=dict(env),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
    )


def _run_witness_test(
    stack: str,
    worktree: Path,
    witness_test: str,
    deps_root: Path,
    command_runner: CommandRunner | None,
    timeout_s: float,
) -> subprocess.CompletedProcess[str]:
    test_cwd, env, created_links = _prepare_stack_env(
        stack, worktree, deps_root, link_deps=command_runner is None
    )
    try:
        cmd = _build_test_command(stack, test_cwd, worktree, witness_test, deps_root)
        if command_runner is not None:
            return command_runner(cmd, test_cwd, env)
        return _default_command_runner(cmd, test_cwd, env, timeout_s)
    finally:
        for link in reversed(created_links):
            _unlink_dir(link)


def _verify_case(
    oracle: StackOracle,
    case: OracleCase,
    repo_dir: Path,
    stack_wt_root: Path,
    deps_root: Path,
    command_runner: CommandRunner | None,
    timeout_s: float,
) -> WitnessCaseRecord:
    left_sha = rev_parse(repo_dir, f"refs/heads/{case.left}")
    right_sha = rev_parse(repo_dir, f"refs/heads/{case.right}")

    # 1. Left baseline check (when specified)
    left_alone_pass = True
    if case.left_witness_test:
        with _checkout_worktree(repo_dir, stack_wt_root / f"case-{case.id}-left", left_sha) as wt_left:
            res_left = _run_witness_test(
                oracle.stack, wt_left, case.left_witness_test, deps_root, command_runner, timeout_s
            )
            left_alone_pass = res_left.returncode == 0
            if not left_alone_pass:
                raise RuntimeError(
                    f"case {case.id}: left baseline test {case.left_witness_test!r} failed on {case.left} "
                    f"(exit {res_left.returncode}):\n{res_left.stdout}\n{res_left.stderr}"
                )

    # 2. Right alone check: witness_test must pass before merging with left
    with _checkout_worktree(repo_dir, stack_wt_root / f"case-{case.id}-right", right_sha) as wt_right:
        res_right = _run_witness_test(
            oracle.stack, wt_right, case.witness_test, deps_root, command_runner, timeout_s
        )
        right_alone_pass = res_right.returncode == 0
        if not right_alone_pass:
            raise RuntimeError(
                f"case {case.id}: witness_test {case.witness_test!r} failed on {case.right} alone "
                f"(exit {res_right.returncode}):\n{res_right.stdout}\n{res_right.stderr}"
            )

    # 3. Clean git merge check + merged witness check
    with _checkout_worktree(repo_dir, stack_wt_root / f"case-{case.id}-merged", left_sha) as wt_merged:
        merge_proc = _run_git(wt_merged, "-c", "core.hooksPath=/dev/null", "merge", "--no-edit", right_sha)
        if merge_proc.returncode != 0:
            raise RuntimeError(
                f"case {case.id}: git merge --no-edit {case.left} + {case.right} failed with textual "
                f"conflict or git error (exit {merge_proc.returncode}):\n{merge_proc.stdout}\n{merge_proc.stderr}"
            )
        clean_git_merge = True

        res_merged = _run_witness_test(
            oracle.stack, wt_merged, case.witness_test, deps_root, command_runner, timeout_s
        )
        merged_pass = res_merged.returncode == 0

    if case.ground_truth == "breaks_merged" and merged_pass:
        raise RuntimeError(
            f"case {case.id}: ground_truth='breaks_merged' but witness_test {case.witness_test!r} "
            f"PASSED after merging {case.left} + {case.right}"
        )
    if case.ground_truth == "safe_merged" and not merged_pass:
        raise RuntimeError(
            f"case {case.id}: ground_truth='safe_merged' but witness_test {case.witness_test!r} "
            f"FAILED after merging {case.left} + {case.right} (exit {res_merged.returncode}):\n"
            f"{res_merged.stdout}\n{res_merged.stderr}"
        )

    verified = (
        left_alone_pass
        and right_alone_pass
        and clean_git_merge
        and ((not merged_pass) if case.ground_truth == "breaks_merged" else merged_pass)
    )
    return WitnessCaseRecord(
        case_id=case.id,
        category=case.category,
        left=case.left,
        right=case.right,
        ground_truth=case.ground_truth,
        left_alone_pass=left_alone_pass,
        right_alone_pass=right_alone_pass,
        clean_git_merge=clean_git_merge,
        merged_pass=merged_pass,
        verified=verified,
        witness_test=case.witness_test,
    )


def verify_stack_witnesses(
    stack_dir: Path,
    *,
    deps_root: Path | None = None,
    worktree_root: Path | None = None,
    write_summary: bool = True,
    strict_matrix: bool = True,
    command_runner: CommandRunner | None = None,
    timeout_s: float = 120.0,
) -> WitnessSummary:
    """Verify every case in `<stack_dir>/oracle.json` via clean git merge and real test runs."""
    oracle = load_stack_oracle(stack_dir, strict_matrix=strict_matrix)
    resolved_deps_root = deps_root if deps_root is not None else default_cache_dir() / "grounding-deps"
    resolved_wt_root = (
        worktree_root if worktree_root is not None else default_cache_dir() / "grounding-witness-worktrees"
    )
    stack_wt_root = resolved_wt_root / oracle.stack
    repo_dir = _prepare_witness_repo(stack_dir, oracle, stack_wt_root)

    records: list[WitnessCaseRecord] = []
    try:
        for case in oracle.cases:
            records.append(
                _verify_case(
                    oracle,
                    case,
                    repo_dir,
                    stack_wt_root,
                    resolved_deps_root,
                    command_runner,
                    timeout_s,
                )
            )
    finally:
        _run_git(repo_dir, "worktree", "prune")

    summary = WitnessSummary(
        schema_version=WITNESS_SCHEMA_VERSION,
        stack=oracle.stack,
        base_sha=oracle.base_sha,
        oracle_sha256=file_sha256(stack_dir / "oracle.json"),
        bundle_sha256=file_sha256(stack_dir / "application.bundle"),
        generated_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        cases=tuple(records),
    )
    if write_summary:
        save_witness_summary(stack_dir, summary)
    return summary


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tests.factory.grounding.witness",
        description="Verify grounding fixture witnesses via clean git merge and real test execution.",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="Verify all stacks under --root.")
    group.add_argument("--stack", action="append", default=None, help="Stack name to verify (repeatable).")
    parser.add_argument("--root", type=Path, default=_DEFAULT_GROUNDING_ROOT, help="Grounding fixtures root.")
    parser.add_argument("--deps-dir", type=Path, default=None, help="External per-stack dependencies directory.")
    parser.add_argument("--worktree-dir", type=Path, default=None, help="External scratch worktree root.")
    parser.add_argument("--timeout", type=float, default=120.0, metavar="SECONDS",
                        help="Limit for one test run (default 120; a first Rust or Go build needs more).")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    ns = parser.parse_args(list(argv) if argv is not None else None)
    if ns.all:
        stack_dirs = sorted(
            (p for p in ns.root.iterdir() if p.is_dir() and (p / "oracle.json").is_file()),
            key=lambda p: p.name,
        )
        if not stack_dirs:
            print(f"witness: no stacks found under {ns.root}", file=sys.stderr)
            return 2
    else:
        stack_dirs = [ns.root / name for name in ns.stack]
        for s_dir in stack_dirs:
            if not (s_dir / "oracle.json").is_file():
                print(f"witness: oracle not found: {s_dir / 'oracle.json'}", file=sys.stderr)
                return 2

    for s_dir in stack_dirs:
        summary = verify_stack_witnesses(
            s_dir,
            deps_root=ns.deps_dir,
            worktree_root=ns.worktree_dir,
            timeout_s=ns.timeout,
        )
        summary_path = s_dir / "witnesses" / "summary.json"
        print(f"witness [{summary.stack}]: verified {len(summary.cases)} case(s) -> {summary_path}")
    return 0


__all__ = [
    "CommandRunner",
    "main",
    "verify_stack_witnesses",
]

if __name__ == "__main__":
    raise SystemExit(main())
