"""Composite semantic adapter: runs the TypeScript, Python, Go and Rust adapters only for the languages a commit has.

Guarantees:
- A pure Python repo never resolves the TypeScript package (`typescript` is never imported or located).
- A pure TypeScript repo never resolves Pyright.
- A repo without `.go` files never resolves the Go toolchain; a pure Go repo needs neither Node nor Pyright.
- A repo without `.rs` files never resolves `rust-analyzer`. A commit with `.rs` files and TypeScript, Python or Go
  files beside them, on a host where `rust-analyzer` is not found (nothing configured: no `rust_analyzer_bin`, no
  `$RUNG_RUST_ANALYZER`), skips the Rust files with a warning (`warnings`) and analyses the rest; the env hash then
  carries an `rs=skipped` part, so skipped and analysed IR never share a cache key. A pure Rust commit, or a
  configured `rust-analyzer` that does not work, still fails loud, and so does a session crash or timeout.
- Python needs Pyright and Pyright runs on Node, so a commit with `.py` files needs Pyright (and Node).
  Missing tooling for a language a commit contains raises `AdapterUnavailable` (fail loud, exit 2).
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rung.factory.adapters import AdapterUnavailable
from rung.factory.adapters.go import GoAdapter, _is_go_source
from rung.factory.adapters.python import PythonAdapter, _is_py_source
from rung.factory.adapters.rust import RustAdapter, _is_rs_source
from rung.factory.adapters.rust_analyzer_lsp import resolve_rust_analyzer
from rung.factory.adapters.typescript import TypeScriptAdapter, _is_extract_target
from rung.factory.canon import enc, normalize_posix_path, sha
from rung.factory.git_ops import list_tree_paths
from rung.factory.ir import SCHEMA_VERSION, CommitGraph, FileFacts


class AdapterPathCollision(AdapterUnavailable):
    """Two child adapters reported the same repository path for one commit (fail closed)."""


RUST_SKIPPED_ENV = "skipped"  # the `rs` env-hash part of a commit whose Rust files were skipped


def _combined_env_hash(parts: Sequence[tuple[str, str]]) -> str:
    """Combine per-language environment hashes into one canonical fingerprint (sorted for determinism)."""
    return sha(enc("env-multi/1", *sorted(f"{name}={h}" for name, h in parts)))


class CompositeAdapter:
    """Auto-detecting multi-language `SemanticAdapter` over the TypeScript, Python, Go and Rust adapters."""

    def __init__(
        self,
        repo_root: Path,
        *,
        ts_lib: Path | None = None,
        node_bin: str = "node",
        pyright_bin: str | None = None,
        go_bin: str | None = None,
        rust_analyzer_bin: str | None = None,
    ) -> None:
        self._repo_root = repo_root.resolve()
        self._ts_lib = ts_lib
        self._node_bin = node_bin
        self._pyright_bin = pyright_bin
        self._go_bin = go_bin
        self._rust_analyzer_bin = rust_analyzer_bin
        self._ts: TypeScriptAdapter | None = None
        self._py: PythonAdapter | None = None
        self._go: GoAdapter | None = None
        self._rs: RustAdapter | None = None
        self._langs_cache: dict[str, tuple[bool, bool, bool, bool]] = {}
        self._env_hash_cache: dict[str, str] = {}
        # None: not probed yet; "": rust-analyzer usable (or explicitly configured); else the skip warning.
        self._rs_skip: str | None = None
        self._warnings: dict[str, None] = {}

    @property
    def warnings(self) -> list[str]:
        """Notes for the user about what this adapter left out (each once, in first-seen order)."""
        return list(self._warnings)

    def __enter__(self) -> CompositeAdapter:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _ts_child(self) -> TypeScriptAdapter:
        """Create the TypeScript child on first use only (no TypeScript resolution happens here)."""
        if self._ts is None:
            self._ts = TypeScriptAdapter(self._repo_root, ts_lib=self._ts_lib, node_bin=self._node_bin)
        return self._ts

    def _py_child(self) -> PythonAdapter:
        """Create the Python child on first use only (Pyright is resolved at first extraction)."""
        if self._py is None:
            self._py = PythonAdapter(self._repo_root, pyright_bin=self._pyright_bin)
        return self._py

    def _go_child(self) -> GoAdapter:
        """Create the Go child on first use only (the Go toolchain is resolved at first extraction)."""
        if self._go is None:
            self._go = GoAdapter(self._repo_root, go_bin=self._go_bin)
        return self._go

    def _rs_child(self) -> RustAdapter:
        """Create the Rust child on first use only (`rust-analyzer` is resolved at first env hash or extraction)."""
        if self._rs is None:
            self._rs = RustAdapter(self._repo_root, rust_analyzer_bin=self._rust_analyzer_bin)
        return self._rs

    def _rust_skip_reason(self) -> str:
        """Empty when Rust can be analysed (or a configured rust-analyzer must be tried, and fail loud); otherwise the
        warning for skipping Rust files: no rust-analyzer was configured and none was found or usable."""
        if self._rs_skip is None:
            configured = self._rust_analyzer_bin is not None or bool(os.environ.get("RUNG_RUST_ANALYZER", "").strip())
            self._rs_skip = ""
            if not configured:
                try:
                    resolve_rust_analyzer(None)
                except AdapterUnavailable as exc:
                    state = "not found" if "not found" in str(exc) else "not usable"
                    self._rs_skip = (
                        f"Rust files skipped: rust-analyzer {state} (install with `rustup component add "
                        "rust-analyzer`, or set $RUNG_RUST_ANALYZER)"
                    )
        return self._rs_skip

    def _rust_mode(self, langs: tuple[bool, bool, bool, bool]) -> str:
        """`analyse`, `skip` (warning recorded) or `none` for a commit's languages. A pure Rust commit never skips:
        with nothing else to analyse, the Rust child runs and fails loud."""
        has_ts, has_py, has_go, has_rs = langs
        if not has_rs:
            return "none"
        reason = self._rust_skip_reason()
        if reason and (has_ts or has_py or has_go):
            self._warnings.setdefault(reason, None)
            return "skip"
        return "analyse"

    def _adopt_root(self, repo_root: Path) -> None:
        resolved = repo_root.resolve()
        if resolved != self._repo_root:
            self.close()
            self._repo_root = resolved
            self._langs_cache.clear()
            self._env_hash_cache.clear()
            self._rs_skip = None

    def _active_languages(self, commit_sha: str) -> tuple[bool, bool, bool, bool]:
        """Return `(has_ts, has_py, has_go, has_rs)` from the commit's tree paths, without reading blobs."""
        cached = self._langs_cache.get(commit_sha)
        if cached is not None:
            return cached
        paths = list_tree_paths(self._repo_root, commit_sha)
        has_ts = any(_is_extract_target(p) for p in paths)
        has_py = any(_is_py_source(p) for p in paths)
        has_go = any(_is_go_source(p) for p in paths)
        has_rs = any(_is_rs_source(p) for p in paths)
        result = (has_ts, has_py, has_go, has_rs)
        self._langs_cache[commit_sha] = result
        return result

    def env_hash(self, repo_root: Path, commit_sha: str) -> str:
        """Combined fingerprint over the child adapters that this commit activates."""
        self._adopt_root(repo_root)
        cached = self._env_hash_cache.get(commit_sha)
        if cached is not None:
            return cached
        langs = self._active_languages(commit_sha)
        has_ts, has_py, has_go, _has_rs = langs
        rs_mode = self._rust_mode(langs)
        parts: list[tuple[str, str]] = []
        if has_ts:
            parts.append(("ts", self._ts_child().env_hash(self._repo_root, commit_sha)))
        if has_py:
            parts.append(("py", self._py_child().env_hash(self._repo_root, commit_sha)))
        if has_go:
            parts.append(("go", self._go_child().env_hash(self._repo_root, commit_sha)))
        if rs_mode == "analyse":
            parts.append(("rs", self._rs_child().env_hash(self._repo_root, commit_sha)))
        elif rs_mode == "skip":
            parts.append(("rs", RUST_SKIPPED_ENV))
        result = _combined_env_hash(parts)
        self._env_hash_cache[commit_sha] = result
        return result

    def extract(
        self,
        repo_root: Path,
        commit_sha: str,
        paths: Sequence[str] | None = None,
    ) -> CommitGraph:
        """Extract the active child graphs for `commit_sha` and merge them into one `CommitGraph`."""
        self._adopt_root(repo_root)
        langs = self._active_languages(commit_sha)
        has_ts, has_py, has_go, _has_rs = langs
        rs_mode = self._rust_mode(langs)

        env_parts: list[tuple[str, str]] = [("rs", RUST_SKIPPED_ENV)] if rs_mode == "skip" else []
        merged: dict[str, FileFacts] = {}
        owners: dict[str, str] = {}

        children: list[tuple[str, TypeScriptAdapter | PythonAdapter | GoAdapter | RustAdapter]] = []
        if has_ts:
            children.append(("ts", self._ts_child()))
        if has_py:
            children.append(("py", self._py_child()))
        if has_go:
            children.append(("go", self._go_child()))
        if rs_mode == "analyse":
            children.append(("rs", self._rs_child()))

        for label, child in children:
            graph: CommitGraph = child.extract(self._repo_root, commit_sha, paths)
            env_parts.append((label, graph.env_hash))
            for path, facts in graph.files.items():
                norm = normalize_posix_path(path)
                if norm in merged:
                    raise AdapterPathCollision(
                        f"path {norm} was reported by both the {owners[norm]} and {label} adapters "
                        f"at {commit_sha[:12]}; refusing to merge"
                    )
                merged[norm] = facts
                owners[norm] = label

        return CommitGraph(
            commit_sha=commit_sha,
            env_hash=_combined_env_hash(env_parts),
            adapter="composite",
            schema_version=SCHEMA_VERSION,
            files=merged,
        )

    def typecheck(
        self, repo_root: Path, commit_sha: str, paths: Sequence[str] | None = None
    ) -> dict[str, list[dict[str, Any]]]:
        """Compiler diagnostics for the files a child adapter can type-check (TypeScript today); every checkable
        file when `paths` is None. Files no child checks are omitted: a missing key means "not checked"."""
        self._adopt_root(repo_root)
        ts_paths = None if paths is None else [p for p in paths if _is_extract_target(normalize_posix_path(p))]
        if ts_paths is not None and not ts_paths:
            return {}
        has_ts = self._active_languages(commit_sha)[0]
        if not has_ts:
            return {}
        return self._ts_child().typecheck(self._repo_root, commit_sha, ts_paths)

    def close(self) -> None:
        """Close every child adapter that was actually created."""
        if self._ts is not None:
            self._ts.close()
            self._ts = None
        if self._py is not None:
            self._py.close()
            self._py = None
        if self._go is not None:
            self._go.close()
            self._go = None
        if self._rs is not None:
            self._rs.close()
            self._rs = None


__all__ = ["RUST_SKIPPED_ENV", "AdapterPathCollision", "CompositeAdapter"]
