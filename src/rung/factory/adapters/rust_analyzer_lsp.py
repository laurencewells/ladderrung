"""Warm offline-capable `rust-analyzer` LSP session and scratch workspace helpers.

Resolution is delegated to `rust-analyzer` (principle 3): Tree-sitter finds candidate Rust
symbol and call sites, while this module manages an external scratch tree, offline
`rust-project.json` synthesis when third-party crates are uncached, and a batched JSON-RPC
session over stdio. Never writes cache, `target/`, or `rust-project.json` inside the
analyzed repository (principle 8).
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import tomllib
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import IO, Any
from urllib.parse import unquote, urlparse

from rung.factory.adapters import AdapterUnavailable
from rung.factory.cache import default_cache_dir
from rung.factory.canon import sha

DEFAULT_TIMEOUT_S = 120.0
PER_QUERY_TIMEOUT_S = 0.05
WRITE_TIMEOUT_S = 60.0
PROBE_TIMEOUT_S = 15.0

_RUSTUP_HINT = "rustup component add rust-analyzer"
_CARGO_METADATA_TIMEOUT_S = 30.0
_LIB_TARGET_KINDS = frozenset({"lib", "rlib", "dylib", "cdylib", "staticlib", "proc-macro"})
_TEST_LIKE_KINDS = frozenset({"test", "bench", "example"})

_RA_VERSION_CACHE: dict[tuple[str, int, int], str] = {}
_RUSTC_VERSION_CACHE: dict[tuple[str, int, int], str] = {}
_SYSROOT_CACHE: dict[tuple[str, int, int], tuple[str | None, str | None]] = {}


def _timeout_floor_from_env() -> float:
    raw = os.environ.get("RUNG_RUST_ANALYZER_TIMEOUT_S", "").strip()
    try:
        value = float(raw) if raw else DEFAULT_TIMEOUT_S
    except ValueError:
        return DEFAULT_TIMEOUT_S
    return value if value > 0 else DEFAULT_TIMEOUT_S


def batch_timeout_s(n_queries: int, floor: float | None = None) -> float:
    """Deadline for a batch of `n_queries` LSP requests: `max(floor, 0.05 * n)` seconds."""
    base = floor if floor is not None else _timeout_floor_from_env()
    return max(base, PER_QUERY_TIMEOUT_S * n_queries)


class RustAnalyzerTimeout(TimeoutError):
    """Raised when `rust-analyzer` does not answer or settle within its timeout."""


class _SessionDied(EOFError):
    """Raised when the `rust-analyzer` subprocess closes stdio or exits unexpectedly."""


def utf16_col(line_bytes: bytes, byte_col: int) -> int:
    """Convert a 0-based UTF-8 byte column into a 0-based LSP UTF-16 code-unit offset."""
    prefix = line_bytes[: max(0, byte_col)].decode("utf-8", errors="replace")
    return len(prefix.encode("utf-16-le")) // 2


def _repo_key(path: Path) -> str:
    return sha(str(path.resolve()).encode("utf-8")).split(":", 1)[1][:16]


def _cargo_bin_dir() -> Path:
    return Path.home() / ".cargo" / "bin"


def _exe_name(stem: str) -> str:
    return f"{stem}.exe" if os.name == "nt" else stem


def _resolve_explicit_or_env_bin(value: str) -> Path | None:
    raw = value.strip()
    if not raw:
        return None
    candidate = Path(raw).expanduser()
    if candidate.is_file():
        return candidate.absolute()
    if candidate.name == raw:
        on_path = shutil.which(raw)
        if on_path:
            return Path(on_path)
    return None


def _probe_version(binary: Path, cache: dict[tuple[str, int, int], str]) -> tuple[str | None, str]:
    """Run `<binary> --version`, caching successful first-line outputs by `(path, mtime_ns, size)`."""
    try:
        st = binary.stat()
    except OSError as exc:
        return None, str(exc)
    key = (str(binary), st.st_mtime_ns, st.st_size)
    cached = cache.get(key)
    if cached is not None:
        return cached, ""
    try:
        proc = subprocess.run(
            [str(binary), "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=PROBE_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return None, str(exc)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        return None, f"exit {proc.returncode}: {detail or 'no output'}"
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        return None, "empty `--version` output"
    version = lines[0]
    cache[key] = version
    return version, ""


def _resolve_toolchain_bin(
    stem: str,
    *,
    env_var: str,
    explicit: str | None = None,
) -> tuple[Path | None, str | None]:
    if explicit is not None:
        found = _resolve_explicit_or_env_bin(explicit)
        return found, (f"explicit `{explicit}`" if found is None else None)
    env_val = os.environ.get(env_var, "").strip()
    if env_val:
        found = _resolve_explicit_or_env_bin(env_val)
        return found, (f"`${env_var}` ({env_val})" if found is None else None)
    on_path = shutil.which(stem)
    if on_path:
        return Path(on_path), None
    home_bin = _cargo_bin_dir() / _exe_name(stem)
    if home_bin.is_file():
        return home_bin, None
    return None, f"PATH or {home_bin.parent}"


def resolve_rust_analyzer(explicit: str | None = None) -> tuple[Path, str]:
    """Locate `rust-analyzer` and probe `--version`, rejecting unpopulated `rustup` shims.

    Search order: `explicit`, `$RUNG_RUST_ANALYZER`, `PATH`, then `~/.cargo/bin/rust-analyzer(.exe)`.
    """
    candidate, missing_where = _resolve_toolchain_bin(
        "rust-analyzer",
        env_var="RUNG_RUST_ANALYZER",
        explicit=explicit,
    )
    if candidate is None:
        raise AdapterUnavailable(
            f"rust-analyzer was not found at {missing_where}; "
            f"install via `{_RUSTUP_HINT}` or set `$RUNG_RUST_ANALYZER`."
        )

    version, err = _probe_version(candidate, _RA_VERSION_CACHE)
    if version is None:
        raise AdapterUnavailable(
            f"rust-analyzer at `{candidate}` is unusable ({err}); "
            f"install via `{_RUSTUP_HINT}` or set `$RUNG_RUST_ANALYZER`."
        )
    return candidate, version


def resolve_cargo(explicit: str | None = None) -> Path | None:
    """Locate `cargo`, returning `None` if unavailable.

    Search order: `explicit`, `$RUNG_CARGO`, `PATH`, then `~/.cargo/bin/cargo(.exe)`.
    """
    candidate, _ = _resolve_toolchain_bin("cargo", env_var="RUNG_CARGO", explicit=explicit)
    return candidate


def _resolve_rustc_path() -> Path | None:
    candidate, _ = _resolve_toolchain_bin("rustc", env_var="RUNG_RUSTC")
    return candidate


def resolve_rustc_version() -> str:
    """Return `rustc --version` output, or `'none'` if `rustc` is unavailable."""
    rustc_path = _resolve_rustc_path()
    if rustc_path is None:
        return "none"
    version, _ = _probe_version(rustc_path, _RUSTC_VERSION_CACHE)
    return version if version is not None else "none"


def _resolve_sysroot() -> tuple[str | None, str | None]:
    rustc_path = _resolve_rustc_path()
    if rustc_path is None:
        return None, None
    try:
        st = rustc_path.stat()
    except OSError:
        return None, None
    key = (str(rustc_path), st.st_mtime_ns, st.st_size)
    cached = _SYSROOT_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        proc = subprocess.run(
            [str(rustc_path), "--print", "sysroot"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=PROBE_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None
    if proc.returncode != 0:
        return None, None
    raw = proc.stdout.strip()
    if not raw:
        return None, None
    sysroot_path = Path(raw)
    src_dir = sysroot_path / "lib" / "rustlib" / "src" / "rust" / "library"
    result = (str(sysroot_path), str(src_dir) if src_dir.is_dir() else None)
    _SYSROOT_CACHE[key] = result
    return result


def _normalize_rel_path(rel: str) -> str:
    posix = PurePosixPath(rel.replace("\\", "/")).as_posix()
    if not posix or posix == "." or posix.startswith("/") or ".." in PurePosixPath(posix).parts:
        raise ValueError(f"invalid relative scratch path: {rel!r}")
    if os.name == "nt" and len(posix) >= 2 and posix[1] == ":":
        raise ValueError(f"invalid relative scratch path: {rel!r}")
    return posix


def _prune_empty_parents(directory: Path, *, stop_at: Path) -> None:
    curr = directory
    while curr != stop_at and curr.is_dir():
        try:
            curr.rmdir()
        except OSError:
            break
        curr = curr.parent


class RustScratchTree:
    """External scratch directory for Rust commits, never writing into `repo_root`."""

    def __init__(self, repo_root: Path, *, cache_root: Path | None = None) -> None:
        base = cache_root if cache_root is not None else default_cache_dir()
        self.root = base / "rust-scratch" / _repo_key(repo_root) / uuid.uuid4().hex
        self.root.mkdir(parents=True, exist_ok=True)
        self._files: dict[str, bytes] = {}

    def sync(self, blobs: Mapping[str, bytes]) -> tuple[list[str], list[str], list[str]]:
        """Synchronize `blobs` onto `self.root` by diffing on-disk contents.

        Returns `(added, modified, removed)` as sorted POSIX relative paths.
        """
        self.root.mkdir(parents=True, exist_ok=True)
        normalized = {_normalize_rel_path(path): data for path, data in blobs.items()}

        added: list[str] = []
        modified: list[str] = []
        removed: list[str] = []

        for rel in sorted(self._files.keys() - normalized.keys()):
            target = self.root / rel
            target.unlink(missing_ok=True)
            _prune_empty_parents(target.parent, stop_at=self.root)
            removed.append(rel)

        for rel in sorted(normalized):
            content = normalized[rel]
            target = self.root / rel
            if target.is_file():
                if target.read_bytes() == content:
                    continue
                target.write_bytes(content)
                modified.append(rel)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
                added.append(rel)

        self._files = normalized
        return added, modified, removed

    def close(self) -> None:
        """Delete the per-session scratch directory."""
        shutil.rmtree(self.root, ignore_errors=True)
        self._files.clear()


def _external_target_dir(key_path: Path) -> Path:
    target = default_cache_dir() / "rust-ra-target" / _repo_key(key_path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def _run_cargo_metadata(
    scratch_root: Path, cargo_bin: Path, *, no_deps: bool, target_dir: Path | None = None
) -> dict[str, Any] | None:
    cmd = [str(cargo_bin), "metadata", "--offline", "--format-version", "1"]
    if no_deps:
        cmd.append("--no-deps")
    env = os.environ.copy()
    env["CARGO_TARGET_DIR"] = str(target_dir if target_dir is not None else _external_target_dir(scratch_root))
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(scratch_root),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_CARGO_METADATA_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    try:
        parsed = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _crates_from_cargo_metadata(scratch_root: Path, meta: dict[str, Any]) -> list[dict[str, Any]]:
    root_resolved = scratch_root.resolve()
    raw_members = meta.get("workspace_members", [])
    ws_ids = {m for m in raw_members if isinstance(m, str)}
    packages = [
        pkg
        for pkg in meta.get("packages", [])
        if isinstance(pkg, dict) and (not ws_ids or pkg.get("id") in ws_ids)
    ]

    crates: list[dict[str, Any]] = []
    crate_meta: list[tuple[dict[str, Any], dict[str, Any], bool]] = []
    pkg_lib_info: dict[str, tuple[int, str]] = {}
    pkg_by_name: dict[str, str] = {}
    pkg_by_dir: dict[Path, str] = {}

    for pkg in packages:
        pkg_id = str(pkg.get("id", ""))
        pkg_name = str(pkg.get("name", ""))
        manifest_raw = pkg.get("manifest_path")
        if pkg_name:
            pkg_by_name[pkg_name] = pkg_id
        if isinstance(manifest_raw, str):
            pkg_by_dir[Path(manifest_raw).resolve().parent] = pkg_id

        for target in pkg.get("targets", []):
            if not isinstance(target, dict):
                continue
            kinds = {str(k) for k in target.get("kind", [])}
            if not kinds or kinds == {"custom-build"}:
                continue
            src_raw = target.get("src_path")
            if not isinstance(src_raw, str):
                continue
            try:
                rel_mod = Path(src_raw).resolve().relative_to(root_resolved).as_posix()
            except ValueError:
                continue
            is_lib = bool(kinds & _LIB_TARGET_KINDS)
            is_test_like = bool(kinds & _TEST_LIKE_KINDS)
            target_name = str(target.get("name", pkg_name or "crate")).replace("-", "_")
            edition = str(target.get("edition") or pkg.get("edition") or "2021")
            idx = len(crates)
            entry: dict[str, Any] = {
                "display_name": target_name,
                "root_module": rel_mod,
                "edition": edition,
                "deps": [],
                "is_workspace_member": True,
            }
            if is_test_like or is_lib:
                entry["cfg"] = ["test"]
            crates.append(entry)
            crate_meta.append((pkg, target, is_lib))
            if is_lib and pkg_id and pkg_id not in pkg_lib_info:
                pkg_lib_info[pkg_id] = (idx, target_name)

    for idx, (pkg, target, is_lib) in enumerate(crate_meta):
        pkg_id = str(pkg.get("id", ""))
        kinds = {str(k) for k in target.get("kind", [])}
        is_test_like = bool(kinds & _TEST_LIKE_KINDS)
        deps: list[dict[str, Any]] = []
        seen_deps: set[tuple[int, str]] = set()

        if not is_lib and pkg_id in pkg_lib_info:
            lib_idx, lib_name = pkg_lib_info[pkg_id]
            if lib_idx != idx:
                deps.append({"crate": lib_idx, "name": lib_name})
                seen_deps.add((lib_idx, lib_name))

        for dep in pkg.get("dependencies", []):
            if not isinstance(dep, dict):
                continue
            dep_kind = dep.get("kind")
            if dep_kind == "build":
                continue
            if dep_kind == "dev" and not (is_lib or is_test_like):
                continue
            target_pkg_id: str | None = None
            dep_path = dep.get("path")
            if isinstance(dep_path, str):
                manifest_raw = pkg.get("manifest_path")
                base_dir = Path(manifest_raw).resolve().parent if isinstance(manifest_raw, str) else root_resolved
                target_pkg_id = pkg_by_dir.get((base_dir / dep_path).resolve())
            if target_pkg_id is None and dep.get("source") is None:
                dep_name_raw = dep.get("name")
                if isinstance(dep_name_raw, str):
                    target_pkg_id = pkg_by_name.get(dep_name_raw)
            if target_pkg_id is None or target_pkg_id not in pkg_lib_info:
                continue
            dep_idx, dep_lib_name = pkg_lib_info[target_pkg_id]
            if dep_idx == idx:
                continue
            alias = str(dep.get("rename") or dep.get("name") or dep_lib_name).replace("-", "_")
            key = (dep_idx, alias)
            if key not in seen_deps:
                seen_deps.add(key)
                deps.append({"crate": dep_idx, "name": alias})

        crates[idx]["deps"] = deps

    return crates


def _crates_from_manifest_or_scan(scratch_root: Path, rs_paths: Sequence[str]) -> list[dict[str, Any]]:
    pkg_name = scratch_root.name.replace("-", "_") or "crate"
    edition = "2021"
    explicit_lib: str | None = None
    explicit_bins: list[tuple[str, str]] = []

    cargo_toml = scratch_root / "Cargo.toml"
    if cargo_toml.is_file():
        try:
            parsed = tomllib.loads(cargo_toml.read_text(encoding="utf-8", errors="replace"))
        except tomllib.TOMLDecodeError:
            parsed = {}
        pkg_sec = parsed.get("package")
        if isinstance(pkg_sec, dict):
            if isinstance(pkg_sec.get("name"), str) and pkg_sec["name"]:
                pkg_name = pkg_sec["name"].replace("-", "_")
            if isinstance(pkg_sec.get("edition"), str) and pkg_sec["edition"]:
                edition = pkg_sec["edition"]
        lib_sec = parsed.get("lib")
        if isinstance(lib_sec, dict) and isinstance(lib_sec.get("path"), str):
            explicit_lib = _normalize_rel_path(lib_sec["path"])
        bin_secs = parsed.get("bin")
        if isinstance(bin_secs, list):
            for b in bin_secs:
                if isinstance(b, dict) and isinstance(b.get("path"), str):
                    bname = str(b.get("name") or pkg_name).replace("-", "_")
                    explicit_bins.append((bname, _normalize_rel_path(b["path"])))

    norm_rs = sorted({_normalize_rel_path(p) for p in rs_paths if (scratch_root / p).is_file()})
    rs_set = set(norm_rs)

    crates: list[dict[str, Any]] = []
    lib_idx: int | None = None
    lib_candidates = [explicit_lib] if explicit_lib else ["src/lib.rs", "lib.rs"]
    for cand in lib_candidates:
        if cand and cand in rs_set:
            lib_idx = len(crates)
            crates.append(
                {
                    "display_name": pkg_name,
                    "root_module": cand,
                    "edition": edition,
                    "deps": [],
                    "is_workspace_member": True,
                    "cfg": ["test"],
                }
            )
            break

    lib_deps = [{"crate": lib_idx, "name": pkg_name}] if lib_idx is not None else []
    seen_roots = {c["root_module"] for c in crates}

    bin_entries: list[tuple[str, str]] = list(explicit_bins)
    for cand in ("src/main.rs", "main.rs"):
        if cand in rs_set:
            bin_entries.append((pkg_name, cand))
    for path in norm_rs:
        parts = path.split("/")
        if len(parts) == 3 and parts[0] == "src" and parts[1] == "bin" and path.endswith(".rs"):
            bin_entries.append((Path(path).stem.replace("-", "_"), path))
        elif len(parts) == 4 and parts[0] == "src" and parts[1] == "bin" and parts[3] == "main.rs":
            bin_entries.append((parts[2].replace("-", "_"), path))

    for name, root_mod in bin_entries:
        if root_mod in seen_roots or root_mod not in rs_set:
            continue
        seen_roots.add(root_mod)
        crates.append(
            {
                "display_name": name,
                "root_module": root_mod,
                "edition": edition,
                "deps": list(lib_deps),
                "is_workspace_member": True,
                "cfg": ["test"],
            }
        )

    for path in norm_rs:
        parts = path.split("/")
        is_test_root = (
            (len(parts) == 2 and parts[0] == "tests" and path.endswith(".rs"))
            or (len(parts) == 3 and parts[0] == "tests" and parts[2] == "main.rs")
        )
        if not is_test_root or path in seen_roots:
            continue
        seen_roots.add(path)
        test_name = parts[1].removesuffix(".rs").replace("-", "_")
        crates.append(
            {
                "display_name": test_name,
                "root_module": path,
                "edition": edition,
                "deps": list(lib_deps),
                "is_workspace_member": True,
                "cfg": ["test"],
            }
        )

    if not crates:
        for path in norm_rs:
            if "/" not in path and path != "build.rs":
                crates.append(
                    {
                        "display_name": Path(path).stem.replace("-", "_"),
                        "root_module": path,
                        "edition": edition,
                        "deps": [],
                        "is_workspace_member": True,
                        "cfg": ["test"],
                    }
                )
        if not crates and norm_rs:
            crates.append(
                {
                    "display_name": pkg_name,
                    "root_module": norm_rs[0],
                    "edition": edition,
                    "deps": [],
                    "is_workspace_member": True,
                    "cfg": ["test"],
                }
            )

    return crates


def cargo_resolves_offline(
    config_blobs: Mapping[str, bytes],
    source_paths: Sequence[str],
    cargo_bin: Path | None,
) -> bool:
    """Whether `synthesize_rust_project` would let `rust-analyzer` use Cargo natively (every dependency resolves
    offline) for a commit with these workspace inputs, probed in a throwaway directory under Rung's cache.

    Writes the Cargo manifests, lockfiles and config, creates the `.rs` source paths empty (Cargo only checks that
    targets exist) and runs `cargo metadata --offline`. False without a root `Cargo.toml` or a `cargo` binary.
    """
    if cargo_bin is None or "Cargo.toml" not in config_blobs:
        return False
    probe = default_cache_dir() / "rust-deps-probe" / uuid.uuid4().hex
    try:
        for rel, data in config_blobs.items():
            target = probe / _normalize_rel_path(rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        for rel in source_paths:
            target = probe / _normalize_rel_path(rel)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.touch()
        return _run_cargo_metadata(probe, cargo_bin, no_deps=False, target_dir=probe / "target") is not None
    finally:
        shutil.rmtree(probe, ignore_errors=True)


def synthesize_rust_project(
    scratch_root: Path,
    rs_paths: Sequence[str],
    cargo_bin: Path | None,
) -> Path | None:
    """Prepare offline project metadata in `scratch_root`, returning `rust-project.json` when needed.

    When `Cargo.toml` resolves cleanly offline (`cargo metadata --offline`), removes any stale
    `rust-project.json` and returns `None` so `rust-analyzer` uses Cargo natively. Otherwise
    writes a workspace-only `rust-project.json` (omitting unfetched external crates) so
    intra-workspace resolution still runs completely offline.
    """
    project_file = scratch_root / "rust-project.json"
    has_cargo_toml = (scratch_root / "Cargo.toml").is_file()

    if has_cargo_toml and cargo_bin is not None:
        if _run_cargo_metadata(scratch_root, cargo_bin, no_deps=False) is not None:
            project_file.unlink(missing_ok=True)
            return None
        no_deps_meta = _run_cargo_metadata(scratch_root, cargo_bin, no_deps=True)
        crates = (
            _crates_from_cargo_metadata(scratch_root, no_deps_meta)
            if no_deps_meta is not None
            else _crates_from_manifest_or_scan(scratch_root, rs_paths)
        )
    else:
        crates = _crates_from_manifest_or_scan(scratch_root, rs_paths)

    sysroot, sysroot_src = _resolve_sysroot()
    payload: dict[str, Any] = {"crates": crates}
    if sysroot is not None:
        payload["sysroot"] = sysroot
    if sysroot_src is not None:
        payload["sysroot_src"] = sysroot_src

    project_file.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return project_file


def rust_analyzer_settings() -> dict[str, Any]:
    """Offline `rust-analyzer` settings: never hit the network, build scripts, or proc-macros."""
    return {
        "cargo": {
            "extraArgs": ["--offline"],
            "buildScripts": {"enable": False},
        },
        "procMacro": {"enable": False},
        "checkOnSave": False,
        "diagnostics": {"enable": False},
        "files": {"watcher": "client"},
    }


def _file_uri(path: Path) -> str:
    return path.as_uri()


def _uri_to_path(uri: str) -> str | None:
    parsed = urlparse(uri)
    if parsed.scheme != "file":
        return None
    raw_path = unquote(parsed.path)
    if os.name == "nt":
        if parsed.netloc and parsed.netloc.lower() != "localhost":
            raw_path = f"//{parsed.netloc}{raw_path}"
        elif len(raw_path) >= 3 and raw_path[0] == "/" and raw_path[2] == ":" and raw_path[1].isalpha():
            raw_path = raw_path[1:]
    return str(Path(raw_path).resolve())


class _RustLspClient:
    """Minimal Windows-hardened LSP JSON-RPC stdio client for `rust-analyzer`."""

    def __init__(self, langserver: Path) -> None:
        self._langserver = langserver
        self._proc: subprocess.Popen[bytes] | None = None
        self._inbox: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._reader: threading.Thread | None = None
        self._stderr_tail: list[str] = []
        self._next_id = 0
        self.settings: dict[str, Any] = rust_analyzer_settings()
        self.write_timeout_s = WRITE_TIMEOUT_S

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def spawn(self, *, cwd: Path, env: Mapping[str, str]) -> None:
        self.kill()
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if sys.platform == "win32" else 0
        try:
            proc = subprocess.Popen(
                [str(self._langserver)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                cwd=str(cwd),
                env=dict(env),
                start_new_session=sys.platform != "win32",
                creationflags=creationflags,
            )
        except OSError as exc:
            raise AdapterUnavailable(f"could not start rust-analyzer (`{self._langserver}`): {exc}") from exc
        self._proc = proc
        inbox: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._inbox = inbox
        self._stderr_tail = []
        self._reader = threading.Thread(target=self._read_loop, args=(proc.stdout, inbox), daemon=True)
        self._reader.start()
        threading.Thread(target=self._drain_stderr, args=(proc.stderr,), daemon=True).start()

    def _drain_stderr(self, stream: IO[bytes] | None) -> None:
        if stream is None:
            return
        try:
            for raw in iter(stream.readline, b""):
                line = raw.decode("utf-8", errors="replace").rstrip()
                if line:
                    self._stderr_tail = (self._stderr_tail + [line])[-20:]
        except OSError:
            pass

    def _read_loop(self, stream: IO[bytes] | None, inbox: queue.Queue[dict[str, Any] | None]) -> None:
        if stream is None:
            inbox.put(None)
            return
        try:
            while True:
                length: int | None = None
                while True:
                    header = stream.readline()
                    if not header:
                        inbox.put(None)
                        return
                    text = header.decode("ascii", errors="replace").strip()
                    if not text:
                        break
                    name, _, value = text.partition(":")
                    if name.lower() == "content-length":
                        length = int(value.strip())
                if length is None:
                    continue
                body = stream.read(length)
                if len(body) != length:
                    inbox.put(None)
                    return
                inbox.put(json.loads(body.decode("utf-8")))
        except (OSError, ValueError):
            inbox.put(None)

    def _write_frame_with_timeout(self, proc: subprocess.Popen[bytes], frame: memoryview) -> None:
        assert proc.stdin is not None
        fd = proc.stdin.fileno()
        if sys.platform != "win32":
            import select

            deadline = time.monotonic() + self.write_timeout_s
            while frame:
                remaining = deadline - time.monotonic()
                _, writable, _ = select.select([], [fd], [], max(0.0, remaining))
                if not writable:
                    self.kill()
                    raise AdapterUnavailable(
                        f"rust-analyzer stdin write blocked past {self.write_timeout_s:.0f}s; server killed"
                    )
                written = os.write(fd, frame[:65536])
                frame = frame[written:]
            return

        err: list[BaseException] = []
        done = threading.Event()
        payload = bytes(frame)

        def _writer() -> None:
            try:
                view = memoryview(payload)
                while view:
                    written = os.write(fd, view[:65536])
                    view = view[written:]
            except BaseException as exc:
                err.append(exc)
            finally:
                done.set()

        threading.Thread(target=_writer, daemon=True).start()
        if not done.wait(timeout=self.write_timeout_s):
            self.kill()
            raise AdapterUnavailable(
                f"rust-analyzer stdin write blocked past {self.write_timeout_s:.0f}s; server killed"
            )
        if err:
            exc = err[0]
            if isinstance(exc, OSError):
                raise exc
            raise _SessionDied(f"rust-analyzer stdin write failed: {exc}") from exc

    @staticmethod
    def _encode_frame(message: dict[str, Any]) -> bytes:
        body = json.dumps(message, ensure_ascii=False).encode("utf-8")
        return f"Content-Length: {len(body)}\r\n\r\n".encode("ascii") + body

    def send(self, message: dict[str, Any]) -> None:
        self.send_many([message])

    def send_many(self, messages: Sequence[dict[str, Any]]) -> None:
        if not messages:
            return
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise _SessionDied("rust-analyzer process is not running")
        payload = b"".join(self._encode_frame(msg) for msg in messages)
        try:
            self._write_frame_with_timeout(proc, memoryview(payload))
        except OSError as exc:
            raise _SessionDied(f"rust-analyzer stdin write failed: {exc}") from exc

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self.send(msg)

    def _config_section(self, section: str | None) -> Any:
        if section in (None, "", "rust-analyzer"):
            return self.settings
        assert section is not None
        trimmed = section.removeprefix("rust-analyzer.")
        node: Any = self.settings
        for part in trimmed.split("."):
            if not isinstance(node, dict) or part not in node:
                return None
            node = node[part]
        return node

    def _answer_server_request(self, msg: dict[str, Any]) -> None:
        method = msg.get("method")
        result: Any = None
        if method == "workspace/configuration":
            items = msg.get("params", {}).get("items", [])
            result = [self._config_section(item.get("section")) for item in items]
        self.send({"jsonrpc": "2.0", "id": msg["id"], "result": result})

    def drain_pending(self) -> None:
        """Process already-queued notifications/server requests without blocking."""
        while True:
            try:
                incoming = self._inbox.get_nowait()
            except queue.Empty:
                return
            if incoming is None:
                tail = "; ".join(self._stderr_tail)
                raise _SessionDied(f"rust-analyzer exited ({tail or 'no stderr'})")
            if "method" in incoming and "id" in incoming:
                self._answer_server_request(incoming)

    def _next_message(self, deadline: float, context: str) -> dict[str, Any]:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RustAnalyzerTimeout(f"rust-analyzer timed out waiting for {context}")
        try:
            incoming = self._inbox.get(timeout=remaining)
        except queue.Empty:
            raise RustAnalyzerTimeout(f"rust-analyzer timed out waiting for {context}") from None
        if incoming is None:
            tail = "; ".join(self._stderr_tail)
            raise _SessionDied(f"rust-analyzer exited during {context} ({tail or 'no stderr'})")
        return incoming

    def wait_for_quiescence(
        self,
        timeout: float,
        *,
        required_request_id: int | None = None,
    ) -> None:
        """Wait until `experimental/serverStatus` reports `quiescent: True` after optional request completes."""
        deadline = time.monotonic() + timeout
        got_req = required_request_id is None
        got_quiescent = False
        while not (got_req and got_quiescent):
            incoming = self._next_message(deadline, "quiescence")
            if "method" in incoming and "id" in incoming:
                self._answer_server_request(incoming)
                continue
            if "method" in incoming:
                if incoming.get("method") == "experimental/serverStatus":
                    params = incoming.get("params")
                    if isinstance(params, dict):
                        quiescent = params.get("quiescent")
                        if got_req and quiescent is True:
                            got_quiescent = True
                        elif quiescent is False:
                            got_quiescent = False
                continue
            if required_request_id is not None and incoming.get("id") == required_request_id:
                if "error" in incoming:
                    err = incoming["error"]
                    self.kill()
                    raise AdapterUnavailable(f"rust-analyzer reload error: {err.get('message', err)}")
                got_req = True
                got_quiescent = False

    def next_request_id(self) -> int:
        self._next_id += 1
        return self._next_id

    def request(self, method: str, params: dict[str, Any] | None, timeout: float) -> Any:
        req_id = self.next_request_id()
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        self.send(msg)
        deadline = time.monotonic() + timeout
        while True:
            incoming = self._next_message(deadline, f"`{method}`")
            if "method" in incoming and "id" in incoming:
                self._answer_server_request(incoming)
                continue
            if "method" in incoming:
                continue
            if incoming.get("id") != req_id:
                continue
            if "error" in incoming:
                err = incoming["error"]
                self.kill()
                raise AdapterUnavailable(f"rust-analyzer error on `{method}`: {err.get('message', err)}")
            return incoming.get("result")

    def request_many(self, calls: list[tuple[str, dict[str, Any]]], timeout: float) -> list[Any]:
        """Send all requests in one batched frame write and collect responses keyed by id."""
        ids: list[int] = []
        messages: list[dict[str, Any]] = []
        for method, params in calls:
            req_id = self.next_request_id()
            ids.append(req_id)
            messages.append({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        self.send_many(messages)
        results: dict[int, Any] = {}
        pending = set(ids)
        deadline = time.monotonic() + timeout
        while pending:
            incoming = self._next_message(deadline, f"{len(pending)} batched requests")
            if "method" in incoming and "id" in incoming:
                self._answer_server_request(incoming)
                continue
            if "method" in incoming:
                continue
            rid = incoming.get("id")
            if rid not in pending:
                continue
            if "error" in incoming:
                err = incoming["error"]
                self.kill()
                raise AdapterUnavailable(f"rust-analyzer error on a batched request: {err.get('message', err)}")
            results[rid] = incoming.get("result")
            pending.discard(rid)
        return [results[rid] for rid in ids]

    def kill(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if sys.platform == "win32":
            if proc.poll() is None:
                try:
                    subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                        capture_output=True,
                        check=False,
                        timeout=10,
                    )
                except (OSError, subprocess.SubprocessError):
                    pass
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
        else:
            try:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                try:
                    proc.kill()
                except OSError:
                    pass
        try:
            proc.wait(timeout=2.0)
        except (OSError, subprocess.TimeoutExpired):
            pass
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass

    def shutdown(self, timeout: float = 5.0) -> None:
        if not self.alive:
            self.kill()
            return
        try:
            self.request("shutdown", None, timeout)
            self.notify("exit")
            assert self._proc is not None
            self._proc.wait(timeout=timeout)
        except (OSError, subprocess.TimeoutExpired, RustAnalyzerTimeout, _SessionDied, AdapterUnavailable):
            pass
        self.kill()


class RustAnalyzerSession:
    """Warm offline `rust-analyzer` session backed by an external scratch directory."""

    def __init__(
        self,
        scratch_root: Path,
        *,
        rust_analyzer_bin: str | None = None,
        timeout_s: float | None = None,
        repo_root: Path | None = None,
    ) -> None:
        self._scratch_root = scratch_root
        self._rust_analyzer_bin = rust_analyzer_bin
        self._timeout = (
            timeout_s if timeout_s is not None and timeout_s > 0 else _timeout_floor_from_env()
        )
        self._target_dir_key = repo_root if repo_root is not None else scratch_root
        self._langserver: Path | None = None
        self._client: _RustLspClient = _RustLspClient(Path("rust-analyzer"))
        self._started = False
        self._open_text: dict[str, str] = {}
        self._open_version: dict[str, int] = {}
        self._last_blobs: dict[str, bytes] = {}
        self._root_resolved: Path | None = None
        self._uri_rel_cache: dict[str, str | None] = {}

    def _uri(self, rel: str) -> str:
        return _file_uri(self._scratch_root / rel)

    def _subprocess_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["CARGO_TARGET_DIR"] = str(_external_target_dir(self._target_dir_key))
        return env

    def _restart(self) -> None:
        self._client.kill()
        self._started = False
        self._open_text.clear()
        self._open_version.clear()

    def _ensure_started(self) -> bool:
        """Start and initialize `rust-analyzer` if not running; return True if newly started."""
        if self._started and self._client.alive:
            return False
        if self._langserver is None:
            langserver, _ = resolve_rust_analyzer(self._rust_analyzer_bin)
            self._langserver = langserver
            self._client = _RustLspClient(langserver)
        self._client.spawn(cwd=self._scratch_root, env=self._subprocess_env())
        root = self._scratch_root
        settings = rust_analyzer_settings()
        self._client.settings = settings
        try:
            self._client.request(
                "initialize",
                {
                    "processId": os.getpid(),
                    "rootUri": _file_uri(root),
                    "rootPath": str(root),
                    "workspaceFolders": [{"uri": _file_uri(root), "name": "scratch"}],
                    "capabilities": {
                        "experimental": {"serverStatusNotification": True},
                        "window": {"workDoneProgress": True},
                        "workspace": {
                            "configuration": True,
                            "workspaceFolders": True,
                            "didChangeWatchedFiles": {"dynamicRegistration": False},
                        },
                        "textDocument": {
                            "definition": {"linkSupport": True},
                            "implementation": {"linkSupport": True},
                            "synchronization": {"didSave": False},
                        },
                    },
                    "initializationOptions": settings,
                },
                self._timeout,
            )
            self._client.notify("initialized", {})
            self._client.wait_for_quiescence(self._timeout)
        except RustAnalyzerTimeout:
            self._restart()
            raise
        self._open_text.clear()
        self._open_version.clear()
        self._started = True
        self._sync_open_rs_docs(self._last_blobs)
        return True

    def _read_text_for(self, rel: str) -> str | None:
        if rel in self._last_blobs:
            return self._last_blobs[rel].decode("utf-8", errors="replace")
        disk_path = self._scratch_root / rel
        if disk_path.is_file():
            return disk_path.read_text(encoding="utf-8", errors="replace")
        return None

    def _doc_sync_messages(self, targets: Mapping[str, str]) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        for rel, text in sorted(targets.items()):
            if self._open_text.get(rel) == text:
                continue
            uri = self._uri(rel)
            if rel not in self._open_text:
                messages.append(
                    {
                        "jsonrpc": "2.0",
                        "method": "textDocument/didOpen",
                        "params": {
                            "textDocument": {
                                "uri": uri,
                                "languageId": "rust",
                                "version": 1,
                                "text": text,
                            }
                        },
                    }
                )
                self._open_version[rel] = 1
            else:
                version = self._open_version.get(rel, 1) + 1
                messages.append(
                    {
                        "jsonrpc": "2.0",
                        "method": "textDocument/didChange",
                        "params": {
                            "textDocument": {"uri": uri, "version": version},
                            "contentChanges": [{"text": text}],
                        },
                    }
                )
                self._open_version[rel] = version
            self._open_text[rel] = text
        return messages

    def _sync_open_rs_docs(self, blobs: Mapping[str, bytes]) -> None:
        rs_texts = {
            rel: data.decode("utf-8", errors="replace")
            for rel, data in blobs.items()
            if rel.endswith(".rs")
        }
        messages: list[dict[str, Any]] = []
        for rel in sorted(self._open_text.keys() - rs_texts.keys()):
            messages.append(
                {
                    "jsonrpc": "2.0",
                    "method": "textDocument/didClose",
                    "params": {"textDocument": {"uri": self._uri(rel)}},
                }
            )
            self._open_text.pop(rel, None)
            self._open_version.pop(rel, None)
        messages.extend(self._doc_sync_messages(rs_texts))
        if messages:
            self._client.send_many(messages)

    def _ensure_queries_open(self, queries: Sequence[tuple[str, int, int]]) -> None:
        needed: dict[str, str] = {}
        for rel, _, _ in queries:
            norm = _normalize_rel_path(rel)
            if norm not in self._open_text and norm not in needed:
                text = self._read_text_for(norm)
                if text is not None:
                    needed[norm] = text
        if needed:
            messages = self._doc_sync_messages(needed)
            if messages:
                self._client.send_many(messages)

    def sync_and_wait(
        self,
        added: Sequence[str],
        modified: Sequence[str],
        removed: Sequence[str],
        blobs: Mapping[str, bytes],
        *,
        reload_workspace: bool = False,
    ) -> None:
        """Synchronize scratch changes to `rust-analyzer` and wait for workspace quiescence when needed."""
        self._last_blobs = {_normalize_rel_path(p): b for p, b in blobs.items()}
        for attempt in range(2):
            try:
                freshly_started = self._ensure_started()
                if freshly_started:
                    return

                messages: list[dict[str, Any]] = []
                closed_set = {_normalize_rel_path(p) for p in removed}
                for rel in sorted(closed_set):
                    if rel in self._open_text:
                        messages.append(
                            {
                                "jsonrpc": "2.0",
                                "method": "textDocument/didClose",
                                "params": {"textDocument": {"uri": self._uri(rel)}},
                            }
                        )
                        self._open_text.pop(rel, None)
                        self._open_version.pop(rel, None)

                rs_updates: dict[str, str] = {}
                for rel, data in self._last_blobs.items():
                    if rel.endswith(".rs"):
                        rs_updates[rel] = data.decode("utf-8", errors="replace")
                messages.extend(self._doc_sync_messages(rs_updates))

                watch_events: list[dict[str, Any]] = []
                for rel in added:
                    watch_events.append({"uri": self._uri(_normalize_rel_path(rel)), "type": 1})
                for rel in modified:
                    watch_events.append({"uri": self._uri(_normalize_rel_path(rel)), "type": 2})
                for rel in removed:
                    watch_events.append({"uri": self._uri(_normalize_rel_path(rel)), "type": 3})
                if watch_events:
                    messages.append(
                        {
                            "jsonrpc": "2.0",
                            "method": "workspace/didChangeWatchedFiles",
                            "params": {"changes": watch_events},
                        }
                    )

                if messages:
                    self._client.send_many(messages)

                if reload_workspace:
                    self._client.drain_pending()
                    req_id = self._client.next_request_id()
                    self._client.send(
                        {"jsonrpc": "2.0", "id": req_id, "method": "rust-analyzer/reloadWorkspace", "params": None}
                    )
                    self._client.wait_for_quiescence(self._timeout, required_request_id=req_id)
                return
            except RustAnalyzerTimeout:
                self._restart()
                raise
            except _SessionDied:
                self._restart()
                if attempt == 1:
                    raise AdapterUnavailable("rust-analyzer crashed repeatedly during workspace sync") from None

    def _uri_to_rel(self, uri: str) -> str | None:
        if uri in self._uri_rel_cache:
            return self._uri_rel_cache[uri]
        if self._root_resolved is None:
            self._root_resolved = self._scratch_root.resolve()
        path = _uri_to_path(uri)
        if path is None:
            self._uri_rel_cache[uri] = None
            return None
        try:
            rel = Path(path).relative_to(self._root_resolved).as_posix()
        except ValueError:
            self._uri_rel_cache[uri] = None
            return None
        self._uri_rel_cache[uri] = rel
        return rel

    def _targets_from_result(self, result: Any) -> list[tuple[str, int, int]]:
        if result is None:
            return []
        items = result if isinstance(result, list) else [result]
        out: list[tuple[str, int, int]] = []
        seen: set[tuple[str, int, int]] = set()
        parseable = 0
        for item in items:
            if not isinstance(item, dict):
                continue
            uri = item.get("targetUri") or item.get("uri")
            rng = item.get("targetSelectionRange") or item.get("range") or item.get("targetRange")
            if not isinstance(uri, str) or not isinstance(rng, dict):
                continue
            parseable += 1
            rel = self._uri_to_rel(uri)
            if rel is None:
                continue
            start = rng.get("start", {})
            target = (rel, int(start.get("line", 0)), int(start.get("character", 0)))
            if target not in seen:
                seen.add(target)
                out.append(target)
        if items and parseable == 0:
            raise AdapterUnavailable(
                f"rust-analyzer answer had no parseable location: {str(result)[:160]}"
            )
        return out

    def _query_many(
        self,
        method: str,
        queries: Sequence[tuple[str, int, int]],
    ) -> list[list[tuple[str, int, int]]]:
        if not queries:
            return []
        for attempt in range(2):
            try:
                self._ensure_started()
                self._ensure_queries_open(queries)
                calls = [
                    (
                        method,
                        {
                            "textDocument": {"uri": self._uri(_normalize_rel_path(rel))},
                            "position": {"line": line0, "character": col16},
                        },
                    )
                    for rel, line0, col16 in queries
                ]
                raw = self._client.request_many(calls, batch_timeout_s(len(calls), self._timeout))
                return [self._targets_from_result(item) for item in raw]
            except RustAnalyzerTimeout:
                self._restart()
                raise
            except _SessionDied:
                self._restart()
                if attempt == 1:
                    raise AdapterUnavailable(
                        f"rust-analyzer crashed repeatedly during `{method}` queries"
                    ) from None
        raise AssertionError("unreachable")

    def definitions_many(
        self,
        queries: Sequence[tuple[str, int, int]],
    ) -> list[list[tuple[str, int, int]]]:
        """Batch `textDocument/definition` queries `(rel_path, line0, utf16_col)`."""
        return self._query_many("textDocument/definition", queries)

    def implementations_many(
        self,
        queries: Sequence[tuple[str, int, int]],
    ) -> list[list[tuple[str, int, int]]]:
        """Batch `textDocument/implementation` queries `(rel_path, line0, utf16_col)`."""
        return self._query_many("textDocument/implementation", queries)

    def close(self) -> None:
        """Gracefully shut down `rust-analyzer` and reset local session state."""
        self._client.shutdown()
        self._started = False
        self._open_text.clear()
        self._open_version.clear()


__all__ = [
    "DEFAULT_TIMEOUT_S",
    "PER_QUERY_TIMEOUT_S",
    "RustAnalyzerSession",
    "RustAnalyzerTimeout",
    "RustScratchTree",
    "WRITE_TIMEOUT_S",
    "batch_timeout_s",
    "resolve_cargo",
    "resolve_rust_analyzer",
    "resolve_rustc_version",
    "rust_analyzer_settings",
    "synthesize_rust_project",
    "utf16_col",
]
