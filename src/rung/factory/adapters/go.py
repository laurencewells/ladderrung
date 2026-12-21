"""Warm Go semantic adapter: go/packages + go/types via a persistent worker, with a Tree-sitter cross-check.

How it works
- The worker (`go_worker/`, a small Go program) is built once per Go version and worker source into the
  external tool cache (`$RUNG_TOOLS_DIR`, else `<XDG cache>/rung/tools`), never into the analysed repo.
- Each commit is materialised into an external scratch tree; the worker loads every module in it with
  `go/packages` (tests included, `GOWORK=off`, `GOTOOLCHAIN=local`) and resolves facts with `go/types`.
- Missing Go, or a module that `go list` cannot load at all, raises `AdapterUnavailable` (fail loud).

Facts (ids are `go:<path>#<Name>`, members `#Type.Field` / `#Type.Method`)
- Symbols: functions, methods, types, package vars/consts, struct fields and interface methods. Each struct
  also has `#T.<fields>` (its positional layout, met only by unkeyed literals) and each interface
  `#I.<methods>` (its method set, met only by conversions to it).
- Signatures drop parameter names (Go has no keyword arguments, so a rename is not an interface change).
- Zero-value defaults: `if p == 0 { p = 20 }`, `if opts.F == 0 { opts.F = 20 }` and the
  `strconv.Atoi(p)` / `if err != nil { n = 20 }` fallback. A caller relies on one when it passes a zero
  literal, or a struct literal that leaves the field out.
- Calls through an interface also reach every module implementation (`candidate_set`); calls through a
  func value reach every module function used as a value with the same type.
- Contracts: gin/echo/chi/net/http routes (`http:app`, `(METHOD, *segments)`), HTTP client reads, and JSON
  wire keys (`go:json`, lower-cased, since encoding/json matches keys case-insensitively).
- Uncertainty: dynamic request URLs (`dynamic_route_read`), non-constant route paths, type errors, and
  `.go` files no package loaded (`go_unloaded_file`, for example a build-constrained file).
"""

from __future__ import annotations

import collections
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import IO, Any, cast

from rung.factory.adapters import AdapterUnavailable
from rung.factory.adapters.pyright_lsp import ScratchTree
from rung.factory.canon import enc, env_fingerprint, normalize_posix_path, sha
from rung.factory.git_ops import list_tree_paths, read_blobs
from rung.factory.ir import (
    SCHEMA_VERSION,
    CommitGraph,
    FileFacts,
    Span,
    Uncertainty,
    _contract_from_dict,
    _reference_from_dict,
    _symbol_from_dict,
    _uncertainty_from_dict,
)

_WORKER_SRC = Path(__file__).with_name("go_worker")
_WORKER_NAME = "rung-go-worker"
_CONFIG_NAMES = frozenset({"go.mod", "go.sum", "go.work", "go.work.sum"})
_SKIP_DIRS = frozenset({"vendor", "testdata", "node_modules"})
_SYNC_SKIP_DIRS = frozenset({"node_modules", ".git"})
_BUILD_TIMEOUT_S = 600.0


def _skipped_dir(part: str) -> bool:
    return part in _SKIP_DIRS or part.startswith(".") or part.startswith("_")


def _is_go_source(posix_path: str) -> bool:
    """A `.go` file the go tool would consider (not under vendor/, testdata/, or dot/underscore dirs)."""
    if not posix_path.endswith(".go"):
        return False
    parts = posix_path.split("/")
    return not any(_skipped_dir(p) for p in parts[:-1])


def _is_config_path(posix_path: str) -> bool:
    parts = posix_path.split("/")
    if any(p in _SYNC_SKIP_DIRS for p in parts):
        return False
    if parts[-1] in _CONFIG_NAMES:
        return True
    return parts[-1] == "modules.txt" and len(parts) >= 2 and parts[-2] == "vendor"


def _module_dirs(paths: Sequence[str]) -> list[str]:
    """Directories holding a go.mod, relative to the repo root (`.` for the root)."""
    out: list[str] = []
    for p in paths:
        parts = p.split("/")
        if parts[-1] != "go.mod" or any(_skipped_dir(x) for x in parts[:-1]):
            continue
        out.append("/".join(parts[:-1]) or ".")
    return sorted(set(out))


def _tools_dir() -> Path:
    override = os.environ.get("RUNG_TOOLS_DIR", "").strip()
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "rung" / "tools"


def _worker_source_hash() -> str:
    h = hashlib.sha256()
    for path in sorted(_WORKER_SRC.iterdir()):
        if path.is_file() and (path.suffix == ".go" or path.name in ("go.mod", "go.sum")):
            h.update(path.name.encode("utf-8") + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()


def _go_env() -> dict[str, str]:
    env = os.environ.copy()
    env["GOWORK"] = "off"
    env["GOTOOLCHAIN"] = "local"
    return env


def _worker_binary_name() -> str:
    return f"{_WORKER_NAME}.exe" if os.name == "nt" else _WORKER_NAME


def _is_executable(path: Path) -> bool:
    return path.is_file() and (os.name == "nt" or os.access(path, os.X_OK))


@contextlib.contextmanager
def _locked_build(path: Path) -> Iterator[None]:
    """Acquire an exclusive lock around worker builds across POSIX (`fcntl`) and Windows (`msvcrt`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as fh:
        try:
            import fcntl
        except ImportError:
            import msvcrt

            locking = getattr(msvcrt, "locking")  # noqa: B009 (Windows-only API, absent from other stubs)
            lk_nblck = getattr(msvcrt, "LK_NBLCK")  # noqa: B009
            lk_unlck = getattr(msvcrt, "LK_UNLCK")  # noqa: B009
            deadline = time.monotonic() + _BUILD_TIMEOUT_S
            while True:
                try:
                    fh.seek(0)
                    locking(fh.fileno(), lk_nblck, 1)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise TimeoutError(
                            f"waited {_BUILD_TIMEOUT_S} s for the Go worker build lock {path}"
                        ) from None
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


def resolve_go(go_bin: str | None = None) -> tuple[str, str]:
    """Return `(go executable, GOVERSION)` from `go_bin`, `$RUNG_GO`, or PATH; fail closed if unusable."""
    candidate = go_bin or os.environ.get("RUNG_GO", "").strip() or shutil.which("go")
    if not candidate:
        raise AdapterUnavailable("the Go toolchain (`go`) is required for Go analysis; install Go or set `$RUNG_GO`.")
    try:
        proc = subprocess.run(
            [candidate, "env", "GOVERSION"],
            capture_output=True,
            text=True,
            timeout=60,
            env=_go_env(),
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AdapterUnavailable(f"could not run the Go toolchain `{candidate}`: {exc}") from exc
    version = proc.stdout.strip()
    if proc.returncode != 0 or not version:
        raise AdapterUnavailable(f"`{candidate} env GOVERSION` failed: {proc.stderr.strip() or 'no output'}")
    return candidate, version


def ensure_worker(go_bin: str, go_version: str) -> Path:
    """Build the worker into the tool cache once per Go version and worker source (atomic, locked)."""
    src_hash = _worker_source_hash()
    out_dir = _tools_dir() / f"go-worker-{go_version}-{src_hash[:16]}"
    worker_name = _worker_binary_name()
    binary = out_dir / worker_name
    if _is_executable(binary):
        return binary
    out_dir.mkdir(parents=True, exist_ok=True)
    with _locked_build(out_dir / ".build.lock"):
        if _is_executable(binary):
            return binary
        tmp = out_dir / f".{worker_name}.{os.getpid()}.tmp"
        build_env = _go_env()
        build_env["GOFLAGS"] = "-mod=readonly"  # the worker ships its own go.sum; never rewrite it
        try:
            proc = subprocess.run(
                [go_bin, "build", "-trimpath", "-o", str(tmp), "."],
                cwd=_WORKER_SRC,
                capture_output=True,
                text=True,
                timeout=_BUILD_TIMEOUT_S,
                env=build_env,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise AdapterUnavailable(f"could not build the Go worker: {exc}") from exc
        if proc.returncode != 0:
            tmp.unlink(missing_ok=True)
            raise AdapterUnavailable(
                "could not build the Go worker (needs golang.org/x/tools in the module cache or a reachable "
                f"GOPROXY): {proc.stderr.strip()[-2000:]}"
            )
        os.replace(tmp, binary)
        return binary


def _load_go_parser() -> Any | None:
    try:
        from tree_sitter_language_pack import get_parser
    except ImportError:
        return None
    try:
        return get_parser("go")
    except Exception:
        return None


def _unc_id(*parts: str) -> str:
    return "unc:" + sha(enc("unc/go", *parts)).split(":", 1)[1][:16]


def _cross_check_tree_sitter(
    rel_path: str,
    raw: bytes,
    resolved: set[tuple[int, int]],
    parser: Any | None,
) -> list[Uncertainty]:
    """Call sites Tree-sitter sees that the type-checked walk did not visit become scoped uncertainty."""
    if parser is None:
        return []
    tree = parser.parse(raw)
    out: list[Uncertainty] = []
    stack: list[Any] = [tree.root_node]
    while stack:
        node = stack.pop()
        stack.extend(reversed(node.children))
        if node.type != "call_expression":
            continue
        row, byte_col = node.start_point
        line, col = row + 1, byte_col + 1
        if (line, col) in resolved:
            continue
        end_row, end_col = node.end_point
        snippet = " ".join(raw[node.start_byte : node.end_byte].decode("utf-8", errors="replace").split())
        if len(snippet) > 160:
            snippet = snippet[:157] + "..."
        out.append(
            Uncertainty(
                id=_unc_id(rel_path, str(line), str(col), "call_expression"),
                scope_file=rel_path,
                scope_symbol=f"go:{rel_path}#*",
                kind="unresolved_syntax",
                detail=snippet,
                span=Span(file=rel_path, line=line, col=col, end_line=end_row + 1, end_col=end_col + 1),
            )
        )
    return out


class GoAdapter:
    """Compiler-backed Go `SemanticAdapter` reusing one warm worker process."""

    def __init__(self, repo_root: Path, *, go_bin: str | None = None) -> None:
        self._repo_root = repo_root.resolve()
        self._explicit_go = go_bin
        self._go: str | None = None
        self._go_version: str | None = None
        self._facts_rev: str | None = None
        self._worker: subprocess.Popen[bytes] | None = None
        self._stderr_lines: collections.deque[str] = collections.deque(maxlen=50)
        self._stderr_thread: threading.Thread | None = None
        self._req_id = 0
        self._scratch: ScratchTree | None = None
        self._parser: Any | None = None
        self._parser_loaded = False
        self._env_hash_cache: dict[tuple[str, str], str] = {}

    def __enter__(self) -> GoAdapter:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # --- toolchain --------------------------------------------------------------------------------

    def _ensure_go(self) -> tuple[str, str]:
        if self._go is None or self._go_version is None:
            self._go, self._go_version = resolve_go(self._explicit_go)
        return self._go, self._go_version

    def _tool_version(self) -> str:
        _, version = self._ensure_go()
        return f"{version}+w{_worker_source_hash()[:12]}"

    def env_hash(self, repo_root: Path, commit_sha: str) -> str:
        """Fingerprint of the Go version, the worker, and every go.mod/go.sum/go.work in the commit."""
        self._adopt_root(repo_root)
        key = (str(self._repo_root), commit_sha)
        cached = self._env_hash_cache.get(key)
        if cached is not None:
            return cached
        config_paths = [p for p in list_tree_paths(self._repo_root, commit_sha) if _is_config_path(p)]
        config_blobs = read_blobs(self._repo_root, commit_sha, paths=config_paths) if config_paths else {}
        result = env_fingerprint("go", self._tool_version(), config_blobs)
        self._env_hash_cache[key] = result
        return result

    def _adopt_root(self, repo_root: Path) -> None:
        resolved = repo_root.resolve()
        if resolved != self._repo_root:
            self.close()
            self._repo_root = resolved

    # --- worker -----------------------------------------------------------------------------------

    def _drain_stderr(self, stream: IO[bytes]) -> None:
        try:
            for raw_line in iter(stream.readline, b""):
                line = raw_line.decode("utf-8", errors="replace").rstrip()
                if line:
                    self._stderr_lines.append(line)
        except OSError:
            pass

    def _spawn(self) -> None:
        self._terminate()
        go_bin, version = self._ensure_go()
        binary = ensure_worker(go_bin, version)
        env = _go_env()
        # The worker runs `go list`; make sure it finds the same toolchain.
        env["PATH"] = str(Path(go_bin).resolve().parent) + os.pathsep + env.get("PATH", "")
        try:
            proc = subprocess.Popen(
                [str(binary)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
        except OSError as exc:
            raise AdapterUnavailable(f"could not start the Go worker: {exc}") from exc
        self._worker = proc
        if proc.stderr is not None:
            t = threading.Thread(target=self._drain_stderr, args=(proc.stderr,), daemon=True)
            t.start()
            self._stderr_thread = t
        resp = self._rpc({"cmd": "version"})
        rev = resp.get("factsRev")
        self._facts_rev = rev if isinstance(rev, str) else None

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        proc = self._worker
        if proc is None or proc.poll() is not None or proc.stdin is None or proc.stdout is None:
            raise EOFError("Go worker process is not running")
        self._req_id += 1
        req = dict(payload)
        req["id"] = self._req_id
        try:
            proc.stdin.write((json.dumps(req) + "\n").encode("utf-8"))
            proc.stdin.flush()
            raw = proc.stdout.readline()
        except OSError as exc:
            raise EOFError(f"Go worker I/O failed: {exc}") from exc
        if not raw:
            raise EOFError(f"Go worker exited unexpectedly ({'; '.join(self._stderr_lines) or 'no stderr'})")
        try:
            resp = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AdapterUnavailable(f"Go worker returned malformed JSON: {exc}") from exc
        if not isinstance(resp, dict):
            raise AdapterUnavailable("Go worker returned a non-object response")
        if not resp.get("ok"):
            raise AdapterUnavailable(f"Go worker error: {resp.get('error') or 'unknown error'}")
        return resp

    def _extract_rpc(self, modules: list[str], targets: list[str]) -> dict[str, dict[str, Any]]:
        assert self._scratch is not None
        for attempt in range(2):
            try:
                if self._worker is None or self._worker.poll() is not None:
                    self._spawn()
                resp = self._rpc(
                    {"cmd": "extract", "dir": str(self._scratch.root), "modules": modules, "targets": targets}
                )
                files = resp.get("files") or {}
                if not isinstance(files, dict):
                    raise AdapterUnavailable("Go worker extract response has no `files` map")
                return cast(dict[str, dict[str, Any]], files)
            except EOFError as exc:
                self._terminate()
                if attempt == 1:
                    raise AdapterUnavailable(f"Go worker crashed repeatedly: {exc}") from exc
        raise AssertionError("unreachable")

    # --- extraction -------------------------------------------------------------------------------

    def extract(
        self,
        repo_root: Path,
        commit_sha: str,
        paths: Sequence[str] | None = None,
    ) -> CommitGraph:
        """Extract a typed `CommitGraph` for the Go files of `commit_sha`."""
        self._adopt_root(repo_root)
        self._ensure_go()
        blobs = read_blobs(self._repo_root, commit_sha)
        sources = sorted(p for p in blobs if _is_go_source(p))
        if paths is None:
            targets = sources
        else:
            wanted = {normalize_posix_path(p) for p in paths}
            targets = [p for p in sources if p in wanted]

        file_facts: dict[str, FileFacts] = {}
        modules = _module_dirs(list(blobs))
        raw_results: dict[str, dict[str, Any]] = {}
        if targets and modules:
            if self._scratch is None:
                self._scratch = ScratchTree(self._repo_root, namespace="go-scratch")
            self._scratch.sync(
                {p: b for p, b in blobs.items() if not any(x in _SYNC_SKIP_DIRS for x in p.split("/"))}
            )
            raw_results = self._extract_rpc(modules, targets)

        if not self._parser_loaded:
            self._parser = _load_go_parser()
            self._parser_loaded = True

        for rel in targets:
            raw_bytes = blobs.get(rel, b"")
            payload = raw_results.get(rel)
            if payload is None or not payload.get("loaded"):
                reason = (payload or {}).get("load_error") or "no Go package in this commit loads this file"
                file_facts[rel] = FileFacts(
                    path=rel,
                    blob_sha=sha(raw_bytes),
                    symbols=(),
                    references=(),
                    contracts=(),
                    uncertainties=(
                        Uncertainty(
                            id=_unc_id(rel, "unloaded"),
                            scope_file=rel,
                            scope_symbol=f"go:{rel}#*",
                            kind="go_unloaded_file",
                            detail=str(reason)[:160],
                            span=Span(file=rel, line=1, col=1, end_line=1, end_col=1),
                        ),
                    ),
                )
                continue
            symbols = tuple(
                _symbol_from_dict(item, f"{rel}.symbols[{i}]") for i, item in enumerate(payload.get("symbols", ()))
            )
            references = tuple(
                _reference_from_dict(item, f"{rel}.references[{i}]")
                for i, item in enumerate(payload.get("references", ()))
            )
            contracts = tuple(
                _contract_from_dict(item, f"{rel}.contracts[{i}]")
                for i, item in enumerate(payload.get("contracts", ()))
            )
            uncertainties = [
                _uncertainty_from_dict(item, f"{rel}.uncertainties[{i}]")
                for i, item in enumerate(payload.get("uncertainties", ()))
            ]
            resolved: set[tuple[int, int]] = set()
            for pair in payload.get("resolved_sites", ()):
                if isinstance(pair, list) and len(pair) == 2 and all(isinstance(v, int) for v in pair):
                    resolved.add((pair[0], pair[1]))
            uncertainties.extend(_cross_check_tree_sitter(rel, raw_bytes, resolved, self._parser))
            file_facts[rel] = FileFacts(
                path=rel,
                blob_sha=sha(raw_bytes),
                symbols=symbols,
                references=references,
                contracts=contracts,
                uncertainties=tuple(uncertainties),
            )

        config = {p: b for p, b in blobs.items() if _is_config_path(p)}
        return CommitGraph(
            commit_sha=commit_sha,
            env_hash=env_fingerprint("go", self._tool_version(), config),
            adapter="go",
            schema_version=SCHEMA_VERSION,
            files=file_facts,
        )

    # --- shutdown ---------------------------------------------------------------------------------

    def _terminate(self) -> None:
        proc = self._worker
        self._worker = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    self._req_id += 1
                    proc.stdin.write((json.dumps({"id": self._req_id, "cmd": "shutdown"}) + "\n").encode("utf-8"))
                    proc.stdin.flush()
                except OSError:
                    pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        finally:
            for handle in (proc.stdin, proc.stdout, proc.stderr):
                if handle is not None:
                    try:
                        handle.close()
                    except OSError:
                        pass
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=1.0)
                self._stderr_thread = None

    def close(self) -> None:
        """Stop the worker and release the scratch tree."""
        self._terminate()
        if self._scratch is not None:
            self._scratch.close()
            self._scratch = None


__all__ = ["GoAdapter", "ensure_worker", "resolve_go"]
