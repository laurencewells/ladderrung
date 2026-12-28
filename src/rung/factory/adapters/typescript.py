"""Warm TypeScript LanguageService semantic adapter with Tree-sitter completeness cross-check."""

from __future__ import annotations

import collections
import json
import os
import posixpath
import subprocess
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import IO, Any, cast

from rung.factory.adapters import AdapterUnavailable
from rung.factory.canon import enc, env_fingerprint, normalize_posix_path, sha
from rung.factory.git_ops import list_tree_paths, read_blobs
from rung.factory.ir import (
    SCHEMA_VERSION,
    CommitGraph,
    Contract,
    FileFacts,
    Reference,
    Span,
    Symbol,
    Uncertainty,
    ValueFact,
    _contract_from_dict,
    _reference_from_dict,
    _symbol_from_dict,
    _uncertainty_from_dict,
    _value_fact_from_dict,
)

_WORKER_SCRIPT = Path(__file__).with_name("ts_worker.mjs")
_SOURCE_EXTS = (".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs")
_DECL_SUFFIXES = (".d.ts", ".d.mts", ".d.cts")
_TS_CHECKED_EXTS = (".ts", ".tsx", ".mts", ".cts")
_LOCKFILE_NAMES = frozenset({"package.json", "package-lock.json", "yarn.lock", "pnpm-lock.yaml"})
# Bumped whenever the worker's emitted facts change, so warm external caches never serve graphs written
# by an older worker (for example graphs without route contracts, which would hide route moves).
_TS_FACTS_REV = "routes5-wire1-fetch-helpers-objmembers3-values3"


def _is_valid_ts_lib_path(candidate: Path) -> bool:
    if (candidate / "lib" / "typescript.js").is_file():
        return True
    return candidate.is_file() and candidate.name == "typescript.js"


def resolve_typescript_lib(repo_root: Path, ts_lib: Path | None = None) -> Path:
    """Resolve the TypeScript compiler package directory or `typescript.js`, failing closed if missing."""
    if ts_lib is not None:
        resolved = ts_lib.expanduser().resolve()
        if _is_valid_ts_lib_path(resolved):
            return resolved
        raise AdapterUnavailable(
            f"TypeScript compiler (`typescript`) not found at `--ts-lib` path {resolved}; "
            "run `npm install` or pass a valid `--ts-lib` path."
        )

    env_val = os.environ.get("RUNG_TS_LIB", "").strip()
    if env_val:
        resolved = Path(env_val).expanduser().resolve()
        if _is_valid_ts_lib_path(resolved):
            return resolved
        raise AdapterUnavailable(
            f"TypeScript compiler (`typescript`) not found at `$RUNG_TS_LIB` path {resolved}; "
            "run `npm install` or pass `--ts-lib`."
        )

    repo_ts = (repo_root / "node_modules" / "typescript").resolve()
    if _is_valid_ts_lib_path(repo_ts):
        return repo_ts

    raise AdapterUnavailable(
        f"TypeScript compiler (`typescript`) not found in {repo_ts}; "
        "run `npm install` in the repository or pass `--ts-lib` / set `$RUNG_TS_LIB`."
    )


def _read_ts_version_from_pkg(ts_lib_path: Path) -> str | None:
    pkg_dir = ts_lib_path.parent.parent if ts_lib_path.is_file() else ts_lib_path
    pkg_json = pkg_dir / "package.json"
    try:
        data = json.loads(pkg_json.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    version = data.get("version")
    return version if isinstance(version, str) and version else None


def _ts_tool_version(ts_version: str) -> str:
    return f"{ts_version}+facts-{_TS_FACTS_REV}"


def _is_in_node_modules(posix_path: str) -> bool:
    parts = posix_path.split("/")
    return "node_modules" in parts or ".git" in parts


def _is_config_path(posix_path: str) -> bool:
    if _is_in_node_modules(posix_path):
        return False
    name = posix_path.rsplit("/", 1)[-1]
    if name in _LOCKFILE_NAMES:
        return True
    return name.startswith("tsconfig") and name.endswith(".json")


def _is_tsconfig_path(posix_path: str) -> bool:
    if _is_in_node_modules(posix_path):
        return False
    name = posix_path.rsplit("/", 1)[-1]
    return name.startswith("tsconfig") and name.endswith(".json")


def _is_ts_source_or_decl(posix_path: str) -> bool:
    if _is_in_node_modules(posix_path):
        return False
    lower = posix_path.lower()
    return lower.endswith(_SOURCE_EXTS)


def _is_extract_target(posix_path: str) -> bool:
    if _is_in_node_modules(posix_path):
        return False
    lower = posix_path.lower()
    return lower.endswith(_SOURCE_EXTS) and not lower.endswith(_DECL_SUFFIXES)


def _decode_source_blob(raw: bytes) -> str | None:
    if b"\x00" in raw:
        return None
    return raw.decode("utf-8", errors="replace")


def _imported_file_hash(blobs: Mapping[str, bytes], importer: str, spec: str) -> str:
    """Hash of the contents of a file that isn't code. A path alias (`@/a.json`) isn't resolved: every file it may
    mean counts."""
    if spec.startswith("."):
        paths = [posixpath.normpath(posixpath.join(posixpath.dirname(importer), spec))]
    else:
        tail = spec.split("/", 1)[-1]
        paths = [p for p in blobs if p == tail or p.endswith(f"/{tail}")]
    return sha(enc("files/1", spec, *[part for p in sorted(paths) for part in (p, sha(blobs.get(p, b"")))]))


def _name_file_contents(raw: Any, hashes: Mapping[str, str]) -> None:
    """Put each file's hash in place of the `file:` mark the worker left in an expression."""
    todo = [raw]
    while todo:
        item = todo.pop()
        if isinstance(item, dict):
            todo.extend(item.values())
        elif isinstance(item, (list, tuple)):
            if isinstance(item, list) and len(item) > 1 and item[0] == "opaque" and item[1] in hashes:
                item[1] = hashes[item[1]]
            todo.extend(item)


def _value_facts(raw: Sequence[Any], rel_path: str) -> tuple[ValueFact, ...]:
    """A file's value facts. A symbol with one that is malformed gets none, so it counts as code that can't be read:
    a reader's mistake never fails the whole extraction."""
    facts: list[ValueFact] = []
    bad: set[object] = set()
    for idx, item in enumerate(raw):
        try:
            facts.append(_value_fact_from_dict(item, f"{rel_path}.values[{idx}]"))
        except (TypeError, ValueError):
            bad.add(item.get("owner_id") if isinstance(item, dict) else None)
    return tuple(f for f in facts if f.owner_id not in bad)


def _pick_tsconfig_path(virtual_files: dict[str, str]) -> str | None:
    if "tsconfig.json" in virtual_files:
        return "tsconfig.json"
    candidates = sorted(p for p in virtual_files if p.rsplit("/", 1)[-1] == "tsconfig.json")
    return candidates[0] if candidates else None


def _ts_col_from_utf8_byte_col(line_bytes: bytes, byte_col: int) -> int:
    prefix = line_bytes[: max(0, byte_col)].decode("utf-8", errors="replace")
    return len(prefix.encode("utf-16-le")) // 2 + 1


def _tree_sitter_language_for_path(posix_path: str) -> str | None:
    lower = posix_path.lower()
    if lower.endswith(_DECL_SUFFIXES):
        return None
    if lower.endswith((".tsx", ".jsx")):
        return "tsx"
    if lower.endswith((".ts", ".mts", ".cts")):
        return "typescript"
    if lower.endswith((".js", ".mjs", ".cjs")):
        return "javascript"
    return None


def _load_ts_parser(lang_name: str) -> Any | None:
    try:
        from tree_sitter_language_pack import get_parser
    except ImportError:
        return None
    try:
        return get_parser(lang_name)  # type: ignore[arg-type]
    except Exception:
        return None


def _cross_check_tree_sitter(
    rel_path: str,
    raw_bytes: bytes,
    resolved_sites: set[tuple[int, int]],
    existing_uncertainties: list[Uncertainty],
    parsers: dict[str, Any | None],
) -> list[Uncertainty]:
    lang_name = _tree_sitter_language_for_path(rel_path)
    if lang_name is None:
        return []
    if lang_name not in parsers:
        parsers[lang_name] = _load_ts_parser(lang_name)
    parser = parsers[lang_name]
    if parser is None:
        return []

    tree = parser.parse(raw_bytes)
    raw_lines = raw_bytes.splitlines(keepends=True)
    if not raw_lines:
        raw_lines = [b""]

    covered_starts = {(u.span.line, u.span.col) for u in existing_uncertainties}
    added: list[Uncertainty] = []
    seen_added: set[tuple[int, int, str]] = set()

    stack: list[Any] = [tree.root_node]
    while stack:
        node = stack.pop()
        children = node.children
        if children:
            stack.extend(reversed(children))
        node_type = node.type
        if node_type not in ("call_expression", "subscript_expression"):
            continue
        start_row, start_byte_col = node.start_point
        end_row, end_byte_col = node.end_point
        line = start_row + 1
        line_bytes = raw_lines[start_row] if start_row < len(raw_lines) else b""
        col = _ts_col_from_utf8_byte_col(line_bytes, start_byte_col)

        if (line, col) in resolved_sites or (line, col) in covered_starts:
            continue
        dedup_key = (line, col, node_type)
        if dedup_key in seen_added:
            continue
        seen_added.add(dedup_key)

        end_line = end_row + 1
        end_line_bytes = raw_lines[end_row] if end_row < len(raw_lines) else b""
        end_col = _ts_col_from_utf8_byte_col(end_line_bytes, end_byte_col)

        snippet_raw = raw_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")
        snippet = " ".join(snippet_raw.split())
        if len(snippet) > 160:
            snippet = snippet[:157] + "..."

        added.append(
            Uncertainty(
                id="unc:" + sha(enc("unc/ts-syntax", rel_path, str(line), str(col), node_type)).split(":", 1)[1][:16],
                scope_file=rel_path,
                scope_symbol=f"ts:{rel_path}#*",
                kind="unresolved_syntax",
                detail=snippet,
                span=Span(file=rel_path, line=line, col=col, end_line=end_line, end_col=end_col),
            )
        )
    return added


class TypeScriptAdapter:
    """Warm compiler-backed TypeScript semantic adapter reusing a persistent Node worker."""

    def __init__(
        self,
        repo_root: Path,
        *,
        ts_lib: Path | None = None,
        node_bin: str = "node",
    ) -> None:
        self._repo_root = repo_root.resolve()
        self._explicit_ts_lib = ts_lib
        self._node_bin = node_bin
        self._ts_lib_path: Path | None = None
        self._ts_version: str | None = None
        self._worker_proc: subprocess.Popen[bytes] | None = None
        self._stderr_lines: collections.deque[str] = collections.deque(maxlen=50)
        self._stderr_thread: threading.Thread | None = None
        self._req_id = 0
        self._loaded_files: dict[str, str] = {}
        self._loaded_tsconfig: str | None = None
        self._initialized = False
        self._parsers: dict[str, Any | None] = {}
        self._env_hash_cache: dict[tuple[str, str], str] = {}

    def __enter__(self) -> TypeScriptAdapter:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _ensure_ts_lib(self) -> Path:
        if self._ts_lib_path is None:
            self._ts_lib_path = resolve_typescript_lib(self._repo_root, self._explicit_ts_lib)
        return self._ts_lib_path

    def _ensure_ts_version(self, repo_root: Path, commit_sha: str) -> str:
        if self._ts_version is not None:
            return self._ts_version
        ts_lib_path = self._ensure_ts_lib()
        pkg_version = _read_ts_version_from_pkg(ts_lib_path)
        if pkg_version is not None:
            self._ts_version = pkg_version
            return pkg_version
        blobs = read_blobs(repo_root, commit_sha)
        virtual_files, tsconfig_path = self._collect_virtual_files(blobs)
        self._start_and_init_worker(virtual_files, tsconfig_path)
        assert self._ts_version is not None
        return self._ts_version

    def env_hash(self, repo_root: Path, commit_sha: str) -> str:
        """Compute canonical environment fingerprint across TS version and project config/lockfiles."""
        key = (str(repo_root.resolve()), commit_sha)
        cached = self._env_hash_cache.get(key)
        if cached is not None:
            return cached
        ts_version = self._ensure_ts_version(repo_root, commit_sha)
        config_paths = [p for p in list_tree_paths(repo_root, commit_sha) if _is_config_path(p)]
        config_blobs = read_blobs(repo_root, commit_sha, paths=config_paths) if config_paths else {}
        result = env_fingerprint("ts", _ts_tool_version(ts_version), config_blobs)
        self._env_hash_cache[key] = result
        return result

    def _collect_virtual_files(self, blobs: dict[str, bytes]) -> tuple[dict[str, str], str | None]:
        virtual_files: dict[str, str] = {}
        for path, raw in blobs.items():
            if not (_is_ts_source_or_decl(path) or _is_config_path(path)):
                continue
            decoded = _decode_source_blob(raw)
            if decoded is not None:
                virtual_files[path] = decoded
        return virtual_files, _pick_tsconfig_path(virtual_files)

    def _drain_stderr(self, stream: IO[bytes]) -> None:
        try:
            for raw_line in iter(stream.readline, b""):
                line = raw_line.decode("utf-8", errors="replace").rstrip()
                if line:
                    self._stderr_lines.append(line)
        except OSError:
            pass

    def _spawn_worker(self) -> None:
        self._terminate_worker()
        self._stderr_lines.clear()
        try:
            proc = subprocess.Popen(
                [self._node_bin, str(_WORKER_SCRIPT)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except OSError as exc:
            raise AdapterUnavailable(
                f"Node.js runtime (`{self._node_bin}`) is required for TypeScript analysis: {exc}"
            ) from exc

        self._worker_proc = proc
        self._initialized = False
        if proc.stderr is not None:
            t = threading.Thread(target=self._drain_stderr, args=(proc.stderr,), daemon=True)
            t.start()
            self._stderr_thread = t

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        proc = self._worker_proc
        if proc is None or proc.poll() is not None or proc.stdin is None or proc.stdout is None:
            raise EOFError("TypeScript worker process is not running")

        self._req_id += 1
        req = dict(payload)
        req["id"] = self._req_id
        encoded = (json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8")
        try:
            proc.stdin.write(encoded)
            proc.stdin.flush()
            raw_resp = proc.stdout.readline()
        except OSError as exc:
            raise EOFError(f"TypeScript worker I/O failed: {exc}") from exc

        if not raw_resp:
            err_tail = "; ".join(self._stderr_lines)
            raise EOFError(f"TypeScript worker exited unexpectedly ({err_tail or 'no stderr'})")

        try:
            resp = json.loads(raw_resp.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AdapterUnavailable(f"TypeScript worker returned malformed JSON: {exc}") from exc

        if not isinstance(resp, dict):
            raise AdapterUnavailable("TypeScript worker returned non-object response")
        if not resp.get("ok"):
            err_msg = str(resp.get("error") or "unknown TypeScript worker error")
            raise AdapterUnavailable(f"TypeScript worker error: {err_msg}")
        return resp

    def _start_and_init_worker(
        self,
        virtual_files: dict[str, str],
        tsconfig_path: str | None,
    ) -> None:
        ts_lib_path = self._ensure_ts_lib()
        if self._worker_proc is None or self._worker_proc.poll() is not None:
            self._spawn_worker()

        resp = self._rpc(
            {
                "cmd": "init",
                "tsLibPath": str(ts_lib_path),
                "repoRoot": str(self._repo_root),
                "tsconfigPath": tsconfig_path,
                "files": virtual_files,
            }
        )
        ts_version = resp.get("tsVersion")
        if isinstance(ts_version, str) and ts_version:
            self._ts_version = ts_version
        self._loaded_files = dict(virtual_files)
        self._loaded_tsconfig = tsconfig_path
        self._initialized = True

    def _compute_patch(self, virtual_files: dict[str, str]) -> dict[str, str | None]:
        patch: dict[str, str | None] = {}
        for removed_path in self._loaded_files.keys() - virtual_files.keys():
            patch[removed_path] = None
        for path, text in virtual_files.items():
            if self._loaded_files.get(path) != text:
                patch[path] = text
        return patch

    def _tsconfig_changed(self, virtual_files: dict[str, str], tsconfig_path: str | None) -> bool:
        if tsconfig_path != self._loaded_tsconfig:
            return True
        old_cfgs = {k: v for k, v in self._loaded_files.items() if _is_tsconfig_path(k)}
        new_cfgs = {k: v for k, v in virtual_files.items() if _is_tsconfig_path(k)}
        return old_cfgs != new_cfgs

    def _worker_extract(
        self,
        files_patch: dict[str, str | None],
        target_paths: list[str],
    ) -> dict[str, Any]:
        return self._worker_call("extract", files_patch, target_paths)

    def _worker_call(
        self,
        cmd: str,
        files_patch: dict[str, str | None],
        target_paths: list[str],
    ) -> dict[str, Any]:
        resp = self._rpc(
            {
                "cmd": "diagnostics" if cmd == "diagnostics_all" else cmd,
                "files": files_patch,
                "targetPaths": target_paths,
                "allFiles": cmd == "diagnostics_all",
            }
        )
        raw_files = resp.get("files")
        if not isinstance(raw_files, dict):
            raise AdapterUnavailable(f"TypeScript worker {cmd} response missing `files` map")
        return cast(dict[str, Any], raw_files)

    def _run_extract_with_recovery(
        self,
        virtual_files: dict[str, str],
        tsconfig_path: str | None,
        target_paths: list[str],
        cmd: str = "extract",
    ) -> dict[str, Any]:
        for attempt in range(2):
            try:
                if (
                    not self._initialized
                    or self._worker_proc is None
                    or self._worker_proc.poll() is not None
                    or self._tsconfig_changed(virtual_files, tsconfig_path)
                ):
                    self._start_and_init_worker(virtual_files, tsconfig_path)
                    patch: dict[str, str | None] = {}
                else:
                    patch = self._compute_patch(virtual_files)

                if cmd == "extract":
                    result = self._worker_extract(patch, target_paths)
                else:
                    result = self._worker_call(cmd, patch, target_paths)
                self._loaded_files = dict(virtual_files)
                self._loaded_tsconfig = tsconfig_path
                return result
            except EOFError as exc:
                self._terminate_worker()
                if attempt == 1:
                    raise AdapterUnavailable(f"TypeScript worker crashed repeatedly: {exc}") from exc
        raise AssertionError("unreachable")

    def extract(
        self,
        repo_root: Path,
        commit_sha: str,
        paths: Sequence[str] | None = None,
    ) -> CommitGraph:
        """Extract a typed `CommitGraph` for `commit_sha` using the warm TypeScript worker."""
        resolved_root = repo_root.resolve()
        if resolved_root != self._repo_root:
            self._repo_root = resolved_root
            self._terminate_worker()

        self._ensure_ts_lib()
        blobs = read_blobs(self._repo_root, commit_sha)
        virtual_files, tsconfig_path = self._collect_virtual_files(blobs)

        if paths is None:
            target_paths = sorted(p for p in virtual_files if _is_extract_target(p))
        else:
            seen: set[str] = set()
            target_paths = []
            for raw_p in paths:
                norm_p = normalize_posix_path(raw_p)
                if norm_p in seen:
                    continue
                seen.add(norm_p)
                if norm_p in virtual_files and _is_extract_target(norm_p):
                    target_paths.append(norm_p)

        raw_results = self._run_extract_with_recovery(virtual_files, tsconfig_path, target_paths)

        ts_version = self._ensure_ts_version(self._repo_root, commit_sha)
        config_blobs = {p: raw for p, raw in blobs.items() if _is_config_path(p)}
        env_hash = env_fingerprint("ts", _ts_tool_version(ts_version), config_blobs)

        file_facts: dict[str, FileFacts] = {}
        for rel_path in target_paths:
            raw_bytes = blobs.get(rel_path, b"")
            blob_sha = sha(raw_bytes)
            payload = raw_results.get(rel_path, {})
            if payload.get("value_files"):
                hashes = {f"file:{spec}": _imported_file_hash(blobs, rel_path, spec) for spec in payload["value_files"]}
                _name_file_contents(payload.get("values", ()), hashes)
                _name_file_contents(payload.get("references", ()), hashes)

            symbols: tuple[Symbol, ...] = tuple(
                _symbol_from_dict(item, f"{rel_path}.symbols[{idx}]")
                for idx, item in enumerate(payload.get("symbols", ()))
            )
            references: tuple[Reference, ...] = tuple(
                _reference_from_dict(item, f"{rel_path}.references[{idx}]")
                for idx, item in enumerate(payload.get("references", ()))
            )
            contracts: tuple[Contract, ...] = tuple(
                _contract_from_dict(item, f"{rel_path}.contracts[{idx}]")
                for idx, item in enumerate(payload.get("contracts", ()))
            )
            uncertainties_list: list[Uncertainty] = [
                _uncertainty_from_dict(item, f"{rel_path}.uncertainties[{idx}]")
                for idx, item in enumerate(payload.get("uncertainties", ()))
            ]

            resolved_sites_raw = payload.get("resolved_sites", ())
            resolved_sites: set[tuple[int, int]] = set()
            for pair in resolved_sites_raw:
                if isinstance(pair, Sequence) and len(pair) == 2:
                    r_line, r_col = pair[0], pair[1]
                    if isinstance(r_line, int) and isinstance(r_col, int):
                        resolved_sites.add((r_line, r_col))

            uncertainties_list.extend(
                _cross_check_tree_sitter(
                    rel_path,
                    raw_bytes,
                    resolved_sites,
                    uncertainties_list,
                    self._parsers,
                )
            )

            file_facts[rel_path] = FileFacts(
                path=rel_path,
                blob_sha=blob_sha,
                symbols=symbols,
                references=references,
                contracts=contracts,
                uncertainties=tuple(uncertainties_list),
                values=_value_facts(payload.get("values", ()), rel_path),
            )

        return CommitGraph(
            commit_sha=commit_sha,
            env_hash=env_hash,
            adapter="ts",
            schema_version=SCHEMA_VERSION,
            files=file_facts,
        )

    def typecheck(
        self, repo_root: Path, commit_sha: str, paths: Sequence[str] | None = None
    ) -> dict[str, list[dict[str, Any]]]:
        """Compiler diagnostics of the TypeScript files among `paths` at `commit_sha` (others are omitted), or of
        every project source file in the program when `paths` is None.

        Each diagnostic is `{"code", "line", "col", "category", "message"}`. A path the program does not include
        is omitted too, so a missing key means "not checked", never "clean".
        """
        resolved_root = repo_root.resolve()
        if resolved_root != self._repo_root:
            self._repo_root = resolved_root
            self._terminate_worker()
        self._ensure_ts_lib()
        blobs = read_blobs(self._repo_root, commit_sha)
        virtual_files, tsconfig_path = self._collect_virtual_files(blobs)
        # JavaScript is only type-checked under checkJs; without it a JS file reports no errors, which would read
        # as "compiles". Only TypeScript sources are checked, so a JS file is never confirmed clean.
        checkable = {p for p in virtual_files if _is_extract_target(p) and p.lower().endswith(_TS_CHECKED_EXTS)}
        if paths is None:
            if not checkable:
                return {}
            raw = self._run_extract_with_recovery(virtual_files, tsconfig_path, [], cmd="diagnostics_all")
            targets = sorted(p for p in raw if p in checkable)
        else:
            targets = sorted({normalize_posix_path(p) for p in paths} & checkable)
            if not targets:
                return {}
            raw = self._run_extract_with_recovery(virtual_files, tsconfig_path, targets, cmd="diagnostics")
        out: dict[str, list[dict[str, Any]]] = {}
        for rel in targets:
            diags = raw.get(rel)
            if isinstance(diags, list):
                out[rel] = [d for d in diags if isinstance(d, dict)]
        return out

    def _terminate_worker(self) -> None:
        proc = self._worker_proc
        self._worker_proc = None
        self._initialized = False
        self._loaded_files = {}
        self._loaded_tsconfig = None
        if proc is None:
            return

        try:
            if proc.poll() is None and proc.stdin is not None:
                try:
                    self._req_id += 1
                    msg = (json.dumps({"id": self._req_id, "cmd": "shutdown"}) + "\n").encode("utf-8")
                    proc.stdin.write(msg)
                    proc.stdin.flush()
                except OSError:
                    pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.terminate()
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
        """Gracefully shut down the warm Node.js TypeScript worker process."""
        self._terminate_worker()


__all__ = ["TypeScriptAdapter", "resolve_typescript_lib"]
