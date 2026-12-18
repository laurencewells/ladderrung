"""Warm `pyright-langserver` session used as the Python symbol resolver.

Resolution is delegated to Pyright (principle 3): the Python adapter's AST walk finds
the name/attribute/import sites and asks this session where each one is defined.

Scratch tree: the analysed commit's `.py` files (plus config files) are materialised
from git blobs under ``<default_cache_dir>/py-scratch/<sha of repo_root path>``. The
repository itself is never written to (principle 8).

Server configuration is supplied through LSP ``workspace/configuration`` answers so the
analysis does not depend on the machine's site-packages (``useLibraryCodeForTypes``
is off and no interpreter environment is configured).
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
import uuid
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import IO, Any

from rung.factory.adapters import AdapterUnavailable
from rung.factory.cache import default_cache_dir
from rung.factory.canon import sha

PYRIGHT_PIN = "1.1.414"
_SCRATCH_LOCK_NAME = ".rung-scratch.lock"
_TOOL_CACHE_ROOT = Path.home() / ".cache" / "rung" / "tools"
_INSTALL_HINT = (
    f"npm install --prefix ~/.cache/rung/tools/pyright-{PYRIGHT_PIN} pyright@{PYRIGHT_PIN}"
)
DEFAULT_TIMEOUT_S = 120.0
# A batch scales with its size (0.05 s per query) on top of the floor; the floor is the explicit
# `pyright_timeout_s`, else `$RUNG_PYRIGHT_TIMEOUT_S`, else DEFAULT_TIMEOUT_S. Timeouts never enter
# env_hash or any fact: they only decide whether an answer arrives.
PER_QUERY_TIMEOUT_S = 0.05
WRITE_TIMEOUT_S = 60.0


def _timeout_floor_from_env() -> float:
    raw = os.environ.get("RUNG_PYRIGHT_TIMEOUT_S", "").strip()
    try:
        value = float(raw) if raw else DEFAULT_TIMEOUT_S
    except ValueError:
        return DEFAULT_TIMEOUT_S
    return value if value > 0 else DEFAULT_TIMEOUT_S


def batch_timeout_s(n_queries: int, floor: float | None = None) -> float:
    """Deadline for a batch of `n_queries` definition requests: `max(floor, 0.05 * n)` seconds."""
    base = floor if floor is not None else _timeout_floor_from_env()
    return max(base, PER_QUERY_TIMEOUT_S * n_queries)


class PyrightTimeout(TimeoutError):
    """A language-server request did not answer within its timeout."""


class _SessionDied(EOFError):
    """The language-server process closed its stdout or exited."""


_PYRIGHT_WIN_EXTS = ("", ".cmd", ".exe", ".bat")


def _langserver_from(candidate: Path) -> Path | None:
    """Map a `pyright` or `pyright-langserver` path to the langserver executable beside it."""
    if not candidate.exists():
        return None
    name = candidate.name
    if os.name != "nt":
        if name == "pyright-langserver":
            return candidate
        if name == "pyright":
            sibling = candidate.with_name("pyright-langserver")
            return sibling if sibling.exists() else None
        return None
    stem = candidate.stem.lower()
    suffix = candidate.suffix.lower()
    if stem in ("pyright-langserver", "pyright") and suffix in _PYRIGHT_WIN_EXTS:
        if suffix:
            if stem == "pyright-langserver":
                return candidate
            exts: tuple[str, ...] = (candidate.suffix, ".exe", ".cmd", ".bat", "")
        else:
            exts = (".exe", ".cmd", ".bat", "")
        for ext in exts:
            sibling = candidate.with_name(f"pyright-langserver{ext}")
            if sibling.exists():
                return sibling
    return None


def _pyright_version_for(langserver: Path) -> str:
    """Read the Pyright package version from the `package.json` beside the resolved binary."""
    here = langserver.resolve().parent
    candidates: list[Path] = []
    if here.name == ".bin":
        # Windows npm wrappers in `node_modules/.bin` are `.cmd` files rather than symlinks into `pyright/`.
        candidates.append(here.parent / "pyright" / "package.json")
    candidates.extend(parent / "package.json" for parent in [here, *here.parents])
    for pkg in candidates:
        if pkg.is_file():
            try:
                data = json.loads(pkg.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            if data.get("name") == "pyright" and isinstance(data.get("version"), str):
                return str(data["version"])
    raise AdapterUnavailable(
        f"could not read the Pyright version next to `{langserver}`; reinstall with `{_INSTALL_HINT}`"
    )


def _newest_tool_cache_langserver() -> Path | None:
    if not _TOOL_CACHE_ROOT.is_dir():
        return None
    names = (
        ("pyright-langserver.exe", "pyright-langserver.cmd", "pyright-langserver.bat", "pyright-langserver")
        if os.name == "nt"
        else ("pyright-langserver",)
    )
    candidates: list[tuple[tuple[int, ...], Path]] = []
    for entry in _TOOL_CACHE_ROOT.glob("pyright-*"):
        bin_dir = entry / "node_modules" / ".bin"
        bin_path = next((bin_dir / n for n in names if (bin_dir / n).exists()), None)
        if bin_path is None:
            continue
        try:
            key = tuple(int(p) for p in entry.name.removeprefix("pyright-").split("."))
        except ValueError:
            key = (0,)
        candidates.append((key, bin_path))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def resolve_pyright_langserver(
    repo_root: Path,
    explicit: str | Path | None = None,
) -> tuple[Path, str]:
    """Locate `pyright-langserver` and its Pyright version, failing closed with an install hint.

    Order: explicit argument, `$RUNG_PYRIGHT`, the project's `.venv/bin` (or `.venv/Scripts`), `node_modules/.bin`,
    `PATH`, then the newest pinned tool cache under `~/.cache/rung/tools/pyright-*`.
    """
    if explicit is not None:
        found = _langserver_from(Path(explicit).expanduser().absolute())
        if found is None:
            raise AdapterUnavailable(
                f"Pyright (`--pyright-bin`) not found at {explicit}; pass `pyright-langserver` or `pyright`."
            )
        return found, _pyright_version_for(found)

    env_val = os.environ.get("RUNG_PYRIGHT", "").strip()
    if env_val:
        found = _langserver_from(Path(env_val).expanduser().absolute())
        if found is None:
            raise AdapterUnavailable(
                f"Pyright not found at `$RUNG_PYRIGHT` path {env_val}; point it at `pyright-langserver`."
            )
        return found, _pyright_version_for(found)

    project_dirs = [
        repo_root / ".venv" / ("Scripts" if os.name == "nt" else "bin"),
        repo_root / "node_modules" / ".bin",
    ]
    names = (
        (
            "pyright.exe",
            "pyright.cmd",
            "pyright",
            "pyright-langserver.exe",
            "pyright-langserver.cmd",
            "pyright-langserver",
        )
        if os.name == "nt"
        else ("pyright", "pyright-langserver")
    )
    for bin_dir in project_dirs:
        for name in names:
            found = _langserver_from(bin_dir / name)
            if found is not None:
                return found, _pyright_version_for(found)

    on_path = shutil.which("pyright-langserver") or shutil.which("pyright")
    if on_path:
        found = _langserver_from(Path(on_path))
        if found is not None:
            return found, _pyright_version_for(found)

    cached = _newest_tool_cache_langserver()
    if cached is not None:
        return cached, _pyright_version_for(cached)

    raise AdapterUnavailable(
        "Pyright (`pyright-langserver`) is required for Python analysis and was not found "
        f"in the project, PATH, or the tool cache; run `{_INSTALL_HINT}` or set `$RUNG_PYRIGHT`."
    )


def utf16_col(line_bytes: bytes, byte_col: int) -> int:
    """Convert a UTF-8 byte column (ast `col_offset`) into an LSP UTF-16 character offset (0-based)."""
    prefix = line_bytes[: max(0, byte_col)].decode("utf-8", errors="replace")
    return len(prefix.encode("utf-16-le")) // 2


def _file_uri(path: Path) -> str:
    return path.as_uri()


def _try_lock_nb(fd: int) -> bool:
    """Acquire an exclusive non-blocking file lock on `fd`; return False if another instance holds it."""
    try:
        import fcntl
    except ImportError:
        import msvcrt

        locking = getattr(msvcrt, "locking")  # noqa: B009 (Windows-only API, absent from other stubs)
        lk_nblck = getattr(msvcrt, "LK_NBLCK")  # noqa: B009
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            locking(fd, lk_nblck, 1)
            return True
        except OSError:
            return False
    flock = getattr(fcntl, "flock")  # noqa: B009 (POSIX-only API, absent from Windows stubs)
    lock_ex = getattr(fcntl, "LOCK_EX")  # noqa: B009
    lock_nb = getattr(fcntl, "LOCK_NB")  # noqa: B009
    try:
        flock(fd, lock_ex | lock_nb)
        return True
    except OSError:
        return False


def _unlock_fd(fd: int) -> None:
    try:
        import fcntl
    except ImportError:
        import msvcrt

        locking = getattr(msvcrt, "locking")  # noqa: B009 (Windows-only API, absent from other stubs)
        lk_unlck = getattr(msvcrt, "LK_UNLCK")  # noqa: B009
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            locking(fd, lk_unlck, 1)
        except OSError:
            pass
    else:
        flock = getattr(fcntl, "flock")  # noqa: B009 (POSIX-only API, absent from Windows stubs)
        lock_un = getattr(fcntl, "LOCK_UN")  # noqa: B009
        try:
            flock(fd, lock_un)
        except OSError:
            pass


class ScratchTree:
    """Materialised commit snapshot outside the analysed repository, updated incrementally.

    One live adapter per repo owns the shared directory: it holds an exclusive file lock on a lock
    file in that directory for its lifetime. A second live instance gets a per-instance sibling
    directory instead of blocking or clobbering. The first sync in a process removes every file
    that is not part of the commit, so stale configs from an earlier process cannot leak in.
    """

    def __init__(self, repo_root: Path, cache_root: Path | None = None, namespace: str = "py-scratch") -> None:
        base = cache_root if cache_root is not None else default_cache_dir()
        key = sha(str(repo_root.resolve()).encode("utf-8")).split(":", 1)[1][:16]
        shared = base / namespace / key
        shared.mkdir(parents=True, exist_ok=True)
        self._lock_fd: int | None = None
        self._private_root: Path | None = None
        lock_fd = os.open(shared / _SCRATCH_LOCK_NAME, os.O_RDWR | os.O_CREAT, 0o644)
        if not _try_lock_nb(lock_fd):
            os.close(lock_fd)
            self.root = base / namespace / f"{key}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
            self._private_root = self.root
        else:
            self._lock_fd = lock_fd
            self.root = shared
        self._primed = False
        self._files: dict[str, bytes] = {}

    def close(self) -> None:
        """Release the lock; a private per-instance directory is removed."""
        if self._lock_fd is not None:
            _unlock_fd(self._lock_fd)
            os.close(self._lock_fd)
            self._lock_fd = None
        if self._private_root is not None:
            shutil.rmtree(self._private_root, ignore_errors=True)
            self._private_root = None
        self._files = {}
        self._primed = False

    def _prime(self) -> None:
        """On the first sync in this process, delete any file left by an earlier run (never the lock)."""
        if self._primed:
            return
        self._primed = True
        if not self.root.is_dir():
            return
        for path in self.root.rglob("*"):
            if path.is_file() or path.is_symlink():
                rel = path.relative_to(self.root).as_posix()
                if rel != _SCRATCH_LOCK_NAME:
                    path.unlink(missing_ok=True)

    @property
    def loaded(self) -> dict[str, bytes]:
        return self._files

    def sync(self, files: dict[str, bytes]) -> dict[str, int]:
        """Make the tree equal `files`; return `{rel: 1|2|3}` for created, changed, deleted paths."""
        self.root.mkdir(parents=True, exist_ok=True)
        self._prime()
        changes: dict[str, int] = {}
        for rel in sorted(self._files.keys() - files.keys()):
            target = self.root / rel
            try:
                target.unlink()
            except FileNotFoundError:
                pass
            changes[rel] = 3
        for rel, content in files.items():
            if self._files.get(rel) == content:
                continue
            target = self.root / rel
            existed = rel in self._files
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            changes[rel] = 2 if existed else 1
        self._files = dict(files)
        return changes

    def abs_path(self, rel: str) -> Path:
        return self.root / rel


class _LspClient:
    """Minimal LSP JSON-RPC client over stdio with Content-Length framing and a reader thread."""

    def __init__(self, langserver: Path) -> None:
        self._langserver = langserver
        self._proc: subprocess.Popen[bytes] | None = None
        self._inbox: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._reader: threading.Thread | None = None
        self._stderr_tail: list[str] = []
        self._next_id = 0
        self.settings: dict[str, Any] = {}
        self.write_timeout_s = WRITE_TIMEOUT_S

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def spawn(self) -> None:
        self.kill()
        try:
            proc = subprocess.Popen(
                [str(self._langserver), "--stdio"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=sys.platform != "win32",
            )
        except OSError as exc:
            raise AdapterUnavailable(f"could not start Pyright (`{self._langserver}`): {exc}") from exc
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
                    # The server stopped reading: kill its process group rather than hang the commit.
                    self.kill()
                    raise AdapterUnavailable(
                        f"Pyright stdin write blocked past {self.write_timeout_s:.0f}s; server killed"
                    )
                written = os.write(fd, frame[:65536])
                frame = frame[written:]
            return

        # Windows `select.select` only accepts sockets; write on a daemon thread and kill the tree on timeout.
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
                f"Pyright stdin write blocked past {self.write_timeout_s:.0f}s; server killed"
            )
        if err:
            exc = err[0]
            if isinstance(exc, OSError):
                raise exc
            raise _SessionDied(f"Pyright stdin write failed: {exc}") from exc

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
            raise _SessionDied("Pyright process is not running")
        payload = b"".join(self._encode_frame(msg) for msg in messages)
        try:
            self._write_frame_with_timeout(proc, memoryview(payload))
        except OSError as exc:
            raise _SessionDied(f"Pyright stdin write failed: {exc}") from exc

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self.send(msg)

    def _answer_server_request(self, msg: dict[str, Any]) -> None:
        method = msg.get("method")
        result: Any = None
        if method == "workspace/configuration":
            items = msg.get("params", {}).get("items", [])
            result = [self._config_section(item.get("section")) for item in items]
        self.send({"jsonrpc": "2.0", "id": msg["id"], "result": result})

    def _config_section(self, section: str | None) -> Any:
        if section is None:
            return self.settings
        if section == "python":
            return self.settings.get("python", {})
        if section == "python.analysis":
            return self.settings.get("python", {}).get("analysis", {})
        if section == "pyright":
            return self.settings.get("pyright", {})
        return None

    def request(self, method: str, params: dict[str, Any] | None, timeout: float) -> Any:
        self._next_id += 1
        req_id = self._next_id
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        self.send(msg)
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise PyrightTimeout(f"Pyright did not answer `{method}` within {timeout:.0f}s")
            try:
                incoming = self._inbox.get(timeout=remaining)
            except queue.Empty:
                raise PyrightTimeout(f"Pyright did not answer `{method}` within {timeout:.0f}s") from None
            if incoming is None:
                tail = "; ".join(self._stderr_tail)
                raise _SessionDied(f"Pyright exited during `{method}` ({tail or 'no stderr'})")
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
                raise AdapterUnavailable(f"Pyright error on `{method}`: {err.get('message', err)}")
            return incoming.get("result")

    def request_many(self, calls: list[tuple[str, dict[str, Any]]], timeout: float) -> list[Any]:
        """Send every request first in one batched write, then collect the answers by id."""
        ids: list[int] = []
        messages: list[dict[str, Any]] = []
        for method, params in calls:
            self._next_id += 1
            ids.append(self._next_id)
            messages.append({"jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params})
        self.send_many(messages)
        results: dict[int, Any] = {}
        pending = set(ids)
        deadline = time.monotonic() + timeout
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise PyrightTimeout(f"Pyright did not answer {len(pending)} batched requests within {timeout:.0f}s")
            try:
                incoming = self._inbox.get(timeout=remaining)
            except queue.Empty:
                raise PyrightTimeout(
                    f"Pyright did not answer {len(pending)} batched requests within {timeout:.0f}s"
                ) from None
            if incoming is None:
                tail = "; ".join(self._stderr_tail)
                raise _SessionDied(f"Pyright exited during a batch ({tail or 'no stderr'})")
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
                raise AdapterUnavailable(f"Pyright error on a batched request: {err.get('message', err)}")
            results[rid] = incoming.get("result")
            pending.discard(rid)
        return [results[rid] for rid in ids]

    def kill(self) -> None:
        """Kill the server and everything it started. Pipes are closed by their reader threads at EOF.

        Closing a stdout pipe from this thread would wait on the reader blocked in that pipe, so a
        grandchild holding the pipe open could stall the caller; the process group is killed instead.
        """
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
        except (OSError, subprocess.TimeoutExpired, PyrightTimeout, _SessionDied, AdapterUnavailable):
            pass
        self.kill()


def pyright_settings(extra_paths: Iterable[str], version_pin: str) -> dict[str, Any]:
    """Analysis settings fed to Pyright; identical on every machine by design.

    `useLibraryCodeForTypes` is off and no interpreter is configured, so site-packages never
    influence results; unresolved third-party imports stay external. `extraPaths` are the
    import roots discovered from the commit's package layout (`backend/`, `src/`, the repo root).
    """
    del version_pin  # recorded in env_hash by the adapter, not sent to the server
    return {
        "python": {
            "analysis": {
                "diagnosticMode": "openFilesOnly",
                "useLibraryCodeForTypes": False,
                "extraPaths": sorted(extra_paths),
                "autoSearchPaths": False,
                "typeCheckingMode": "off",
            },
        },
        "pyright": {"disableLanguageServices": False, "disableOrganizeImports": True},
    }


class PyrightSession:
    """One warm `pyright-langserver` per adapter; restarts once on a crash; scratch-tree backed."""

    def __init__(self, langserver: Path, scratch: ScratchTree, *, timeout: float = DEFAULT_TIMEOUT_S) -> None:
        self._client = _LspClient(langserver)
        self.scratch = scratch
        self._timeout = timeout
        self._open_text: dict[str, str] = {}
        self._open_version: dict[str, int] = {}
        self._extra_paths: tuple[str, ...] = ()
        self._started = False
        self._root_resolved: Path | None = None
        self._uri_rel_cache: dict[str, str | None] = {}

    def _ensure_started(self) -> None:
        if self._started and self._client.alive:
            return
        self._client.spawn()
        root = self.scratch.root
        self._client.settings = pyright_settings(self._extra_paths, "")
        self._client.request(
            "initialize",
            {
                "processId": os.getpid(),
                "rootUri": _file_uri(root),
                "rootPath": str(root),
                "workspaceFolders": [{"uri": _file_uri(root), "name": "scratch"}],
                "capabilities": {
                    "workspace": {
                        "configuration": True,
                        "workspaceFolders": True,
                        "didChangeWatchedFiles": {"dynamicRegistration": False},
                    },
                    "textDocument": {"definition": {"linkSupport": True}, "synchronization": {"didSave": False}},
                    "window": {"workDoneProgress": True},
                },
                "initializationOptions": self._client.settings,
            },
            self._timeout,
        )
        self._client.notify("initialized", {})
        self._open_text.clear()
        self._open_version.clear()
        self._started = True

    def set_extra_paths(self, extra_paths: Iterable[str]) -> None:
        new = tuple(sorted(extra_paths))
        if new != self._extra_paths:
            self._extra_paths = new
            self.restart()

    def restart(self) -> None:
        self._client.kill()
        self._started = False

    def watched_changes(self, changes: dict[str, int]) -> None:
        if not changes or not self._started or not self._client.alive:
            return
        events = [{"uri": _file_uri(self.scratch.abs_path(rel)), "type": kind} for rel, kind in changes.items()]
        self._client.notify("workspace/didChangeWatchedFiles", {"changes": events})

    def _uri(self, rel: str) -> str:
        return _file_uri(self.scratch.abs_path(rel))

    def ensure_open(self, rel: str, text: str) -> None:
        """Open `rel` in the server (or update its text) so definition queries see current content."""
        if self._open_text.get(rel) == text:
            return
        uri = self._uri(rel)
        if rel not in self._open_text:
            self._client.notify(
                "textDocument/didOpen",
                {"textDocument": {"uri": uri, "languageId": "python", "version": 1, "text": text}},
            )
            self._open_version[rel] = 1
        else:
            version = self._open_version.get(rel, 1) + 1
            self._client.notify(
                "textDocument/didChange",
                {"textDocument": {"uri": uri, "version": version}, "contentChanges": [{"text": text}]},
            )
            self._open_version[rel] = version
        self._open_text[rel] = text

    def sync_documents(self, texts: dict[str, str]) -> None:
        """Make the open documents exactly `texts` before any query, so no file answers with stale text.

        Pyright only sees a file's current content once it is opened or changed, and cross-file
        resolution reads every open document; syncing all of them per commit keeps results exact.
        """
        self._ensure_started()
        messages: list[dict[str, Any]] = []
        for rel in sorted(self._open_text.keys() - texts.keys()):
            messages.append(
                {
                    "jsonrpc": "2.0",
                    "method": "textDocument/didClose",
                    "params": {"textDocument": {"uri": self._uri(rel)}},
                }
            )
            self._open_text.pop(rel, None)
            self._open_version.pop(rel, None)
        for rel in sorted(texts):
            text = texts[rel]
            if self._open_text.get(rel) == text:
                continue
            uri = self._uri(rel)
            if rel not in self._open_text:
                messages.append(
                    {
                        "jsonrpc": "2.0",
                        "method": "textDocument/didOpen",
                        "params": {"textDocument": {"uri": uri, "languageId": "python", "version": 1, "text": text}},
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
        self._client.send_many(messages)

    def definition(self, rel: str, text: str, line0: int, char16: int) -> list[tuple[str, int, int]]:
        """Return `(scratch-relative path, 0-based line, 0-based utf-16 char)` targets; empty if none.

        Targets outside the scratch tree (stdlib typeshed, site-packages) are dropped: callers
        treat them as external.
        """
        for attempt in range(2):
            try:
                self._ensure_started()
                self.ensure_open(rel, text)
                result = self._client.request(
                    "textDocument/definition",
                    {
                        "textDocument": {"uri": self._uri(rel)},
                        "position": {"line": line0, "character": char16},
                    },
                    self._timeout,
                )
                return self._targets_from_result(result)
            except _SessionDied:
                self.restart()
                if attempt == 1:
                    raise AdapterUnavailable("Pyright crashed repeatedly during definition queries") from None
        raise AssertionError("unreachable")

    def definitions(self, queries: list[tuple[str, str, int, int]]) -> list[list[tuple[str, int, int]]]:
        """Batch `definition` queries `(rel, text, line0, char16)`; results are returned in query order."""
        if not queries:
            return []
        for attempt in range(2):
            try:
                self._ensure_started()
                for rel, text, _, _ in queries:
                    self.ensure_open(rel, text)
                calls = [
                    (
                        "textDocument/definition",
                        {
                            "textDocument": {"uri": self._uri(rel)},
                            "position": {"line": line0, "character": char16},
                        },
                    )
                    for rel, _, line0, char16 in queries
                ]
                raw = self._client.request_many(calls, batch_timeout_s(len(calls), self._timeout))
                return [self._targets_from_result(item) for item in raw]
            except _SessionDied:
                self.restart()
                if attempt == 1:
                    raise AdapterUnavailable("Pyright crashed repeatedly during definition queries") from None
        raise AssertionError("unreachable")

    def _uri_to_rel(self, uri: str) -> str | None:
        if uri in self._uri_rel_cache:
            return self._uri_rel_cache[uri]
        if self._root_resolved is None:
            self._root_resolved = self.scratch.root.resolve()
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
            # A non-null answer that names no location is a protocol surprise, never "no definition".
            raise AdapterUnavailable(f"Pyright definition answer had no parseable location: {str(result)[:160]}")
        return out

    def close(self) -> None:
        self._client.shutdown()
        self._started = False
        self._open_text.clear()
        self._open_version.clear()
        self.scratch.close()


def _uri_to_path(uri: str) -> str | None:
    from urllib.parse import unquote, urlparse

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


__all__ = [
    "PYRIGHT_PIN",
    "PyrightSession",
    "PyrightTimeout",
    "ScratchTree",
    "batch_timeout_s",
    "resolve_pyright_langserver",
    "utf16_col",
]
