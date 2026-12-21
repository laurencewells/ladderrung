"""Cross-platform portability unit tests for `rung.factory.adapters.pyright_lsp`."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from rung.factory.adapters import AdapterUnavailable


def test_pyright_lsp_imports_without_fcntl() -> None:
    script = (
        "import builtins\n"
        "real_import = builtins.__import__\n"
        "def _no_fcntl(name, *args, **kwargs):\n"
        "    if name == 'fcntl':\n"
        "        raise ImportError('no fcntl on Windows')\n"
        "    return real_import(name, *args, **kwargs)\n"
        "builtins.__import__ = _no_fcntl\n"
        "import rung.factory.adapters.pyright_lsp as mod\n"
        "assert hasattr(mod, 'ScratchTree')\n"
        "assert hasattr(mod, 'PyrightSession')\n"
        "assert hasattr(mod, 'resolve_pyright_langserver')\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_scratch_tree_locks_and_releases_cross_platform(tmp_path: Path) -> None:
    from rung.factory.adapters.pyright_lsp import ScratchTree

    repo = tmp_path / "repo"
    cache_root = tmp_path / "cache"
    first = ScratchTree(repo, cache_root=cache_root)
    second = ScratchTree(repo, cache_root=cache_root)
    try:
        assert second.root != first.root
        first.sync({"pkg/a.py": b"A = 1\n"})
        second.sync({"pkg/a.py": b"B = 2\n"})
        assert (first.root / "pkg" / "a.py").read_bytes() == b"A = 1\n"
        assert (second.root / "pkg" / "a.py").read_bytes() == b"B = 2\n"
    finally:
        second.close()
        first.close()

    third = ScratchTree(repo, cache_root=cache_root)
    try:
        assert third.root == first.root
    finally:
        third.close()


def test_targets_from_result_resolves_file_uris_on_current_platform(tmp_path: Path) -> None:
    from rung.factory.adapters.pyright_lsp import PyrightSession, ScratchTree

    scratch = ScratchTree(tmp_path / "repo", cache_root=tmp_path / "cache")
    try:
        scratch.sync({"pkg/mod.py": b"x = 1\n"})
        session = PyrightSession(tmp_path / "unused", scratch)
        mod_path = scratch.abs_path("pkg/mod.py").resolve()
        uris = [mod_path.as_uri()]
        if sys.platform == "win32":
            # Windows LSP servers commonly percent-encode the colon and lowercase the drive letter.
            drive, rest = str(mod_path).split(":", 1)
            posix_rest = rest.replace("\\", "/")
            uris.append(f"file:///{drive.lower()}%3A{posix_rest}")

        for uri in uris:
            targets = session._targets_from_result(
                [
                    {
                        "uri": uri,
                        "range": {"start": {"line": 3, "character": 4}, "end": {"line": 3, "character": 8}},
                    }
                ]
            )
            assert targets == [("pkg/mod.py", 3, 4)]

        outside = (tmp_path / "outside.py").resolve().as_uri()
        assert (
            session._targets_from_result(
                [{"uri": outside, "range": {"start": {"line": 0, "character": 0}}}]
            )
            == []
        )
    finally:
        scratch.close()


def test_lsp_client_send_timeout_kills_process_and_fails_closed(tmp_path: Path) -> None:
    from rung.factory.adapters.pyright_lsp import _LspClient

    client = _LspClient(tmp_path / "unused")
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=sys.platform != "win32",
    )
    client._proc = proc
    client.write_timeout_s = 0.25
    started = time.monotonic()
    try:
        with pytest.raises(AdapterUnavailable, match="stdin write"):
            client.send({"jsonrpc": "2.0", "method": "big", "params": {"text": "x" * (4 * 1024 * 1024)}})
        assert time.monotonic() - started < 15.0
        assert client._proc is None
        assert proc.poll() is not None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)


class _NtOs:
    """`os` as the adapter sees it on Windows. Setting `os.name` on the real module would also make pathlib build
    WindowsPath objects, which cannot be instantiated off Windows."""

    name = "nt"

    def __getattr__(self, attr: str) -> object:
        return getattr(os, attr)


def test_resolve_pyright_langserver_handles_windows_cmd_wrappers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rung.factory.adapters import pyright_lsp

    monkeypatch.delenv("RUNG_PYRIGHT", raising=False)
    monkeypatch.setattr(pyright_lsp, "os", _NtOs())
    fake_root = tmp_path / "proj"
    bin_dir = fake_root / "node_modules" / ".bin"
    pkg_dir = fake_root / "node_modules" / "pyright"
    bin_dir.mkdir(parents=True)
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "package.json").write_text('{"name": "pyright", "version": "1.1.414"}', encoding="utf-8")
    pyright_cmd = bin_dir / "pyright.cmd"
    langserver_cmd = bin_dir / "pyright-langserver.cmd"
    pyright_cmd.write_text("@echo off\r\n", encoding="utf-8")
    langserver_cmd.write_text("@echo off\r\n", encoding="utf-8")

    found_explicit, ver_explicit = pyright_lsp.resolve_pyright_langserver(fake_root, explicit=pyright_cmd)
    assert found_explicit == langserver_cmd
    assert ver_explicit == "1.1.414"

    found_project, ver_project = pyright_lsp.resolve_pyright_langserver(fake_root)
    assert found_project == langserver_cmd
    assert ver_project == "1.1.414"


def test_langserver_from_prefers_windows_wrappers_over_extensionless_shims(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from rung.factory.adapters import pyright_lsp

    monkeypatch.delenv("RUNG_PYRIGHT", raising=False)
    monkeypatch.setattr(pyright_lsp, "os", _NtOs())
    fake_root = tmp_path / "proj"
    bin_dir = fake_root / "node_modules" / ".bin"
    pkg_dir = fake_root / "node_modules" / "pyright"
    bin_dir.mkdir(parents=True)
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "package.json").write_text('{"name": "pyright", "version": "1.1.414"}', encoding="utf-8")

    # npm writes both POSIX #!/bin/sh shims (extensionless) and Windows .cmd wrappers into node_modules/.bin.
    pyright_shim = bin_dir / "pyright"
    langserver_shim = bin_dir / "pyright-langserver"
    pyright_cmd = bin_dir / "pyright.cmd"
    langserver_cmd = bin_dir / "pyright-langserver.cmd"
    pyright_shim.write_text("#!/bin/sh\n", encoding="utf-8")
    langserver_shim.write_text("#!/bin/sh\n", encoding="utf-8")
    pyright_cmd.write_text("@echo off\r\n", encoding="utf-8")
    langserver_cmd.write_text("@echo off\r\n", encoding="utf-8")

    assert pyright_lsp.resolve_pyright_langserver(fake_root, explicit=pyright_shim) == (langserver_cmd, "1.1.414")
    assert pyright_lsp.resolve_pyright_langserver(fake_root, explicit=langserver_shim) == (langserver_cmd, "1.1.414")

    monkeypatch.setenv("RUNG_PYRIGHT", str(langserver_shim))
    assert pyright_lsp.resolve_pyright_langserver(fake_root) == (langserver_cmd, "1.1.414")
