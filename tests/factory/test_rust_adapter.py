"""Unit and integration tests for `rust-analyzer` discovery, offline fallback, and warm LSP session."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from rung.factory.adapters import AdapterUnavailable
from rung.factory.adapters.rust_analyzer_lsp import (
    RustAnalyzerSession,
    RustAnalyzerTimeout,
    RustScratchTree,
    resolve_cargo,
    resolve_rust_analyzer,
    resolve_rustc_version,
    synthesize_rust_project,
    utf16_col,
)


def _rust_toolchain_mark() -> pytest.MarkDecorator:
    """Skip without `cargo`/`rustc` (fail instead when RUNG_REQUIRE_RUST=1); fail loud when `rustc` is present
    without rust-analyzer. The same policy as `_ensure_stack_toolchain` in test_grounding.py."""
    if resolve_cargo() is None or resolve_rustc_version() == "none":
        if os.environ.get("RUNG_REQUIRE_RUST") == "1":
            pytest.fail("cargo/rustc not found, and RUNG_REQUIRE_RUST=1 says the Rust adapter tests must run")
        return pytest.mark.skip(reason="Rust toolchain (`cargo`/`rustc`) not on PATH, $RUNG_CARGO or ~/.cargo/bin")
    try:
        resolve_rust_analyzer()
    except AdapterUnavailable as exc:
        pytest.fail(f"rust-analyzer is required for the Rust adapter tests while `rustc` is present: {exc}",
                    pytrace=False)
    return pytest.mark.skipif(False, reason="Rust toolchain present")


pytestmark = _rust_toolchain_mark()


def _offline_crate_blobs(*, util_prefix: str = "") -> dict[str, bytes]:
    cargo_toml = (
        '[package]\n'
        'name = "offline-demo"\n'
        'version = "0.1.0"\n'
        'edition = "2021"\n\n'
        '[dependencies]\n'
        'nonexistent_crate_xyz = "99.0.0"\n'
    )
    lib_rs = (
        "pub mod util;\n"
        "\n"
        "pub trait Processor {\n"
        "    fn process(&self) -> i32;\n"
        "}\n"
        "\n"
        "pub struct FastProcessor;\n"
        "\n"
        "impl Processor for FastProcessor {\n"
        "    fn process(&self) -> i32 {\n"
        "        util::compute()\n"
        "    }\n"
        "}\n"
        "\n"
        "pub fn call_compute() -> i32 {\n"
        "    util::compute()\n"
        "}\n"
        "\n"
        "pub fn call_trait(p: &dyn Processor) -> i32 {\n"
        "    p.process()\n"
        "}\n"
    )
    util_rs = f"{util_prefix}pub fn compute() -> i32 {{\n    42\n}}\n"
    return {
        "Cargo.toml": cargo_toml.encode("utf-8"),
        "src/lib.rs": lib_rs.encode("utf-8"),
        "src/util.rs": util_rs.encode("utf-8"),
    }


def test_resolve_rust_analyzer_rejects_unpopulated_rustup_shim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if os.name == "nt":
        shim = tmp_path / "rust-analyzer.cmd"
        shim.write_text(
            "@echo off\r\n"
            "echo error: Unknown binary 'rust-analyzer' in toolchain 'stable-x86_64-pc-windows-msvc' 1>&2\r\n"
            "exit /b 1\r\n",
            encoding="utf-8",
        )
    else:
        shim = tmp_path / "rust-analyzer"
        shim.write_text(
            "#!/bin/sh\necho \"error: Unknown binary 'rust-analyzer'\" >&2\nexit 1\n",
            encoding="utf-8",
        )
        shim.chmod(0o755)

    with pytest.raises(AdapterUnavailable, match=r"rustup component add rust-analyzer"):
        resolve_rust_analyzer(explicit=str(shim))

    missing = tmp_path / ("missing-rust-analyzer.exe" if os.name == "nt" else "missing-rust-analyzer")
    monkeypatch.setenv("RUNG_RUST_ANALYZER", str(missing))
    with pytest.raises(AdapterUnavailable, match=r"rustup component add rust-analyzer"):
        resolve_rust_analyzer()

    monkeypatch.delenv("RUNG_RUST_ANALYZER", raising=False)
    path, version = resolve_rust_analyzer()
    assert path.is_file()
    assert "rust-analyzer" in version
    assert "none" != resolve_rustc_version()


def test_rust_scratch_tree_diffs_blobs_externally_and_cleans_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "ext-cache"
    monkeypatch.setenv("RUNG_CACHE_DIR", str(cache_dir))

    repo_root = tmp_path / "target-repo"
    repo_root.mkdir()
    scratch = RustScratchTree(repo_root)
    try:
        assert cache_dir in scratch.root.parents
        assert not (repo_root / "rust-project.json").exists()

        added, modified, removed = scratch.sync(
            {
                "Cargo.toml": b'[package]\nname = "demo"\nversion = "0.1.0"\nedition = "2021"\n',
                "src/lib.rs": b"pub mod a;\n",
                "src/a.rs": b"pub fn one() -> i32 { 1 }\n",
            }
        )
        assert (added, modified, removed) == (["Cargo.toml", "src/a.rs", "src/lib.rs"], [], [])
        assert (scratch.root / "src" / "a.rs").is_file()
        assert list(repo_root.iterdir()) == []

        added2, modified2, removed2 = scratch.sync(
            {
                "Cargo.toml": b'[package]\nname = "demo"\nversion = "0.1.0"\nedition = "2021"\n',
                "src/lib.rs": b"pub mod b;\n",
                "src/b.rs": b"pub fn two() -> i32 { 2 }\n",
            }
        )
        assert (added2, modified2, removed2) == (["src/b.rs"], ["src/lib.rs"], ["src/a.rs"])
        assert not (scratch.root / "src" / "a.rs").exists()
        assert (scratch.root / "src" / "b.rs").is_file()
    finally:
        scratch_root = scratch.root
        scratch.close()

    assert not scratch_root.exists()
    assert list(repo_root.iterdir()) == []


def test_synthesize_rust_project_offline_fallback_with_uncached_crates(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    (scratch / "src").mkdir(parents=True)
    (scratch / "tests").mkdir(parents=True)
    (scratch / "Cargo.toml").write_text(
        '[package]\n'
        'name = "offline-demo"\n'
        'version = "0.1.0"\n'
        'edition = "2021"\n\n'
        '[dependencies]\n'
        'nonexistent_crate_xyz = "99.0.0"\n',
        encoding="utf-8",
    )
    (scratch / "src" / "lib.rs").write_text(
        "pub mod util;\npub fn run() -> i32 { util::compute() }\n",
        encoding="utf-8",
    )
    (scratch / "src" / "util.rs").write_text("pub fn compute() -> i32 { 42 }\n", encoding="utf-8")
    (scratch / "tests" / "it.rs").write_text(
        "use offline_demo::run;\n#[test]\nfn it_works() { assert_eq!(run(), 42); }\n",
        encoding="utf-8",
    )

    project_file = synthesize_rust_project(
        scratch,
        ["src/lib.rs", "src/util.rs", "tests/it.rs"],
        resolve_cargo(),
    )
    assert project_file == scratch / "rust-project.json"
    assert project_file.is_file()

    data = json.loads(project_file.read_text(encoding="utf-8"))
    assert "sysroot" in data or "sysroot_src" in data
    crates = data["crates"]
    assert isinstance(crates, list)

    lib_idx = next(i for i, c in enumerate(crates) if str(c["root_module"]).endswith("src/lib.rs"))
    test_crate = next(c for c in crates if str(c["root_module"]).endswith("tests/it.rs"))
    assert crates[lib_idx]["edition"] == "2021"
    assert any(dep["crate"] == lib_idx and dep["name"] == "offline_demo" for dep in test_crate["deps"])

    # Clean offline crate without uncached deps returns None and removes any stale rust-project.json.
    (scratch / "Cargo.toml").write_text(
        '[package]\nname = "offline-demo"\nversion = "0.1.0"\nedition = "2021"\n',
        encoding="utf-8",
    )
    if resolve_cargo() is not None:
        assert synthesize_rust_project(scratch, ["src/lib.rs", "src/util.rs", "tests/it.rs"], resolve_cargo()) is None
        assert not (scratch / "rust-project.json").exists()

    # Manifest-less fallback also produces lib + integration test crates.
    bare = tmp_path / "bare"
    (bare / "src").mkdir(parents=True)
    (bare / "tests").mkdir(parents=True)
    (bare / "src" / "lib.rs").write_text("pub fn ok() -> bool { true }\n", encoding="utf-8")
    (bare / "tests" / "smoke.rs").write_text("#[test]\nfn smoke() {}\n", encoding="utf-8")
    bare_project = synthesize_rust_project(bare, ["src/lib.rs", "tests/smoke.rs"], resolve_cargo())
    assert bare_project == bare / "rust-project.json"
    bare_data = json.loads(bare_project.read_text(encoding="utf-8"))
    bare_roots = {str(c["root_module"]) for c in bare_data["crates"]}
    assert "src/lib.rs" in bare_roots
    assert "tests/smoke.rs" in bare_roots


@pytest.mark.slow  # starts rust-analyzer
def test_rust_analyzer_session_resolves_cross_module_definition_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    scratch = RustScratchTree(repo_root)
    blobs = _offline_crate_blobs()
    session: RustAnalyzerSession | None = None
    try:
        added, modified, removed = scratch.sync(blobs)
        rs_paths = sorted(p for p in blobs if p.endswith(".rs"))
        project_file = synthesize_rust_project(scratch.root, rs_paths, resolve_cargo())
        assert project_file is not None

        session = RustAnalyzerSession(scratch.root)
        session.sync_and_wait(added, modified, removed, blobs)

        defs = session.definitions_many(
            [
                ("src/lib.rs", 15, 10),  # util::compute()
                ("src/lib.rs", 19, 6),   # p.process()
            ]
        )
        assert defs[0] == [("src/util.rs", 0, 7)]
        assert defs[1] == [("src/lib.rs", 3, 7)]

        impls = session.implementations_many([("src/lib.rs", 19, 6)])
        assert impls == [[("src/lib.rs", 9, 7)]]

        # Warm edit updates target location incrementally without touching repo_root.
        blobs_v2 = _offline_crate_blobs(util_prefix="pub fn extra() -> i32 { 1 }\n")
        added2, modified2, removed2 = scratch.sync(blobs_v2)
        assert modified2 == ["src/util.rs"]
        session.sync_and_wait(added2, modified2, removed2, blobs_v2)
        defs_v2 = session.definitions_many([("src/lib.rs", 15, 10)])
        assert defs_v2 == [[("src/util.rs", 1, 7)]]

        # Adding a new module + reload_workspace=True updates module resolution cleanly.
        blobs_v3 = dict(blobs_v2)
        blobs_v3["src/extra.rs"] = b"pub fn bonus() -> i32 { 7 }\n"
        blobs_v3["src/lib.rs"] = (
            b"pub mod extra;\n"
            + blobs_v2["src/lib.rs"]
            + b"\npub fn call_bonus() -> i32 {\n    extra::bonus()\n}\n"
        )
        added3, modified3, removed3 = scratch.sync(blobs_v3)
        assert added3 == ["src/extra.rs"]
        assert modified3 == ["src/lib.rs"]
        session.sync_and_wait(added3, modified3, removed3, blobs_v3, reload_workspace=True)
        defs_v3 = session.definitions_many([("src/lib.rs", 24, 11)])  # extra::bonus()
        assert defs_v3 == [[("src/extra.rs", 0, 7)]]
        assert list(repo_root.iterdir()) == []
    finally:
        if session is not None:
            session.close()
        scratch.close()


@pytest.mark.slow  # starts rust-analyzer
def test_rust_analyzer_session_recovers_after_crash_and_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rung.factory.adapters import rust_analyzer_lsp

    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    repo_root = tmp_path / "repo"
    repo_root.mkdir()
    scratch = RustScratchTree(repo_root)
    blobs = _offline_crate_blobs()
    session: RustAnalyzerSession | None = None
    try:
        added, modified, removed = scratch.sync(blobs)
        synthesize_rust_project(scratch.root, ["src/lib.rs", "src/util.rs"], resolve_cargo())

        # Startup quiescence timeout fails closed and cleans up the subprocess.
        session = RustAnalyzerSession(scratch.root, timeout_s=0.01)
        with pytest.raises(RustAnalyzerTimeout):
            session.sync_and_wait(added, modified, removed, blobs)
        assert not session._client.alive

        # Restoring timeout recovers cleanly on the same session instance.
        session._timeout = 60.0
        session.sync_and_wait(added, modified, removed, blobs)
        assert session.definitions_many([("src/lib.rs", 15, 10)]) == [[("src/util.rs", 0, 7)]]

        # Simulate subprocess crash before next sync/query.
        proc = session._client._proc
        assert proc is not None
        proc.kill()
        proc.wait(timeout=5.0)

        session.sync_and_wait([], [], [], blobs)
        assert session.definitions_many([("src/lib.rs", 15, 10)]) == [[("src/util.rs", 0, 7)]]

        # Also verify direct recovery if subprocess crashes right before definitions_many.
        proc2 = session._client._proc
        assert proc2 is not None
        proc2.kill()
        proc2.wait(timeout=5.0)
        assert session.definitions_many([("src/lib.rs", 15, 10)]) == [[("src/util.rs", 0, 7)]]

        # Trigger RustAnalyzerTimeout during definitions_many, verify restart and fresh inbox.
        with monkeypatch.context() as m:
            m.setattr(rust_analyzer_lsp, "batch_timeout_s", lambda _n, _floor=None: 0.0)
            with pytest.raises(RustAnalyzerTimeout):
                session.definitions_many([("src/lib.rs", 15, 10)])
        assert not session._client.alive

        assert session.definitions_many([("src/lib.rs", 15, 10)]) == [[("src/util.rs", 0, 7)]]
    finally:
        if session is not None:
            session.close()
        scratch.close()


def test_rust_analyzer_lsp_portability_and_utf16(tmp_path: Path) -> None:
    script = (
        "import builtins\n"
        "real_import = builtins.__import__\n"
        "def _no_fcntl(name, *args, **kwargs):\n"
        "    if name == 'fcntl':\n"
        "        raise ImportError('no fcntl on Windows')\n"
        "    return real_import(name, *args, **kwargs)\n"
        "builtins.__import__ = _no_fcntl\n"
        "import rung.factory.adapters.rust_analyzer_lsp as mod\n"
        "assert hasattr(mod, 'RustAnalyzerSession')\n"
        "assert hasattr(mod, 'RustScratchTree')\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    # Emoji is 4 UTF-8 bytes and 2 UTF-16 code units.
    line = 'let _ = "🦀"; call_it();'.encode()
    byte_col = line.index(b"call_it")
    assert utf16_col(line, byte_col) == len('let _ = "') + 2 + len('"; ')

    scratch_root = tmp_path / "scratch"
    (scratch_root / "src").mkdir(parents=True)
    util_path = (scratch_root / "src" / "util.rs").resolve()
    util_path.write_text("pub fn compute() -> i32 { 42 }\n", encoding="utf-8")
    session = RustAnalyzerSession(scratch_root)
    uris = [util_path.as_uri()]
    if sys.platform == "win32":
        drive, rest = str(util_path).split(":", 1)
        uris.append(f"file:///{drive.lower()}%3A{rest.replace(chr(92), '/')}")
    for uri in uris:
        assert session._targets_from_result(
            [{"uri": uri, "range": {"start": {"line": 0, "character": 7}, "end": {"line": 0, "character": 14}}}]
        ) == [("src/util.rs", 0, 7)]


def test_subprocess_utf8_decoding_handles_non_cp1252_output(tmp_path: Path) -> None:
    from rung.factory.adapters import rust_analyzer_lsp

    # Write a tiny probe helper in Python that prints UTF-8 containing bytes invalid in cp1252
    # (0x9d from '東京', 0x9f from '🦀') so Windows cp1252 default decoding fails without encoding="utf-8".
    helper = tmp_path / "utf8_tool.py"
    helper.write_text(
        "import sys\n"
        "sys.stdout.buffer.write(b'rust-analyzer 1.99.1 (\\xe6\\x9d\\xb1\\xe4\\xba\\xac \\xf0\\x9f\\xa6\\x80)\\n')\n",
        encoding="utf-8",
    )
    if os.name == "nt":
        wrapper = tmp_path / "ra-utf8.cmd"
        wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{helper}" %*\r\n', encoding="utf-8")
    else:
        wrapper = tmp_path / "ra-utf8"
        wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{helper}" "$@"\n', encoding="utf-8")
        wrapper.chmod(0o755)

    resolved_path, version = resolve_rust_analyzer(explicit=str(wrapper))
    assert resolved_path == wrapper.absolute()
    assert "東京" in version and "🦀" in version

    cargo_bin = resolve_cargo()
    if cargo_bin is not None:
        scratch = tmp_path / "crate"
        (scratch / "src").mkdir(parents=True)
        (scratch / "Cargo.toml").write_text(
            '[package]\n'
            'name = "utf8-meta"\n'
            'version = "0.1.0"\n'
            'edition = "2021"\n'
            'description = "東京 🦀"\n',
            encoding="utf-8",
        )
        (scratch / "src" / "lib.rs").write_text("pub fn ok() -> bool { true }\n", encoding="utf-8")
        meta = rust_analyzer_lsp._run_cargo_metadata(scratch, cargo_bin, no_deps=False)
        assert meta is not None
        assert meta["packages"][0]["description"] == "東京 🦀"

    sysroot_helper = tmp_path / "utf8_rustc.py"
    sysroot_helper.write_text(
        "import sys\n"
        "sys.stdout.buffer.write(b'C:/tmp/sysroot_\\xe6\\x9d\\xb1\\xe4\\xba\\xac\\n')\n",
        encoding="utf-8",
    )
    if os.name == "nt":
        rustc_wrapper = tmp_path / "rustc-utf8.cmd"
        rustc_wrapper.write_text(f'@echo off\r\n"{sys.executable}" "{sysroot_helper}" %*\r\n', encoding="utf-8")
    else:
        rustc_wrapper = tmp_path / "rustc-utf8"
        rustc_wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{sysroot_helper}" "$@"\n', encoding="utf-8")
        rustc_wrapper.chmod(0o755)

    # Also verify without PYTHONUTF8=1 (Windows default cp1252 locale encoding).
    child_env = {k: v for k, v in os.environ.items() if k != "PYTHONUTF8"}
    child_env["RUNG_RUSTC"] = str(rustc_wrapper)
    child_script = (
        "from pathlib import Path\n"
        "from rung.factory.adapters import rust_analyzer_lsp\n"
        f"path, ver = rust_analyzer_lsp.resolve_rust_analyzer(explicit={str(wrapper)!r})\n"
        "assert '東京' in ver and '🦀' in ver\n"
        "sr, _ = rust_analyzer_lsp._resolve_sysroot()\n"
        "assert sr is not None and '東京' in sr\n"
        "cargo_bin = rust_analyzer_lsp.resolve_cargo()\n"
        "if cargo_bin is not None:\n"
        f"    crate_dir = Path({str(tmp_path / 'crate')!r})\n"
        "    meta = rust_analyzer_lsp._run_cargo_metadata(crate_dir, cargo_bin, no_deps=False)\n"
        "    assert meta is not None and meta['packages'][0]['description'] == '東京 🦀'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-X", "utf8=0", "-c", child_script],
        env=child_env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_wait_for_quiescence_ignores_server_status_before_reload_reply() -> None:
    from rung.factory.adapters.rust_analyzer_lsp import _RustLspClient

    client = _RustLspClient(Path("rust-analyzer"))
    # A quiescent=True emitted before the reloadWorkspace response must not satisfy wait_for_quiescence.
    client._inbox.put(
        {"jsonrpc": "2.0", "method": "experimental/serverStatus", "params": {"health": "ok", "quiescent": True}}
    )
    client._inbox.put({"jsonrpc": "2.0", "id": 42, "result": None})
    with pytest.raises(RustAnalyzerTimeout):
        client.wait_for_quiescence(0.05, required_request_id=42)

    # Only a quiescent=True arriving after the reloadWorkspace response completes the wait.
    client2 = _RustLspClient(Path("rust-analyzer"))
    client2._inbox.put(
        {"jsonrpc": "2.0", "method": "experimental/serverStatus", "params": {"health": "ok", "quiescent": True}}
    )
    client2._inbox.put({"jsonrpc": "2.0", "id": 43, "result": None})
    client2._inbox.put(
        {"jsonrpc": "2.0", "method": "experimental/serverStatus", "params": {"health": "ok", "quiescent": False}}
    )
    client2._inbox.put(
        {"jsonrpc": "2.0", "method": "experimental/serverStatus", "params": {"health": "ok", "quiescent": True}}
    )
    client2.wait_for_quiescence(1.0, required_request_id=43)
    assert client2._inbox.empty()


# --- Task 2: Core RustAdapter symbol, default, struct, behaviour, and dyn trait extraction ---


def _git_cmd(root: Path, *args: str, env: dict[str, str] | None = None) -> str:
    merged = os.environ.copy()
    merged.update(
        {
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        }
    )
    if env:
        merged.update(env)
    proc = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=merged,
        check=True,
    )
    return proc.stdout.strip()


def _commit_rust(root: Path, files: dict[str, str | None], message: str, ts: int) -> str:
    for rel, content in files.items():
        target = root / rel
        if content is None:
            target.unlink(missing_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
    _git_cmd(root, "add", "--", *sorted(files))
    stamp = {"GIT_AUTHOR_DATE": f"{ts} +0000", "GIT_COMMITTER_DATE": f"{ts} +0000"}
    _git_cmd(
        root,
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-m",
        message,
        env=stamp,
    )
    return _git_cmd(root, "rev-parse", "HEAD")


def _init_rust_repo(tmp_path: Path, files: dict[str, str], *, name: str = "rust-repo") -> tuple[Path, str]:
    root = tmp_path / name
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main", str(root)], check=True, capture_output=True)
    cargo_toml = files.get(
        "Cargo.toml",
        '[package]\nname = "demo"\nversion = "0.1.0"\nedition = "2021"\n',
    )
    all_files = {"Cargo.toml": cargo_toml, **files}
    return root, _commit_rust(root, all_files, "base", 1_700_000_000)


def _branch_rust(root: Path, base: str, name: str, files: dict[str, str | None], ts: int) -> str:
    _git_cmd(root, "checkout", "-q", "-B", name, base)
    sha_val = _commit_rust(root, files, name, ts)
    _git_cmd(root, "checkout", "-q", "main")
    return sha_val


def _plan_rust(root: Path, refs: list[str]):
    from rung.factory.adapters import SemanticAdapter
    from rung.factory.adapters.rust import RustAdapter
    from rung.factory.planner import build_plan

    with RustAdapter(root) as adapter:
        assert isinstance(adapter, SemanticAdapter)
        plan = build_plan(root, base="main", refs=refs, adapter=adapter)
    assert _git_cmd(root, "status", "--porcelain", "--ignored") == ""
    return plan


@pytest.mark.slow  # starts rust-analyzer
def test_rust_interface_break_holds_caller(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    base_files = {
        "src/lib.rs": "pub mod pricing;\npub mod cart;\n",
        "src/pricing.rs": "pub fn price(qty: u32) -> u32 {\n    qty * 10\n}\n",
        "src/cart.rs": "use crate::pricing::price;\n\npub fn base_total() -> u32 {\n    price(1)\n}\n",
    }
    root, base = _init_rust_repo(tmp_path, base_files)
    _branch_rust(
        root,
        base,
        "work/a",
        {"src/pricing.rs": "pub fn price(qty: u32, tax: u32) -> u32 {\n    qty * 10 + tax\n}\n"},
        1_700_000_100,
    )
    _branch_rust(
        root,
        base,
        "work/b",
        {
            "src/cart.rs": (
                "use crate::pricing::price;\n\n"
                "pub fn base_total() -> u32 {\n    price(1)\n}\n\n"
                "pub fn quick_total() -> u32 {\n    price(2)\n}\n"
            )
        },
        1_700_000_200,
    )

    plan = _plan_rust(root, ["work/a", "work/b"])
    assert plan.held == ("work/b",)
    assert len(plan.repair_tickets) == 1
    ticket = plan.repair_tickets[0]
    assert ticket.reason_kind == "interface"
    assert any(
        ix.kind == "interface" and ix.target == "rs:src/pricing.rs#price"
        for ix in ticket.interactions
    )


@pytest.mark.slow  # starts rust-analyzer
def test_rust_exhaustive_literal_catches_e0063_while_default_update_and_field_read_stay_clear(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    base_files = {
        "Cargo.toml": (
            '[package]\nname = "demo"\nversion = "0.1.0"\nedition = "2021"\n\n'
            '[dependencies]\nserde = { version = "1.0", features = ["derive"] }\n'
        ),
        "src/lib.rs": "pub mod models;\npub mod consumers;\n",
        "src/models.rs": (
            "#[derive(Default, serde::Deserialize)]\n"
            "pub struct User {\n"
            "    pub name: String,\n"
            "}\n"
        ),
        "src/consumers.rs": "use crate::models::User;\n\npub fn placeholder(_u: &User) {}\n",
    }
    root, base = _init_rust_repo(tmp_path, base_files)
    _branch_rust(
        root,
        base,
        "work/a",
        {
            "src/models.rs": (
                "#[derive(Default, serde::Deserialize)]\n"
                "pub struct User {\n"
                "    pub name: String,\n"
                "    #[serde(default)]\n"
                "    pub nickname: Option<String>,\n"
                "}\n"
            )
        },
        1_700_000_100,
    )
    _branch_rust(
        root,
        base,
        "work/b_exhaustive",
        {
            "src/consumers.rs": (
                "use crate::models::User;\n\n"
                "pub fn make_user() -> User {\n"
                '    User { name: "a".into() }\n'
                "}\n"
            )
        },
        1_700_000_200,
    )
    _branch_rust(
        root,
        base,
        "work/c_default_update",
        {
            "src/consumers.rs": (
                "use crate::models::User;\n\n"
                "pub fn make_user() -> User {\n"
                '    User { name: "a".into(), ..Default::default() }\n'
                "}\n"
            )
        },
        1_700_000_300,
    )
    _branch_rust(
        root,
        base,
        "work/d_field_read",
        {
            "src/consumers.rs": (
                "use crate::models::User;\n\n"
                "pub fn user_name(user: &User) -> &str {\n"
                "    &user.name\n"
                "}\n"
            )
        },
        1_700_000_400,
    )

    plan_exhaustive = _plan_rust(root, ["work/a", "work/b_exhaustive"])
    assert plan_exhaustive.held == ("work/b_exhaustive",)
    assert plan_exhaustive.repair_tickets[0].reason_kind == "interface"
    assert any(
        ix.kind == "interface" and ix.target == "rs:src/models.rs#User.<fields>"
        for ix in plan_exhaustive.repair_tickets[0].interactions
    )

    plan_default_update = _plan_rust(root, ["work/a", "work/c_default_update"])
    assert plan_default_update.held == ()
    assert len(plan_default_update.waves) == 1
    assert plan_default_update.waves[0].mode == "parallel_batch"

    plan_field_read = _plan_rust(root, ["work/a", "work/d_field_read"])
    assert plan_field_read.held == ()
    assert len(plan_field_read.waves) == 1
    assert plan_field_read.waves[0].mode == "parallel_batch"


@pytest.mark.slow  # starts rust-analyzer
def test_rust_required_field_added_holds_deserialize_consumer_and_clears_functional_update(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    base_files = {
        "Cargo.toml": (
            '[package]\nname = "demo"\nversion = "0.1.0"\nedition = "2021"\n\n'
            '[dependencies]\nserde = { version = "1.0", features = ["derive"] }\nserde_json = "1.0"\n'
        ),
        "src/lib.rs": "pub mod models;\npub mod consumers;\n",
        "src/models.rs": (
            "#[derive(serde::Deserialize)]\n"
            "pub struct User {\n"
            "    pub name: String,\n"
            "}\n"
        ),
        "src/consumers.rs": "use crate::models::User;\n\npub fn keep(_u: &User) {}\n",
    }
    root, base = _init_rust_repo(tmp_path, base_files)
    _branch_rust(
        root,
        base,
        "work/a",
        {
            "src/models.rs": (
                "#[derive(serde::Deserialize)]\n"
                "pub struct User {\n"
                "    pub name: String,\n"
                "    pub role: String,\n"
                "}\n"
            )
        },
        1_700_000_100,
    )
    _branch_rust(
        root,
        base,
        "work/b_deserialize",
        {
            "src/consumers.rs": (
                "use crate::models::User;\n\n"
                "pub fn decode_user(raw: &str) -> Result<User, serde_json::Error> {\n"
                "    serde_json::from_str::<User>(raw)\n"
                "}\n"
            )
        },
        1_700_000_200,
    )
    _branch_rust(
        root,
        base,
        "work/b_update_no_default",
        {
            "src/consumers.rs": (
                "use crate::models::User;\n\n"
                "pub fn rename_user(base_u: User) -> User {\n"
                '    User { name: "b".into(), ..base_u }\n'
                "}\n"
            )
        },
        1_700_000_300,
    )

    plan_de = _plan_rust(root, ["work/a", "work/b_deserialize"])
    assert plan_de.held == ("work/b_deserialize",)
    assert any(
        ix.kind == "interface" and ix.target == "rs:src/models.rs#User.<required_fields>"
        for ix in plan_de.repair_tickets[0].interactions
    )

    # Negative control: `..base_u` fills the added field from an existing value, so it still compiles.
    plan_upd = _plan_rust(root, ["work/a", "work/b_update_no_default"])
    assert plan_upd.held == ()
    assert _pair_interactions(plan_upd, "work/a", "work/b_update_no_default") == []


@pytest.mark.slow  # starts rust-analyzer
def test_rust_option_default_meets_the_none_caller_and_clears_the_some_caller(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    base_files = {
        "src/lib.rs": "pub mod repo;\npub mod api;\n",
        "src/repo.rs": (
            "pub fn list(limit: Option<u32>) -> u32 {\n"
            "    limit.unwrap_or(20)\n"
            "}\n"
        ),
        "src/api.rs": "use crate::repo::list;\n\npub fn baseline() -> u32 {\n    list(Some(1))\n}\n",
    }
    root, base = _init_rust_repo(tmp_path, base_files)
    _branch_rust(
        root,
        base,
        "work/a",
        {
            "src/repo.rs": (
                "pub fn list(limit: Option<u32>) -> u32 {\n"
                "    limit.unwrap_or(50)\n"
                "}\n"
            )
        },
        1_700_000_100,
    )
    _branch_rust(
        root,
        base,
        "work/b_none",
        {
            "src/api.rs": (
                "use crate::repo::list;\n\n"
                "pub fn default_page() -> u32 {\n"
                "    list(None)\n"
                "}\n"
            )
        },
        1_700_000_200,
    )
    _branch_rust(
        root,
        base,
        "work/c_some",
        {
            "src/api.rs": (
                "use crate::repo::list;\n\n"
                "pub fn explicit_page() -> u32 {\n"
                "    list(Some(10))\n"
                "}\n"
            )
        },
        1_700_000_300,
    )

    plan_none = _plan_rust(root, ["work/a", "work/b_none"])
    # The default meeting is found; since 2026-12-19 it is serialized, never held (zero false holds).
    assert plan_none.held == ()
    assert any(ix.kind == "default" and ix.target == "rs:src/repo.rs#list" for ix in plan_none.interactions)
    assert any(w.mode == "serialized_verify" for w in plan_none.waves)

    plan_some = _plan_rust(root, ["work/a", "work/c_some"])
    assert plan_some.held == ()
    assert not any(ix.kind == "default" for ix in plan_some.interactions)
    assert len(plan_some.waves) == 1
    assert plan_some.waves[0].mode == "parallel_batch"


@pytest.mark.slow  # starts rust-analyzer
def test_rust_impl_default_meets_an_omitted_field_and_clears_an_explicit_field(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    base_files = {
        "src/lib.rs": "pub mod config;\npub mod boot;\n",
        "src/config.rs": (
            "pub struct Config {\n"
            "    pub timeout: u32,\n"
            "    pub retries: u32,\n"
            "}\n\n"
            "impl Default for Config {\n"
            "    fn default() -> Self {\n"
            "        Self { timeout: 30, retries: 3 }\n"
            "    }\n"
            "}\n"
        ),
        "src/boot.rs": "use crate::config::Config;\n\npub fn keep(_c: Config) {}\n",
    }
    root, base = _init_rust_repo(tmp_path, base_files)
    _branch_rust(
        root,
        base,
        "work/a",
        {
            "src/config.rs": (
                "pub struct Config {\n"
                "    pub timeout: u32,\n"
                "    pub retries: u32,\n"
                "}\n\n"
                "impl Default for Config {\n"
                "    fn default() -> Self {\n"
                "        Self { timeout: 30, retries: 5 }\n"
                "    }\n"
                "}\n"
            )
        },
        1_700_000_100,
    )
    _branch_rust(
        root,
        base,
        "work/b_omitted",
        {
            "src/boot.rs": (
                "use crate::config::Config;\n\n"
                "pub fn build_cfg() -> Config {\n"
                "    Config { timeout: 10, ..Default::default() }\n"
                "}\n"
            )
        },
        1_700_000_200,
    )
    _branch_rust(
        root,
        base,
        "work/c_explicit",
        {
            "src/boot.rs": (
                "use crate::config::Config;\n\n"
                "pub fn build_cfg() -> Config {\n"
                "    Config { retries: 1, ..Default::default() }\n"
                "}\n"
            )
        },
        1_700_000_300,
    )

    plan_omitted = _plan_rust(root, ["work/a", "work/b_omitted"])
    assert plan_omitted.held == ()  # serialized, never held (2026-12-19)
    assert any(ix.kind == "default" and "retries" in ix.detail for ix in plan_omitted.interactions)

    plan_explicit = _plan_rust(root, ["work/a", "work/c_explicit"])
    assert plan_explicit.held == ()
    assert not any(ix.kind == "default" for ix in plan_explicit.interactions)
    assert len(plan_explicit.waves) == 1
    assert plan_explicit.waves[0].mode == "parallel_batch"

    # Negative control: a new field that the hand-written `impl Default` fills keeps
    # `Config { timeout: 10, ..Default::default() }` compiling with unchanged defaults.
    _branch_rust(
        root,
        base,
        "work/a_add_field",
        {
            "src/config.rs": (
                "pub struct Config {\n"
                "    pub timeout: u32,\n"
                "    pub retries: u32,\n"
                "    pub verbose: bool,\n"
                "}\n\n"
                "impl Default for Config {\n"
                "    fn default() -> Self {\n"
                "        Self { timeout: 30, retries: 3, verbose: false }\n"
                "    }\n"
                "}\n"
            )
        },
        1_700_000_400,
    )
    plan_added = _plan_rust(root, ["work/a_add_field", "work/b_omitted"])
    assert plan_added.held == ()
    assert _pair_interactions(plan_added, "work/a_add_field", "work/b_omitted") == []


def _config_rs(fields: dict[str, tuple[str, str]]) -> str:
    """`src/config.rs`: `Config` with `fields` (name -> (type, default)) and a hand-written `impl Default`."""
    decls = "".join(f"    pub {name}: {ty},\n" for name, (ty, _) in fields.items())
    inits = ", ".join(f"{name}: {val}" for name, (_, val) in fields.items())
    return (
        f"pub struct Config {{\n{decls}}}\n\n"
        "impl Default for Config {\n"
        "    fn default() -> Self {\n"
        f"        Self {{ {inits} }}\n"
        "    }\n"
        "}\n"
    )


@pytest.mark.slow  # starts rust-analyzer
def test_rust_impl_default_field_removal_or_rename_clears_functional_update_caller(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Removing or renaming a field in both the struct and its `impl Default` keeps
    `Config { timeout: 10, ..Default::default() }` compiling: no hold. A changed default it omits still holds."""
    from rung.factory.adapters.rust import RustAdapter

    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    full = {"timeout": ("u32", "30"), "retries": ("u32", "3"), "verbose": ("bool", "false")}
    base_files = {
        "src/lib.rs": "pub mod config;\npub mod boot;\n",
        "src/config.rs": _config_rs(full),
        "src/boot.rs": "use crate::config::Config;\n\npub fn keep(_c: Config) {}\n",
    }
    root, base = _init_rust_repo(tmp_path, base_files)
    removed = {k: v for k, v in full.items() if k != "verbose"}
    renamed = {**removed, "debug": ("bool", "false")}
    changed = {**full, "retries": ("u32", "5")}
    _branch_rust(root, base, "work/a_remove", {"src/config.rs": _config_rs(removed)}, 1_700_000_100)
    _branch_rust(root, base, "work/a_rename", {"src/config.rs": _config_rs(renamed)}, 1_700_000_200)
    _branch_rust(root, base, "work/a_change", {"src/config.rs": _config_rs(changed)}, 1_700_000_300)
    _branch_rust(
        root,
        base,
        "work/b_omitted",
        {
            "src/boot.rs": (
                "use crate::config::Config;\n\n"
                "pub fn build_cfg() -> Config {\n"
                "    Config { timeout: 10, ..Default::default() }\n"
                "}\n"
            )
        },
        1_700_000_400,
    )
    plan = _plan_rust(root, ["work/a_remove", "work/a_rename", "work/a_change", "work/b_omitted"])
    hard = {"text_conflict", "interface", "default", "behaviour", "contract"}
    for left in ("work/a_remove", "work/a_rename"):
        found = [(ix.kind, ix.target, ix.detail) for ix in _pair_interactions(plan, left, "work/b_omitted")]
        assert not [f for f in found if f[0] in hard], (left, found)
    caught = [ix for ix in _pair_interactions(plan, "work/a_change", "work/b_omitted") if ix.kind == "default"]
    assert any("retries" in ix.detail for ix in caught), caught

    # The defaults ride on a class member of the impl, not on the `default` method itself.
    with RustAdapter(root) as adapter:
        syms = {s.id: s for s in adapter.extract(root, base).files["src/config.rs"].symbols}
    method = next(s for sid, s in syms.items() if sid.endswith("Config::Default.default"))
    assert method.defaults == ()
    members = syms[method.id + ".<default_fields>"]
    assert members.kind == "class"
    assert dict(members.defaults) == {"timeout": "30", "retries": "3", "verbose": "false"}
    assert _git_cmd(root, "status", "--porcelain", "--ignored") == ""


@pytest.mark.slow  # starts rust-analyzer
def test_rust_behaviour_direct_and_indirect_both_serialize(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    base_files = {
        "src/lib.rs": "pub mod svc;\npub mod app;\npub mod other;\n",
        "src/svc.rs": (
            "pub fn leaf(x: i32) -> i32 {\n    x + 1\n}\n"
            "pub fn step1(x: i32) -> i32 {\n    leaf(x)\n}\n"
            "pub fn step2(x: i32) -> i32 {\n    step1(x)\n}\n"
            "pub fn entry(x: i32) -> i32 {\n    step2(x)\n}\n"
        ),
        "src/app.rs": "pub fn idle() -> i32 {\n    0\n}\n",
        "src/other.rs": "pub fn ping() -> i32 {\n    1\n}\n",
    }
    root, base = _init_rust_repo(tmp_path, base_files)
    _branch_rust(
        root,
        base,
        "work/a",
        {
            "src/svc.rs": base_files["src/svc.rs"].replace("x + 1", "x + 2"),
        },
        1_700_000_100,
    )
    _branch_rust(
        root,
        base,
        "work/b_direct",
        {
            "src/app.rs": "use crate::svc::leaf;\n\npub fn run() -> i32 {\n    leaf(5)\n}\n",
        },
        1_700_000_200,
    )
    _branch_rust(
        root,
        base,
        "work/b_indirect",
        {
            "src/app.rs": "use crate::svc::entry;\n\npub fn run() -> i32 {\n    entry(5)\n}\n",
        },
        1_700_000_300,
    )
    _branch_rust(
        root,
        base,
        "work/c_unrelated",
        {
            "src/other.rs": "pub fn ping() -> i32 {\n    2\n}\n",
        },
        1_700_000_400,
    )

    # Policy (b), 2026-12-17: a changed body met by a direct call meets as `behaviour` and is serialized, not held.
    plan_direct = _plan_rust(root, ["work/a", "work/b_direct"])
    assert plan_direct.held == ()
    assert "work/b_direct" in {r for w in plan_direct.waves if w.mode == "serialized_verify" for r in w.refs}
    assert any(ix.kind == "behaviour" and ix.target == "rs:src/svc.rs#leaf" for ix in plan_direct.interactions)

    plan_indirect = _plan_rust(root, ["work/a", "work/b_indirect", "work/c_unrelated"])
    assert plan_indirect.held == ()
    parallel = {r for w in plan_indirect.waves if w.mode == "parallel_batch" for r in w.refs}
    serialized = {r for w in plan_indirect.waves if w.mode == "serialized_verify" for r in w.refs}
    assert "work/a" in parallel
    assert "work/c_unrelated" in parallel
    assert "work/b_indirect" in serialized
    indirect_ixs = [
        ix
        for ix in plan_indirect.interactions
        if {ix.left, ix.right} == {"work/a", "work/b_indirect"} and ix.kind == "uncertain"
    ]
    assert indirect_ixs
    assert indirect_ixs[0].target == "rs:src/svc.rs#leaf"
    assert len(indirect_ixs[0].path) >= 2
    assert not any("work/c_unrelated" in (ix.left, ix.right) for ix in plan_indirect.interactions)


@pytest.mark.slow  # starts rust-analyzer
def test_rust_dyn_trait_dispatch_emits_target_scoped_uncertainty_without_poisoning_unrelated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    base_files = {
        "src/lib.rs": "pub mod fmt;\npub mod render;\npub mod unrelated;\n",
        "src/fmt.rs": (
            "pub trait Formatter {\n"
            "    fn fmt(&self) -> String;\n"
            "}\n\n"
            "pub struct JsonFmt;\n\n"
            "impl Formatter for JsonFmt {\n"
            '    fn fmt(&self) -> String {\n        "{}".into()\n    }\n'
            "}\n\n"
            "pub struct TextFmt;\n\n"
            "impl Formatter for TextFmt {\n"
            '    fn fmt(&self) -> String {\n        "txt".into()\n    }\n'
            "}\n"
        ),
        "src/render.rs": "pub fn noop() {}\n",
        "src/unrelated.rs": "pub fn ping() -> i32 {\n    1\n}\n",
    }
    root, base = _init_rust_repo(tmp_path, base_files)
    _branch_rust(
        root,
        base,
        "work/a",
        {
            "src/fmt.rs": base_files["src/fmt.rs"].replace('"{}".into()', '"{\\"v\\":1}".into()'),
        },
        1_700_000_100,
    )
    _branch_rust(
        root,
        base,
        "work/b",
        {
            "src/render.rs": (
                "use crate::fmt::Formatter;\n\n"
                "pub fn render(f: Box<dyn Formatter>) -> String {\n"
                '    println!("rendering");\n'
                "    let _items = vec![1, 2];\n"
                "    f.fmt()\n"
                "}\n"
            ),
        },
        1_700_000_200,
    )
    _branch_rust(
        root,
        base,
        "work/c",
        {
            "src/unrelated.rs": "pub fn ping() -> i32 {\n    2\n}\n",
        },
        1_700_000_300,
    )

    plan = _plan_rust(root, ["work/a", "work/b", "work/c"])
    assert plan.held == ()
    parallel = {r for w in plan.waves if w.mode == "parallel_batch" for r in w.refs}
    serialized = {r for w in plan.waves if w.mode == "serialized_verify" for r in w.refs}
    assert "work/a" in parallel
    assert "work/c" in parallel
    assert "work/b" in serialized
    ab_ixs = [ix for ix in plan.interactions if {ix.left, ix.right} == {"work/a", "work/b"}]
    assert ab_ixs
    assert all(ix.kind == "uncertain" for ix in ab_ixs)
    assert any(
        ix.target in ("rs:src/fmt.rs#JsonFmt::Formatter.fmt", "rs:src/fmt.rs#Formatter.fmt")
        for ix in ab_ixs
    )
    assert not any("work/c" in (ix.left, ix.right) for ix in plan.interactions)


@pytest.mark.slow  # starts rust-analyzer
def test_rust_canonical_symbol_ids_and_comment_invariance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rung.factory.adapters.rust import RustAdapter
    from rung.factory.delta import compute_delta
    from rung.factory.ir import SCHEMA_VERSION

    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    lib_src = (
        "pub type ItemId = u64;\n"
        "pub const MAX_ITEMS: usize = 100;\n"
        "pub static GLOBAL_FLAG: bool = true;\n"
        "\n"
        "pub enum Color {\n"
        "    Red,\n"
        "    Rgb(u8, u8, u8),\n"
        "}\n"
        "\n"
        "pub trait Renderable {\n"
        "    fn label(&self) -> &str;\n"
        "}\n"
        "\n"
        "pub struct Item {\n"
        "    pub name: String,\n"
        "    pub note: Option<String>,\n"
        "}\n"
        "\n"
        "pub struct Pair(pub i32, pub String);\n"
        "\n"
        "impl Item {\n"
        "    pub fn render(&self, qty: u32) -> usize {\n"
        "        self.name.len() + qty as usize\n"
        "    }\n"
        "}\n"
        "\n"
        "impl Renderable for Item {\n"
        "    fn label(&self) -> &str {\n"
        "        &self.name\n"
        "    }\n"
        "}\n"
        "\n"
        "pub fn free_fn(x: ItemId) -> ItemId {\n"
        "    x + 1\n"
        "}\n"
        "\n"
        "pub mod mod_a {\n"
        "    pub fn inner_fn() -> i32 {\n"
        "        7\n"
        "    }\n"
        "}\n"
    )
    root, base = _init_rust_repo(tmp_path, {"src/lib.rs": lib_src})
    commented_src = (
        "/// Leading doc comment.\n"
        + lib_src.replace(
            "pub fn free_fn(x: ItemId) -> ItemId {\n    x + 1\n}",
            "/* block */\npub fn free_fn(renamed: ItemId) -> ItemId {\n    // inline\n    renamed + 1\n}",
        )
    )
    head = _branch_rust(root, base, "work/comments", {"src/lib.rs": commented_src}, 1_700_000_100)

    with RustAdapter(root) as adapter:
        g_base = adapter.extract(root, base)
        g_head = adapter.extract(root, head)

    assert g_base.adapter == "rs"
    assert g_base.schema_version == SCHEMA_VERSION
    by_id = {s.id: s for s in g_base.files["src/lib.rs"].symbols}
    assert by_id["rs:src/lib.rs#ItemId"].kind == "type"
    assert by_id["rs:src/lib.rs#MAX_ITEMS"].kind == "const"
    assert by_id["rs:src/lib.rs#GLOBAL_FLAG"].kind == "const"
    assert by_id["rs:src/lib.rs#Color"].kind == "type"
    assert by_id["rs:src/lib.rs#Renderable"].kind == "type"
    assert by_id["rs:src/lib.rs#Renderable.label"].kind == "method"
    assert by_id["rs:src/lib.rs#Item"].kind == "type"
    assert by_id["rs:src/lib.rs#Item.name"].kind == "field"
    assert by_id["rs:src/lib.rs#Item.<fields>"].kind == "field"
    assert by_id["rs:src/lib.rs#Item.<fields>"].signature == "(name, note)"
    # Required fields ride in `defaults` (name -> "") on a constant signature, so only an added required field
    # changes something a Deserialize consumer meets (delta rule 2b); a relaxed or removed one does not.
    assert by_id["rs:src/lib.rs#Item.<required_fields>"].kind == "class"
    assert by_id["rs:src/lib.rs#Item.<required_fields>"].defaults == (("name", ""),)
    assert by_id["rs:src/lib.rs#Color.<variants>"].signature == "(Red, Rgb)"
    assert by_id["rs:src/lib.rs#Color.Rgb"].kind == "field"
    assert by_id["rs:src/lib.rs#Pair"].kind == "type"
    assert by_id["rs:src/lib.rs#Pair.<fields>"].kind == "field"
    assert by_id["rs:src/lib.rs#Pair.<fields>"].signature == "(i32, String)"
    assert by_id["rs:src/lib.rs#Item.render"].kind == "method"
    assert by_id["rs:src/lib.rs#Item.render"].positional == ("qty",)
    assert by_id["rs:src/lib.rs#Item::Renderable.label"].kind == "method"
    assert by_id["rs:src/lib.rs#free_fn"].kind == "fn"
    assert by_id["rs:src/lib.rs#mod_a.inner_fn"].kind == "fn"

    delta = compute_delta("work/comments", g_base, g_head, ["src/lib.rs"])
    assert delta.interface_changed == ()

    # Adding a tuple field to Pair holds tuple constructor/destructure caller.
    _branch_rust(
        root,
        base,
        "work/tuple_a",
        {
            "src/lib.rs": lib_src.replace(
                "pub struct Pair(pub i32, pub String);", "pub struct Pair(pub i32, pub String, pub bool);"
            )
        },
        1_700_000_200,
    )
    _branch_rust(
        root,
        base,
        "work/tuple_b",
        {"src/lib.rs": lib_src + "\npub fn mk_pair() -> Pair {\n    Pair(1, \"a\".into())\n}\n"},
        1_700_000_300,
    )
    plan_tuple = _plan_rust(root, ["work/tuple_a", "work/tuple_b"])
    assert len(plan_tuple.held) == 1
    assert any(ix.kind == "interface" and ix.target == "rs:src/lib.rs#Pair.<fields>" for ix in plan_tuple.interactions)


@pytest.mark.slow  # starts rust-analyzer
def test_rust_option_unwrap_or_else_if_let_and_serde_default_fn(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rung.factory.adapters.rust import RustAdapter

    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    base_files = {
        "Cargo.toml": (
            '[package]\nname = "demo"\nversion = "0.1.0"\nedition = "2021"\n\n'
            '[dependencies]\nserde = { version = "1.0", features = ["derive"] }\n'
        ),
        "src/lib.rs": "pub mod opts;\npub mod caller;\n",
        "src/opts.rs": (
            "pub fn default_role() -> String {\n"
            '    "viewer".into()\n'
            "}\n\n"
            "#[derive(serde::Deserialize)]\n"
            "pub struct Member {\n"
            "    pub name: String,\n"
            '    #[serde(default = "default_role")]\n'
            "    pub role: String,\n"
            "}\n\n"
            "pub fn page_else(limit: Option<u32>) -> u32 {\n"
            "    limit.unwrap_or_else(|| 25)\n"
            "}\n\n"
            "pub fn page_if_let(limit: Option<u32>) -> u32 {\n"
            "    if let Some(v) = limit { v } else { 35 }\n"
            "}\n"
        ),
        "src/caller.rs": "pub fn idle() -> u32 {\n    0\n}\n",
    }
    root, base = _init_rust_repo(tmp_path, base_files)

    with RustAdapter(root) as adapter:
        graph = adapter.extract(root, base)

    facts = graph.files["src/opts.rs"]
    by_id = {s.id: s for s in facts.symbols}
    assert by_id["rs:src/opts.rs#page_else"].defaults == (("limit", "25"),)
    assert by_id["rs:src/opts.rs#page_if_let"].defaults == (("limit", "35"),)
    assert any(
        r.source_id == "rs:src/opts.rs#Member.role"
        and r.target_id == "rs:src/opts.rs#default_role"
        and r.kind == "call"
        for r in facts.references
    )

    _branch_rust(
        root,
        base,
        "work/a",
        {
            "src/opts.rs": base_files["src/opts.rs"].replace("|| 25", "|| 40").replace("{ 35 }", "{ 60 }"),
        },
        1_700_000_100,
    )
    _branch_rust(
        root,
        base,
        "work/b_none",
        {
            "src/caller.rs": (
                "use crate::opts::page_if_let;\n\n"
                "pub fn call_none() -> u32 {\n"
                "    page_if_let(None)\n"
                "}\n"
            ),
        },
        1_700_000_200,
    )
    _branch_rust(
        root,
        base,
        "work/c_some",
        {
            "src/caller.rs": (
                "use crate::opts::page_else;\n\n"
                "pub fn call_some() -> u32 {\n"
                "    page_else(Some(5))\n"
                "}\n"
            ),
        },
        1_700_000_300,
    )
    # The meeting is found for the None caller (serialized since 2026-12-19) and not for the Some caller.
    assert any(ix.kind == "default" for ix in _plan_rust(root, ["work/a", "work/b_none"]).interactions)
    assert not any(ix.kind == "default" for ix in _plan_rust(root, ["work/a", "work/c_some"]).interactions)


@pytest.mark.slow  # starts rust-analyzer
def test_rust_intra_crate_macro_uncertainty_and_env_hash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rung.factory.adapters import AdapterUnavailable
    from rung.factory.adapters.rust import RustAdapter

    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    base_files = {
        "src/lib.rs": "pub mod macros;\npub mod caller;\npub mod other;\n",
        "src/macros.rs": (
            "#[macro_export]\n"
            "macro_rules! custom_log {\n"
            "    ($val:expr) => {\n"
            "        let _ = $val;\n"
            "    };\n"
            "}\n"
            "pub fn helper() -> i32 { 1 }\n"
        ),
        "src/caller.rs": (
            "pub fn ok_macros() {\n"
            '    println!("hello");\n'
            '    eprintln!("err");\n'
            '    let _s = format!("x={}", 1);\n'
            "    let _v = vec![1, 2];\n"
            "    assert_eq!(1, 1);\n"
            "}\n"
        ),
        "src/other.rs": "pub fn unrelated() -> i32 {\n    1\n}\n",
    }
    root, base = _init_rust_repo(tmp_path, base_files)
    _branch_rust(
        root,
        base,
        "work/a_macro_def",
        {
            "src/macros.rs": base_files["src/macros.rs"].replace("let _ = $val;", "let _x = $val;"),
        },
        1_700_000_100,
    )
    _branch_rust(
        root,
        base,
        "work/b_macro_use",
        {
            "src/caller.rs": (
                base_files["src/caller.rs"]
                + "\npub fn invoke_macro() {\n    crate::custom_log!(42);\n}\n"
            ),
        },
        1_700_000_200,
    )
    _branch_rust(
        root,
        base,
        "work/c_other",
        {"src/other.rs": "pub fn unrelated() -> i32 {\n    2\n}\n"},
        1_700_000_300,
    )

    with RustAdapter(root) as adapter:
        g_base = adapter.extract(root, base)
        assert g_base.files["src/caller.rs"].uncertainties == ()
        h1 = adapter.env_hash(root, base)
        assert h1 == adapter.env_hash(root, base)
        manifest_head = _branch_rust(
            root,
            base,
            "work/manifest",
            {"Cargo.toml": '[package]\nname = "demo"\nversion = "0.2.0"\nedition = "2021"\n'},
            1_700_000_400,
        )
        assert adapter.env_hash(root, manifest_head) != h1

    plan = _plan_rust(root, ["work/a_macro_def", "work/b_macro_use", "work/c_other"])
    assert plan.held == ()
    parallel = {r for w in plan.waves if w.mode == "parallel_batch" for r in w.refs}
    serialized = {r for w in plan.waves if w.mode == "serialized_verify" for r in w.refs}
    assert "work/a_macro_def" in parallel
    assert "work/c_other" in parallel
    assert "work/b_macro_use" in serialized
    assert any(
        {ix.left, ix.right} == {"work/a_macro_def", "work/b_macro_use"} and ix.kind == "uncertain"
        for ix in plan.interactions
    )
    assert not any("work/c_other" in (ix.left, ix.right) for ix in plan.interactions)

    missing = tmp_path / ("missing-ra.exe" if os.name == "nt" else "missing-ra")
    with RustAdapter(root, rust_analyzer_bin=str(missing)) as bad_adapter, pytest.raises(AdapterUnavailable):
        bad_adapter.env_hash(root, base)


# --- Task 2 fix round 1: false holds and gaps found in review (F1-F7) ---


def _pair_interactions(plan, left: str, right: str) -> list:
    return [ix for ix in plan.interactions if {ix.left, ix.right} == {left, right}]


def test_rust_env_hash_records_the_dependency_mode_once_per_config_digest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Native Cargo (every dependency resolves offline) and a synthesized `rust-project.json` (external crates
    dropped) give different IR, so they never share an `env_hash`; the mode is probed once per config digest."""
    from rung.factory.adapters import rust as rust_mod
    from rung.factory.adapters.rust import RustAdapter

    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    root, base = _init_rust_repo(tmp_path, {"src/lib.rs": "pub fn one() -> i32 {\n    1\n}\n"})
    unfetched = (
        '[package]\nname = "demo"\nversion = "0.1.0"\nedition = "2021"\n\n'
        '[dependencies]\nnonexistent_crate_xyz = "99.0.0"\n'
    )
    dep_sha = _branch_rust(root, base, "work/dep", {"Cargo.toml": unfetched}, 1_700_000_100)
    src_sha = _branch_rust(root, base, "work/src", {"src/lib.rs": "pub fn one() -> i32 {\n    2\n}\n"}, 1_700_000_200)
    with RustAdapter(root) as adapter:
        h_base = adapter.env_hash(root, base)
        adapter.env_hash(root, dep_sha)
        assert sorted(adapter._dep_mode.values()) == ["cargo", "rust-project"]

    # The same commit in the other mode gets another hash; a commit with the same config reuses the probe.
    real = rust_mod.cargo_resolves_offline
    calls: list[object] = []

    def flipped(*args: object) -> bool:
        calls.append(args)
        return not real(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(rust_mod, "cargo_resolves_offline", flipped)
    with RustAdapter(root) as other:
        h_other = other.env_hash(root, base)
        assert h_other != h_base
        assert other.env_hash(root, src_sha) == h_other
    assert len(calls) == 1
    assert _git_cmd(root, "status", "--porcelain", "--ignored") == ""


@pytest.mark.slow  # starts rust-analyzer
def test_rust_field_held_trait_object_serializes_and_generic_field_receiver_stays_static(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rung.factory.adapters.rust import RustAdapter

    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    base_files = {
        "src/lib.rs": "pub mod store;\npub mod svc;\npub mod direct;\npub mod generic;\n",
        "src/store.rs": (
            "pub trait Store {\n"
            "    fn save(&self) -> i32;\n"
            "}\n\n"
            "pub struct Disk;\n\n"
            "impl Store for Disk {\n"
            "    fn save(&self) -> i32 {\n        1\n    }\n"
            "}\n\n"
            "pub struct Svc {\n"
            "    pub store: Box<dyn Store>,\n"
            "}\n\n"
            "pub struct Wrap<T> {\n"
            "    pub inner: T,\n"
            "}\n"
        ),
        "src/svc.rs": "pub fn noop() {}\n",
        "src/direct.rs": "pub fn noop() {}\n",
        "src/generic.rs": "pub fn noop() {}\n",
    }
    root, base = _init_rust_repo(tmp_path, base_files)
    _branch_rust(
        root,
        base,
        "work/a_impl",
        {"src/store.rs": base_files["src/store.rs"].replace("        1\n", "        2\n")},
        1_700_000_100,
    )
    _branch_rust(
        root,
        base,
        "work/b_field_dyn",
        {
            "src/svc.rs": (
                "use crate::store::Svc;\n\n"
                "pub fn run(s: &Svc) -> i32 {\n"
                "    s.store.save()\n"
                "}\n"
            )
        },
        1_700_000_200,
    )
    _branch_rust(
        root,
        base,
        "work/c_direct",
        {
            "src/direct.rs": (
                "use crate::store::{Disk, Store};\n\n"
                "pub fn direct(d: &Disk) -> i32 {\n"
                "    d.save()\n"
                "}\n"
            )
        },
        1_700_000_300,
    )
    generic_head = _branch_rust(
        root,
        base,
        "work/d_generic",
        {
            "src/generic.rs": (
                "use crate::store::{Store, Wrap};\n\n"
                "pub fn both<T: Store>(w: &Wrap<T>, d: &dyn Store) -> i32 {\n"
                "    w.inner.save() + d.save()\n"
                "}\n"
            )
        },
        1_700_000_400,
    )

    plan = _plan_rust(root, ["work/a_impl", "work/b_field_dyn", "work/c_direct"])
    # A direct call on the concrete type meets the changed impl body: serialized, not held (policy (b)).
    assert plan.held == ()
    # A call through a field typed `Box<dyn Store>` is dynamic: target-scoped uncertainty, never a hold.
    serialized = {r for w in plan.waves if w.mode == "serialized_verify" for r in w.refs}
    assert "work/c_direct" in serialized
    assert any(ix.kind == "behaviour" and ix.target == "rs:src/store.rs#Disk::Store.save"
               for ix in _pair_interactions(plan, "work/a_impl", "work/c_direct"))
    assert "work/b_field_dyn" in serialized
    ab = _pair_interactions(plan, "work/a_impl", "work/b_field_dyn")
    assert ab
    assert all(ix.kind == "uncertain" for ix in ab)
    assert any(ix.target == "rs:src/store.rs#Disk::Store.save" for ix in ab)

    # A generic field receiver (`inner: T`) stays static even though the function also has a `dyn` local.
    with RustAdapter(root) as adapter:
        graph = adapter.extract(root, generic_head)
    facts = graph.files["src/generic.rs"]
    inner_refs = [r for r in facts.references if r.detail == "w.inner.save()"]
    assert any(
        r.kind == "call" and r.confidence == "candidate_set" and r.target_id == "rs:src/store.rs#Disk::Store.save"
        for r in inner_refs
    )
    dyn_details = {u.detail for u in facts.uncertainties if u.kind == "dynamic_dispatch"}
    assert "d.save()" in dyn_details
    assert "w.inner.save()" not in dyn_details


@pytest.mark.slow  # starts rust-analyzer
def test_rust_enum_variant_added_clears_users_and_holds_exhaustive_match(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    enum_src = "pub enum Color {\n    Red,\n    Green,\n    Rgb(u8, u8, u8),\n}\n"
    base_files = {
        "src/lib.rs": "pub mod model;\npub mod pick;\npub mod show;\n",
        "src/model.rs": enum_src,
        "src/pick.rs": "pub fn noop() {}\n",
        "src/show.rs": "pub fn noop() {}\n",
    }
    root, base = _init_rust_repo(tmp_path, base_files)
    _branch_rust(
        root,
        base,
        "work/a",
        {"src/model.rs": enum_src.replace("    Green,\n", "    Green,\n    Blue,\n")},
        1_700_000_100,
    )
    _branch_rust(
        root,
        base,
        "work/b_users",
        {
            "src/pick.rs": (
                "use crate::model::Color;\n\n"
                "pub fn pick() -> Color {\n"
                "    Color::Red\n"
                "}\n\n"
                "pub fn grey() -> Color {\n"
                "    Color::Rgb(1, 2, 3)\n"
                "}\n\n"
                "pub fn wild(c: Color) -> i32 {\n"
                "    match c {\n"
                "        Color::Red => 1,\n"
                "        _ => 0,\n"
                "    }\n"
                "}\n"
            )
        },
        1_700_000_200,
    )
    _branch_rust(
        root,
        base,
        "work/c_match",
        {
            "src/show.rs": (
                "use crate::model::Color;\n\n"
                "pub fn code(c: Color) -> i32 {\n"
                "    match c {\n"
                "        Color::Red => 1,\n"
                "        Color::Green => 2,\n"
                "        Color::Rgb(..) => 3,\n"
                "    }\n"
                "}\n"
            )
        },
        1_700_000_300,
    )

    plan = _plan_rust(root, ["work/a", "work/b_users", "work/c_match"])
    # Positive catch: an exhaustive match with no catch-all arm stops compiling (E0004).
    assert plan.held == ("work/c_match",)
    assert any(
        ix.kind == "interface" and ix.target == "rs:src/model.rs#Color.<variants>"
        for ix in _pair_interactions(plan, "work/a", "work/c_match")
    )
    # Returning, constructing, or wildcard-matching the enum still compiles.
    assert _pair_interactions(plan, "work/a", "work/b_users") == []


@pytest.mark.slow  # starts rust-analyzer
def test_rust_relaxing_required_fields_clears_deserialize_consumer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    model_src = (
        "#[derive(serde::Deserialize)]\n"
        "pub struct User {\n"
        "    pub name: String,\n"
        "    pub role: String,\n"
        "    pub level: u32,\n"
        "    pub legacy: String,\n"
        "}\n"
    )
    base_files = {
        "Cargo.toml": (
            '[package]\nname = "demo"\nversion = "0.1.0"\nedition = "2021"\n\n'
            '[dependencies]\nserde = { version = "1.0", features = ["derive"] }\nserde_json = "1.0"\n'
        ),
        "src/lib.rs": "pub mod models;\npub mod consumers;\n",
        "src/models.rs": model_src,
        "src/consumers.rs": "pub fn noop() {}\n",
    }
    root, base = _init_rust_repo(tmp_path, base_files)
    _branch_rust(
        root,
        base,
        "work/a_relax",
        {
            "src/models.rs": (
                "#[derive(serde::Deserialize)]\n"
                "pub struct User {\n"
                "    pub name: String,\n"
                "    pub role: Option<String>,\n"
                "    #[serde(default)]\n"
                "    pub level: u32,\n"
                "    #[serde(skip)]\n"
                "    pub cache: Vec<u8>,\n"
                "}\n"
            )
        },
        1_700_000_100,
    )
    with_email = model_src.replace("    pub legacy: String,\n", "    pub legacy: String,\n    pub email: String,\n")
    _branch_rust(
        root,
        base,
        "work/a_add",
        {"src/models.rs": with_email},
        1_700_000_150,
    )
    _branch_rust(
        root,
        base,
        "work/b_de",
        {
            "src/consumers.rs": (
                "use crate::models::User;\n\n"
                "pub fn decode_user(raw: &str) -> Result<User, serde_json::Error> {\n"
                "    serde_json::from_str::<User>(raw)\n"
                "}\n"
            )
        },
        1_700_000_200,
    )

    # Making a field Option, adding #[serde(default)], adding a #[serde(skip)] field or removing a field only
    # accepts more payloads: nothing a Deserialize consumer relies on breaks.
    plan_relax = _plan_rust(root, ["work/a_relax", "work/b_de"])
    assert plan_relax.held == ()
    assert not any(ix.kind != "uncertain" for ix in plan_relax.interactions)

    # Positive catch: a new required field rejects payloads that decoded before.
    plan_add = _plan_rust(root, ["work/a_add", "work/b_de"])
    assert plan_add.held == ("work/b_de",)
    assert any(
        ix.kind == "interface" and ix.target == "rs:src/models.rs#User.<required_fields>"
        for ix in plan_add.interactions
    )


@pytest.mark.slow  # starts rust-analyzer
def test_rust_tuple_struct_layout_change_clears_mentions_and_holds_constructor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    base_files = {
        "src/lib.rs": "pub mod geo;\npub mod mention;\npub mod make;\n",
        "src/geo.rs": "pub struct Pair(pub i32, pub i32);\n",
        "src/mention.rs": "pub fn noop() {}\n",
        "src/make.rs": "pub fn noop() {}\n",
    }
    root, base = _init_rust_repo(tmp_path, base_files)
    _branch_rust(
        root,
        base,
        "work/a",
        {"src/geo.rs": "pub struct Pair(pub i32, pub i32, pub i32);\n"},
        1_700_000_100,
    )
    _branch_rust(
        root,
        base,
        "work/b_mention",
        {
            "src/mention.rs": (
                "use crate::geo::Pair;\n\n"
                "pub fn show(_p: &Pair) -> i32 {\n"
                "    0\n"
                "}\n"
            )
        },
        1_700_000_200,
    )
    _branch_rust(
        root,
        base,
        "work/c_ctor",
        {
            "src/make.rs": (
                "use crate::geo::Pair;\n\n"
                "pub fn make(x: i32) -> Pair {\n"
                "    Pair(1, x)\n"
                "}\n"
            )
        },
        1_700_000_300,
    )

    plan = _plan_rust(root, ["work/a", "work/b_mention", "work/c_ctor"])
    assert plan.held == ("work/c_ctor",)
    assert any(
        ix.kind == "interface" and ix.target == "rs:src/geo.rs#Pair.<fields>"
        for ix in _pair_interactions(plan, "work/a", "work/c_ctor")
    )
    assert _pair_interactions(plan, "work/a", "work/b_mention") == []


_TWINS_SRC = (
    "pub struct A;\n"
    "pub struct B;\n"
    "pub struct E(pub i32);\n\n"
    "impl From<A> for E {\n"
    "    fn from(_: A) -> E {\n        E(1)\n    }\n"
    "}\n\n"
    "impl From<B> for E {\n"
    "    fn from(_: B) -> E {\n        E(2)\n    }\n"
    "}\n\n"
    '#[cfg(feature = "alt")]\n'
    "pub fn pick() -> i32 {\n    1\n}\n\n"
    '#[cfg(not(feature = "alt"))]\n'
    "pub fn pick() -> i32 {\n    2\n}\n"
)


@pytest.mark.slow  # starts rust-analyzer
def test_rust_twin_items_get_stable_content_ids_not_line_numbers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rung.factory.adapters.rust import RustAdapter

    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    base_files = {
        "src/lib.rs": "pub mod err;\npub mod conv;\n",
        "src/err.rs": _TWINS_SRC,
        "src/conv.rs": "pub fn noop() {}\n",
    }
    root, base = _init_rust_repo(tmp_path, base_files)
    with RustAdapter(root) as adapter:
        ids = {s.id for s in adapter.extract(root, base).files["src/err.rs"].symbols}
    assert "rs:src/err.rs#E::From<A>.from" in ids
    assert "rs:src/err.rs#E::From<B>.from" in ids
    assert not any("@" in sid for sid in ids)

    _branch_rust(
        root,
        base,
        "work/a_shift",
        {"src/err.rs": "pub struct Pad;\n\npub fn pad() -> i32 {\n    0\n}\n\n" + _TWINS_SRC},
        1_700_000_100,
    )
    _branch_rust(
        root,
        base,
        "work/a_body",
        {"src/err.rs": _TWINS_SRC.replace("E(2)", "E(3)")},
        1_700_000_150,
    )
    _branch_rust(
        root,
        base,
        "work/b_caller",
        {
            "src/conv.rs": (
                "use crate::err::{pick, B, E};\n\n"
                "pub fn conv(b: B) -> E {\n"
                "    E::from(b)\n"
                "}\n\n"
                "pub fn choose() -> i32 {\n"
                "    pick()\n"
                "}\n"
            )
        },
        1_700_000_200,
    )

    # Shifting the twins down a few lines changes nothing a caller relies on.
    plan_shift = _plan_rust(root, ["work/a_shift", "work/b_caller"])
    assert plan_shift.held == ()
    assert plan_shift.interactions == ()

    # Positive catch: the caller still resolves to the right twin and meets its body change (serialized, policy (b)).
    plan_body = _plan_rust(root, ["work/a_body", "work/b_caller"])
    assert plan_body.held == ()
    assert "work/b_caller" in {r for w in plan_body.waves if w.mode == "serialized_verify" for r in w.refs}
    assert any(
        ix.kind == "behaviour" and ix.target == "rs:src/err.rs#E::From<B>.from"
        for ix in plan_body.interactions
    )


def test_rust_adapter_leaves_unset_timeout_to_session_env_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rung.factory.adapters.rust as rust_mod
    from rung.factory.adapters.rust_analyzer_lsp import _timeout_floor_from_env

    captured: list[float | None] = []

    class _FakeSession:
        def __init__(self, scratch_root: Path, **kwargs: object) -> None:
            timeout = kwargs.get("timeout_s")
            captured.append(timeout if isinstance(timeout, float) or timeout is None else -1.0)

        def sync_and_wait(self, *_args: object, **_kwargs: object) -> None:
            return None

        def close(self) -> None:
            return None

    monkeypatch.setattr(rust_mod, "RustAnalyzerSession", _FakeSession)
    monkeypatch.setattr(rust_mod, "resolve_rust_analyzer", lambda explicit=None: (Path("ra"), "ra-test"))
    monkeypatch.setattr(rust_mod, "resolve_cargo", lambda explicit=None: None)
    monkeypatch.setattr(rust_mod, "synthesize_rust_project", lambda *_a, **_k: None)
    monkeypatch.setenv("RUNG_RUST_ANALYZER_TIMEOUT_S", "7.5")
    repo = tmp_path / "repo"
    repo.mkdir()
    blobs = {"src/lib.rs": b"pub fn f() {}\n"}

    with rust_mod.RustAdapter(repo) as adapter:
        adapter._ensure_session(blobs, ["src/lib.rs"], "cfg")
    with rust_mod.RustAdapter(repo, timeout_s=3.0) as explicit:
        explicit._ensure_session(blobs, ["src/lib.rs"], "cfg")

    # Unset: the session receives None and applies `$RUNG_RUST_ANALYZER_TIMEOUT_S` itself; explicit wins.
    assert captured == [None, 3.0]
    assert _timeout_floor_from_env() == 7.5
    assert list(repo.iterdir()) == []


# --- Task 4: incremental `_RustAnalyzerAnchor`, crate-wide subset resolution, `CompositeAdapter` wiring ---

_WARM_LIB = (
    "pub mod models;\npub mod service;\npub mod util;\npub mod other;\npub mod greet;\npub mod via;\n"
    "pub use util::compute;\n"
)
_WARM_MODELS = (
    "pub trait Greeter {\n"
    "    fn greet(&self) -> String;\n"
    "}\n"
    "\n"
    "pub struct User {\n"
    "    pub name: String,\n"
    "    pub age: u32,\n"
    "}\n"
    "\n"
    "impl Greeter for User {\n"
    "    fn greet(&self) -> String {\n"
    "        self.name.clone()\n"
    "    }\n"
    "}\n"
)
_WARM_SERVICE = (
    "use crate::models::{Greeter, User};\n"
    "use crate::util::compute;\n"
    "\n"
    "pub fn make_user() -> User {\n"
    "    User { name: String::new(), age: compute() }\n"
    "}\n"
    "\n"
    "pub fn greet_static<G: Greeter>(g: &G) -> String {\n"
    "    g.greet()\n"
    "}\n"
    "\n"
    "pub fn greet_dyn(g: &dyn Greeter) -> String {\n"
    "    g.greet()\n"
    "}\n"
)
_WARM_UTIL = "pub fn compute() -> u32 {\n    helper()\n}\n\nfn helper() -> u32 {\n    42\n}\n"
_WARM_OTHER = "pub fn unrelated() -> i32 {\n    1\n}\n"
_WARM_VIA = "pub fn via_reexport() -> u32 {\n    crate::compute()\n}\n"
_WARM_GREET = "use crate::models::Greeter;\n\npub fn hello<G: Greeter>(g: &G) -> String {\n    g.greet()\n}\n"


def _graph_bytes(graph: object) -> str:
    from rung.factory.ir import to_dict

    return json.dumps(to_dict(graph), sort_keys=True)


@pytest.mark.slow  # starts rust-analyzer
def test_warm_incremental_rust_extraction_matches_cold_extraction_exactly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import rung.factory.adapters.rust as rust_mod
    from rung.factory.adapters.rust import RustAdapter

    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    root, base = _init_rust_repo(
        tmp_path,
        {
            "src/lib.rs": _WARM_LIB,
            "src/models.rs": _WARM_MODELS,
            "src/service.rs": _WARM_SERVICE,
            "src/util.rs": _WARM_UTIL,
            "src/other.rs": _WARM_OTHER,
            "src/greet.rs": _WARM_GREET,
            "src/via.rs": _WARM_VIA,
        },
    )
    # Body edit that also shifts every line of `util.rs`: callers' cached answers into it must be re-asked.
    c_body = _branch_rust(
        root,
        base,
        "work/body",
        {"src/util.rs": "// helper\n\n" + _WARM_UTIL.replace("    helper()\n", "    helper() + 0\n")},
        1_700_000_100,
    )
    # Model edit: a new struct field (a declaration change, not a body change).
    c_model = _branch_rust(
        root,
        base,
        "work/model",
        {"src/models.rs": _WARM_MODELS.replace("    pub age: u32,\n", "    pub age: u32,\n    pub email: String,\n")},
        1_700_000_200,
    )
    # Body edit inside a trait impl method, shifting its lines: cached `implementations` answers into it go stale.
    c_impl_body = _branch_rust(
        root,
        base,
        "work/impl-body",
        {
            "src/models.rs": _WARM_MODELS.replace(
                "        self.name.clone()\n", "        // upper\n        self.name.to_uppercase()\n"
            )
        },
        1_700_000_250,
    )
    # A new `.rs` module: the file set changes, so the anchor refreshes cleanly.
    c_module = _branch_rust(
        root,
        base,
        "work/module",
        {
            "src/lib.rs": _WARM_LIB + "pub mod extra;\n",
            "src/extra.rs": "use crate::util::compute;\n\npub fn twice() -> u32 {\n    compute() * 2\n}\n",
        },
        1_700_000_300,
    )
    # Config-only edit: Cargo.toml changes, no `.rs` file does.
    c_cargo = _branch_rust(
        root,
        base,
        "work/cargo",
        {"Cargo.toml": '[package]\nname = "demo"\nversion = "0.2.0"\nedition = "2021"\n'},
        1_700_000_400,
    )

    # `c_module -> c_body` removes a module; `c_body -> c_cargo` is a config-only step relative to base.
    # Attribute changes on an out-of-line `mod`: compiling a module out, and re-pointing modules with `#[path]`.
    c_cfg_mod = _branch_rust(
        root,
        base,
        "work/cfg-mod",
        {"src/lib.rs": _WARM_LIB.replace("pub mod util;\n", "#[cfg(any())]\npub mod util;\n")},
        1_700_000_500,
    )
    c_path_mod = _branch_rust(
        root,
        base,
        "work/path-mod",
        {
            "src/lib.rs": _WARM_LIB.replace("pub mod util;\n", '#[path = "other.rs"]\npub mod util;\n').replace(
                "pub mod other;\n", '#[path = "util.rs"]\npub mod other;\n'
            )
        },
        1_700_000_600,
    )

    # `#[cfg]` on unnamed items: gating out the trait impl `greet.rs` reaches, and the re-export `via.rs` calls.
    c_cfg_impl = _branch_rust(
        root,
        base,
        "work/cfg-impl",
        {"src/models.rs": _WARM_MODELS.replace("impl Greeter for User {", "#[cfg(any())]\nimpl Greeter for User {")},
        1_700_000_700,
    )
    c_cfg_use = _branch_rust(
        root,
        base,
        "work/cfg-use",
        {"src/lib.rs": _WARM_LIB.replace("pub use util::compute;\n", "#[cfg(any())]\npub use util::compute;\n")},
        1_700_000_800,
    )

    # Each attribute step is followed by `base`, which removes the attribute again.
    order = [base, c_body, c_impl_body, c_model, c_module, c_body, c_cargo, base, c_cfg_mod, base, c_path_mod, base]
    order += [c_cfg_impl, base, c_cfg_use, base]
    warm_graphs: list[str] = []
    dirty_seen: list[frozenset[str] | None] = []
    with RustAdapter(root) as warm:
        assert warm._tool_version().endswith("+facts=rs-facts-10")
        base_env = warm.env_hash(root, base)
        monkeypatch.setattr(rust_mod, "_RUST_FACTS_REV", "rs-facts-probe")
        with RustAdapter(root) as probe:
            assert probe.env_hash(root, base) != base_env  # the facts rev is part of `env_hash` itself
        monkeypatch.setattr(rust_mod, "_RUST_FACTS_REV", "rs-facts-10")
        for commit in order:
            graph = warm.extract(root, commit)
            assert graph.env_hash == warm.env_hash(root, commit)
            warm_graphs.append(_graph_bytes(graph))
            dirty_seen.append(warm._last_dirty)
        assert warm.env_hash(root, c_cargo) != warm.env_hash(root, base)
        assert warm._anchor is not None and any(warm._anchor.lsp_impls_by_file["src/greet.rs"].values())

    # The anchor re-asks rust-analyzer only for the changed file plus the files whose answers point into it.
    assert dirty_seen[0] is None
    body_dirty = dirty_seen[1]
    assert body_dirty is not None
    assert {"src/util.rs", "src/service.rs"} <= body_dirty
    assert "src/other.rs" not in body_dirty and "src/greet.rs" not in body_dirty  # `greet.rs` reuses its impls
    impl_dirty = dirty_seen[2]
    assert impl_dirty is not None and "src/greet.rs" in impl_dirty and "src/other.rs" not in impl_dirty
    model_dirty = dirty_seen[3]
    assert model_dirty is not None
    assert "src/service.rs" in model_dirty and "src/other.rs" not in model_dirty
    assert dirty_seen[4] is None  # module added: full refresh
    assert dirty_seen[5] is None  # module removed: full refresh
    assert dirty_seen[6] is None  # Cargo.toml edited: full refresh
    assert dirty_seen[8] is None and dirty_seen[9] is None  # `#[cfg]` on `mod util;` added, then removed
    assert dirty_seen[10] is None and dirty_seen[11] is None  # `#[path]` on `mod` added, then removed
    assert dirty_seen[12] is None and dirty_seen[13] is None  # `#[cfg]` on a trait `impl` added, then removed
    assert dirty_seen[14] is None and dirty_seen[15] is None  # `#[cfg]` on a `pub use` re-export added, then removed

    for commit, warm_bytes in zip(order, warm_graphs, strict=True):
        with RustAdapter(root) as cold:
            cold_bytes = _graph_bytes(cold.extract(root, commit))
        assert warm_bytes == cold_bytes, f"warm incremental graph drifted from cold graph for {commit[:12]}"
    assert _git_cmd(root, "status", "--porcelain", "--ignored") == ""


_SUBSET_APP_RS = (
    "use axum::Router;\n"
    "\n"
    "use crate::routes;\n"
    "\n"
    "pub fn create_app() -> Router {\n"
    "    Router::new()\n"
    '        .nest("/v1", routes::cat::create_route())\n'
    "}\n"
)
_SUBSET_CAT_RS = (
    "use axum::{routing::get, Json, Router};\n"
    "\n"
    "pub async fn list_cats() -> Json<Vec<String>> {\n"
    "    Json(Vec::new())\n"
    "}\n"
    "\n"
    "pub fn create_route() -> Router {\n"
    '    Router::new().route("/cats", get(list_cats))\n'
    "}\n"
)


@pytest.mark.slow  # starts rust-analyzer
def test_rust_subset_extraction_matches_full_extraction_with_nest_in_another_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rung.factory.adapters.rust import RustAdapter

    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    root, base = _init_rust_repo(
        tmp_path,
        {
            "src/lib.rs": "pub mod app;\npub mod routes;\n",
            "src/app.rs": _SUBSET_APP_RS,
            "src/routes/mod.rs": "pub mod cat;\n",
            "src/routes/cat.rs": _SUBSET_CAT_RS,
        },
    )
    c_body = _branch_rust(
        root,
        base,
        "work/body",
        {"src/routes/cat.rs": _SUBSET_CAT_RS.replace("Json(Vec::new())", "Json(vec![String::new()])")},
        1_700_000_100,
    )
    subset = ["src/routes/cat.rs"]

    with RustAdapter(root) as cold_full:
        full_base = cold_full.extract(root, base)
    with RustAdapter(root) as cold_full_body:
        full_body = cold_full_body.extract(root, c_body)
    cat_routes = {
        c.key_parts for c in full_base.files["src/routes/cat.rs"].contracts if c.kind == "route" and c.mode == "define"
    }
    assert ("GET", "v1", "cats") in cat_routes, cat_routes

    # Cold subset: the router builder in `app.rs` (not a target) still resolves, so the define keeps its prefix.
    with RustAdapter(root) as cold_subset:
        sub_base = cold_subset.extract(root, base, paths=subset)
    assert set(sub_base.files) == set(subset)
    assert _graph_bytes(sub_base.files["src/routes/cat.rs"]) == _graph_bytes(full_base.files["src/routes/cat.rs"])

    # Warm subset after a full extract: cached answers for `app.rs` plus fresh ones for the edited file.
    with RustAdapter(root) as warm:
        warm.extract(root, base)
        sub_body = warm.extract(root, c_body, paths=subset)
    assert set(sub_body.files) == set(subset)
    assert _graph_bytes(sub_body.files["src/routes/cat.rs"]) == _graph_bytes(full_body.files["src/routes/cat.rs"])
    assert _git_cmd(root, "status", "--porcelain", "--ignored") == ""


RUST_SKIPPED_WARNING = (
    "Rust files skipped: rust-analyzer not found (install with `rustup component add rust-analyzer`, or set "
    "$RUNG_RUST_ANALYZER)"
)


def _hide_rust_analyzer(mp: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Nothing configured and no rust-analyzer on PATH or in ~/.cargo/bin (it is installed on this host)."""
    from rung.factory.adapters import rust_analyzer_lsp

    mp.delenv("RUNG_RUST_ANALYZER", raising=False)
    names = ("rust-analyzer", "rust-analyzer.exe")
    dirs = [Path(p) for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    kept = [str(d) for d in dirs if not any((d / name).exists() for name in names)]
    mp.setenv("PATH", os.pathsep.join(kept))
    mp.setattr(rust_analyzer_lsp, "_cargo_bin_dir", lambda: tmp_path / "no-cargo-home" / "bin")


def _mixed_py_rs_repo(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "mixed-skip"
    root.mkdir()
    subprocess.run(["git", "init", "-b", "main", str(root)], check=True, capture_output=True)
    files: dict[str, str | None] = {
        "pyproject.toml": '[project]\nname = "mixed"\nversion = "0.1.0"\nrequires-python = ">=3.12"\n',
        "pkg/__init__.py": "",
        "pkg/calc.py": "def scale(n: int) -> int:\n    return n * 2\n",
        "Cargo.toml": '[package]\nname = "demo"\nversion = "0.1.0"\nedition = "2021"\n',
        "src/lib.rs": "pub fn twice(n: u32) -> u32 {\n    n * 2\n}\n",
    }
    return root, _commit_rust(root, files, "mixed", 1_700_000_000)


def test_missing_rust_analyzer_warning_reaches_the_cli_and_the_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Rust skipped in a mixed repo is never silent: `plan` prints the warning on stderr (stdout stays JSON) and the
    gate's answer carries it in its note."""
    from rung.factory import cli as factory_cli
    from rung.factory.gate import GateRequest, run_gate

    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    root, base = _mixed_py_rs_repo(tmp_path)
    cand = _branch_rust(
        root, base, "work/b", {"pkg/calc.py": "def scale(n: int) -> int:\n    return n * 3\n"}, 1_700_000_100
    )
    _hide_rust_analyzer(monkeypatch, tmp_path)

    assert factory_cli.main(["plan", str(root), "--json", "--no-cache"]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out)["mrs"]
    assert f"rung factory plan: warning: {RUST_SKIPPED_WARNING}" in err

    answer = run_gate(
        root, GateRequest(main_ref=base, candidate_id="b", candidate_ref=cand), state_dir=tmp_path / "gate-state"
    )
    assert answer.decision == "allow"
    assert answer.status == "incomplete"  # P2 (2026-12-18): skipped Rust is not compared, so never `clear`
    assert answer.note is not None and RUST_SKIPPED_WARNING in answer.note
    assert _git_cmd(root, "status", "--porcelain", "--ignored") == ""


def test_a_rust_crate_with_one_stray_script_is_mixed_and_its_gate_is_incomplete_not_clear(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1 (2026-12-18): "mixed" means any TypeScript, Python or Go file beside the `.rs` files, so one helper script
    makes a Rust crate mixed and, without rust-analyzer, its Rust is skipped. P2 makes that safe: the gate says
    `incomplete` with the warning, never `clear`. A pure Rust crate still fails loud (nothing left to analyse)."""
    from rung.factory.adapters import AdapterUnavailable
    from rung.factory.gate import GateRequest, run_gate

    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    root = tmp_path / "crate-with-script"
    root.mkdir()
    subprocess.run(["git", "init", "-b", "main", str(root)], check=True, capture_output=True)
    base = _commit_rust(
        root,
        {
            "Cargo.toml": '[package]\nname = "demo"\nversion = "0.1.0"\nedition = "2021"\n',
            "src/lib.rs": "pub fn twice(n: u32) -> u32 {\n    n * 2\n}\n",
            "scripts/bump.py": "print('bump')\n",
        },
        "crate",
        1_700_000_000,
    )
    cand = _branch_rust(
        root, base, "work/b", {"src/lib.rs": "pub fn twice(n: u32) -> u32 {\n    n * 3\n}\n"}, 1_700_000_100
    )
    _hide_rust_analyzer(monkeypatch, tmp_path)

    answer = run_gate(
        root, GateRequest(main_ref=base, candidate_id="b", candidate_ref=cand), state_dir=tmp_path / "gate-state"
    )
    assert (answer.decision, answer.status) == ("allow", "incomplete")
    assert answer.note is not None and RUST_SKIPPED_WARNING in answer.note

    pure = tmp_path / "pure-crate"
    pure.mkdir()
    subprocess.run(["git", "init", "-b", "main", str(pure)], check=True, capture_output=True)
    pure_base = _commit_rust(
        pure,
        {
            "Cargo.toml": '[package]\nname = "demo"\nversion = "0.1.0"\nedition = "2021"\n',
            "src/lib.rs": "pub fn twice(n: u32) -> u32 {\n    n * 2\n}\n",
        },
        "pure",
        1_700_000_000,
    )
    pure_cand = _branch_rust(
        pure, pure_base, "work/b", {"src/lib.rs": "pub fn twice(n: u32) -> u32 {\n    n * 3\n}\n"}, 1_700_000_100
    )
    with pytest.raises(AdapterUnavailable):
        run_gate(
            pure,
            GateRequest(main_ref=pure_base, candidate_id="b", candidate_ref=pure_cand),
            state_dir=tmp_path / "gate-state-pure",
        )


@pytest.mark.slow  # starts rust-analyzer
def test_composite_adapter_isolates_rust_and_merges_mixed_repos(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rung.factory.adapters.registry import RUST_SKIPPED_ENV, CompositeAdapter, _combined_env_hash

    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    bogus_ra = "/nonexistent/rust-analyzer"

    # Pure Python commit, then a commit that adds a Rust crate beside it (mixed).
    root = tmp_path / "mixed"
    root.mkdir()
    subprocess.run(["git", "init", "-b", "main", str(root)], check=True, capture_output=True)
    py_files: dict[str, str | None] = {
        "pyproject.toml": '[project]\nname = "mixed"\nversion = "0.1.0"\nrequires-python = ">=3.12"\n',
        "pkg/__init__.py": "",
        "pkg/calc.py": "def scale(n: int) -> int:\n    return n * 2\n",
    }
    py_only = _commit_rust(root, py_files, "python", 1_700_000_000)
    mixed = _commit_rust(
        root,
        {
            "Cargo.toml": '[package]\nname = "demo"\nversion = "0.1.0"\nedition = "2021"\n',
            "src/lib.rs": "pub fn twice(n: u32) -> u32 {\n    n * 2\n}\n",
        },
        "rust",
        1_700_000_100,
    )

    with CompositeAdapter(root, rust_analyzer_bin=bogus_ra) as composite:
        assert composite._active_languages(py_only) == (False, True, False, False)
        py_graph = composite.extract(root, py_only)
        composite.env_hash(root, py_only)
        assert composite._rs is None
    assert set(py_graph.files) == {"pkg/__init__.py", "pkg/calc.py"}

    # A pure Rust commit with no usable rust-analyzer fails loud (configured or not): nothing else to analyse.
    rs_root, rs_base = _init_rust_repo(tmp_path, {"src/lib.rs": "pub fn one() -> i32 {\n    1\n}\n"}, name="pure-rs")
    with CompositeAdapter(rs_root, rust_analyzer_bin=bogus_ra) as composite:
        assert composite._active_languages(rs_base) == (False, False, False, True)
        with pytest.raises(AdapterUnavailable):
            composite.extract(rs_root, rs_base)
    with monkeypatch.context() as hidden:
        _hide_rust_analyzer(hidden, tmp_path)
        with CompositeAdapter(rs_root) as composite, pytest.raises(AdapterUnavailable):
            composite.extract(rs_root, rs_base)
        assert composite.warnings == []

    # Mixed, with an explicitly configured rust-analyzer that is broken: fail loud, never a silent skip.
    with CompositeAdapter(root, rust_analyzer_bin=bogus_ra) as composite:
        with pytest.raises(AdapterUnavailable):
            composite.extract(root, mixed)
        with pytest.raises(AdapterUnavailable):
            composite.env_hash(root, mixed)
        assert composite.warnings == []
    with monkeypatch.context() as env_set:
        env_set.setenv("RUNG_RUST_ANALYZER", bogus_ra)
        with CompositeAdapter(root) as composite, pytest.raises(AdapterUnavailable):
            composite.extract(root, mixed)

    # Mixed, nothing configured and none found: Rust is skipped with a warning; the env hash says so.
    with monkeypatch.context() as hidden:
        _hide_rust_analyzer(hidden, tmp_path)
        with CompositeAdapter(root) as composite:
            skipped = composite.extract(root, mixed)
            assert composite._rs is None and composite._py is not None
            py_hash = composite._py.env_hash(root, mixed)
            assert set(skipped.files) == {"pkg/__init__.py", "pkg/calc.py"}
            assert skipped.env_hash == _combined_env_hash([("py", py_hash), ("rs", RUST_SKIPPED_ENV)])
            assert composite.env_hash(root, mixed) == skipped.env_hash
            assert composite.warnings == [RUST_SKIPPED_WARNING]

    # Mixed Python + Rust: one composite graph with both languages and the combined env hash.
    with CompositeAdapter(root) as composite:
        assert composite._active_languages(mixed) == (False, True, False, True)
        graph = composite.extract(root, mixed)
        assert composite._rs is not None and composite._py is not None
        py_hash = composite._py.env_hash(root, mixed)
        rs_hash = composite._rs.env_hash(root, mixed)
        assert graph.adapter == "composite"
        assert set(graph.files) == {"pkg/__init__.py", "pkg/calc.py", "src/lib.rs"}
        assert graph.files["src/lib.rs"].symbols
        assert graph.env_hash == _combined_env_hash([("py", py_hash), ("rs", rs_hash)])
        assert composite.env_hash(root, mixed) == graph.env_hash
        assert graph.env_hash != skipped.env_hash  # skipped and analysed IR never share a cache key
        assert composite.warnings == []
    assert composite._rs is None  # closed with the composite
    assert _git_cmd(root, "status", "--porcelain", "--ignored") == ""
    assert _git_cmd(rs_root, "status", "--porcelain", "--ignored") == ""
