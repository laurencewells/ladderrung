"""Tests for `rung factory` CLI subcommands and live `bulletproof-react` multi-MR replays."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from rung import cli as root_cli
from rung.factory.adapters.typescript import TypeScriptAdapter
from rung.factory.cache import GraphCache
from rung.factory.planner import build_plan
from rung.factory.runner import execute_plan

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRATCH_TS_LIB = _REPO_ROOT / ".superpowers" / "ts-test-pkg" / "node_modules" / "typescript"
_REPLAY_ARCHIVE = _REPO_ROOT / "tests" / "fixtures" / "replays" / "typescript-evidence.tar.gz"
_BUNDLE_MEMBER = "mit-adoption/artifacts/application.bundle"
_BULLETPROOF_BASE_SHA = "4eeac273cc1fcdc1706b4986df8231e212555351"

_TSCONFIG = """{
  "compilerOptions": {
    "target": "ESNext",
    "module": "ESNext",
    "moduleResolution": "Bundler",
    "strict": true,
    "noEmit": true
  },
  "include": ["src"]
}
"""


def _resolve_test_ts_lib() -> Path:
    if (_SCRATCH_TS_LIB / "lib" / "typescript.js").is_file():
        return _SCRATCH_TS_LIB
    env_lib = os.environ.get("RUNG_TS_LIB")
    if env_lib:
        candidate = Path(env_lib)
        if (candidate / "lib" / "typescript.js").is_file() or (
            candidate.is_file() and candidate.name == "typescript.js"
        ):
            return candidate
    pytest.skip("local TypeScript package not found in .superpowers/ts-test-pkg or $RUNG_TS_LIB")


def _git(root: Path, *args: str, env: dict[str, str] | None = None) -> str:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    merged_env.setdefault("GIT_AUTHOR_NAME", "Test Author")
    merged_env.setdefault("GIT_AUTHOR_EMAIL", "test@example.com")
    merged_env.setdefault("GIT_COMMITTER_NAME", "Test Committer")
    merged_env.setdefault("GIT_COMMITTER_EMAIL", "test@example.com")
    proc = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=merged_env,
        check=True,
    )
    return proc.stdout.strip()


def _commit_files(
    root: Path,
    files: dict[str, str | None],
    message: str,
    timestamp: int,
) -> str:
    for rel_path, content in files.items():
        target = root / rel_path
        if content is None:
            if target.exists():
                target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
    _git(root, "add", "-A")
    env = {
        "GIT_AUTHOR_DATE": f"{timestamp} +0000",
        "GIT_COMMITTER_DATE": f"{timestamp} +0000",
    }
    _git(
        root,
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-m",
        message,
        env=env,
    )
    return _git(root, "rev-parse", "HEAD")


def _init_local_ts_repo(tmp_path: Path, name: str = "repo") -> tuple[Path, str]:
    root = tmp_path / name
    root.mkdir()
    subprocess.run(["git", "init", "-b", "main", str(root)], check=True, capture_output=True)
    base_sha = _commit_files(
        root,
        {
            "package.json": '{"name": "local-app", "private": true}\n',
            "tsconfig.json": _TSCONFIG,
            "src/math.ts": (
                "export function scale(n: number, factor = 2): number {\n"
                "  return n * factor;\n"
                "}\n"
            ),
            "src/a.ts": (
                "import { scale } from './math';\n"
                "export function runA(): number {\n"
                "  return scale(3);\n"
                "}\n"
            ),
        },
        "base",
        1_700_000_000,
    )
    return root, base_sha


def _create_branch(
    root: Path,
    base_sha: str,
    branch: str,
    files: dict[str, str | None],
    timestamp: int,
) -> str:
    _git(root, "checkout", "-b", branch, base_sha)
    sha = _commit_files(root, files, f"commit on {branch}", timestamp)
    _git(root, "checkout", "main")
    return sha


def test_cli_factory_plan_and_land_json_on_local_git_init_repo(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from rung.factory import cli as factory_cli

    ts_lib = _resolve_test_ts_lib()
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("RUNG_AGENT", "agent-1")
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("AI_AGENT", "1")

    root, base_sha = _init_local_ts_repo(tmp_path)
    assert not (root / "rung.toml").exists()

    # good1 makes `factor` required (no default) and updates the existing call site in src/a.ts explicitly. (Until
    # 2026-12-19 this fixture changed the default instead; a default meeting is now serialized, never a hold, so the
    # end-to-end hold uses a break the compiler confirms.)
    _create_branch(
        root,
        base_sha,
        "good1",
        {
            "src/math.ts": (
                "export function scale(n: number, factor: number): number {\n"
                "  return n * factor;\n"
                "}\n"
            ),
            "src/a.ts": (
                "import { scale } from './math';\n"
                "export function runA(): number {\n"
                "  return scale(3, 2);\n"
                "}\n"
            ),
        },
        1_700_000_010,
    )
    # good2 adds an independent module.
    _create_branch(
        root,
        base_sha,
        "good2",
        {
            "src/other.ts": "export function greet(name: string): string {\n  return 'hello ' + name;\n}\n",
        },
        1_700_000_020,
    )
    # bad calls `scale` without `factor`, which good1 made required: the merge doesn't type-check (TS2554).
    _create_branch(
        root,
        base_sha,
        "bad",
        {
            "src/bad.ts": (
                "import { scale } from './math';\n"
                "export function runBad(): number {\n"
                "  return scale(5);\n"
                "}\n"
            ),
        },
        1_700_000_030,
    )

    # Human output for plan
    rc_human = factory_cli.main(
        ["plan", str(root), "--base", "main", "--ts-lib", str(ts_lib)]
    )
    assert rc_human == 0
    human_out, human_err = capsys.readouterr()
    assert human_err == ""
    assert "main" in human_out
    assert "Wave 1 [parallel_batch]: good1, good2" in human_out
    assert "bad" in human_out
    assert "interface" in human_out

    # JSON output for plan
    rc_plan = factory_cli.main(
        ["plan", str(root), "--base", "main", "--ts-lib", str(ts_lib), "--json"]
    )
    assert rc_plan == 0
    plan_out, plan_err = capsys.readouterr()
    assert plan_err == ""
    plan_data = json.loads(plan_out)
    assert plan_data["base_ref"] == "main"
    assert plan_data["base_sha"] == base_sha
    assert len(plan_data["plan_hash"]) > 12
    assert plan_data["waves"] == [
        {"index": 1, "refs": ["good1", "good2"], "mode": "parallel_batch"}
    ]
    assert plan_data["held"] == ["bad"]
    assert len(plan_data["repair_tickets"]) == 1
    assert plan_data["repair_tickets"][0]["ref"] == "bad"
    assert plan_data["repair_tickets"][0]["reason_kind"] == "interface"
    assert plan_data["repair_tickets"][0]["blocked_by"] == ["good1"]

    verify_cmd = (
        f'"{sys.executable}" -c "import pathlib; '
        "assert pathlib.Path('src/other.ts').is_file() and 'factor: number' in pathlib.Path('src/math.ts').read_text()"
        '"'
    )

    # Dry-run human output does not advance main
    rc_dry = factory_cli.main(
        [
            "land",
            str(root),
            "--base",
            "main",
            "--ts-lib",
            str(ts_lib),
            "--verify",
            verify_cmd,
            "--dry-run",
        ]
    )
    assert rc_dry == 0
    dry_out, dry_err = capsys.readouterr()
    assert dry_err == ""
    assert "good1" in dry_out and "good2" in dry_out
    assert _git(root, "rev-parse", "main") == base_sha
    assert _git(root, "status", "--porcelain") == ""

    # Detach HEAD at base_sha (like a factory coordinator) so advancing refs/heads/main
    # leaves the working tree and index clean against HEAD.
    before_files = sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if ".git" not in p.relative_to(root).parts
    )
    _git(root, "checkout", "--detach", base_sha)

    # Real land with --json
    rc_land = factory_cli.main(
        [
            "land",
            str(root),
            "--base",
            "main",
            "--ts-lib",
            str(ts_lib),
            "--verify",
            verify_cmd,
            "--json",
        ]
    )
    assert rc_land == 0
    land_out, land_err = capsys.readouterr()
    assert land_err == ""
    land_data = json.loads(land_out)
    assert land_data["plan"]["plan_hash"] == plan_data["plan_hash"]
    result = land_data["result"]
    assert result["landed"] == ["good1", "good2"]
    assert result["held"] == ["bad"]
    assert result["failed"] == []
    assert result["end_sha"] != base_sha

    new_main = _git(root, "rev-parse", "main")
    assert new_main == result["end_sha"]
    tree_files = set(_git(root, "ls-tree", "-r", "--name-only", "main").splitlines())
    assert {"src/math.ts", "src/a.ts", "src/other.ts"} <= tree_files
    assert "src/bad.ts" not in tree_files
    assert _git(root, "status", "--porcelain") == ""
    after_files = sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if ".git" not in p.relative_to(root).parts
    )
    assert after_files == before_files
    assert not (root / "node_modules").exists()
    assert not (root / ".rung").exists()


def test_cli_missing_ts_exits_2_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from rung.factory import cli as factory_cli

    monkeypatch.delenv("RUNG_TS_LIB", raising=False)
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    root, base_sha = _init_local_ts_repo(tmp_path)
    _create_branch(root, base_sha, "feat", {"src/feat.ts": "export const x = 1;\n"}, 1_700_000_010)
    assert not (root / "node_modules").exists()

    rc = factory_cli.main(["plan", str(root)])
    assert rc == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert err.startswith("rung factory plan: ")
    assert err.count("\n") == 1
    assert "typescript" in err.lower()
    assert "Traceback" not in err

    rc_json = factory_cli.main(["plan", str(root), "--json"])
    assert rc_json == 2
    out_json, err_json = capsys.readouterr()
    assert err_json == ""
    parsed = json.loads(out_json)
    assert parsed["exit"] == 2
    assert "typescript" in parsed["error"].lower()

    rc_land_json = factory_cli.main(["land", str(root), "--json"])
    assert rc_land_json == 2
    out_land, err_land = capsys.readouterr()
    assert err_land == ""
    parsed_land = json.loads(out_land)
    assert parsed_land["exit"] == 2
    assert "typescript" in parsed_land["error"].lower()


def test_cli_git_error_and_land_exit_codes_and_no_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from rung.factory import cli as factory_cli

    ts_lib = _resolve_test_ts_lib()
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("RUNG_CACHE_DIR", str(cache_dir))

    root, base_sha = _init_local_ts_repo(tmp_path)

    # Empty queue exits 0 cleanly for both plan and land
    assert factory_cli.main(["plan", str(root), "--ts-lib", str(ts_lib), "--no-cache"]) == 0
    capsys.readouterr()
    assert factory_cli.main(["land", str(root), "--ts-lib", str(ts_lib), "--no-cache"]) == 0
    capsys.readouterr()
    assert not cache_dir.exists()

    # Invalid base ref exits 2 cleanly in both text and JSON modes
    assert factory_cli.main(["plan", str(root), "--base", "missing-ref", "--ts-lib", str(ts_lib)]) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert err.startswith("rung factory plan: ")
    assert err.count("\n") == 1

    assert (
        factory_cli.main(
            ["land", str(root), "--base", "missing-ref", "--ts-lib", str(ts_lib), "--json"]
        )
        == 2
    )
    out_j, err_j = capsys.readouterr()
    assert err_j == ""
    assert json.loads(out_j)["exit"] == 2

    # Invalid --timeout exits 2 cleanly
    assert (
        factory_cli.main(
            ["land", str(root), "--ts-lib", str(ts_lib), "--timeout", "0", "--json"]
        )
        == 2
    )
    out_t, err_t = capsys.readouterr()
    assert err_t == ""
    assert json.loads(out_t)["exit"] == 2

    # When MRs exist and verification fails for all MRs, land exits 1
    _create_branch(root, base_sha, "feat", {"src/feat.ts": "export const x = 1;\n"}, 1_700_000_010)
    fail_cmd = f'"{sys.executable}" -c "import sys; sys.exit(1)"'
    rc_fail = factory_cli.main(
        [
            "land",
            str(root),
            "--ts-lib",
            str(ts_lib),
            "--verify",
            fail_cmd,
            "--no-cache",
            "--json",
        ]
    )
    assert rc_fail == 1
    fail_out, fail_err = capsys.readouterr()
    assert fail_err == ""
    fail_data = json.loads(fail_out)
    assert fail_data["result"]["landed"] == []
    assert fail_data["result"]["failed"] == ["feat"]
    assert not cache_dir.exists()

    # Partial landing via bisection (feat passes, bad_verify fails) exits 0
    _create_branch(root, base_sha, "bad_verify", {"src/bad_verify.ts": "export const y = 2;\n"}, 1_700_000_020)
    partial_cmd = (
        f'"{sys.executable}" -c "import pathlib, sys; '
        "sys.exit(1 if pathlib.Path('src/bad_verify.ts').exists() else 0)"
        '"'
    )
    _git(root, "checkout", "--detach", base_sha)
    rc_partial = factory_cli.main(
        [
            "land",
            str(root),
            "--ts-lib",
            str(ts_lib),
            "--verify",
            partial_cmd,
            "--no-cache",
        ]
    )
    assert rc_partial == 0
    part_out, part_err = capsys.readouterr()
    assert part_err == ""
    assert "landed (1): feat" in part_out
    assert "failed (1): bad_verify" in part_out
    assert "repair bad_verify: verify_failed" in part_out
    assert _git(root, "status", "--porcelain") == ""

    # Invalid subcommand/option returns exit code 2 cleanly
    assert factory_cli.main(["bogus"]) == 2
    capsys.readouterr()
    # Non-directory root returns exit code 2 cleanly
    missing_dir = tmp_path / "does-not-exist"
    assert factory_cli.main(["plan", str(missing_dir), "--json"]) == 2
    miss_out, miss_err = capsys.readouterr()
    assert miss_err == ""
    assert json.loads(miss_out)["exit"] == 2

    # When MRs exist and all are held (e.g., stale conflict with main), land exits 1
    held_root, held_base = _init_local_ts_repo(tmp_path, name="held-repo")
    _create_branch(
        held_root,
        held_base,
        "stale-conflict",
        {"src/math.ts": "export function scale(n: number): number { return n * 99; }\n"},
        1_700_000_010,
    )
    _git(held_root, "checkout", "main")
    _commit_files(
        held_root,
        {"src/math.ts": "export function scale(n: number): number { return n * 42; }\n"},
        "advance main",
        1_700_000_020,
    )
    rc_held = factory_cli.main(
        ["land", str(held_root), "--ts-lib", str(ts_lib), "--no-cache", "--json"]
    )
    assert rc_held == 1
    held_out, held_err = capsys.readouterr()
    assert held_err == ""
    held_data = json.loads(held_out)
    assert held_data["plan"]["waves"] == []
    assert held_data["result"]["landed"] == []
    assert held_data["result"]["held"] == ["stale-conflict"]
    assert held_data["result"]["failed"] == []


def test_cli_closes_adapter_on_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from rung.factory import cli as factory_cli
    from rung.factory.adapters import AdapterUnavailable
    from rung.factory.adapters.registry import CompositeAdapter

    root, _base_sha = _init_local_ts_repo(tmp_path)
    closed = {"count": 0}
    orig_close = CompositeAdapter.close

    def tracked_close(self: CompositeAdapter) -> None:
        closed["count"] += 1
        orig_close(self)

    def boom(*_args: object, **_kwargs: object) -> object:
        raise AdapterUnavailable("forced failure")

    monkeypatch.setattr(CompositeAdapter, "close", tracked_close)
    monkeypatch.setattr(factory_cli, "build_plan", boom)

    rc = factory_cli.main(["plan", str(root), "--no-cache"])
    assert rc == 2
    assert closed["count"] == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err.strip() == "rung factory plan: forced failure"


def test_rung_cli_dispatches_factory_subcommand(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for argv in (
        ["rung", "factory", "plan", "--help"],
        ["rung", "factory", "land", "--help"],
        ["rung", "factory", "--help"],
    ):
        monkeypatch.setattr("sys.argv", argv)
        with pytest.raises(SystemExit) as exc:
            root_cli.main()
        assert exc.value.code == 0
        out, err = capsys.readouterr()
        assert err == ""
        assert "rung factory" in out
        assert "Traceback" not in out


def test_bulletproof_react_multi_mr_replays(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ts_lib = _resolve_test_ts_lib()
    assert _REPLAY_ARCHIVE.is_file()

    bundle_extract_dir = tmp_path / "extracted"
    with tarfile.open(_REPLAY_ARCHIVE, "r:gz") as tf:
        tf.extract(_BUNDLE_MEMBER, path=bundle_extract_dir, filter="data")
    bundle_path = bundle_extract_dir / _BUNDLE_MEMBER
    assert bundle_path.is_file()

    repo = tmp_path / "bulletproof-react"
    subprocess.run(["git", "init", "-b", "main", str(repo)], check=True, capture_output=True)
    _git(
        repo,
        "fetch",
        "--update-head-ok",
        str(bundle_path),
        "refs/heads/main:refs/heads/main",
        "refs/heads/work/*:refs/heads/work/*",
    )
    _git(repo, "checkout", "-f", "main")
    assert _git(repo, "rev-parse", "main") == _BULLETPROOF_BASE_SHA

    cache = GraphCache(tmp_path / "cache" / "factory")
    with TypeScriptAdapter(repo, ts_lib=ts_lib) as adapter:
        # 1. Safe parallel wave (work/a, work/c, work/e, work/g)
        safe_plan = build_plan(repo, base="main", pattern="work/[aceg]", adapter=adapter, cache=cache)
        assert safe_plan.interactions == ()
        assert len(safe_plan.waves) == 1
        assert safe_plan.waves[0].mode == "parallel_batch"
        assert set(safe_plan.waves[0].refs) == {"work/a", "work/c", "work/e", "work/g"}
        assert safe_plan.held == ()
        safe_res = execute_plan(repo, safe_plan, dry_run=True)
        assert set(safe_res.landed) == {"work/a", "work/c", "work/e", "work/g"}
        assert safe_res.held == ()
        assert safe_res.failed == ()

        # 2. Collision queue (work/a, work/b, work/e, work/f, work/g)
        collision_plan = build_plan(
            repo, base="main", pattern="work/[abefg]", adapter=adapter, cache=cache
        )
        assert any(
            ix.kind == "default"
            and {ix.left, ix.right} == {"work/a", "work/b"}
            and "useDisclosure" in ix.target
            and "initial" in ix.detail
            for ix in collision_plan.interactions
        )
        assert any(
            ix.kind == "contract"
            and {ix.left, ix.right} == {"work/e", "work/f"}
            and "discussions" in ix.target
            for ix in collision_plan.interactions
        )
        # 2026-12-19 (zero false holds): the default meeting a/b is serialized, never held; the contract one holds.
        assert collision_plan.waves[0].mode == "parallel_batch"
        assert set(collision_plan.waves[0].refs) == {"work/a", "work/e", "work/g"}
        assert [r for w in collision_plan.waves if w.mode == "serialized_verify" for r in w.refs] == ["work/b"]
        assert set(collision_plan.held) == {"work/f"}
        tickets_by_ref = {t.ref: t for t in collision_plan.repair_tickets}
        assert set(tickets_by_ref) == {"work/f"}
        assert tickets_by_ref["work/f"].reason_kind == "contract"
        assert tickets_by_ref["work/f"].blocked_by == ("work/e",)
        collision_res = execute_plan(repo, collision_plan, dry_run=True)
        assert {"work/a", "work/e", "work/g"} <= set(collision_res.landed)
        assert set(collision_res.held) == {"work/f"}
        assert collision_res.failed == ()

        # 3. Scoped uncertainty queue (work/a, work/d, work/g)
        unc_plan = build_plan(repo, base="main", pattern="work/[adg]", adapter=adapter, cache=cache)
        assert any(
            ix.kind == "uncertain"
            and {ix.left, ix.right} == {"work/a", "work/d"}
            and ("disclosure[name]" in ix.detail or "use-disclosure.ts" in ix.target)
            for ix in unc_plan.interactions
        )
        assert len(unc_plan.waves) == 2
        assert unc_plan.waves[0].mode == "parallel_batch"
        assert set(unc_plan.waves[0].refs) == {"work/a", "work/g"}
        assert unc_plan.waves[1].mode == "serialized_verify"
        assert unc_plan.waves[1].refs == ("work/d",)
        assert unc_plan.held == ()
        unc_res = execute_plan(repo, unc_plan, dry_run=True)
        assert set(unc_res.landed) == {"work/a", "work/g", "work/d"}
        assert unc_res.held == ()
        assert unc_res.failed == ()

    # Also verify CLI plan + dry-run land against the cached bulletproof-react repo
    from rung.factory import cli as factory_cli

    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    rc = factory_cli.main(
        [
            "land",
            str(repo),
            "--base",
            "main",
            "--refs",
            "work/[abefg]",
            "--ts-lib",
            str(ts_lib),
            "--value-changes",
            "ask",
            "--dry-run",
            "--json",
        ]
    )
    assert rc == 0
    cli_out, cli_err = capsys.readouterr()
    assert cli_err == ""
    cli_payload = json.loads(cli_out)
    # work/b relies on the default work/a changed: once work/a lands, it is asked about that instead of landing.
    assert set(cli_payload["result"]["landed"]) == {"work/a", "work/e", "work/g"}
    (question,) = cli_payload["result"]["questions"]
    assert question["ref"] == "work/b" and "useDisclosure" in question["change"]["changed_id"]
    assert (question["change"]["old"], question["change"]["new"]) == ("false", "true")
    assert set(cli_payload["result"]["held"]) == {"work/f"}

    # Verify human output on uncertain queue shows Wave 1 [parallel_batch] and Wave 2 [serialized_verify]
    rc_unc = factory_cli.main(
        [
            "plan",
            str(repo),
            "--base",
            "main",
            "--refs",
            "work/[adg]",
            "--ts-lib",
            str(ts_lib),
        ]
    )
    assert rc_unc == 0
    unc_out, unc_err = capsys.readouterr()
    assert unc_err == ""
    assert "Wave 1 [parallel_batch]:" in unc_out
    assert "Wave 2 [serialized_verify]: work/d" in unc_out

    # Repo must remain completely clean after planning and dry-run landing
    assert _git(repo, "rev-parse", "main") == _BULLETPROOF_BASE_SHA
    assert _git(repo, "status", "--porcelain") == ""
    assert not (repo / "node_modules").exists()
    assert not (repo / ".rung").exists()
