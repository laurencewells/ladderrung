"""Composite TypeScript + Python adapter tests: CLI auto-detect, mixed-language repos, and TS-only parity."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tarfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from rung import cli as root_cli
from rung.factory import cli as factory_cli
from rung.factory.adapters import AdapterUnavailable
from rung.factory.adapters.python import PythonAdapter
from rung.factory.adapters.registry import AdapterPathCollision, CompositeAdapter
from rung.factory.adapters.typescript import TypeScriptAdapter
from rung.factory.cache import GraphCache
from rung.factory.canon import enc, sha
from rung.factory.ir import SCHEMA_VERSION, CommitGraph, FileFacts, Interaction, WavePlan
from rung.factory.planner import build_plan
from rung.factory.runner import execute_plan

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRATCH_TS_LIB = _REPO_ROOT / ".superpowers" / "ts-test-pkg" / "node_modules" / "typescript"

_TSCONFIG = """{
  "compilerOptions": {
    "target": "ESNext",
    "module": "ESNext",
    "moduleResolution": "Bundler",
    "strict": true,
    "noEmit": true
  },
  "include": ["src", "web/src"]
}
"""


def _ts_lib() -> Path:
    """Return the TypeScript package for tests; fails (never skips) so the gate cannot pass vacuously."""
    if (_SCRATCH_TS_LIB / "lib" / "typescript.js").is_file():
        return _SCRATCH_TS_LIB
    env_lib = os.environ.get("RUNG_TS_LIB", "").strip()
    if env_lib:
        candidate = Path(env_lib).expanduser()
        if (candidate / "lib" / "typescript.js").is_file() or (
            candidate.is_file() and candidate.name == "typescript.js"
        ):
            return candidate
    pytest.fail("TypeScript package required: set RUNG_TS_LIB for tests/factory", pytrace=False)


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


def _commit_files(root: Path, files: dict[str, str | None], message: str, timestamp: int) -> str:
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


def _init_repo(tmp_path: Path, base_files: dict[str, str], name: str = "repo") -> tuple[Path, str]:
    root = tmp_path / name
    root.mkdir()
    subprocess.run(["git", "init", "-b", "main", str(root)], check=True, capture_output=True)
    base_sha = _commit_files(root, base_files, "base", 1_700_000_000)
    return root, base_sha


def _create_branch(root: Path, base_sha: str, branch: str, files: dict[str, str | None], ts: int) -> str:
    _git(root, "checkout", "-b", branch, base_sha)
    sha_val = _commit_files(root, files, f"commit on {branch}", ts)
    _git(root, "checkout", "main")
    return sha_val


# --- Pure Python repo: CLI must succeed with no TypeScript package at all ------------------------

_PY_BASE: dict[str, str] = {
    "pyproject.toml": '[project]\nname = "pure-py"\nversion = "0.1.0"\nrequires-python = ">=3.12"\n',
    "pkg/__init__.py": "",
    "pkg/calc.py": "def scale(n: int, factor: int = 2) -> int:\n    return n * factor\n",
    "pkg/use_a.py": "from pkg.calc import scale\n\n\ndef run_a() -> int:\n    return scale(3, 2)\n",
}


def test_composite_adapter_pure_python_repo_needs_no_typescript(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("RUNG_TS_LIB", raising=False)
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))

    def forbidden(self: TypeScriptAdapter, *_args: object) -> object:
        raise AssertionError("a pure Python repo must never resolve the TypeScript package")

    monkeypatch.setattr(TypeScriptAdapter, "_ensure_ts_lib", forbidden)

    root, base_sha = _init_repo(tmp_path, _PY_BASE)
    _create_branch(
        root,
        base_sha,
        "work/other",
        {"pkg/other.py": "def greet() -> str:\n    return 'hi'\n"},
        1_700_000_100,
    )
    assert not (root / "node_modules").exists()

    monkeypatch.setattr("sys.argv", ["rung", "factory", "plan", str(root), "--json"])
    with pytest.raises(SystemExit) as exc:
        root_cli.main()
    assert exc.value.code == 0

    out, err = capsys.readouterr()
    assert err == ""
    payload = json.loads(out)
    assert payload["base_sha"] == base_sha
    assert payload["waves"] == [{"index": 1, "refs": ["work/other"], "mode": "parallel_batch"}]
    assert payload["held"] == []
    assert payload["env_hash"].startswith("sha256:")


def test_cli_missing_pyright_on_python_commit_exits_2_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("RUNG_PYRIGHT", raising=False)
    root, base_sha = _init_repo(tmp_path, _PY_BASE)
    _create_branch(root, base_sha, "work/other", {"pkg/other.py": "x = 1\n"}, 1_700_000_100)

    rc = factory_cli.main(["plan", str(root), "--pyright-bin", str(tmp_path / "missing-pyright")])
    assert rc == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert "Pyright" in err
    assert "Traceback" not in err


# --- Mixed TypeScript + Python repo -------------------------------------------------------------

_MIXED_BASE: dict[str, str] = {
    "tsconfig.json": _TSCONFIG,
    "pyproject.toml": '[project]\nname = "fullstack"\nversion = "0.1.0"\nrequires-python = ">=3.12"\n',
    "pkg/__init__.py": "",
    "pkg/calc.py": "def scale(n: int, factor: int = 2) -> int:\n    return n * factor\n",
    "pkg/use_a.py": "from pkg.calc import scale\n\n\ndef run_a() -> int:\n    return scale(3, 2)\n",
    "web/src/math.ts": "export function scale(n: number, factor = 2): number {\n  return n * factor;\n}\n",
    "web/src/a.ts": ("import { scale } from './math';\nexport function runA(): number {\n  return scale(3, 2);\n}\n"),
}

_MIXED_BRANCHES: dict[str, dict[str, str]] = {
    # Python default change vs a Python caller that relies on the default.
    "work/py-caller": {"pkg/bad.py": "from pkg.calc import scale\n\n\ndef run_bad() -> int:\n    return scale(5)\n"},
    "work/py-default": {"pkg/calc.py": "def scale(n: int, factor: int = 10) -> int:\n    return n * factor\n"},
    "work/py-ok": {"pkg/other.py": "def greet() -> str:\n    return 'hi'\n"},
    # TypeScript default change vs a TypeScript caller that relies on the default.
    "work/ts-caller": {
        "web/src/bad.ts": "import { scale } from './math';\nexport function runBad(): number {\n  return scale(5);\n}\n"
    },
    "work/ts-default": {
        "web/src/math.ts": "export function scale(n: number, factor = 10): number {\n  return n * factor;\n}\n"
    },
    "work/ts-ok": {"web/src/other.ts": "export function greet(): string {\n  return 'hi';\n}\n"},
}


def _mixed_repo(tmp_path: Path) -> tuple[Path, str]:
    root, base_sha = _init_repo(tmp_path, _MIXED_BASE, name="fullstack")
    for ts_offset, (branch, files) in enumerate(_MIXED_BRANCHES.items()):
        _create_branch(root, base_sha, branch, files, 1_700_000_100 + ts_offset * 10)
    return root, base_sha


def _combined_env_for(root: Path, commit_sha: str, ts_lib: Path) -> str:
    """Recompute the plan's composite env hash for a commit that has both TypeScript and Python sources."""
    with TypeScriptAdapter(root, ts_lib=ts_lib) as ts_child, PythonAdapter(root) as py_child:
        parts = [
            f"ts={ts_child.env_hash(root, commit_sha)}",
            f"py={py_child.env_hash(root, commit_sha)}",
        ]
    return sha(enc("env-multi/1", *sorted(parts)))


def test_composite_adapter_mixed_fullstack_ts_and_python_repo(tmp_path: Path) -> None:
    ts_lib = _ts_lib()
    root, base_sha = _mixed_repo(tmp_path)

    with CompositeAdapter(root, ts_lib=ts_lib) as adapter:
        base_graph = adapter.extract(root, base_sha)
        plan = build_plan(root, base="main", adapter=adapter)

    # One CommitGraph holds both languages' files, labelled as the composite adapter.
    assert base_graph.adapter == "composite"
    assert "pkg/calc.py" in base_graph.files
    assert "web/src/math.ts" in base_graph.files
    assert base_graph.env_hash == _combined_env_for(root, base_sha, ts_lib)

    # Both collisions are caught in the same WavePlan, each in its own language.
    defaults = {(ix.left, ix.right): ix for ix in plan.interactions if ix.kind == "default"}
    py_pair = ("work/py-caller", "work/py-default")
    ts_pair = ("work/ts-caller", "work/ts-default")
    assert py_pair in defaults
    assert ts_pair in defaults
    assert defaults[py_pair].target == "py:pkg/calc.py#scale"
    assert defaults[ts_pair].target == "ts:web/src/math.ts#scale"

    # Disjoint Python and TypeScript MRs batch into Wave 1 together with the callers. The default meetings are
    # serialized, never held (2026-12-19, zero false holds).
    assert plan.waves[0].mode == "parallel_batch"
    assert set(plan.waves[0].refs) == {"work/py-caller", "work/py-ok", "work/ts-caller", "work/ts-ok"}
    assert {r for w in plan.waves if w.mode == "serialized_verify" for r in w.refs} == {
        "work/py-default", "work/ts-default"}
    assert plan.held == ()


def test_composite_mixed_cli_plan_reports_both_languages_in_one_plan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ts_lib = _ts_lib()
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    root, _base_sha = _mixed_repo(tmp_path)

    rc = factory_cli.main(["plan", str(root), "--ts-lib", str(ts_lib), "--json"])
    assert rc == 0
    out, err = capsys.readouterr()
    assert err == ""
    payload = json.loads(out)
    default_targets = {ix["target"] for ix in payload["interactions"] if ix["kind"] == "default"}
    assert default_targets == {"py:pkg/calc.py#scale", "ts:web/src/math.ts#scale"}
    assert payload["held"] == []  # serialized, never held


# --- Pure TypeScript repo: verdicts identical to TypeScriptAdapter alone -----------------------

_TS_BASE: dict[str, str] = {
    "tsconfig.json": _TSCONFIG,
    "src/math.ts": "export function scale(n: number, factor = 2): number {\n  return n * factor;\n}\n",
    "src/a.ts": ("import { scale } from './math';\nexport function runA(): number {\n  return scale(3);\n}\n"),
}


def test_composite_pure_ts_repo_verdicts_match_typescript_adapter(tmp_path: Path) -> None:
    ts_lib = _ts_lib()
    root, base_sha = _init_repo(tmp_path, _TS_BASE, name="ts-only")
    _create_branch(
        root,
        base_sha,
        "good1",
        # `factor` becomes required (and good1 updates its own caller), so `bad`'s scale(5) breaks the merge (TS2554):
        # a hold the compiler confirms, with diagnostics, to compare across the two adapters.
        {"src/math.ts": "export function scale(n: number, factor: number): number {\n  return n * factor;\n}\n",
         "src/a.ts": "import { scale } from './math';\nexport function runA(): number {\n  return scale(3, 2);\n}\n"},
        1_700_000_010,
    )
    _create_branch(
        root,
        base_sha,
        "good2",
        {"src/other.ts": "export function greet(name: string): string {\n  return 'hello ' + name;\n}\n"},
        1_700_000_020,
    )
    _create_branch(
        root,
        base_sha,
        "bad",
        {"src/bad.ts": "import { scale } from './math';\nexport function runBad(): number {\n  return scale(5);\n}\n"},
        1_700_000_030,
    )

    with TypeScriptAdapter(root, ts_lib=ts_lib) as ts_only:
        ts_plan = build_plan(root, base="main", adapter=ts_only)
    with CompositeAdapter(root, ts_lib=ts_lib) as composite:
        composite_plan = build_plan(root, base="main", adapter=composite)

    assert ts_plan.held == ("bad",)
    assert ts_plan.repair_tickets[0].reason_kind == "interface"
    assert "TS2554" in (ts_plan.repair_tickets[0].diagnostics or "")
    assert composite_plan.interactions == ts_plan.interactions
    assert composite_plan.waves == ts_plan.waves
    assert composite_plan.held == ts_plan.held
    assert composite_plan.repair_tickets == ts_plan.repair_tickets
    assert composite_plan.mrs == ts_plan.mrs
    assert composite_plan.base_sha == ts_plan.base_sha
    # Only the adapter label and the environment fingerprint (and therefore the plan hash) differ.
    assert composite_plan.env_hash != ts_plan.env_hash
    assert composite_plan.plan_hash != ts_plan.plan_hash


# --- Fail-closed behaviour -----------------------------------------------------------------------


class _StubChild:
    """Child adapter returning fixed file facts for a commit (used to force a path collision)."""

    def __init__(self, label: str, paths: tuple[str, ...]) -> None:
        self.label = label
        self.paths = paths
        self.closed = False

    def env_hash(self, repo_root: Path, commit_sha: str) -> str:
        return sha(enc("stub/1", self.label))

    def extract(self, repo_root: Path, commit_sha: str, paths: object = None) -> CommitGraph:
        files = {
            p: FileFacts(path=p, blob_sha=sha(p.encode()), symbols=(), references=(), contracts=(), uncertainties=())
            for p in self.paths
        }
        return CommitGraph(
            commit_sha=commit_sha,
            env_hash=self.env_hash(repo_root, commit_sha),
            adapter=self.label,
            schema_version=SCHEMA_VERSION,
            files=files,
        )

    def close(self) -> None:
        self.closed = True


def test_composite_path_collision_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, base_sha = _init_repo(tmp_path, {"app/x.py": "x = 1\n", "web/y.ts": "export const y = 1;\n"})
    composite = CompositeAdapter(root, ts_lib=_ts_lib())
    ts_stub = _StubChild("ts", ("shared/both.ts",))
    py_stub = _StubChild("py", ("shared/both.ts",))
    composite._ts = ts_stub  # type: ignore[assignment]
    composite._py = py_stub  # type: ignore[assignment]

    with pytest.raises(AdapterPathCollision, match="shared/both.ts"):
        composite.extract(root, base_sha)
    assert issubclass(AdapterPathCollision, AdapterUnavailable)


def test_composite_close_closes_every_child_it_created(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root, base_sha = _init_repo(tmp_path, {"app/x.py": "x = 1\n", "web/y.ts": "export const y = 1;\n"})
    composite = CompositeAdapter(root, ts_lib=_ts_lib())
    ts_stub = _StubChild("ts", ("web/y.ts",))
    py_stub = _StubChild("py", ("app/x.py",))
    composite._ts = ts_stub  # type: ignore[assignment]
    composite._py = py_stub  # type: ignore[assignment]

    graph = composite.extract(root, base_sha)
    assert set(graph.files) == {"app/x.py", "web/y.ts"}
    composite.close()
    assert ts_stub.closed and py_stub.closed


# --- Cross-language route contracts: FastAPI define vs TypeScript fetch -------------------------

_ROUTE_ITEMS = "backend/app/api/items.py"
_ROUTE_ITEMS_SRC = (
    "from fastapi import APIRouter\n\n"
    'router = APIRouter(prefix="/api/v1/items")\n\n\n'
    '@router.get("/{item_id}")\n'
    "def read_item(item_id: str) -> str:\n"
    "    return item_id\n"
)
_ROUTE_MIXED_BASE: dict[str, str] = {
    "tsconfig.json": _TSCONFIG,
    "backend/pyproject.toml": '[project]\nname = "routes-demo"\nversion = "0.1.0"\nrequires-python = ">=3.12"\n',
    "backend/app/__init__.py": "",
    "backend/app/api/__init__.py": "",
    _ROUTE_ITEMS: _ROUTE_ITEMS_SRC,
    "backend/app/main.py": (
        "from fastapi import FastAPI\nfrom app.api.items import router\n\napp = FastAPI()\napp.include_router(router)\n"
    ),
    "web/src/api.ts": (
        "export function readHealth(): Promise<unknown> {\n  return fetch('/api/v1/health').then((r) => r.json());\n}\n"
    ),
}


def test_fastapi_route_rename_collides_with_ts_fetch_and_clears_unrelated_client(tmp_path: Path) -> None:
    from rung.factory.delta import compare_deltas, compute_delta

    ts_lib = _ts_lib()
    root, fork_sha = _init_repo(tmp_path, _ROUTE_MIXED_BASE, name="routes")
    rename_sha = _create_branch(
        root,
        fork_sha,
        "work/route-rename",
        {_ROUTE_ITEMS: _ROUTE_ITEMS_SRC.replace('@router.get("/{item_id}")', '@router.get("/by-id/{item_id}")')},
        1_700_000_100,
    )
    client_sha = _create_branch(
        root,
        fork_sha,
        "work/web-client",
        {
            "web/src/items.ts": (
                "export function getItem(id: string): Promise<unknown> {\n"
                "  return fetch('/api/v1/items/' + id).then((r) => r.json());\n"
                "}\n"
            )
        },
        1_700_000_200,
    )
    clear_sha = _create_branch(
        root,
        fork_sha,
        "work/web-clear",
        {
            "web/src/users.ts": (
                "export function getUser(id: string): Promise<unknown> {\n"
                "  return fetch('/api/v1/users/' + id).then((r) => r.json());\n"
                "}\n"
            )
        },
        1_700_000_300,
    )

    with CompositeAdapter(root, ts_lib=ts_lib) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph_rename = adapter.extract(root, rename_sha)
        graph_client = adapter.extract(root, client_sha)
        graph_clear = adapter.extract(root, clear_sha)

    # Positive: the TypeScript concatenated fetch keys the route with its item id as `*`.
    client_reads = sorted(
        c.key_parts for c in graph_client.files["web/src/items.ts"].contracts if c.kind == "route" and c.mode == "read"
    )
    assert client_reads == [("GET", "api", "v1", "items", "*")]
    defines = sorted(
        c.key_parts for c in fork_graph.files[_ROUTE_ITEMS].contracts if c.kind == "route" and c.mode == "define"
    )
    assert defines == [("GET", "api", "v1", "items", "*")]

    d_rename = compute_delta("work/route-rename", fork_graph, graph_rename, [_ROUTE_ITEMS])
    d_client = compute_delta("work/web-client", fork_graph, graph_client, ["web/src/items.ts"])
    d_clear = compute_delta("work/web-clear", fork_graph, graph_clear, ["web/src/users.ts"])

    hits = compare_deltas("work/web-client", d_client, "work/route-rename", d_rename)
    assert [(h.kind, h.target) for h in hits] == [("contract", "route:http:app:GET/api/v1/items/*")]
    # Negative control: a TypeScript client of an unrelated route stays clear of the same rename.
    assert compare_deltas("work/web-clear", d_clear, "work/route-rename", d_rename) == []


# --- Live full-stack-fastapi-template multi-MR replays (python-evidence.tar.gz) ------------------

_PYTHON_REPLAY_ARCHIVE = _REPO_ROOT / "tests" / "fixtures" / "replays" / "python-evidence.tar.gz"
_PRIMARY_MEMBER = "python-mit-adoption/artifacts/application.bundle"
_DIAGNOSTIC_MEMBER = "python-mit-adoption/artifacts/literal-prefix-diagnostic.bundle"
_PRIMARY_BASE_SHA = "f530110bebe9ca825e40a3911cefbf1b532425d2"
_DIAGNOSTIC_BASE_SHA = "13c26024b7cebede6b74fa63aa377c21e999121f"
_ITEMS_ROUTE = "backend/app/api/routes/items.py"


@dataclass(frozen=True)
class _Replay:
    repo: Path
    adapter: CompositeAdapter
    cache: GraphCache


@pytest.fixture(scope="module")
def replay_extract_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Extract both Python replay bundles once per module; the archive is untrusted data, read-only use."""
    extract_dir = tmp_path_factory.mktemp("python-evidence")
    with tarfile.open(_PYTHON_REPLAY_ARCHIVE, "r:gz") as tf:
        tf.extract(_PRIMARY_MEMBER, path=extract_dir, filter="data")
        tf.extract(_DIAGNOSTIC_MEMBER, path=extract_dir, filter="data")
    assert (extract_dir / _PRIMARY_MEMBER).is_file()
    assert (extract_dir / _DIAGNOSTIC_MEMBER).is_file()
    return extract_dir


def _clone_bundle(bundle: Path, dest: Path, expected_base: str) -> Path:
    """Fresh `git init` repo whose local branches come from the frozen bundle (main + work/*)."""
    dest.mkdir(parents=True)
    subprocess.run(["git", "init", "-b", "main", str(dest)], check=True, capture_output=True)
    _git(dest, "fetch", "--update-head-ok", str(bundle), "refs/heads/*:refs/heads/*")
    _git(dest, "checkout", "-f", "main")
    assert _git(dest, "rev-parse", "main") == expected_base
    return dest


@pytest.fixture(scope="module")
def replay_cache(tmp_path_factory: pytest.TempPathFactory) -> Iterator[GraphCache]:
    cache_root = tmp_path_factory.mktemp("replay-cache")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("RUNG_CACHE_DIR", str(cache_root))
        yield GraphCache(cache_root / "factory")


@pytest.fixture(scope="module")
def primary_replay(
    replay_extract_dir: Path,
    replay_cache: GraphCache,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[_Replay]:
    repo = _clone_bundle(
        replay_extract_dir / _PRIMARY_MEMBER,
        tmp_path_factory.mktemp("primary") / "full-stack-fastapi-template",
        _PRIMARY_BASE_SHA,
    )
    with CompositeAdapter(repo) as adapter:
        yield _Replay(repo=repo, adapter=adapter, cache=replay_cache)


@pytest.fixture(scope="module")
def diagnostic_replay(
    replay_extract_dir: Path,
    replay_cache: GraphCache,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[_Replay]:
    repo = _clone_bundle(
        replay_extract_dir / _DIAGNOSTIC_MEMBER,
        tmp_path_factory.mktemp("diagnostic") / "full-stack-fastapi-template",
        _DIAGNOSTIC_BASE_SHA,
    )
    with CompositeAdapter(repo) as adapter:
        yield _Replay(repo=repo, adapter=adapter, cache=replay_cache)


def _plan(replay: _Replay, pattern: str) -> WavePlan:
    return build_plan(replay.repo, base="main", pattern=pattern, adapter=replay.adapter, cache=replay.cache)


def _pair_interactions(plan: WavePlan, a: str, b: str) -> list[Interaction]:
    return [ix for ix in plan.interactions if {ix.left, ix.right} == {a, b}]


def _touching(plan: WavePlan, ref: str) -> list[Interaction]:
    return [ix for ix in plan.interactions if ref in (ix.left, ix.right)]


def _assert_precision(plan: WavePlan) -> None:
    """The six pair verdicts shared by both frozen bundles (full work/a..h queue)."""
    # a+b collide: `default` on read_items `limit`.
    assert any(
        ix.kind == "default" and "read_items" in ix.target and "limit" in ix.detail
        for ix in _pair_interactions(plan, "work/a", "work/b")
    )
    # a+c clear (explicit limit=100 on both sides).
    assert _pair_interactions(plan, "work/a", "work/c") == []
    # a+d caught: `default` through the _ITEM_READERS computed map, or a scoped uncertainty.
    assert any(ix.kind in ("default", "uncertain") for ix in _pair_interactions(plan, "work/a", "work/d"))
    # e+f collide: serialization_alias "summary" vs model_dump(by_alias=True)["data"]["description"].
    assert any(
        ix.kind == "contract" and "ItemPublic" in ix.target and "description" in ix.target
        for ix in _pair_interactions(plan, "work/e", "work/f")
    )
    # e+h clear: direct attribute access entry.description is not the wire key.
    assert _pair_interactions(plan, "work/e", "work/h") == []
    # g+c clear: unrelated FastAPI summary metadata edit.
    assert _pair_interactions(plan, "work/g", "work/c") == []


def _assert_clean_and_untouched(repo: Path) -> None:
    assert _git(repo, "status", "--porcelain", "--ignored") == ""


def test_primary_safe_queue_a_c_g_is_clear_and_batches_into_wave_one(primary_replay: _Replay) -> None:
    plan = _plan(primary_replay, "work/[acg]")
    assert plan.base_sha == _PRIMARY_BASE_SHA
    # a+c clear, g+a and g+c clear: zero interactions, zero uncertainties on g.
    assert plan.interactions == ()
    assert _touching(plan, "work/g") == []
    assert _pair_interactions(plan, "work/a", "work/c") == []
    assert len(plan.waves) == 1
    assert plan.waves[0].mode == "parallel_batch"
    assert set(plan.waves[0].refs) == {"work/a", "work/c", "work/g"}
    assert plan.held == ()
    _assert_clean_and_untouched(primary_replay.repo)


def test_primary_collision_queue_holds_f_and_serializes_b(primary_replay: _Replay) -> None:
    plan = _plan(primary_replay, "work/[abefg]")
    assert any(
        ix.kind == "default" and "read_items" in ix.target and "limit" in ix.detail
        for ix in _pair_interactions(plan, "work/a", "work/b")
    )
    assert any(
        ix.kind == "contract" and "ItemPublic" in ix.target and "description" in ix.target
        for ix in _pair_interactions(plan, "work/e", "work/f")
    )
    assert _touching(plan, "work/g") == []
    # 2026-12-19 (zero false holds): the default meeting a/b is serialized; the contract one e/f holds.
    assert plan.waves[0].mode == "parallel_batch"
    assert set(plan.waves[0].refs) == {"work/a", "work/e", "work/g"}
    assert [r for w in plan.waves if w.mode == "serialized_verify" for r in w.refs] == ["work/b"]
    assert set(plan.held) == {"work/f"}
    tickets = {t.ref: t for t in plan.repair_tickets}
    assert set(tickets) == {"work/f"}
    assert tickets["work/f"].reason_kind == "contract"
    # work/b is placed now (serialized), and it also has a text conflict with work/f: both block f.
    assert tickets["work/f"].blocked_by == ("work/b", "work/e")

    result = execute_plan(primary_replay.repo, plan, dry_run=True)
    assert set(result.landed) == {"work/a", "work/e", "work/g", "work/b"}
    assert set(result.held) == {"work/f"}
    assert result.failed == ()
    _assert_clean_and_untouched(primary_replay.repo)


def test_primary_attribute_and_computed_map_queue_precision(primary_replay: _Replay) -> None:
    plan = _plan(primary_replay, "work/[adeh]")
    # e+h clear: entry.description attribute access does not collide with the wire alias.
    assert _pair_interactions(plan, "work/e", "work/h") == []
    # a+d caught: computed _ITEM_READERS[reader] dependency on read_items `limit`.
    caught = _pair_interactions(plan, "work/a", "work/d")
    assert caught
    assert all(ix.kind in ("default", "uncertain") for ix in caught)
    for wave in plan.waves:
        if wave.mode == "parallel_batch":
            assert not {"work/a", "work/d"} <= set(wave.refs)
    _assert_clean_and_untouched(primary_replay.repo)


def test_primary_full_queue_precision_matches_pinned_pairs(primary_replay: _Replay) -> None:
    _assert_precision(_plan(primary_replay, "work/[a-h]"))
    _assert_clean_and_untouched(primary_replay.repo)


def test_diagnostic_literal_prefix_bundle_has_identical_precision(diagnostic_replay: _Replay) -> None:
    plan = _plan(diagnostic_replay, "work/[a-h]")
    assert plan.base_sha == _DIAGNOSTIC_BASE_SHA
    _assert_precision(plan)
    _assert_clean_and_untouched(diagnostic_replay.repo)


def test_ladder_server_lands_safe_python_queue_end_to_end(
    primary_replay: _Replay,
    replay_cache: GraphCache,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    replay_extract_dir: Path,
) -> None:
    import httpx

    from rung.factory.client import FactoryClient, run_worker_once, submit_branches
    from rung.factory.server import create_factory_app
    from rung.factory.store import SQLiteFactoryStore

    monkeypatch.setenv("RUNG_AGENT", "alice")
    monkeypatch.setenv("CLAUDECODE", "1")
    monkeypatch.setenv("AI_AGENT", "1")
    monkeypatch.setenv("RUNG_CACHE_DIR", str(replay_cache.root.parent))

    # Own clone: landing moves main, which must not leak into the shared module-scoped replay repo.
    repo = _clone_bundle(
        replay_extract_dir / _PRIMARY_MEMBER,
        tmp_path / "ladder" / "full-stack-fastapi-template",
        _PRIMARY_BASE_SHA,
    )
    # Landing is a bare update-ref CAS and does not sync a checked-out base (a finding, not fixed here),
    # so detach HEAD exactly as the bulletproof e2e test does; the clone then stays clean after landing.
    _git(repo, "checkout", "--detach", _PRIMARY_BASE_SHA)
    verify_cmd = f'"{sys.executable}" -c "pass"'

    with CompositeAdapter(repo) as adapter, SQLiteFactoryStore(tmp_path / "factory.db") as store:
        app = create_factory_app(store)
        transport = httpx.ASGITransport(app=app)
        with FactoryClient("http://testserver", transport=transport) as client:
            submit_resp = submit_branches(
                client,
                repo,
                "fastapi-safe",
                base="main",
                pattern="work/[acg]",
                adapter=adapter,
                cache=replay_cache,
                submitted_by="alice",
            )
            assert submit_resp["base_sha"] == _PRIMARY_BASE_SHA
            assert {s["ref"] for s in submit_resp["submissions"]} == {"work/a", "work/c", "work/g"}

            plan_resp = client.plan("fastapi-safe", pattern="work/[acg]")
            assert plan_resp["plan"]["waves"][0]["mode"] == "parallel_batch"
            assert set(plan_resp["plan"]["waves"][0]["refs"]) == {"work/a", "work/c", "work/g"}

            for idx in range(5):
                if run_worker_once(client, "fastapi-safe", worker_id=f"worker-{idx}", verify_cmd=verify_cmd) is None:
                    break

            state = client.state("fastapi-safe")
            landed = sorted(ref for landing in state["landings"] for ref in landing["landed_refs"])
            assert landed == ["work/a", "work/c", "work/g"]
            assert state["repair_tickets"] == []

    assert _git(repo, "rev-parse", "main") != _PRIMARY_BASE_SHA
    for ref in ("work/a", "work/c", "work/g"):
        _git(repo, "merge-base", "--is-ancestor", ref, "main")
    assert _git(repo, "status", "--porcelain", "--ignored") == ""
