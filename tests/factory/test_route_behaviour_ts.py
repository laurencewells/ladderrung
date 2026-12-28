"""A route that answers differently, through the TypeScript adapter and the planner (HANDOFF.md, 2026-12-23).

A route define names the code that answers it (`Contract.handlers`): an Express handler function, a controller
method, or the declaration holding an inline handler (an MSW mock list). Changing what a handler reaches and newly
reading its route sends the pair to serialized verification; it is never held.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from rung.factory.adapters.typescript import TypeScriptAdapter
from rung.factory.cache import GraphCache
from rung.factory.ir import CommitGraph, WavePlan
from rung.factory.planner import build_plan

_TSCONFIG = """{
  "compilerOptions": {"target": "ESNext", "module": "ESNext", "moduleResolution": "Bundler", "strict": true,
                      "noEmit": true, "esModuleInterop": true},
  "include": ["src"]
}
"""

_MAIN = """import express from 'express';
import { listUsers } from './users';
import { controller } from './controller';

const app = express();
app.get('/api/users', listUsers);
app.get('/api/tags', controller.listTags);
app.get('/health', (req, res) => res.json({ ok: true }));

export default app;
"""

_USERS = """import { load } from './repo';

export function listUsers(req: unknown, res: { json(v: unknown): void }): void {
  res.json({ users: load() });
}
"""

_CONTROLLER = """class Controller {
  public listTags = (req: unknown, res: { json(v: unknown): void }): void => {
    res.json({ tags: [] });
  };
}

export const controller = new Controller();
"""

_REPO = (
    "export function load(): number[] {\n  return [1, 2, 3];\n}\n\n"
    "export function other(): number {\n  return 1;\n}\n"
)

_BASE = {
    "package.json": '{"name": "api", "private": true}\n',
    "tsconfig.json": _TSCONFIG,
    "src/main.ts": _MAIN,
    "src/users.ts": _USERS,
    "src/controller.ts": _CONTROLLER,
    "src/repo.ts": _REPO,
}

_MSW = """import { HttpResponse, http } from 'msw';

export const discussionsHandlers = [
  http.get('/discussions', async () => {
    return HttpResponse.json({ data: [], meta: { page: 1 } });
  }),
];
"""


@pytest.fixture(autouse=True)
def _ts_lib() -> None:
    lib = os.environ.get("RUNG_TS_LIB", "")
    if not lib or not Path(lib).expanduser().is_dir():
        pytest.skip("set RUNG_TS_LIB to a TypeScript package for the route behaviour tests")


def _git(root: Path, *args: str, env: dict[str, str] | None = None) -> str:
    merged = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
              "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com", **(env or {})}
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True,
                          env=merged).stdout.strip()


def _commit(root: Path, files: dict[str, str], message: str, ts: int) -> str:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text, encoding="utf-8")
    _git(root, "add", "--", *sorted(files))
    stamp = {"GIT_AUTHOR_DATE": f"{ts} +0000", "GIT_COMMITTER_DATE": f"{ts} +0000"}
    _git(root, "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false", "commit", "-qm", message, env=stamp)
    return _git(root, "rev-parse", "HEAD")


def _init(tmp_path: Path, files: dict[str, str]) -> tuple[Path, str]:
    root = tmp_path / "repo"
    root.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    return root, _commit(root, files, "base", 1_700_000_000)


def _graph(tmp_path: Path, files: dict[str, str]) -> CommitGraph:
    root, base = _init(tmp_path, files)
    with TypeScriptAdapter(root) as adapter:
        return adapter.extract(root, base)


def _handlers(graph: CommitGraph, path: str) -> dict[tuple[str, ...], tuple[str, ...]]:
    return {c.key_parts: c.handlers for c in graph.files[path].contracts if c.kind == "route" and c.mode == "define"}


def test_express_defines_name_their_handlers(tmp_path: Path) -> None:
    graph = _graph(tmp_path, _BASE)
    assert _handlers(graph, "src/main.ts") == {
        ("GET", "api", "users"): ("ts:src/users.ts#listUsers",),
        ("GET", "api", "tags"): ("ts:src/controller.ts#Controller.listTags",),
        ("GET", "health"): (),  # inline at module level: no symbol holds it
    }


def test_an_msw_handler_is_answered_by_the_declaration_holding_it(tmp_path: Path) -> None:
    graph = _graph(tmp_path, {**_BASE, "src/mocks.ts": _MSW})
    assert _handlers(graph, "src/mocks.ts") == {("GET", "discussions"): ("ts:src/mocks.ts#discussionsHandlers",)}


def _plan(tmp_path: Path, a: dict[str, str], b: dict[str, str], *, a_on_main: bool) -> WavePlan:
    root, base = _init(tmp_path, _BASE)
    _git(root, "checkout", "-q", "-b", "work/a", base)
    _commit(root, a, "a", 1_700_000_100)
    _git(root, "checkout", "-q", "-b", "work/b", base)
    _commit(root, b, "b", 1_700_000_200)
    _git(root, "checkout", "-q", "main")
    if a_on_main:
        _git(root, "merge", "-q", "--ff-only", "work/a")
        _git(root, "branch", "-q", "-D", "work/a")
    with TypeScriptAdapter(root) as adapter:
        return build_plan(root, base="main", pattern="work/*", adapter=adapter,
                          cache=GraphCache(tmp_path / "cache" / "factory"))


_REVERSED = {"src/repo.ts": _REPO.replace("return [1, 2, 3];", "return [3, 2, 1];")}
_OTHER = {"src/repo.ts": _REPO.replace("return 1;", "return 2;")}
_READS_USERS = {"src/web/first.ts": "export async function firstUser() {\n  return fetch('/api/users');\n}\n"}


def _waves(plan: WavePlan) -> list[tuple[str, tuple[str, ...]]]:
    return [(w.mode, w.refs) for w in plan.waves]


@pytest.mark.parametrize("a_on_main", [False, True])
def test_a_changed_answer_and_a_new_read_of_its_route_are_serialized_never_held(
    tmp_path: Path, a_on_main: bool
) -> None:
    plan = _plan(tmp_path, _REVERSED, _READS_USERS, a_on_main=a_on_main)
    assert plan.held == ()
    assert ("behaviour", "route:http:app:GET/api/users") in {(i.kind, i.target) for i in plan.interactions}
    serial = [refs for mode, refs in _waves(plan) if mode == "serialized_verify"]
    assert serial and "work/b" in serial[0]


@pytest.mark.parametrize("a_on_main", [False, True])
def test_a_change_the_handler_does_not_reach_stays_parallel(tmp_path: Path, a_on_main: bool) -> None:
    plan = _plan(tmp_path, _OTHER, _READS_USERS, a_on_main=a_on_main)
    assert plan.held == ()
    assert not [i for i in plan.interactions if i.target.startswith("route:")]
    assert [mode for mode, _ in _waves(plan)] == ["parallel_batch"]


_MSW_TWO = """import { HttpResponse, http } from 'msw';

export const discussionsHandlers = [
  http.get('/discussions', async () => {
    return HttpResponse.json({ data: [], meta: { page: 1 } });
  }),
  http.get('/discussions/:id', async () => {
    return HttpResponse.json({ data: {} });
  }),
];
"""
_STATS = """  http.get('/discussions/stats', async () => {
    return HttpResponse.json({ total: 0 });
  }),
];
"""


def _hashes(graph: CommitGraph) -> dict[tuple[str, ...], str]:
    return {c.key_parts: c.body_hash for c in graph.files["src/mocks.ts"].contracts
            if c.kind == "route" and c.mode == "define"}


def test_an_msw_registration_hashes_its_own_code(tmp_path: Path) -> None:
    before = _hashes(_graph(tmp_path / "a", {**_BASE, "src/mocks.ts": _MSW_TWO}))
    sibling = _hashes(_graph(tmp_path / "b", {**_BASE, "src/mocks.ts": _MSW_TWO.replace("];\n", _STATS)}))
    edited = _hashes(_graph(tmp_path / "c", {**_BASE, "src/mocks.ts": _MSW_TWO.replace("page: 1", "page: 2")}))
    assert all(before.values()) and before[("GET", "discussions")] != before[("GET", "discussions", "*")]
    assert {k: v for k, v in sibling.items() if k in before} == before
    assert edited[("GET", "discussions")] != before[("GET", "discussions")]
    assert edited[("GET", "discussions", "*")] == before[("GET", "discussions", "*")]


def _msw_plan(tmp_path: Path, a_mocks: str) -> WavePlan:
    base = {**_BASE, "src/mocks.ts": _MSW_TWO}
    reader = {"src/web/list.ts": "export async function list() {\n  return fetch('/discussions');\n}\n"}
    root, sha = _init(tmp_path, base)
    _git(root, "checkout", "-q", "-b", "work/a", sha)
    _commit(root, {"src/mocks.ts": a_mocks}, "a", 1_700_000_100)
    _git(root, "checkout", "-q", "-b", "work/b", sha)
    _commit(root, reader, "b", 1_700_000_200)
    _git(root, "checkout", "-q", "main")
    with TypeScriptAdapter(root) as adapter:
        return build_plan(root, base="main", pattern="work/*", adapter=adapter,
                          cache=GraphCache(tmp_path / "cache" / "factory"))


def test_an_msw_handler_that_answers_differently_meets_and_a_new_sibling_does_not(tmp_path: Path) -> None:
    met = _msw_plan(tmp_path / "met", _MSW_TWO.replace("page: 1", "page: 2"))
    assert ("behaviour", "route:http:app:GET/discussions") in {(i.kind, i.target) for i in met.interactions}
    assert met.held == ()
    sibling = _msw_plan(tmp_path / "sibling", _MSW_TWO.replace("];\n", _STATS))
    assert not [i for i in sibling.interactions if i.target.startswith("route:")]
    assert [w.mode for w in sibling.waves] == ["parallel_batch"]
