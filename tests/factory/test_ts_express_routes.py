"""Express route contracts in the TypeScript adapter (language-neutral `route` kind, owner `http:app`).

Routers are found by import, so no `node_modules` is needed: `express()` is an app (the root), `Router()` and
`express.Router()` are routers. `R.get/post/put/patch/delete/head/options/all(path, ...)` and
`R.route(path).get(...)` register routes. `R.use([path,] ...routers)` mounts routers under a prefix, across
files through imports and `export default`. Every file on the mount chain carries the define, so a prefix edit
in the mounting file is a contract change there. An unmounted router gets the `**` prefix; a non-constant path
is a scoped uncertainty.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from rung.factory.adapters.typescript import TypeScriptAdapter
from rung.factory.delta import compare_deltas, compute_delta
from rung.factory.ir import CommitGraph, Interaction

_TSCONFIG = """{
  "compilerOptions": {"target": "ESNext", "module": "ESNext", "moduleResolution": "Bundler", "strict": true,
                      "noEmit": true, "esModuleInterop": true},
  "include": ["src"]
}
"""

_TAGS = """import { Router } from 'express';

const router = Router();

router.get('/tags', (req, res) => res.json({ tags: [] }));

export default router;
"""

_ARTICLES = """import { Router } from 'express';

const router = Router();

router.get('/articles/:slug', (req, res) => res.json({}));
router.route('/articles/:slug/comments').get((req, res) => res.json({})).post((req, res) => res.json({}));
router.delete('/articles/:slug/comments/:id', (req, res) => res.status(204).end());

export default router;
"""

_ROUTES = """import { Router } from 'express';
import tagsController from './tag/tag.controller';
import articlesController from './article/article.controller';

const api = Router()
  .use(tagsController)
  .use(articlesController);

export default Router().use('/api', api);
"""

_MAIN = """import express from 'express';
import routes from './app/routes';

const app = express();
app.use(routes);
app.get('/', (req, res) => res.json({ status: 'ok' }));

export default app;
"""

_BASE = {
    "package.json": '{"name": "api", "private": true}\n',
    "tsconfig.json": _TSCONFIG,
    "src/main.ts": _MAIN,
    "src/app/routes.ts": _ROUTES,
    "src/app/tag/tag.controller.ts": _TAGS,
    "src/app/article/article.controller.ts": _ARTICLES,
}


@pytest.fixture(autouse=True)
def _ts_lib() -> None:
    lib = os.environ.get("RUNG_TS_LIB", "")
    if not lib or not Path(lib).expanduser().is_dir():
        pytest.skip("set RUNG_TS_LIB to a TypeScript package for the Express route tests")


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


def _repo(tmp_path: Path, files: dict[str, str]) -> tuple[Path, str]:
    root = tmp_path / "repo"
    root.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    return root, _commit(root, files, "base", 1_700_000_000)


def _graph(tmp_path: Path, files: dict[str, str]) -> CommitGraph:
    root, base = _repo(tmp_path, files)
    with TypeScriptAdapter(root) as adapter:
        return adapter.extract(root, base)


def _defines(graph: CommitGraph, path: str) -> set[tuple[str, ...]]:
    return {c.key_parts for c in graph.files[path].contracts if c.kind == "route" and c.mode == "define"}


def _pair(tmp_path: Path, base: dict[str, str], a: dict[str, str], b: dict[str, str]) -> list[Interaction]:
    root, base_sha = _repo(tmp_path, base)
    _git(root, "checkout", "-q", "-b", "work/a", base_sha)
    a_sha = _commit(root, a, "a", 1_700_000_100)
    _git(root, "checkout", "-q", "-b", "work/b", base_sha)
    b_sha = _commit(root, b, "b", 1_700_000_200)
    with TypeScriptAdapter(root) as adapter:
        g0, ga, gb = (adapter.extract(root, s) for s in (base_sha, a_sha, b_sha))
    da = compute_delta("work/a", g0, ga, sorted(a))
    db = compute_delta("work/b", g0, gb, sorted(b))
    return compare_deltas("work/a", da, "work/b", db)


def test_routes_take_prefixes_through_chained_mounts_and_default_exports(tmp_path: Path) -> None:
    graph = _graph(tmp_path, _BASE)
    assert _defines(graph, "src/app/tag/tag.controller.ts") == {("GET", "api", "tags")}
    assert _defines(graph, "src/app/article/article.controller.ts") == {
        ("GET", "api", "articles", "*"),
        ("GET", "api", "articles", "*", "comments"),
        ("POST", "api", "articles", "*", "comments"),
        ("DELETE", "api", "articles", "*", "comments", "*"),
    }
    # The mount chain's files carry the defines too.
    assert ("GET", "api", "tags") in _defines(graph, "src/app/routes.ts")
    assert ("GET", "api", "tags") in _defines(graph, "src/main.ts")
    assert ("GET",) in _defines(graph, "src/main.ts")


def test_route_move_meets_a_client_of_the_old_path_and_clears_other_routes(tmp_path: Path) -> None:
    a = {"src/app/tag/tag.controller.ts": _TAGS.replace("'/tags'", "'/tag-list'")}
    client = "export async function tags() {\n  return fetch('/api/tags');\n}\n"
    hits = _pair(tmp_path / "hit", _BASE, a, {"src/web/tags.ts": client})
    assert ("contract", "route:http:app:GET/api/tags") in {(h.kind, h.target) for h in hits}

    other = "export async function one(slug: string) {\n  return fetch(`/api/articles/${slug}`);\n}\n"
    assert _pair(tmp_path / "clear", _BASE, a, {"src/web/article.ts": other}) == []


def test_prefix_edit_in_the_mounting_file_is_a_contract_change_there(tmp_path: Path) -> None:
    a = {"src/app/routes.ts": _ROUTES.replace("'/api'", "'/v2'")}
    client = "export async function tags() {\n  return fetch('/api/tags');\n}\n"
    hits = _pair(tmp_path, _BASE, a, {"src/web/tags.ts": client})
    assert ("contract", "route:http:app:GET/api/tags") in {(h.kind, h.target) for h in hits}


def test_unmounted_router_gets_a_wildcard_prefix_and_dynamic_paths_are_uncertain(tmp_path: Path) -> None:
    files = {
        **_BASE,
        "src/app/extra.ts": (
            "import express from 'express';\n\nconst r = express.Router();\nconst p = process.env.P ?? '/x';\n"
            "r.post('/ping', (req, res) => res.end());\nr.get(p, (req, res) => res.end());\n\nexport default r;\n"
        ),
    }
    facts = _graph(tmp_path, files).files["src/app/extra.ts"]
    defines = {c.key_parts for c in facts.contracts if c.kind == "route" and c.mode == "define"}
    assert defines == {("POST", "**", "ping")}
    assert [u.kind for u in facts.uncertainties if u.kind == "unresolved_route_path"] == ["unresolved_route_path"]


# --- Review gate 1 (6aeb54e): prefixes, sub-apps, CommonJS, unresolved receivers, Express 5 wildcards ---------

_USERS = (
    "import { Router } from 'express';\n\nconst r = Router();\nr.get('/a', (req, res) => res.end());\n\n"
    "export default r;\n"
)


def _main(body: str, head: str = "") -> str:
    return f"import express from 'express';\nimport users from './users';\n{head}\nconst app = express();\n{body}\n"


def _users_defines(tmp_path: Path, files: dict[str, str], path: str = "src/users.ts") -> set[tuple[str, ...]]:
    return _defines(_graph(tmp_path, {**_BASE_MIN, **files}), path)


_BASE_MIN = {"package.json": '{"name": "api", "private": true}\n', "tsconfig.json": _TSCONFIG}


def test_constant_and_imported_prefixes_resolve(tmp_path: Path) -> None:
    files = {"src/users.ts": _USERS, "src/main.ts": _main("app.use(PREFIX, users);", "const PREFIX = '/api';")}
    assert _users_defines(tmp_path / "const", files) == {("GET", "api", "a")}
    files = {
        "src/users.ts": _USERS,
        "src/config.ts": "export const API = '/v3';\n",
        "src/main.ts": _main("app.use(API, users);", "import { API } from './config';"),
    }
    assert _users_defines(tmp_path / "imported", files) == {("GET", "v3", "a")}


def test_prefix_arrays_and_router_arrays_mount_each(tmp_path: Path) -> None:
    files = {"src/users.ts": _USERS, "src/main.ts": _main("app.use(['/v1', '/v2'], users);")}
    assert _users_defines(tmp_path / "prefixes", files) == {("GET", "v1", "a"), ("GET", "v2", "a")}
    files = {"src/users.ts": _USERS, "src/main.ts": _main("app.use('/api', [users]);")}
    assert _users_defines(tmp_path / "routers", files) == {("GET", "api", "a")}


def test_unreadable_prefix_defines_nothing_and_is_a_scoped_uncertainty(tmp_path: Path) -> None:
    # A hold must be certain: a router under a prefix Rung can't read defines no route (not a guessed root or
    # catch-all key); a newly added unreadable mount is a scoped uncertainty in the mounting file.
    for name, body in {
        "template": "const v = process.env.V;\napp.use(`/${v}`, users);",
        "regex": "app.use(/^\\/api/, users);",
        "string-call": "function pathOf(n: string): string { return '/' + n; }\napp.use(pathOf('users'), users);",
    }.items():
        graph = _graph(tmp_path / name, {**_BASE_MIN, "src/users.ts": _USERS, "src/main.ts": _main(body)})
        assert _defines(graph, "src/users.ts") == set(), name
        kinds = [u.kind for u in graph.files["src/main.ts"].uncertainties if u.kind == "unresolved_mount_path"]
        assert kinds == ["unresolved_mount_path"], name


def test_middleware_first_argument_keeps_the_root_prefix(tmp_path: Path) -> None:
    body = "function auth(req: any, res: any, next: any) { next(); }\napp.use(auth, users);"
    files = {"src/users.ts": _USERS, "src/main.ts": _main(body)}
    assert _users_defines(tmp_path, files) == {("GET", "a")}


def test_sub_app_takes_its_mount_prefix(tmp_path: Path) -> None:
    main = (
        "import express from 'express';\n\nconst app = express();\nconst admin = express();\n"
        "admin.get('/stats', (req, res) => res.end());\napp.use('/admin', admin);\n"
    )
    assert _defines(_graph(tmp_path, {**_BASE_MIN, "src/main.ts": main}), "src/main.ts") == {("GET", "admin", "stats")}


def test_commonjs_express_is_recognised(tmp_path: Path) -> None:
    cases = {
        "require-app": ("const express = require('express');\nconst app = express();\n", "app", ("GET", "a")),
        "require-router": ("const r = require('express').Router();\n", "r", ("GET", "**", "a")),
        "destructured": ("const { Router } = require('express');\nconst r = Router();\n", "r", ("GET", "**", "a")),
        "import-equals": ("import express = require('express');\nconst app = express();\n", "app", ("GET", "a")),
    }
    for name, (head, recv, key) in cases.items():
        src = f"{head}{recv}.get('/a', (req: any, res: any) => res.end());\n"
        assert _defines(_graph(tmp_path / name, {**_BASE_MIN, "src/main.ts": src}), "src/main.ts") == {key}, name


def test_untraced_receivers_define_nothing(tmp_path: Path) -> None:
    # Accepted miss: a router Rung can't trace to `express` (a parameter, a class field) gets no guessed key.
    param = (
        "import { Router } from 'express';\n\n"
        "export function userRoutes(router: Router) {\n  router.get('/users', (req, res) => res.end());\n}\n"
    )
    assert _defines(_graph(tmp_path / "param", {**_BASE_MIN, "src/routes.ts": param}), "src/routes.ts") == set()


def test_sub_app_route_move_meets_a_new_client_and_clears_others(tmp_path: Path) -> None:
    main = (
        "import express from 'express';\n\nconst app = express();\nconst admin = express();\n"
        "admin.get('/stats', (req, res) => res.end());\napp.use('/admin', admin);\n"
    )
    base = {**_BASE_MIN, "src/main.ts": main}
    a = {"src/main.ts": main.replace("'/stats'", "'/metrics'")}
    client = "export async function f() {\n  return fetch('/admin/stats');\n}\n"
    hits = _pair(tmp_path / "hit", base, a, {"src/web/c.ts": client})
    assert ("contract", "route:http:app:GET/admin/stats") in {(h.kind, h.target) for h in hits}
    root_client = "export async function f() {\n  return fetch('/stats');\n}\n"
    assert _pair(tmp_path / "clear", base, a, {"src/web/c.ts": root_client}) == []


def test_express5_named_wildcards_match_any_run_of_segments(tmp_path: Path) -> None:
    src = (
        "import express from 'express';\n\nconst app = express();\n"
        "app.get('/files/*splat', (req, res) => res.end());\napp.get('/docs{/*rest}', (req, res) => res.end());\n"
        "app.get('/raw/*.json', (req, res) => res.end());\n"
    )
    assert _defines(_graph(tmp_path, {**_BASE_MIN, "src/main.ts": src}), "src/main.ts") == {
        ("GET", "files", "**"),
        ("GET", "docs", "**"),
        ("GET", "raw", "*.json"),
    }


def test_non_routes_are_not_defines(tmp_path: Path) -> None:
    src = (
        "import express from 'express';\nimport axios from 'axios';\n\nconst app = express();\n"
        "const mode = app.get('env');\nconst m = new Map<string, number>();\nm.get('/k');\n"
        "export async function f() {\n  return axios.get('/remote', { params: { mode } });\n}\n"
    )
    assert _defines(_graph(tmp_path, {**_BASE_MIN, "src/main.ts": src}), "src/main.ts") == set()


# --- supertest reads: `request(app).get(path)` in a test is a read of the route ------------------------------


def test_supertest_read_of_a_moved_route_collides_and_other_routes_stay_clear(tmp_path: Path) -> None:
    a = {"src/app/tag/tag.controller.ts": _TAGS.replace("'/tags'", "'/tag-list'")}
    test_src = (
        "import request from 'supertest';\nimport app from '../main';\n\n"
        "export async function check() {\n  await request(app).get('{path}').expect(200);\n}\n"
    )
    hits = _pair(tmp_path / "hit", _BASE, a, {"src/__tests__/tags.test.ts": test_src.replace("{path}", "/api/tags")})
    assert ("contract", "route:http:app:GET/api/tags") in {(h.kind, h.target) for h in hits}
    other = test_src.replace("{path}", "/api/articles/one")
    assert _pair(tmp_path / "clear", _BASE, a, {"src/__tests__/articles.test.ts": other}) == []


def test_supertest_agent_and_commonjs_forms_are_reads(tmp_path: Path) -> None:
    a = {"src/app/tag/tag.controller.ts": _TAGS.replace("'/tags'", "'/tag-list'")}
    for name, src in {
        "agent": "import request from 'supertest';\nimport app from '../main';\n\n"
                 "export async function f() {\n  await request.agent(app).get('/api/tags');\n}\n",
        "cjs": "const request = require('supertest');\nimport app from '../main';\n\n"
               "export async function f() {\n  await request(app).get('/api/tags');\n}\n",
    }.items():
        hits = _pair(tmp_path / name, _BASE, a, {"src/__tests__/t.test.ts": src})
        assert ("contract", "route:http:app:GET/api/tags") in {(h.kind, h.target) for h in hits}, name
    # A URL target is some other server, not this app: not a read.
    remote = ("import request from 'supertest';\n\nexport async function f() {\n"
              "  await request('https://api.example.com').get('/api/tags');\n}\n")
    assert _pair(tmp_path / "remote", _BASE, a, {"src/__tests__/r.test.ts": remote}) == []


def test_supertest_reads_need_one_resolved_root_app(tmp_path: Path) -> None:
    # Review gate 1: a route key carries no app, so a read is only certain against the program's only root app.
    a = {"src/app/tag/tag.controller.ts": _TAGS.replace("'/tags'", "'/tag-list'")}
    head = "import request from 'supertest';\nimport app from '../main';\n\nexport async function f() {\n"
    listen = head + "  const server = app.listen(0);\n  await request(server).get('/api/tags');\n}\n"
    hits = _pair(tmp_path / "listen", _BASE, a, {"src/__tests__/l.test.ts": listen})
    assert ("contract", "route:http:app:GET/api/tags") in {(h.kind, h.target) for h in hits}
    # A URL typed `string | undefined` is some server, not this app.
    env = head + "  await request(process.env.API_URL).get('/api/tags');\n}\n"
    assert _pair(tmp_path / "env", _BASE, a, {"src/__tests__/e.test.ts": env}) == []
    # Two root apps: which app's /api/tags a read means is not certain.
    two = {**_BASE, "src/admin.ts": "import express from 'express';\n\nconst admin = express();\n"
                                    "admin.get('/api/tags', (req, res) => res.end());\n\nexport default admin;\n"}
    plain = head + "  await request(app).get('/api/tags');\n}\n"
    assert _pair(tmp_path / "two", two, a, {"src/__tests__/p.test.ts": plain}) == []


def test_test_only_express_apps_do_not_block_supertest_or_emit_prod_defines(tmp_path: Path) -> None:
    middleware_test = (
        "import express from 'express';\nimport request from 'supertest';\n\n"
        "export async function run() {\n"
        "  const app = express();\n"
        "  app.get('/error', (_req, res) => res.status(500).end());\n"
        "  await request(app).get('/error');\n"
        "}\n"
    )
    spec_test = (
        "import express from 'express';\n\n"
        "const scratch = express();\n"
        "scratch.get('/api/tags', (_req, res) => res.end());\n"
    )
    base = {
        **_BASE,
        "src/common/__tests__/errorHandler.test.ts": middleware_test,
        "src/common/scratch.spec.ts": spec_test,
    }
    # Test-local express() apps do not pollute production route defines.
    graph = _graph(tmp_path / "graph", base)
    assert _defines(graph, "src/common/__tests__/errorHandler.test.ts") == set()
    assert _defines(graph, "src/common/scratch.spec.ts") == set()

    # Supertest against the real app still detects a moved route and a changed mount prefix.
    a_route = {"src/app/tag/tag.controller.ts": _TAGS.replace("'/tags'", "'/tag-list'")}
    a_prefix = {"src/app/routes.ts": _ROUTES.replace("'/api'", "'/v2'")}
    consumer = (
        "import request from 'supertest';\nimport app from '../main';\n\n"
        "export async function check() {\n  await request(app).get('/api/tags').expect(200);\n}\n"
    )
    hits_route = _pair(tmp_path / "route", base, a_route, {"src/__tests__/tags.test.ts": consumer})
    assert ("contract", "route:http:app:GET/api/tags") in {(h.kind, h.target) for h in hits_route}
    hits_prefix = _pair(tmp_path / "prefix", base, a_prefix, {"src/__tests__/tags.test.ts": consumer})
    assert ("contract", "route:http:app:GET/api/tags") in {(h.kind, h.target) for h in hits_prefix}

    # Negative control: supertest against a test-local express() app does not collide with the real app's route.
    local_consumer = (
        "import express from 'express';\nimport request from 'supertest';\n\n"
        "export async function check() {\n"
        "  const localApp = express();\n"
        "  localApp.get('/api/tags', (_req, res) => res.end());\n"
        "  await request(localApp).get('/api/tags').expect(200);\n"
        "}\n"
    )
    assert _pair(tmp_path / "local", base, a_route, {"src/__tests__/local.test.ts": local_consumer}) == []


# --- reads through a fetch helper: `api("GET", "/api/tags")` where `api(method, path)` calls `fetch(path, ...)` ----

_HELPERS = (
    "export function api(method: string, path: string, body?: unknown): Promise<any> {\n"
    "  return fetch(path, { method, body: JSON.stringify(body) }).then((r) => r.json());\n}\n\n"
    "export const getJson = (path: string) => fetch(path).then((r) => r.json());\n\n"
    "export function log(method: string, path: string): void {\n  console.log(method, path);\n}\n"
)
_BASE_HELPERS = {**_BASE, "src/web/client.ts": _HELPERS}
_MOVE_TAGS = {"src/app/tag/tag.controller.ts": _TAGS.replace("'/tags'", "'/tag-list'")}


def _uses(call: str) -> dict[str, str]:
    return {"src/web/tags.ts": f"import {{ api, getJson, log }} from './client';\n\nexport const f = () => {call};\n"}


def test_a_literal_path_through_a_fetch_helper_is_a_read_of_the_route(tmp_path: Path) -> None:
    # The helper passes its `path` parameter straight to fetch (and its `method` as the init's method), so a call
    # with literals reads that route: moving the route meets it, as a direct fetch would.
    for name, call in {"method_param": "api('GET', '/api/tags')", "path_only": "getJson('/api/tags')"}.items():
        hits = _pair(tmp_path / name, _BASE_HELPERS, _MOVE_TAGS, _uses(call))
        assert ("contract", "route:http:app:GET/api/tags") in {(h.kind, h.target) for h in hits}, name


def test_a_fetch_helper_call_to_another_route_stays_clear(tmp_path: Path) -> None:
    clear = _uses("(slug: string) => api('GET', `/api/articles/${slug}`)")
    assert _pair(tmp_path / "other", _BASE_HELPERS, _MOVE_TAGS, clear) == []
    # A function that takes a path but never passes it to fetch reads no route.
    assert _pair(tmp_path / "log", _BASE_HELPERS, _MOVE_TAGS, _uses("log('GET', '/api/tags')")) == []


def test_a_fetch_helper_call_with_an_unreadable_path_or_method_is_scoped_uncertainty(tmp_path: Path) -> None:
    files = {**_BASE_HELPERS, "src/web/dyn.ts": (
        "import { api } from './client';\n\n"
        "export const a = (p: string) => api('GET', p);\nexport const b = (m: string) => api(m, '/api/tags');\n"
    )}
    facts = _graph(tmp_path, files).files["src/web/dyn.ts"]
    assert [c for c in facts.contracts if c.kind == "route"] == []
    assert [u.kind for u in facts.uncertainties if u.kind == "dynamic_route_read"] == ["dynamic_route_read"] * 2


# Review gate 1: a helper only counts when its path and method parameters reach fetch unchanged, through the real fetch.
_RISKY_HELPERS = (
    "export function gh(path: string) {\n  path = `https://api.github.com${path}`;\n  return fetch(path);\n}\n\n"
    "export function v1(path: string) {\n  var path = '/v1' + path;\n  return fetch(path);\n}\n\n"
    "export function guess(method: string, path: string, body?: unknown) {\n"
    "  if (body) method = 'DELETE';\n  return fetch(path, { method });\n}\n\n"
    "export function both(path: string) {\n  fetch(path);\n  return fetch(path);\n}\n\n"
    "export function late(path: string) {\n  return Promise.resolve().then(() => fetch(path));\n}\n\n"
    "export function req(method: string, path: string, init?: RequestInit) {\n"
    "  return fetch(path, { method, ...init });\n}\n\n"
    "export function bound(this: unknown, path: string, method = 'GET') {\n  return fetch(path, { method });\n}\n\n"
    "export let swap = (path: string) => fetch(path);\n\n"
    "export function loop(path: string) {\n  for (path of [`https://ext.example${path}`]);\n"
    "  return fetch(path);\n}\n\n"
    "export function post(path: string, init?: RequestInit) {\n  return fetch(path, { 'method': 'GET', ...init });\n}\n"
)
_LOCAL_FETCH = (
    "const fetch = (key: string) => Promise.resolve(key);\n\n"
    "export const load = (key: string) => fetch(key);\n"
)


def test_helpers_that_change_or_hide_the_path_or_method_are_not_route_reads(tmp_path: Path) -> None:
    base = {**_BASE_HELPERS, "src/web/risky.ts": _RISKY_HELPERS, "src/web/store.ts": _LOCAL_FETCH}
    for name, call in {
        "reassigned": "gh('/api/tags')", "redeclared": "v1('/api/tags')", "method_written": "guess('GET', '/api/tags')",
        "two_fetches": "both('/api/tags')", "nested_fetch": "late('/api/tags')",
        "spread_init": "req('GET', '/api/tags', { method: 'DELETE' })", "let_binding": "swap('/api/tags')",
        "local_fetch": "load('/api/tags')", "spread_args": "api(...(['GET'] as const), '/api/tags')",
        "for_of_write": "loop('/api/tags')", "quoted_method_spread": "post('/api/tags', { method: 'DELETE' })",
        "external": "getJson('https://example.com/api/tags')", "other_verb": "api('POST', '/api/tags')",
    }.items():
        b = {"src/web/tags.ts": ("import { api, getJson } from './client';\n"
                                 "import { gh, v1, guess, both, late, req, swap, loop, post } from './risky';\n"
                                 f"import {{ load }} from './store';\n\nexport const f = () => {call};\n")}
        hits = [h for h in _pair(tmp_path / name, base, _MOVE_TAGS, b) if h.kind == "contract"]
        assert hits == [], name


def test_helper_reads_follow_this_params_defaults_verbs_and_aliased_imports(tmp_path: Path) -> None:
    base = {**_BASE_HELPERS, "src/web/risky.ts": _RISKY_HELPERS,
            "src/web/index.ts": "export { api as call } from './client';\n"}
    a_post = {"src/app/tag/tag.controller.ts": _TAGS.replace(
        "router.get('/tags'", "router.post('/tags', (req, res) => res.end());\nrouter.get('/tag-list'")}
    for name, (a, call, key) in {
        "this_param": (_MOVE_TAGS, "bound('/api/tags')", "GET/api/tags"),
        "aliased_reexport": (_MOVE_TAGS, "call('GET', '/api/tags')", "GET/api/tags"),
        "post_verb": ({"src/app/tag/tag.controller.ts": a_post["src/app/tag/tag.controller.ts"].replace(
            "router.post('/tags'", "router.post('/tag-new'")}, "call('POST', '/api/tags')", "POST/api/tags"),
    }.items():
        b = {"src/web/tags.ts": ("import { call } from './index';\nimport { bound } from './risky';\n\n"
                                 f"export const f = () => {call};\n")}
        base_n = base if name != "post_verb" else {**base, **a_post}
        hits = _pair(tmp_path / name, base_n, a, b)
        assert ("contract", f"route:http:app:{key}") in {(h.kind, h.target) for h in hits}, name


def test_an_unreadable_helper_call_is_uncertain_at_its_own_call_site(tmp_path: Path) -> None:
    b = {"src/web/dyn.ts": "import { api } from './client';\n\nexport const g = (m: string) => api(m, '/api/tags');\n"}
    hits = _pair(tmp_path, _BASE_HELPERS, _MOVE_TAGS, b)
    assert [h.kind for h in hits] == ["uncertain"]
    assert {s.file for h in hits for s in h.right_spans} == {"src/web/dyn.ts"}
