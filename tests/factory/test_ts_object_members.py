"""Members of a module-level object literal are symbols (`paths.app.users.getHref`), and a resolved call into repo code
that still has no symbol id is a scoped uncertainty, never dropped (2026-12-17 replay: TS Run A2 seq 26 was silent)."""

from __future__ import annotations

import tempfile
from pathlib import Path

from rung.factory.adapters.typescript import TypeScriptAdapter
from tests.factory.test_ts_members import _TSCONFIG, _commit, _git, _kinds, _pair, _resolve_ts_lib

_PATHS = """export const paths = {
  home: {
    path: '/',
    getHref: () => '/',
  },
  app: {
    root: {
      path: '/app',
      getHref: () => '/app',
    },
    users: {
      path: 'users',
      getHref: () => '/app/users',
    },
  },
} as const;
"""

_DASHBOARD = """import { paths } from '@/config/paths';

export const usersHref = (): string => paths.app.users.getHref();
"""


def _members(interactions: list) -> list[str]:  # type: ignore[type-arg]
    return sorted(f"{i.kind}:{i.target.split('#', 1)[1]}" for i in interactions)


def test_renaming_a_config_entry_collides_with_a_new_call_to_it(tmp_path: Path) -> None:
    # T24 renames `paths.app.users` to `members`; T23 adds `paths.app.users.getHref()`: merged, it does not compile.
    base = {"src/config/paths.ts": _PATHS}
    renamed = {"src/config/paths.ts": _PATHS.replace("users: {", "members: {").replace("/app/users", "/app/members")
               .replace("path: 'users'", "path: 'members'")}
    caller = {"src/app/dashboard.ts": _DASHBOARD}
    hits = _pair(tmp_path, base, renamed, caller)
    assert "interface:paths.app.users.getHref" in _members(hits), _members(hits)
    assert "uncertain" not in _kinds(hits)


def test_adding_a_config_entry_stays_clear_of_a_new_call_to_another(tmp_path: Path) -> None:
    # Negative control: a branch that only adds a route under `paths.app` changes no member the caller uses.
    base = {"src/config/paths.ts": _PATHS}
    reports = "    reports: {\n      path: 'reports',\n      getHref: () => '/app/reports',\n    },\n"
    added = {"src/config/paths.ts": _PATHS.replace("    users: {", reports + "    users: {")}
    caller = {"src/app/dashboard.ts": _DASHBOARD}
    assert _pair(tmp_path, base, added, caller) == []


def test_changing_the_called_entry_s_body_meets_the_new_caller_as_behaviour(tmp_path: Path) -> None:
    base = {"src/config/paths.ts": _PATHS}
    moved = {"src/config/paths.ts": _PATHS.replace("() => '/app/users'", "() => '/app/people'")}
    caller = {"src/app/dashboard.ts": _DASHBOARD}
    assert _members(_pair(tmp_path, base, moved, caller)) == ["behaviour:paths.app.users.getHref"]


def test_a_call_into_an_unnamed_repo_object_member_is_uncertain_not_dropped(tmp_path: Path) -> None:
    # The member lives in an object literal passed to a call, so it has no symbol id: the call is a scoped uncertainty
    # in the declaring file, so a branch changing that file meets it (serialized verification), never silence.
    store = (
        "const make = <T,>(spec: T): T => spec;\n"
        "export const store = make({\n  count: () => 1,\n});\n"
    )
    base = {"src/store.ts": store}
    edited = {"src/store.ts": store.replace("() => 1", "() => 2")}
    caller = {"src/use.ts": "import { store } from './store';\nexport const n = (): number => store.count();\n"}
    hits = _pair(tmp_path, base, edited, caller)
    assert _kinds(hits) == ["uncertain"], _members(hits)
    assert "unresolved_ref" in hits[0].detail


def test_an_object_over_the_member_cap_has_no_member_ids_so_its_calls_are_uncertain(tmp_path: Path) -> None:
    # Review B1: the cap is all-or-nothing per object. Past it, no member is named, so a call into it is an
    # `unresolved_ref` uncertainty (met by a change to the file) rather than a reference to an id that is no symbol.
    big = ",\n".join(f"  k{i}: {i}" for i in range(2100))
    cfg = f"export const cfg = {{\n{big},\n  api: {{\n    get: () => 1,\n  }},\n}};\n"
    base = {"src/cfg.ts": cfg}
    edited = {"src/cfg.ts": cfg.replace("get: () => 1", "get: () => 2")}
    caller = {"src/use.ts": "import { cfg } from './cfg';\nexport const n = (): number => cfg.api.get();\n"}
    hits = _pair(tmp_path, base, edited, caller)
    assert _kinds(hits) == ["uncertain"], _members(hits)
    assert "unresolved_ref" in hits[0].detail


def test_members_of_a_non_exported_object_reached_through_an_exported_one_are_symbols(tmp_path: Path) -> None:
    # Review N2: `endpoints` is not exported, but `api.endpoints.list()` resolves to its member: it must be a symbol.
    lib = (
        "const endpoints = {\n  list: () => 'a',\n};\n"
        "export const api = { endpoints };\n"
    )
    base = {"src/api.ts": lib}
    removed = {"src/api.ts": lib.replace("  list: () => 'a',\n", "  all: () => 'a',\n")}
    caller = {"src/use.ts": "import { api } from './api';\nexport const l = (): string => api.endpoints.list();\n"}
    assert "interface:endpoints.list" in _members(_pair(tmp_path, base, removed, caller))


def test_calls_to_locals_and_through_function_types_are_not_unresolved_refs(tmp_path: Path) -> None:
    # Negative controls for intent 2, on the extracted facts themselves (a pair test could not see a wrong
    # uncertainty scoped to a file the other branch never changes): a local helper, a callback parameter typed with a
    # function type, and a module-level function with an id raise no `unresolved_ref`; a member of an object literal
    # passed to a call does.
    files = {
        "src/lib.ts": (
            "export type Fn = () => number;\n"
            "export const run = (f: Fn): number => f();\n"
            "const make = <T,>(spec: T): T => spec;\n"
            "export const store = make({\n  count: () => 1,\n});\n"
        ),
        "src/use.ts": (
            "import { run, store } from './lib';\n"
            "export const go = (): number => {\n  const local = () => 2;\n"
            "  return local() + run(() => 3) + store.count();\n};\n"
        ),
    }
    root = Path(tempfile.mkdtemp(dir=tmp_path, prefix="repo-"))
    _git(root, "init", "-b", "main", str(root))
    sha = _commit(root, {"tsconfig.json": _TSCONFIG, **files}, "base", 1_700_000_000)
    with TypeScriptAdapter(root, ts_lib=_resolve_ts_lib()) as adapter:
        graph = adapter.extract(root, sha)
    unresolved = {
        (path, u.detail.split(":", 1)[0])
        for path, ff in graph.files.items()
        for u in ff.uncertainties
        if u.kind == "unresolved_ref"
    }
    assert unresolved == {("src/use.ts", "call to count in src/lib.ts has no symbol id")}, unresolved


def test_a_tagged_template_into_an_unnamed_repo_member_is_uncertain(tmp_path: Path) -> None:
    store = (
        "const make = <T,>(spec: T): T => spec;\n"
        "export const tags = make({\n  css: (s: TemplateStringsArray): string => s.join(''),\n});\n"
    )
    base = {"src/tags.ts": store}
    edited = {"src/tags.ts": store.replace("s.join('')", "s.join(' ')")}
    caller = {"src/use.ts": "import { tags } from './tags';\nexport const c = (): string => tags.css`a`;\n"}
    hits = _pair(tmp_path, base, edited, caller)
    assert _kinds(hits) == ["uncertain"], _members(hits)
