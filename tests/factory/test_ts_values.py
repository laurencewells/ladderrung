"""What the TypeScript worker records about values, checked by evaluating a use before and after a change."""

from __future__ import annotations

from pathlib import Path

import pytest

from rung.factory.adapters.typescript import TypeScriptAdapter, _value_facts
from rung.factory.ir import CommitGraph, Reference
from rung.factory.values import Changed, Equal, Unread, ValueIndex, Verdict, compare, evaluate
from tests.factory.test_ts_adapter import _BASE_TSCONFIG, _commit_files, _init_ts_repo, _resolve_test_ts_lib

LIB = "src/lib.ts"


class Pair:
    """The same uses against a library before and after a change."""

    def __init__(self, tmp_path: Path, old: str | dict[str, str],
                 new: str | dict[str, str], use: str) -> None:
        before = {LIB: old} if isinstance(old, str) else old
        after = {LIB: new} if isinstance(new, str) else new
        files: dict[str, str | None] = {"tsconfig.json": _BASE_TSCONFIG, "src/use.tsx": use, **before}
        root, fork = _init_ts_repo(tmp_path, {k: v for k, v in files.items() if v is not None})
        head = _commit_files(root, {**{k: None for k in before if k not in after}, **after}, "change", 1_700_000_100)
        adapter = TypeScriptAdapter(root, ts_lib=_resolve_test_ts_lib())
        self.old: CommitGraph = adapter.extract(root, fork)
        self.new: CommitGraph = adapter.extract(root, head)

    def ref(self, target: str, nth: int = 0) -> Reference:
        refs = [r for r in self.old.files["src/use.tsx"].references
                if (r.target_id or "").endswith(f"#{target}") and r.kind in ("call", "read")]
        assert len(refs) > nth, [r.target_id for r in self.old.files["src/use.tsx"].references]
        return refs[nth]

    def verdict(self, target: str, nth: int = 0) -> Verdict:
        r = self.ref(target, nth)
        before, after = evaluate(r, ValueIndex.of(self.old)), evaluate(r, ValueIndex.of(self.new))
        assert before is not None and after is not None
        return compare(before, after)


@pytest.fixture()
def pair(tmp_path: Path):  # noqa: ANN201
    return lambda old, new, use: Pair(tmp_path, old, new, use)


def _known(v: Verdict) -> tuple[str, str, bool]:
    assert isinstance(v, Changed), v
    return v.old, v.new, v.known


def test_default_parameter(pair) -> None:  # noqa: ANN001
    lib = ("import React from 'react';\nexport const useDisclosure = (initial = %s) => {\n"
           "  const [isOpen, setIsOpen] = React.useState(initial);\n"
           "  const open = React.useCallback(() => setIsOpen(true), []);\n  return { isOpen, open };\n};\n")
    p = pair(lib % "false", lib % "true",
             "import { useDisclosure } from './lib';\nexport const usePreview = () => useDisclosure();\n"
             "export const useOpen = () => useDisclosure(false);\n")
    assert _known(p.verdict("useDisclosure")) == ("false", "true", True)
    assert p.verdict("useDisclosure", 1) == Equal()


def test_enum_member_default(pair) -> None:  # noqa: ANN001
    lib = ("import { StatusCodes } from 'http-status-codes';\nexport class Res {\n"
           "  static failure(message: string, code: number = StatusCodes.%s) {\n"
           "    return { message, code };\n  }\n}\n")
    v = pair(lib % "BAD_REQUEST", lib % "UNPROCESSABLE_ENTITY",
             "import { Res } from './lib';\nexport const bad = (m: string) => Res.failure(m);\n").verdict("Res.failure")
    assert _known(v) == ("StatusCodes.BAD_REQUEST", "StatusCodes.UNPROCESSABLE_ENTITY", False)


def test_format_string(pair) -> None:  # noqa: ANN001
    lib = "import dayjs from 'dayjs';\nexport const formatDate = (date: number) =>\n  dayjs(date).format('%s');\n"
    v = pair(lib % "MMMM D, YYYY h:mm A", lib % "YYYY-MM-DD HH:mm",
             "import { formatDate } from './lib';\nexport const label = (t: number) => `Created ${formatDate(t)}`;\n"
             ).verdict("formatDate")
    assert _known(v) == ("'MMMM D, YYYY h:mm A'", "'YYYY-MM-DD HH:mm'", True)


def test_query_key_module_refactor(pair) -> None:  # noqa: ANN001
    old = """import { queryOptions, infiniteQueryOptions } from '@tanstack/react-query';
export const getDiscussionsQueryOptions = ({ page }: { page?: number } = {}) =>
  queryOptions({ queryKey: page ? ['discussions', { page }] : ['discussions'], queryFn: () => page });
export const getDiscussionQueryOptions = (discussionId: string) =>
  queryOptions({ queryKey: ['discussions', discussionId], queryFn: () => discussionId });
export const getInfiniteCommentsQueryOptions = (discussionId: string) =>
  infiniteQueryOptions({ queryKey: ['comments', discussionId], queryFn: () => discussionId });
export const getUsersQueryOptions = () => queryOptions({ queryKey: ['users'], queryFn: () => 1 });
export const getTeamsQueryOptions = () => queryOptions({ queryKey: ['teams'], queryFn: () => 1 });
"""
    keys = """export const queryKeys = {
  discussions: {
    all: ['discussions'] as const,
    list: (page?: number) => page ? (['discussions', { page }] as const) : (['discussions'] as const),
    detail: (id: string) => ['discussions', id] as const,
  },
  comments: { byDiscussion: (id: string) => ['comments', id] as const },
  users: { all: ['users'] as const },
  teams: { all: ['teams'] as const },
};
"""
    new = "import { queryKeys } from './keys';\n" + old
    for was, now in (("page ? ['discussions', { page }] : ['discussions']", "queryKeys.discussions.list(page)"),
                     ("['discussions', discussionId]", "queryKeys.discussions.detail(discussionId)"),
                     ("['comments', discussionId]", "queryKeys.comments.byDiscussion(discussionId)"),
                     ("['users']", "queryKeys.users.all"), ("['teams']", "queryKeys.teams.all")):
        assert was in new
        new = new.replace(was, now)
    names = ("getDiscussionsQueryOptions", "getDiscussionQueryOptions", "getInfiniteCommentsQueryOptions",
             "getUsersQueryOptions", "getTeamsQueryOptions")
    args = ("{ page: n }", "id", "id", "", "")
    calls = ", ".join(f"{name}({a})" for name, a in zip(names, args, strict=True))
    use = (f"import {{ {', '.join(names)} }} from './lib';\n"
           f"export function all(n: number, id: string) {{\n  return [{calls}];\n}}\n")
    p = pair({LIB: old}, {LIB: new, "src/keys.ts": keys}, use)
    assert {name: p.verdict(name) for name in names} == {name: Equal() for name in names}


def test_early_return_equals_ternary(pair) -> None:  # noqa: ANN001
    v = pair("export function f(n: number) {\n  if (n > 3) return 'big';\n  return 'small';\n}\n",
             "export const f = (n: number) => (n > 3 ? 'big' : 'small');\n",
             "import { f } from './lib';\nexport const g = (n: number) => f(n);\n").verdict("f")
    assert v == Equal()


def test_early_return_equals_else(pair) -> None:  # noqa: ANN001
    v = pair("export function f(n: number) {\n  if (n > 3) {\n    log('a');\n    return 1;\n  }\n  log('b');\n"
             "  return 2;\n}\n"
             "declare function log(s: string): void;\n",
             "export function f(n: number) {\n  if (n > 3) {\n    log('a');\n    return 1;\n  } else {\n    log('b');\n"
             "    return 2;\n  }\n}\ndeclare function log(s: string): void;\n",
             "import { f } from './lib';\nexport const g = (n: number) => f(n);\n").verdict("f")
    assert v == Equal()


def test_rename_local_and_reorder_consts(pair) -> None:  # noqa: ANN001
    v = pair("export function f(n: number) {\n  const a = n * 2;\n  const b = n + 1;\n  return { a, b: [b] };\n}\n",
             "export function f(m: number) {\n  const next = m + 1;\n  const twice = m * 2;\n"
             "  return { a: twice, b: [next] };\n}\n",
             "import { f } from './lib';\nexport const g = (n: number) => f(n);\n").verdict("f")
    assert v == Equal()


@pytest.mark.parametrize(("code", "uses"), [
    ("const { data } = f();\n  return data;", ("data",)),
    ("const r = f();\n  return r.meta.total + r.data;", ("data", "meta.total")),
    ("const { meta: { total } } = f();\n  return total;", ("meta.total",)),
    ("return f().data;", ("data",)),
    ("return g(f());", None),
    ("return { ...f() };", None),
    ("const { data, ...rest } = f();\n  return [data, rest];", None),
    ("f();\n  return 1;", ()),
])
def test_uses(pair, code: str, uses: tuple[str, ...] | None) -> None:  # noqa: ANN001
    lib = "export const f = () => ({ data: 1, meta: { total: 2 } });\nexport const g = (x: unknown) => x;\n"
    p = pair(lib, lib + "\nexport const h = 1;\n",
             f"import {{ f, g }} from './lib';\nexport function use() {{\n  {code}\n}}\nexport const k = g(1);\n")
    assert p.ref("f").uses == uses


def test_for_loop_is_opaque(pair) -> None:  # noqa: ANN001
    lib = ("export function f(xs: number[]) {\n  let total = 0;\n  for (const x of xs) {\n    total += x%s;\n  }\n"
           "  return total;\n}\n")
    use = "import { f } from './lib';\nexport const g = (xs: number[]) => f(xs);\n"
    v = pair(lib % "", lib % " * 2", use).verdict("f")
    assert isinstance(v, Unread) and any("src/lib.ts:" in s for s in v.spots), v


def test_a_constant_inside_a_loop_is_still_seen(pair) -> None:  # noqa: ANN001
    lib = ("const STEP = %d;\nexport function f(xs: number[]) {\n  let total = 0;\n  for (const x of xs) {\n"
           "    total += x * STEP;\n  }\n  return total;\n}\n")
    use = "import { f } from './lib';\nexport const g = (xs: number[]) => f(xs);\n"
    assert _known(pair(lib % 2, lib % 3, use).verdict("f")) == ("2", "3", True)


def test_a_changed_mutation_of_a_local_is_unread(pair) -> None:  # noqa: ANN001
    lib = "export function f(n: number) {\n  const out: number[] = [];\n  out.push(n%s);\n  return out;\n}\n"
    use = "import { f } from './lib';\nexport const g = (n: number) => f(n);\n"
    assert isinstance(pair(lib % "", lib % " + 1", use).verdict("f"), Unread)


def test_wrapped_field(pair) -> None:  # noqa: ANN001
    lib = ("type User = { id: number; email: string };\ndeclare function load(id: number): Promise<User>;\n"
           "export async function f(id: number) {\n  const found = await load(id);\n  return %s;\n}\n")
    p = pair(lib % "found", lib % "{ ...found, email: found.email.toLowerCase() }",
             "import { f } from './lib';\nexport async function a() {\n  const u = await f(1);\n  return u.email;\n}\n"
             "export async function b() {\n  const u = await f(1);\n  return u.id;\n}\n")
    v = p.verdict("f")
    assert isinstance(v, Changed) and not v.known and "toLowerCase" in v.new
    assert p.verdict("f", 1) == Equal()


def test_a_constant_read_by_name(pair) -> None:  # noqa: ANN001
    lib = "export const PAGE_SIZE = %d;\nexport const LIMITS = { page: %d, max: 9 };\n"
    p = pair(lib % (10, 10), lib % (25, 25),
             "import { PAGE_SIZE, LIMITS } from './lib';\nexport const a = (n: number) => n / PAGE_SIZE;\n"
             "export const b = () => LIMITS.page;\nexport const c = () => LIMITS.max;\n"
             "export const d = () => { const { max } = LIMITS; return max; };\n")
    assert p.ref("PAGE_SIZE").value_only
    assert _known(p.verdict("PAGE_SIZE")) == ("10", "25", True)
    assert _known(p.verdict("LIMITS.page")) == ("10", "25", True)
    assert p.verdict("LIMITS.max") == Equal()
    assert p.verdict("LIMITS") == Equal()  # only `d` reads the object itself, and only its `max`


def test_a_change_in_a_method_reached_through_this_and_try(pair) -> None:  # noqa: ANN001
    lib = ("export class Repo {\n  async find(id: number) {\n    return { id, email: %s };\n  }\n}\n"
           "export class Service {\n  private repo: Repo;\n  constructor(repo: Repo = new Repo()) {\n"
           "    this.repo = repo;\n  }\n  async find(id: number) {\n    try {\n"
           "      return { user: await this.repo.find(id) };\n    } catch (e) {\n      return { user: null };\n    }\n"
           "  }\n}\nexport const service = new Service();\n")
    v = pair(lib % "'A'", lib % "'a'",
             "import { service } from './lib';\nexport const g = (id: number) => service.find(id);\n"
             ).verdict("Service.find")
    assert _known(v) == ("'A'", "'a'", True)


def test_a_changed_class_field_is_seen(pair) -> None:  # noqa: ANN001
    lib = "export class A {\n  limit = %d;\n  list() {\n    return [this.limit];\n  }\n}\n"
    v = pair(lib % 20, lib % 10,
             "import { A } from './lib';\nexport const g = (a: A) => a.list();\n").verdict("A.list")
    assert _known(v) == ("20", "10", True)


def test_a_new_error_is_a_change(pair) -> None:  # noqa: ANN001
    lib = "export function f(n: number) {\n%s  return n;\n}\n"
    v = pair(lib % "", lib % "  if (n < 0) throw new Error('negative');\n",
             "import { f } from './lib';\nexport const g = (n: number) => f(n);\n").verdict("f")
    assert isinstance(v, Changed) and not v.known


def test_an_effect_in_an_unused_const_is_a_change(pair) -> None:  # noqa: ANN001
    lib = "declare function send(s: string): number;\nexport function f(n: number) {\n%s  return n;\n}\n"
    v = pair(lib % "", lib % "  const sent = send('x');\n",
             "import { f } from './lib';\nexport const g = (n: number) => f(n);\n").verdict("f")
    assert isinstance(v, Changed) and not v.known


def test_an_optional_field_left_out_takes_the_destructured_default(pair) -> None:  # noqa: ANN001
    lib = "export const f = ({ limit = %d, q }: { limit?: number; q: string }) => [q, limit];\n"
    p = pair(lib % 20, lib % 10,
             "import { f } from './lib';\nexport const a = () => f({ q: 'x' });\n"
             "export const b = () => f({ q: 'x', limit: 5 });\n"
             "export const c = (n: number) => f({ q: 'x', limit: n });\n"
             "export const d = (n?: number) => f({ q: 'x', limit: n });\n")
    assert _known(p.verdict("f")) == ("20", "10", True)
    assert p.verdict("f", 1) == Equal()
    assert p.verdict("f", 2) == Equal()
    assert _known(p.verdict("f", 3)) == ("20", "10", True)


def test_a_destructured_export_of_another_file_is_followed(pair) -> None:  # noqa: ANN001
    lib = ("import { make } from 'maker';\nimport { limit } from './limit';\n"
           "export const { useIt } = make({ limit });\n")
    use = ("import { useIt } from './lib';\nexport const g = () => useIt();\n"
           "import { g as h } from './mid';\nexport const k = () => h();\n")
    mid = "import { useIt } from './lib';\nexport const g = () => useIt();\n"
    p = pair({LIB: lib, "src/mid.ts": mid, "src/limit.ts": "export const limit = 1;\n"},
             {LIB: lib, "src/mid.ts": mid, "src/limit.ts": "export const limit = 2;\n"}, use)
    assert _known(p.verdict("g")) == ("1", "2", True)


def test_a_malformed_fact_leaves_only_its_symbol_unread() -> None:
    good = {"owner_id": "ts:a.ts#f", "output": "return", "expr": ["const", "num:1"]}
    bad = [{"owner_id": "ts:a.ts#g", "output": "return"}, {"owner_id": "ts:a.ts#h", "output": "return", "expr": None}]
    other = {"owner_id": "ts:a.ts#g", "output": "throws", "expr": ["arr"]}  # half of what `g` does would mislead
    assert [f.owner_id for f in _value_facts([good, *bad, other], "a.ts")] == ["ts:a.ts#f"]


def test_a_parameter_property_is_the_same_as_setting_the_field(pair) -> None:  # noqa: ANN001
    use = "import { C } from './lib';\nexport const g = () => new C();\n"
    short = "class B {}\nexport class C extends B {\n  constructor(public n = %d) { super(); }\n}\n"
    long = ("class B {}\nexport class C extends B {\n  n: number;\n"
            "  constructor(n = 1) { super(); this.n = n; }\n}\n")
    assert pair(short % 1, long, use).verdict("C.constructor") == Equal()
