"""A clear must be proven: a real change in any of these shapes keeps its meeting, whatever the reader makes of it.

Each case is a library file whose `@` one side changes and a use the other side adds. All of them are planned together.
"""
# ruff: noqa: E501  (a table of code reads better on fewer lines)

from __future__ import annotations

from pathlib import Path

import pytest

from rung.factory import planner
from rung.factory.ir import WavePlan
from tests.factory.test_meetings import _plan
from tests.factory.test_ts_compiler_check import _ts_lib  # noqa: F401

CALL = "import { f } from './lib';\nexport const g = (k: any) => f(k);\n"


def _use(expr: str, name: str = "f") -> str:
    return f"import {{ {name} }} from './lib';\nexport const g = (k: any) => {expr};\n"


DB = "declare const db: { save(k: string): Promise<void> };\n"
# name: (library with @, before, after[, use])
KEPT: dict[str, tuple[str, ...]] = {
    # After code that can't be read and may return
    "loop_then_return": ("export function f(k: string) {\n  for (const x of ['b', 'c']) {\n    if (x === k) return 1;\n  }\n"
                         "  return @;\n}\n", "10", "20"),
    "try_then_return": ("export function f(k: string) {\n  try {\n    return JSON.parse(k).size;\n  } catch {}\n"
                        "  return @;\n}\n", "10", "20"),
    "switch_then_return": ("export function f(k: string) {\n  switch (k) { case 'b': return 1; }\n  return @;\n}\n", "10", "20"),
    "loop_then_effect": ("export function f(k: string) {\n  for (const x of ['b']) { if (x === k) return; }\n"
                         "  localStorage.setItem('k', '@');\n}\n", "10", "20"),
    "loop_then_throw": ("export async function f(k: string) {\n  for (let i = 0; i < 3; i++) {\n"
                        "    try { return await fetch(k); } catch {}\n  }\n  throw new Error('@');\n}\n", "x", "y"),
    "loop_then_helper": ("const dflt = () => @;\nexport function f(k: string) {\n"
                         "  for (const x of ['b']) if (x === k) return 0;\n  return dflt();\n}\n", "1", "2"),
    "nested_loop_then_return": ("export function f(k: string) {\n  if (k) {\n    for (const x of ['b']) if (x === k) return 0;\n"
                                "  }\n  return @;\n}\n", "1", "2"),
    "loop_then_method": ("export class S {\n  constructor(private k: string) {}\n  private n() { return @; }\n  f() {\n"
                         "    for (const x of 'ab') { if (x === this.k) return 0; }\n    return this.n();\n  }\n}\n", "1", "2",
                         "import { S } from './lib';\nexport const g = (s: S) => s.f();\n"),
    # Writes through another name
    "alias": ("export function f(k: string) {\n  const a = { k, n: 1 };\n  const b = a;\n  b.n = @;\n  return a;\n}\n", "10", "20"),
    "alias_in_a_box": ("export function f(k: string) {\n  const a = { k, n: 1 };\n  const box = { a };\n  box.a.n = @;\n"
                       "  return a;\n}\n", "10", "20"),
    "alias_assigned": ("export const items: string[] = [];\nexport function f(k: string) {\n  let xs: string[] = [];\n"
                       "  xs = items;\n  xs.push(k + '@');\n}\n", "1", "2"),
    "alias_of_a_loop_item": ("export function f(k: string) {\n  const xs = [{ n: 1 }];\n  for (const x of xs) x.n = @;\n"
                             "  return xs;\n}\n", "10", "20"),
    "alias_of_state": ("const users = new Map<string, { role: string }>();\nexport function f(k: string) {\n"
                       "  const user = users.get(k)!;\n  user.role = '@';\n}\n", "member", "admin"),
    "alias_of_the_page": ("export function f(k: string) {\n  const el = document.getElementById(k)!;\n"
                          "  el.textContent = '@';\n}\n", "Saved", "Error"),
    "alias_push": ("export const items: string[] = [];\nexport function f(k: string) {\n  const xs = items;\n"
                   "  xs.push(k + '@');\n}\n", "1", "2"),
    "alias_of_this": ("export class S {\n  items: string[] = [];\n  f(k: string) {\n    const it = this.items;\n"
                      "    it.push(k + '@');\n  }\n}\n", "1", "2",
                      "import { S } from './lib';\nexport const g = (s: S) => s.f('a');\n"),
    # Classes
    "constructor": ("class X {\n  n: number;\n  constructor(k: string) { this.n = k.length + @; }\n}\n"
                    "export function f(k: string) { return new X(k); }\n", "1", "2"),
    "constructor_field_read": ("class X {\n  n: number;\n  constructor(k: string) { this.n = k.length + @; }\n}\n"
                               "export const f = (k: string) => new X(k).n;\n", "1", "2"),
    "super": ("class B {\n  n: number;\n  constructor(k: string) { this.n = k.length + @; }\n}\n"
              "export class X extends B {\n  constructor(k: string) { super(k); }\n}\n"
              "export const f = (k: string) => new X(k);\n", "1", "2"),
    "super_direct": ("class B {\n  n: number;\n  constructor(k: string) { this.n = k.length + @; }\n}\n"
                     "export class X extends B {\n  constructor(k: string) { super(k); }\n}\n", "1", "2", _use("new X(k)", "X")),
    # What unread code uses
    "local_function": ("export function f(k: string) {\n  function w(x: string) { return x + @; }\n"
                       "  try { return w(k); } catch { return ''; }\n}\n", "10", "20"),
    "local_behind_a_getter": ("export function f(k: string) {\n  const n = @;\n  const o = { get v() { return n; } };\n"
                              "  try { return o.v; } catch { return 0; }\n}\n", "10", "20"),
    "local_behind_a_local": ("export function f(k: string) {\n  const a = @;\n  const b = a + 1;\n"
                             "  try { return b; } catch { return 0; }\n}\n", "10", "20"),
    "destructured_default": ("export function f(k: string, { size = @ }: { size?: number } = {}) {\n"
                             "  try { return k.repeat(size); } catch { return ''; }\n}\n", "10", "20"),
    "reassigned_from_a_helper": ("const dep = () => @;\nexport function f(k: string) {\n  let v = 0;\n  v = dep();\n"
                                 "  try { return v; } catch { return 1; }\n}\n", "10", "20"),
    # Order, waiting and missing values
    "await_dropped": (DB + "export async function f(k: string): Promise<void> {\n  @db.save(k);\n}\n", "await ", ""),
    "await_fetch": ("export async function f(k: string): Promise<void> {\n  @fetch('/a/' + k);\n}\n", "await ", ""),
    "await_in_repo": ("const save = async (k: string) => { localStorage.setItem(k, k); };\n"
                      "export async function f(k: string): Promise<void> {\n  @save(k);\n}\n", "await ", ""),
    "await_in_a_value": ("export async function f(k: string): Promise<{ n: unknown }> {\n  return { n: @fetch(k) };\n}\n",
                         "await ", ""),
    "optional_chain": ("export const f = (k: { p?: { n: string } }): any => @;\n", "k.p?.n", "k.p!.n"),
    "optional_call": ("export const f = (k: string, cb?: (s: string) => void): any => { @(k); };\n", "cb?.", "cb!"),
    "one_call_or_two": ("export function f(k: string) {\n  @;\n}\n", "const id = Math.random();\n  return [k, id, id]",
                        "return [k, Math.random(), Math.random()]"),
    "which_call": ("export function f(k: string) {\n  const a = Math.random();\n  const b = Math.random();\n"
                   "  return [k, a, @];\n}\n", "a", "b"),
    "read_before_write": ("const st: string[] = [];\nconst size = (): number => st.length;\n"
                          "export function f(k: string) {\n  @;\n}\n", "const n = size();\n  st.push(k);\n  return n",
                          "st.push(k);\n  return size()"),
    "read_moved_past_a_write": ("const st: string[] = [];\nconst size = (): number => st.length;\n"
                                "export function f(k: string) {\n  @\n  console.log(k);\n  return n;\n}\n",
                                "const n = size();\n  st.push(k);", "st.push(k);\n  const n = size();"),
    # Differences a reader can see
    "key_order": ("export const f = (k: string) => Object.keys({ @ });\n", "b: 1, a: 2", "a: 2, b: 1"),
    "undefined_key": ("export const f = (k: string): any => ({ k@ });\n", "", ", x: undefined"),
    "undefined_item": ("export const f = (k: string): any => [k@];\n", "", ", undefined"),
    # Effects outside a statement of their own
    "effect_in_a_test": ("export function f(k: string) {\n  if (navigator.sendBeacon('/@', k)) { }\n}\n", "a", "b"),
    "effect_kept_for_a_test": ("export function f(k: string) {\n  const ok = navigator.sendBeacon('/@', k);\n"
                               "  if (!ok) return;\n}\n", "a", "b"),
    "effect_in_an_ignored_argument": ("const second = (a: unknown, b: string) => b;\n"
                                      "export const f = (k: string) => second(localStorage.setItem('k', '@'), k);\n", "a", "b"),
    "effect_in_a_part_not_read": ("const both = (k: string) => k;\n"
                                  "export const f = (k: string) => [localStorage.getItem('@'), both(k)][1];\n", "a", "b"),
    # A parameter that is also a field
    "parameter_property": ("export class C {\n  constructor(public n = @) {}\n}\n", "1", "2",
                           "import { C } from './lib';\nexport const g = () => new C().n;\n"),
    "parameter_property_read_by_a_method": (
        "export class C {\n  constructor(private readonly n = @) {}\n  size() { return this.n; }\n}\n", "1", "2",
        "import { C } from './lib';\nexport const g = () => new C().size();\n"),
    # Taken apart into names other files import
    "exported_pattern": ("export const f = (k: string) => ({ k, size: @ });\n", "10", "25",
                         "import { f } from './lib';\nexport const { size } = f('a');\n"),
    "exported_list_pattern": ("export const f = (k: string) => [k, @] as const;\n", "10", "25",
                              "import { f } from './lib';\nexport const [a, size] = f('a');\n"),
    # An effect before a throw happens; after it, it doesn't
    "effect_moved_past_a_throw": ("export function f(k: string) {\n  @\n}\n",
                                  "localStorage.setItem('k', k);\n  if (k) throw new Error('a');",
                                  "if (k) throw new Error('a');\n  localStorage.setItem('k', k);"),
    "effect_moved_past_a_throwing_helper": (
        "const check = (k: string) => { if (k) throw new Error('a'); };\nexport function f(k: string) {\n  @\n}\n",
        "localStorage.setItem('k', k);\n  check(k);", "check(k);\n  localStorage.setItem('k', k);"),
    "effect_moved_past_a_throw_in_a_callback": (
        "export const f = (k: string) => [k].forEach((x) => {\n  @\n});\n",
        "localStorage.setItem('k', x);\n  if (x) throw new Error('a');",
        "if (x) throw new Error('a');\n  localStorage.setItem('k', x);"),
    # Constants that aren't what they look like
    "zero_bigint": ("export const f = (k: string) => [k, @];\n", "0n ? 1 : 2", "1"),
    "negative_zero": ("export const f = (k: string) => [k, 1 / @];\n", "0", "-0"),
    "nan_is_not_itself": ("export const f = (k: string) => [k, @];\n", "NaN === NaN ? 1 : 2", "1"),
    "a_regex_is_not_another": ("export const f = (k: string) => [k, @];\n", "/a/ === /a/ ? 1 : 2", "1"),
}


def _files(cases: dict[str, tuple[str, ...]], which: int) -> dict[str, str]:
    return {f"src/{name}/lib.ts": case[0].replace("@", case[which]) for name, case in cases.items()}


def _uses(cases: dict[str, tuple[str, ...]]) -> dict[str, str]:
    return {f"src/{name}/use.ts": case[3] if len(case) > 3 else CALL for name, case in cases.items()}


def _met(plan: WavePlan) -> set[str]:
    return {span.file.split("/")[1] for ix in plan.interactions for span in (*ix.left_spans, *ix.right_spans)}


@pytest.fixture()
def mode(monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    """Plans with one `value_changes` setting."""
    real = planner.build_plan

    def use(value: str) -> None:
        monkeypatch.setattr(planner, "build_plan", lambda *a, **k: real(*a, **{**k, "value_changes": value}))

    return use


@pytest.mark.parametrize("setting", ["ask", "note", "off"])
def test_every_gap_keeps_its_meeting(tmp_path: Path, mode, setting: str) -> None:  # noqa: ANN001
    mode(setting)
    plan = _plan(tmp_path, _files(KEPT, 1), _files(KEPT, 2), _uses(KEPT), on_main=True)
    assert set(KEPT) - _met(plan) == set()


SAME: dict[str, tuple[str, ...]] = {
    "return_await": (DB.replace("void", "string") + "export async function f(k: string) {\n  return @db.save(k);\n}\n",
                     "await ", ""),
    "inlined_const": ("export function f(k: string) {\n  @;\n}\n", "const n = k.trim();\n  return n", "return k.trim()"),
    "inlined_await": ("export async function f(k: string) {\n  @;\n}\n", "const r = await fetch(k);\n  return r.json()",
                      "return (await fetch(k)).json()"),
    "unused_local": ("export function f(k: string) {\n  for (const x of [k]) console.log(x);\n  @return 1;\n}\n", "",
                     "const n = 2;\n  "),
    "throwing_helper_inlined": ("const check = (k: string) => { if (!k) throw new Error('a'); };\n"
                                "export function f(k: string) {\n  @;\n  localStorage.setItem('k', k);\n}\n",
                                "check(k)", "if (!k) throw new Error('a')"),
    "exported_pattern_without_it": ("export const f = (k: string) => ({ k, size: @ });\n", "10", "25",
                                    "import { f } from './lib';\nexport const { k } = f('a');\n"),
    "true_bigint": ("export const f = (k: string) => [k, @];\n", "2n ? 1 : 2", "1"),
}


def test_equal_code_clears_unless_values_are_off(tmp_path: Path, mode) -> None:  # noqa: ANN001
    for setting, met in (("ask", set()), ("note", set()), ("off", set(SAME))):
        (tmp_path / setting).mkdir()
        mode(setting)
        plan = _plan(tmp_path / setting, _files(SAME, 1), _files(SAME, 2), _uses(SAME), on_main=True)
        assert _met(plan) == met, setting


# An equal rewrite can end up as different constants, so none of these may be held.
REWRITES: dict[str, tuple[str, ...]] = {
    "product": ("export const f = (n: number) => n * @;\n", "60 * 1000", "1000 * 60"),
    "ternary": ("export const f = (k: 'open' | 'closed') => @;\n", "k === 'open' ? 'green' : 'red'",
                "k === 'closed' ? 'red' : 'green'"),
    "list": ("export const f = (k: string) => [@].includes(k);\n", "'a', 'b'", "'b', 'a'"),
    "set": ("export const f = new Set([@]);\n", "'a', 'b'", "'b', 'a'", _use("f.has(k)")),
    "regex": ("export const f = (k: string) => /^@+$/.test(k);\n", r"\d", "[0-9]"),
    "optional_argument": ("export const f = (k: string) => parseInt(@);\n", "k", "k, 10"),
    "optional_argument_of_a_method": ("export const f = (k: number) => k.toFixed(@);\n", "", "0"),
}


def test_strict_never_holds_what_may_be_an_equal_rewrite(tmp_path: Path, mode) -> None:  # noqa: ANN001
    mode("strict")
    plan = _plan(tmp_path, _files(REWRITES, 1), _files(REWRITES, 2), _uses(REWRITES), on_main=True)
    assert plan.held == ()
    assert [ix.target for ix in plan.interactions if ix.value is not None and ix.value.known] == []


@pytest.mark.parametrize("first", [
    "let client: string | undefined;\nexport const get = () => (client ??= 'x');\n",
    "declare const VERSION: string;\nexport const v = () => VERSION;\n",
    "export enum E { A = 'abc'.length }\n",
])
def test_a_declaration_without_a_readable_value_can_come_first(tmp_path: Path, first: str) -> None:
    base = {"src/lib.ts": "export const f = () => 1;\n", "src/db.ts": first}
    assert _plan(tmp_path, base, {"src/a.ts": "export const a = 1;\n"}, {"src/b.ts": "export const b = 1;\n"}).held == ()


def test_a_reader_failure_is_never_a_failed_gate(tmp_path: Path) -> None:
    nested = "[" * 600 + "1" + "]" * 600
    base = {"src/lib.ts": f"export const deep: any = {nested};\nexport const f = () => deep;\n"}
    _plan(tmp_path, base, {"src/a.ts": "export const a = 1;\n"}, {"src/b.ts": "export const b = 1;\n"})


THROWS = ("export function f(x: number): number { if (x > 1) throw new Error('a'); throw new Error('b'); }\n"
          "export function g(x: number) { if (x > 1) { throw new Error('a'); } else { throw new Error('b'); } }\n"
          "export async function h(x: number) { if (x > 1) throw new Error('a'); throw new Error('b'); }\n"
          "export const i = [1].map((x) => { if (x > 1) throw new Error('a'); throw new Error('b'); });\n"
          "export function j(x: number) {\n  if (x > 1) { if (x > 2) throw new Error('a'); else throw new Error('@'); }\n"
          "  return x;\n}\n")


def test_a_function_that_only_throws_is_read(tmp_path: Path, mode) -> None:  # noqa: ANN001
    mode("ask")
    use = "import { f, j } from './lib';\nexport const u = () => f(1);\nexport const v = (n: number) => j(n);\n"
    plan = _plan(tmp_path, {"src/lib.ts": THROWS}, {"src/lib.ts": THROWS.replace("@", "c")}, {"src/use.ts": use},
                 on_main=True)
    assert [ix.target.split("#")[1] for ix in plan.interactions] == ["j"]


def test_values_that_repeat_themselves_do_not_take_forever(tmp_path: Path, mode) -> None:  # noqa: ANN001
    mode("ask")
    nest = "[k, @]"
    for _ in range(40):
        nest = f"d({nest})"
    wide = "const f0 = (x: any): any => [x, x, x, x, x, x];\n" + "".join(
        f"const f{i} = (x: any): any => f{i - 1}([x, x, x, x, x, x]);\n" for i in range(1, 10))
    cases: dict[str, tuple[str, ...]] = {
        "double": (f"const d = (x: any): any => [x, x];\nexport const f = (k: any): any => {nest};\n", "1", "2"),
        "chain": (wide + "export const f = (k: any): any => f9([k, @]);\n", "1", "2"),
    }
    plan = _plan(tmp_path, _files(cases, 1), _files(cases, 2), _uses(cases), on_main=True)
    assert _met(plan) == set(cases)


@pytest.mark.parametrize("spec", ["./cfg.json", "@/cfg.json"])
def test_a_changed_json_file_is_seen(tmp_path: Path, mode, spec: str) -> None:  # noqa: ANN001
    mode("ask")
    lib = f"import cfg from '{spec}';\nexport const f = (k: string) => {{ %s }};\n"
    base = {"src/lib.ts": lib % "return k + cfg.size;", "src/cfg.json": '{"size": 10}\n'}
    left = {"src/lib.ts": lib % "const s = k + cfg.size; return s;", "src/cfg.json": '{"size": 20}\n'}
    plan = _plan(tmp_path, base, left, {"src/use.ts": CALL}, on_main=True)
    assert plan.interactions != ()


def test_a_rename_that_also_changes_the_value_does_not_clear(tmp_path: Path, mode) -> None:  # noqa: ANN001
    mode("ask")
    rows = ("import { formatDate } from './lib';\n\n\nexport function row(n: number) {\n  const day = formatDate(n);\n"
            "\n\n\n\n\n\n  const note = 'a';\n  return [day, note];\n}\n")
    plan = _plan(tmp_path, {"src/lib.ts": "export const formatDate = (n: number) => `d${n}`;\n", "src/list.ts": rows},
                 {"src/lib.ts": "export const showDate = (n: number) => `CHANGED${n * 2}`;\n",
                  "src/list.ts": rows.replace("formatDate", "showDate")},
                 {"src/list.ts": rows.replace("'a'", "'b'")}, on_main=True)
    assert plan.interactions != ()


def test_a_changed_symbol_the_values_do_not_reach_keeps_its_meeting(tmp_path: Path, mode,  # noqa: ANN001
                                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """The call graph sees f -> inner. If the value facts didn't, "no path" would prove nothing."""
    from rung.factory.values import ValueIndex
    mode("ask")
    real = ValueIndex.dependencies
    monkeypatch.setattr(ValueIndex, "dependencies",
                        lambda self, sid: frozenset(d for d in real(self, sid) if not d.endswith("#inner")))
    lib = "const inner = () => %d;\nexport const f = (k: string) => inner();\n"
    plan = _plan(tmp_path, {"src/lib.ts": lib % 1}, {"src/lib.ts": lib % 2}, {"src/use.ts": CALL}, on_main=True)
    assert plan.interactions != ()
