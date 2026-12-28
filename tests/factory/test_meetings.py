"""Meetings between two sides are settled by the values that flow through them (rung.factory.meetings)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from rung.factory import planner
from rung.factory.adapters.registry import CompositeAdapter
from rung.factory.ir import Interaction, WavePlan
from tests.factory.test_ts_compiler_check import _TSCONFIG, _commit, _git, _ts_lib  # noqa: F401

LIB = "src/lib.ts"


def _plan(tmp_path: Path, base: dict[str, str], left: dict[str, str], right: dict[str, str], *,
          on_main: bool = False, config: str = _TSCONFIG, stamp: str = "tsconfig.json") -> WavePlan:
    """Plan two branches of one base; with `on_main`, the left one has already landed."""
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(root)], check=True)
    _commit(root, {stamp: config, **base}, "base", 1_700_000_000)
    for i, (name, files) in enumerate((("work/left", left), ("work/right", right))):
        _git(root, "checkout", "-q", "-b", name, "main")
        gone = [f for f, text in files.items() if text == "<removed>"]
        for f in gone:
            _git(root, "rm", "-q", f)
        _commit(root, {f: t for f, t in files.items() if f not in gone}, name, 1_700_000_100 + i)
    _git(root, "checkout", "-q", "main")
    refs = ["work/left", "work/right"]
    if on_main:
        _git(root, "merge", "-q", "--ff-only", "work/left")
        refs = ["work/right"]
    with CompositeAdapter(root) as adapter:
        return planner.build_plan(root, base="main", refs=refs, adapter=adapter, value_changes="ask")


def _valued(plan: WavePlan) -> Interaction:
    found = [ix for ix in plan.interactions if ix.value is not None]
    assert len(found) == 1, plan.interactions
    return found[0]


def _parallel(plan: WavePlan) -> set[str]:
    return {r for w in plan.waves if w.mode == "parallel_batch" for r in w.refs}


CONSTS = "export const PAGE_SIZE = %d;\nexport const LIMITS = { page: %d, max: 9 };\n"
READ = "import { PAGE_SIZE } from './lib';\nexport const pages = (n: number) => n / PAGE_SIZE;\n"
READ_FIELD = "import { LIMITS } from './lib';\nexport const pages = (n: number) => n / LIMITS.page;\n"


@pytest.mark.parametrize("on_main", [True, False])
@pytest.mark.parametrize(("use", "target"), [(READ, "PAGE_SIZE"), (READ_FIELD, "LIMITS.page")])
def test_changed_constant_read_by_the_other_branch(tmp_path: Path, use: str, target: str, on_main: bool) -> None:
    plan = _plan(tmp_path, {LIB: CONSTS % (10, 10)}, {LIB: CONSTS % (25, 25)}, {"src/use.ts": use}, on_main=on_main)
    ix = _valued(plan)
    assert ix.value is not None
    assert (ix.kind, ix.target) == ("value", f"ts:{LIB}#{target}")
    assert (ix.value.old, ix.value.new, ix.value.known) == ("10", "25", True)
    assert ix.value.changed_by == ("main" if on_main else "work/left")
    assert ix.value.consumer_id == "ts:src/use.ts#pages"
    assert plan.held == () and "work/right" not in _parallel(plan)


def test_a_constant_that_did_not_change_is_clear(tmp_path: Path) -> None:
    plan = _plan(tmp_path, {LIB: CONSTS % (10, 10)}, {LIB: CONSTS % (10, 25)}, {"src/use.ts": READ})
    assert plan.interactions == () and _parallel(plan) == {"work/left", "work/right"}


def test_equal_refactor_clears(tmp_path: Path) -> None:
    plan = _plan(tmp_path, {LIB: "export const f = (id: string) => ['comments', id];\n"},
                 {LIB: "import { key } from './keys';\nexport const f = (id: string) => key(id);\n",
                  "src/keys.ts": "export const key = (id: string) => ['comments', id];\n"},
                 {"src/use.ts": "import { f } from './lib';\nexport const g = () => f('a');\n"})
    assert plan.interactions == () and _parallel(plan) == {"work/left", "work/right"}


def test_unused_field_clears(tmp_path: Path) -> None:
    lib = "export const f = (xs: string[]) => ({ items: xs, total: %s });\n"
    plan = _plan(tmp_path, {LIB: lib % "1"}, {LIB: lib % "2"},
                 {"src/use.ts": "import { f } from './lib';\nexport const g = () => f(['a']).items;\n"})
    assert plan.interactions == () and _parallel(plan) == {"work/left", "work/right"}


def test_a_changed_body_names_both_values(tmp_path: Path) -> None:
    lib = "export const f = (xs: string[]) => ({ items: xs, total: %s });\n"
    plan = _plan(tmp_path, {LIB: lib % "1"}, {LIB: lib % "2"},
                 {"src/use.ts": "import { f } from './lib';\nexport const g = () => f(['a']).total;\n"})
    ix = _valued(plan)
    assert ix.value is not None and ix.kind == "behaviour" and (ix.value.old, ix.value.new) == ("1", "2")


def test_unread_change_stays_unsure(tmp_path: Path) -> None:
    lib = ("export function f(xs: number[]) {\n  let n = 0;\n  for (const x of xs) {\n    n += x%s;\n  }\n"
           "  return n;\n}\n")
    plan = _plan(tmp_path, {LIB: lib % ""}, {LIB: lib % " * 2"},
                 {"src/use.ts": "import { f } from './lib';\nexport const g = () => f([1]);\n"})
    (ix,) = plan.interactions
    assert ix.value is None and ix.kind == "behaviour" and f"{LIB}:" in ix.detail
    assert _parallel(plan) == {"work/left"}


def test_both_directions(tmp_path: Path) -> None:
    """Main's new code reads the constant the branch changes."""
    plan = _plan(tmp_path, {LIB: CONSTS % (10, 10)}, {"src/use.ts": READ}, {LIB: CONSTS % (25, 25)}, on_main=True)
    ix = _valued(plan)
    assert ix.value is not None and ix.value.changed_by == "work/right"
    assert (ix.value.old, ix.value.new, ix.value.consumer_id) == ("10", "25", "ts:src/use.ts#pages")


def test_the_same_edit_on_both_sides_is_not_asked(tmp_path: Path) -> None:
    """The branch was written against the new value: a squash-merged parent, or a cherry-pick."""
    lib = "export const N: number = %d;\nexport const f = (k: number) => k + %d;\n"
    use = "import { N, f } from './lib';\nexport const g = () => N;\nexport const h = () => f(1);\n"
    edited = {LIB: lib % (2, 2)}
    plan = _plan(tmp_path, {LIB: lib % (1, 1)}, edited, {**edited, "src/use.ts": use}, on_main=True)
    assert [ix for ix in plan.interactions if ix.value is not None] == [] and plan.questions == ()


def test_the_same_value_from_different_edits_is_asked(tmp_path: Path) -> None:
    """Each side makes the sum 3 in its own way, so together they make it 4."""
    base = {"src/a.ts": "export const A: number = 1;\n", "src/b.ts": "export const B: number = 1;\n",
            LIB: "import { A } from './a';\nimport { B } from './b';\nexport const sum = () => A + B;\n"}
    plan = _plan(tmp_path, base, {"src/a.ts": "export const A: number = 2;\n"},
                 {"src/b.ts": "export const B: number = 2;\n",
                  "src/use.ts": "import { sum } from './lib';\nexport const g = () => sum();\n"}, on_main=True)
    assert _valued(plan).target == "ts:src/a.ts#A" and len(plan.questions) == 1


def test_path_beyond_three_calls(tmp_path: Path) -> None:
    chain = "".join(f"export const f{i} = () => f{i + 1}();\n" for i in range(5)) + "export const f5 = () => %d;\n"
    plan = _plan(tmp_path, {LIB: chain % 1}, {LIB: chain % 2},
                 {"src/use.ts": "import { f0 } from './lib';\nexport const g = () => f0();\n"})
    ix = _valued(plan)
    assert ix.value is not None
    assert ix.value.path == ("ts:src/use.ts#g", *(f"ts:{LIB}#f{i}" for i in range(6)))


def test_the_change_named_is_the_one_that_matters(tmp_path: Path) -> None:
    """Two things on the way changed; the nearer one is only a rewrite."""
    lib = "export const inner = () => %d;\nexport const f = () => %s;\n"
    plan = _plan(tmp_path, {LIB: lib % (1, "inner()")}, {LIB: lib % (2, "{ return inner(); }")},
                 {"src/use.ts": "import { f } from './lib';\nexport const g = () => f();\n"})
    ix = _valued(plan)
    assert ix.target == f"ts:{LIB}#inner"


RENAME_BASE = {LIB: "export const formatDate = (n: number) => `d${n}`;\n",
               "src/list.ts": "import { formatDate } from './lib';\n\n\nexport function row(n: number) {\n"
                              "  const day = formatDate(n);\n\n\n\n\n\n  const note = 'a';\n  return [day, note];\n}\n"}
RENAMED = {LIB: "export const showDate = (n: number) => `d${n}`;\n",
           "src/list.ts": RENAME_BASE["src/list.ts"].replace("formatDate", "showDate")}


def test_rename_carried_through_by_git_clears(tmp_path: Path) -> None:
    edited = {"src/list.ts": RENAME_BASE["src/list.ts"].replace("'a'", "'b'")}
    plan = _plan(tmp_path, RENAME_BASE, RENAMED, edited, on_main=True)
    assert plan.held == () and plan.interactions == ()


def test_leftover_use_of_a_removed_name_does_not(tmp_path: Path) -> None:
    edited = {"src/list.ts": RENAME_BASE["src/list.ts"].replace("  const note = 'a';", "  const note = formatDate(1);")}
    plan = _plan(tmp_path, RENAME_BASE, RENAMED, edited, on_main=True)
    assert plan.interactions != ()


def test_rendered_component_change_is_as_today(tmp_path: Path) -> None:
    box = "export const Box = ({ size = '%s' }: { size?: string }) => <p>{size}</p>;\n"
    plan = _plan(tmp_path, {"src/box.tsx": box % "sm"}, {"src/box.tsx": box % "lg"},
                 {"src/page.tsx": "import { Box } from './box';\nexport const Page = () => <Box />;\n"})
    assert all(ix.value is None for ix in plan.interactions) and plan.held == ()


def test_proven_holds_are_untouched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lib = "export const f = (n: %s) => n;\nexport const PAGE = %d;\n"
    args = ({LIB: lib % ("number", 1)}, {LIB: lib % ("string", 2)},
            {"src/use.ts": "import { f, PAGE } from './lib';\nexport const g = () => f(3) + PAGE;\n"})
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    settled = _plan(tmp_path / "a", *args, on_main=True)
    monkeypatch.setattr(planner, "settle", lambda *a, **k: list(a[5]))
    today = _plan(tmp_path / "b", *args, on_main=True)
    assert settled.held == ("work/right",)
    assert settled.repair_tickets == today.repair_tickets


def test_python_only_plan_is_unchanged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("tree_sitter")
    base = {"app/lib.py": "LIMIT = 1\n\n\ndef f(n: int = 1) -> int:\n    return n\n", "app/__init__.py": ""}
    left = {"app/lib.py": "LIMIT = 2\n\n\ndef f(n: int = 2) -> int:\n    return n + 0\n"}
    right = {"app/use.py": "from app.lib import LIMIT, f\n\n\ndef g() -> int:\n    return f() + LIMIT\n"}
    config, stamp = "[project]\nname = 'app'\nversion = '0'\n", "pyproject.toml"
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    settled = _plan(tmp_path / "a", base, left, right, config=config, stamp=stamp)
    monkeypatch.setattr(planner, "settle", lambda *a, **k: list(a[5]))
    today = _plan(tmp_path / "b", base, left, right, config=config, stamp=stamp)
    assert settled.interactions == today.interactions != ()


def test_a_rendered_const_component_is_as_today_too(tmp_path: Path) -> None:
    """A component made by a call (`forwardRef`, `memo`) is a constant, but rendering it reads no value either."""
    box = ("import { memo } from 'react';\n"
           "export const Box = memo(({ size }: { size?: string%s }) => <p>{size}%s</p>);\n"
           "export const Ui = { Box };\n")
    plan = _plan(tmp_path, {"src/box.tsx": box % ("", "")}, {"src/box.tsx": box % ("; hint?: string", "!")},
                 {"src/page.tsx": "import { Box, Ui } from './box';\nexport const Page = () => <Box />;\n"
                                  "export const Other = () => <Ui.Box>x</Ui.Box>;\n"})
    assert all(ix.value is None for ix in plan.interactions) and plan.held == ()


DEFAULT_LIB = "export default function formatDate(n: number) {\n  return `d${n}`;\n}\n"


@pytest.mark.parametrize("on_main", [True, False])
def test_a_removed_name_used_under_another_one_does_not_clear(tmp_path: Path, on_main: bool) -> None:
    """`import fmt from './lib'` never spells the removed name, so its absence proves nothing."""
    base = {LIB: DEFAULT_LIB, "src/list.ts": RENAME_BASE["src/list.ts"].replace("{ formatDate }", "fmt")
            .replace("formatDate(n)", "fmt(n)")}
    edited = {"src/list.ts": base["src/list.ts"].replace("'a'", "'b'")}
    plan = _plan(tmp_path, base, {LIB: "export const other = 1;\n"}, edited, on_main=on_main)
    assert plan.interactions != ()


def test_the_merged_code_is_not_compiled_again_for_a_removed_name(tmp_path: Path,
                                                                  monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    extract = CompositeAdapter.extract

    def counted(self: CompositeAdapter, root: Path, sha: str):  # noqa: ANN202
        seen.append(sha)
        return extract(self, root, sha)

    monkeypatch.setattr(CompositeAdapter, "extract", counted)
    edited = {"src/list.ts": RENAME_BASE["src/list.ts"].replace("'a'", "'b'")}
    assert _plan(tmp_path, RENAME_BASE, RENAMED, edited, on_main=True).interactions == ()
    assert len(seen) == 3  # the fork, main and the branch
