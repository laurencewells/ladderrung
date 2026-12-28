"""An empty answer from rust-analyzer is not proof that a call goes nowhere.

It answers with nothing both for a function outside the repository and when it has no answer yet. A plain `f(..)` whose
own module defines `f` can only mean that function, so there an empty answer is asked again and, if it stays empty, the
call is unsure. It is never dropped, and never held: the code may be switched off by a `cfg`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest

from rung.factory.adapters.rust_analyzer_lsp import RustAnalyzerSession
from tests.factory.test_rust_contracts import (
    _BASE_FILES,
    _STATUS_RS,
    _branch,
    _hard,
    _helper_chain_client,
    _init_repo,
    _pair,
    _plan,
    _rust_toolchain_mark,
)

pytestmark = [_rust_toolchain_mark(), pytest.mark.slow]

_Query = tuple[str, int, int]


def _silence(mp: pytest.MonkeyPatch, rel: str, *, rounds: int | None) -> list[int]:
    """Empty every answer for `rel`, in the first `rounds` batches that ask about it (None: in all of them)."""
    real: Callable[..., list[list[_Query]]] = RustAnalyzerSession.definitions_many
    batches: list[int] = []

    def silent(self: RustAnalyzerSession, queries: Sequence[_Query]) -> list[list[_Query]]:
        answers = real(self, queries)
        if not any(q[0] == rel for q in queries):
            return answers
        batches.append(len(queries))
        if rounds is not None and len(batches) > rounds:
            return answers
        return [[] if q[0] == rel else a for q, a in zip(queries, answers, strict=True)]

    mp.setattr(RustAnalyzerSession, "definitions_many", silent)
    return batches


def _route_repo(tmp_path: Path) -> Path:
    root, base = _init_repo(tmp_path, _BASE_FILES)
    moved = _STATUS_RS.replace('.route("/status",', '.route("/status/health",')
    _branch(root, base, "work/a", {"src/routes/status.rs": moved}, 1_700_000_100)
    _branch(root, base, "work/b", {"src/client_b.rs": _helper_chain_client("/status", 2)}, 1_700_000_200)
    return root


@pytest.fixture(autouse=True)
def _own_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))


def test_a_helper_call_with_no_answer_is_unsure_not_silent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _route_repo(tmp_path)
    _silence(monkeypatch, "src/client_b.rs", rounds=None)
    ixs = _pair(_plan(root, ["work/a", "work/b"]), "work/a", "work/b")
    assert any(ix.kind == "uncertain" and "dynamic_route_read" in ix.detail for ix in ixs), ixs
    assert _hard(ixs) == []


def test_an_answer_that_comes_late_is_asked_for_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _route_repo(tmp_path)
    batches = _silence(monkeypatch, "src/client_b.rs", rounds=1)
    ixs = _pair(_plan(root, ["work/a", "work/b"]), "work/a", "work/b")
    assert any(ix.kind == "contract" and "GET/status" in ix.target for ix in ixs), ixs
    assert len(batches) > 1


_LIB = "pub mod calc;\n"
_CALC = "pub fn twice(n: u32) -> u32 {\n    n * 2\n}\n\npub fn gap() -> u32 {\n    1\n}\n"


@pytest.mark.parametrize("silent", [False, True])
def test_an_ordinary_call_with_no_answer_is_unsure_not_dropped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, silent: bool
) -> None:
    root, base = _init_repo(tmp_path, {"src/lib.rs": _LIB, "src/calc.rs": _CALC})
    changed = _CALC.replace("twice(n: u32)", "twice(n: u32, by: u32)").replace("n * 2", "n * by")
    _branch(root, base, "work/a", {"src/calc.rs": changed}, 1_700_000_100)
    caller = "\npub fn four() -> u32 {\n    twice(2)\n}\n"
    _branch(root, base, "work/b", {"src/calc.rs": _CALC + caller}, 1_700_000_200)
    if silent:
        _silence(monkeypatch, "src/calc.rs", rounds=None)
    ixs = _pair(_plan(root, ["work/a", "work/b"]), "work/a", "work/b")
    if silent:
        assert any(ix.kind == "uncertain" and "twice" in ix.target for ix in ixs), ixs
        assert _hard(ixs) == []
    else:
        assert any(ix.kind == "interface" and "twice" in ix.target for ix in ixs), ixs


_SCOPES = """
use axum::routing::get;

fn own() {}
fn twin() {}
#[cfg(unix)]
fn split() {}
#[cfg(windows)]
fn split() {}

fn uses(param: fn()) {
    own();
    get();
    crate::other::own();
    param();
    split();
    let twin = || ();
    twin();
}

fn nested() {
    fn own() {}
    own();
}

struct S;
impl S {
    fn method(&self) {
        own();
        self.own();
    }
}

mod inner {
    fn deep() {}
    fn uses() {
        own();
        deep();
    }
}
"""


def test_only_a_plain_call_to_a_function_of_the_same_module_is_certain() -> None:
    from rung.factory.adapters import rust
    from rung.factory.adapters.rust_contracts import same_module_fn

    pf: Any = rust._parse_rust_file("src/x.rs", _SCOPES.encode(), rust._load_rust_parser())
    found = {
        (site.source_id.split("#")[-1], fn_id.split("#")[-1])
        for site in pf.query_sites
        if (fn_id := same_module_fn(pf, site.pos0)) is not None
    }
    assert found == {("uses", "own"), ("S.method", "own"), ("inner.uses", "inner.deep")}
