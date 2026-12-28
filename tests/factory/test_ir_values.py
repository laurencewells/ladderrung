"""Value facts in the typed IR: what a symbol produces, and what a reference passes and reads."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

import pytest

from rung.factory.ir import (
    SCHEMA_VERSION,
    CommitGraph,
    FileFacts,
    Reference,
    Span,
    ValueExpr,
    ValueFact,
    commit_graph_from_dict,
    to_dict,
)

_SPAN = Span("src/a.ts", 1, 1, 1, 9)
_REF = Reference(
    source_id="ts:src/a.ts#use", target_id="ts:src/a.ts#f", kind="call", span=_SPAN, explicit_args=("id",),
    defaulted_args=("limit",), confidence="exact", scope="src/a.ts", detail="f(1)", arity=1,
)
_FACT = ValueFact(
    owner_id="ts:src/a.ts#f",
    output="return",
    expr=ValueExpr(
        "obj",
        keys=("items", "total"),
        args=(
            ValueExpr("call", "ts:src/b.ts#g", (ValueExpr("param", "id"),), ("id",)),
            ValueExpr("opaque", "sha256:ab", (ValueExpr("ref", "ts:src/b.ts#LIMIT"),), ("src/a.ts:4: for loop",)),
        ),
    ),
)


def _graph(ref: Reference, values: tuple[ValueFact, ...] = (_FACT,)) -> CommitGraph:
    facts = FileFacts(path="src/a.ts", blob_sha="b", symbols=(), references=(ref,), contracts=(), uncertainties=(),
                      values=values)
    return CommitGraph(commit_sha="c", env_hash="e", adapter="ts", schema_version=SCHEMA_VERSION,
                       files={"src/a.ts": facts})


def _round_trip(graph: CommitGraph) -> CommitGraph:
    return commit_graph_from_dict(json.loads(json.dumps(to_dict(graph))))


def test_schema_is_four() -> None:
    assert SCHEMA_VERSION == 4


def test_value_facts_round_trip() -> None:
    graph = _graph(replace(_REF, args=(("id", ValueExpr("const", "num:1")),), uses=("data", "meta.total"),
                           value_only=True))
    assert _round_trip(graph) == graph


@pytest.mark.parametrize("uses", [None, ()])
def test_uses_none_and_empty_stay_different(uses: tuple[str, ...] | None) -> None:
    assert _round_trip(_graph(replace(_REF, uses=uses))).files["src/a.ts"].references[0].uses == uses


def test_facts_without_values_still_parse() -> None:
    raw: dict[str, Any] = json.loads(json.dumps(to_dict(_graph(_REF, ()))))
    del raw["files"]["src/a.ts"]["values"]
    for key in ("args", "uses", "value_only"):
        del raw["files"]["src/a.ts"]["references"][0][key]
    assert commit_graph_from_dict(raw) == _graph(_REF, ())


def test_unknown_op_is_refused() -> None:
    raw = json.loads(json.dumps(to_dict(_graph(_REF, (replace(_FACT, expr=ValueExpr("const", "num:1")),)))))
    raw["files"]["src/a.ts"]["values"][0]["expr"][0] = "guess"
    with pytest.raises(ValueError, match="guess"):
        commit_graph_from_dict(raw)
