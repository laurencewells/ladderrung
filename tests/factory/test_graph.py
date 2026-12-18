"""DependencyGraph over a commit's compiler-resolved references, and indirect meetings (2026-12-14-graph-routing)."""

from __future__ import annotations

from rung.factory.delta import compute_delta
from rung.factory.graph import DependencyGraph, Reach, indirect_meetings
from rung.factory.ir import SCHEMA_VERSION, CommitGraph, FileFacts, Interaction, Reference, Span, Symbol

LIB = "src/lib.ts"
APP = "src/app.ts"


def _span(file: str, line: int = 1) -> Span:
    return Span(file=file, line=line, col=1, end_line=line, end_col=9)


def _sym(name: str, file: str, body: str = "b0", line: int = 1) -> Symbol:
    return Symbol(id=f"ts:{file}#{name}", kind="fn", name=name, span=_span(file, line), signature="() => void",
                  defaults=(), body_hash=body, exports=(name,))


def _call(src: str, dst: str, file: str, line: int, confidence: str = "exact") -> Reference:
    return Reference(source_id=f"ts:{file}#{src}", target_id=f"ts:{LIB}#{dst}", kind="call", span=_span(file, line),
                     explicit_args=(), defaulted_args=(), confidence=confidence, scope=file,  # type: ignore[arg-type]
                     detail=f"{dst}()")


def _graph(sha: str, files: dict[str, FileFacts]) -> CommitGraph:
    return CommitGraph(commit_sha=sha, env_hash="sha256:e", adapter="ts", schema_version=SCHEMA_VERSION, files=files)


# lib.ts: z -> y -> x (z calls y, y calls x)
_LIB_REFS = (_call("z", "y", LIB, 5), _call("y", "x", LIB, 3))


def _lib(x_body: str) -> FileFacts:
    return FileFacts(LIB, f"l-{x_body}", (_sym("x", LIB, x_body, 2), _sym("y", LIB, line=3), _sym("z", LIB, line=5)),
                     _LIB_REFS, (), ())


def test_paths_and_dependents_follow_exact_edges_only() -> None:
    unknown = _call("w", "z", LIB, 7, confidence="unknown")
    g = DependencyGraph.from_commit(_graph("h", {LIB: FileFacts(LIB, "l", (), (*_LIB_REFS, unknown), (), ())}))
    x, y, z = (f"ts:{LIB}#{n}" for n in "xyz")
    assert g.dependents({x}, max_steps=3) == {y: 1, z: 2}
    assert g.paths_to({x}, max_steps=3)[z] == (z, y, x)
    assert f"ts:{LIB}#w" not in g.dependents({x}, max_steps=3)


def test_behaviour_change_three_steps_away_is_an_uncertain_meeting_with_its_path() -> None:
    fork = _graph("f", {LIB: _lib("b0"), APP: FileFacts(APP, "a0", (), (), (), ())})
    head_a = _graph("a", {LIB: _lib("b1")})  # A changes x's body
    head_b = _graph("b", {APP: FileFacts(APP, "a1", (_sym("show", APP),), (_call("show", "z", APP, 4),), (), ())})
    da = compute_delta("main", fork, head_a, [LIB])
    db = compute_delta("work/b", fork, head_b, [APP])
    ixs = indirect_meetings("main", Reach.of(da, DependencyGraph.from_commit(head_a)), "work/b", db)
    assert [(i.kind, i.target) for i in ixs] == [("uncertain", f"ts:{LIB}#x")]
    assert f"ts:{APP}#show -> ts:{LIB}#z -> ts:{LIB}#y -> ts:{LIB}#x" in ixs[0].detail
    assert [s.file for s in ixs[0].right_spans] == [APP]
    assert ixs[0].path == (f"ts:{APP}#show", f"ts:{LIB}#z", f"ts:{LIB}#y", f"ts:{LIB}#x")


def test_no_meeting_without_a_path_or_for_a_direct_reference() -> None:
    fork = _graph("f", {LIB: _lib("b0"), APP: FileFacts(APP, "a0", (), (), (), ())})
    head_a = _graph("a", {LIB: _lib("b1")})
    da = compute_delta("main", fork, head_a, [LIB])
    reach = Reach.of(da, DependencyGraph.from_commit(head_a))
    unrelated = _graph("b", {APP: FileFacts(APP, "a1", (_sym("show", APP),), (), (), ())})
    assert indirect_meetings("main", reach, "work/b", compute_delta("work/b", fork, unrelated, [APP])) == []
    direct = _graph("b", {APP: FileFacts(APP, "a1", (_sym("show", APP),), (_call("show", "x", APP, 4),), (), ())})
    # One hop is the pair rules' (behaviour), not an indirect meeting.
    assert indirect_meetings("main", reach, "work/b", compute_delta("work/b", fork, direct, [APP])) == []


def test_a_function_passed_as_a_value_does_not_start_a_meeting() -> None:
    # Review gate 1, item 2: registering a handler (a read) does not run it.
    fork = _graph("f", {LIB: _lib("b0"), APP: FileFacts(APP, "a0", (), (), (), ())})
    head_a = _graph("a", {LIB: _lib("b1")})
    da = compute_delta("main", fork, head_a, [LIB])
    reach = Reach.of(da, DependencyGraph.from_commit(head_a))
    read = Reference(source_id=f"ts:{APP}#setup", target_id=f"ts:{LIB}#z", kind="read", span=_span(APP, 4),
                     explicit_args=(), defaulted_args=(), confidence="exact", scope=APP, detail="z")
    head_b = _graph("b", {APP: FileFacts(APP, "a1", (_sym("setup", APP),), (read,), (), ())})
    assert indirect_meetings("main", reach, "work/b", compute_delta("work/b", fork, head_b, [APP])) == []


def test_routing_moves_branches_after_holds_are_decided() -> None:
    # Review gate 1, item 1: an indirect meeting only moves a parallel branch to serialized verification.
    from rung.factory.ir import Wave
    from rung.factory.planner import _route_indirect

    def meet(left: str, right: str) -> Interaction:
        return Interaction(left=left, right=right, kind="uncertain", target="t", detail="d", left_spans=(),
                           right_spans=(), path=("a", "b"))

    waves = [Wave(index=1, refs=("b0", "b1", "b2"), mode="parallel_batch"),
             Wave(index=2, refs=("b3",), mode="serialized_verify")]
    routed = _route_indirect(waves, [meet("main", "b1")], [meet("b0", "b2"), meet("b3", "b0"), meet("held", "b0")])
    assert [(w.mode, w.refs) for w in routed] == [("parallel_batch", ("b0",)),
                                                    ("serialized_verify", ("b3", "b1", "b2"))]
    assert _route_indirect(waves, [], []) == waves
