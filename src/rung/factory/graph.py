"""A dependency graph over one commit's compiler-resolved references, and indirect meetings between two branches.

Edges are the language tooling's `call` references with confidence `exact` or `candidate_set`: a source symbol runs a
target symbol. A `read` (a function passed as a value, such as a route handler being registered) is not an edge: it
does not run the target. An unresolved site is not an edge (it is already a scoped `Uncertainty`). Built from the IR
only, in pure Python, so the CLI runs it on any platform.

Indirect meetings start only from a function or method whose behaviour (body) changed. A type-level change is
carried along the chain by the compiler and met directly by the pair rules; a class's field changes are met field by
field. A dependent keeps one shortest path (to its nearest changed symbol), so a symbol reaching two changed symbols
is reported once per distinct target that B's calls reach through it.

A route that answers differently (2026-12-23) meets the same way at the other end of an HTTP call: one side changes
code a route's handler reaches (`Contract.handlers`; here a constant read by name counts as reached too), the other
newly reads that route, directly or through a call it adds that reaches code reading it. Never proof for a hold.

Known limits: TypeScript references carry no `candidate_set`, so a call through an interface reaches the interface
member, not an implementation whose body changed; a call inside a callback is attributed to its enclosing declared
symbol, which can add a path that never runs (serialization only, never a hold); default and signature changes are
not followed through chains (types are the compiler's).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from rung.factory.delta import counted_references, route_serves
from rung.factory.ir import CommitGraph, Contract, Delta, FileFacts, Interaction, Reference, Span, Symbol

EDGE_KINDS = frozenset({"call"})
BEHAVIOUR_KINDS = frozenset({"fn", "method"})
EDGE_CONFIDENCE = frozenset({"exact", "candidate_set"})
# How many symbols may sit between B's reference and A's changed symbol: 3 means B's code is up to 4 steps away.
MAX_STEPS = 3


@dataclass(frozen=True)
class DependencyGraph:
    """Target symbol id -> the symbols that rely on it directly."""

    callers: Mapping[str, frozenset[str]]

    @classmethod
    def from_commit(cls, graph: CommitGraph, *, value_reads: bool = False) -> DependencyGraph:
        """`value_reads`: a read of a constant by name (`Reference.value_only`) is an edge too."""
        acc: dict[str, set[str]] = defaultdict(set)
        for facts in graph.files.values():
            for ref in facts.references:
                if (
                    ref.target_id
                    and (ref.kind in EDGE_KINDS or (value_reads and ref.kind == "read" and ref.value_only))
                    and ref.confidence in EDGE_CONFIDENCE
                    and ref.source_id != ref.target_id
                ):
                    acc[ref.target_id].add(ref.source_id)
        return cls({target: frozenset(sources) for target, sources in acc.items()})

    def paths_to(self, targets: Iterable[str], max_steps: int = MAX_STEPS) -> dict[str, tuple[str, ...]]:
        """Each symbol reaching a target through 1..`max_steps` edges -> its shortest path, itself first and the
        target last (ties broken by id, so the result is deterministic). The targets themselves are not included."""
        paths: dict[str, tuple[str, ...]] = {t: (t,) for t in sorted(set(targets))}
        frontier = sorted(paths)
        for _ in range(max_steps):
            nxt: list[str] = []
            for node in frontier:
                for source in sorted(self.callers.get(node, ())):
                    if source not in paths:
                        paths[source] = (source, *paths[node])
                        nxt.append(source)
            frontier = nxt
        return {node: path for node, path in paths.items() if len(path) > 1}

    def dependents(self, ids: Iterable[str], max_steps: int = MAX_STEPS) -> dict[str, int]:
        """Each symbol relying on one of `ids` within `max_steps` -> its distance in edges."""
        return {node: len(path) - 1 for node, path in self.paths_to(ids, max_steps).items()}


@dataclass(frozen=True)
class Reach:
    """What reaches one branch's behaviour changes: each dependent's shortest path to a function or method whose body
    the branch changed (within `max_steps`), and the changed symbols' spans. Computed once per branch."""

    paths: Mapping[str, tuple[str, ...]]
    changed: Mapping[str, Span]

    @classmethod
    def of(cls, a: Delta, graph_a: DependencyGraph, max_steps: int = MAX_STEPS) -> Reach:
        changed = {new.id: new.span for _, new in a.body_changed if new.kind in BEHAVIOUR_KINDS}
        return cls(graph_a.paths_to(changed, max_steps) if changed else {}, changed)


def _span_key(span: Span) -> tuple[str, int, int]:
    return (span.file, span.line, span.col)


def indirect_meetings(a_ref: str, reach: Reach, b_ref: str, b: Delta) -> list[Interaction]:
    """B's calls reaching a function or method whose behaviour A changed, through 1..`MAX_STEPS` other symbols of
    A's head graph: one `uncertain` interaction per changed symbol B's code reaches (its shortest path in `path`).
    A direct call is the pair rules' business (behaviour), not this."""
    if not reach.paths:
        return []
    by_target: dict[str, list[tuple[tuple[str, ...], Reference]]] = defaultdict(list)
    for ref in counted_references(b):
        if ref.kind not in EDGE_KINDS:
            continue  # a read (a function passed as a value) does not run it
        path = reach.paths.get(ref.target_id or "")
        if path is not None:
            by_target[path[-1]].append(((ref.source_id, *path), ref))
    out: list[Interaction] = []
    for target in sorted(by_target):
        found = sorted(by_target[target], key=lambda item: (len(item[0]), item[0]))
        shortest = found[0][0]
        out.append(
            Interaction(
                left=a_ref,
                right=b_ref,
                kind="uncertain",
                target=target,
                detail=(
                    f"reaches what {a_ref} changed through {len(shortest) - 2} other symbol(s): "
                    + " -> ".join(shortest)
                ),
                left_spans=(reach.changed[target],),
                right_spans=tuple(sorted({ref.span for _, ref in found}, key=_span_key)),
                path=shortest,
            )
        )
    return out


# --- A route that answers differently ------------------------------------------------------------------------------


def route_target(c: Contract) -> str:
    """A route's interaction target, as the contract rule names it."""
    return f"{c.kind}:{c.owner_id}:{'/'.join(c.key_parts)}"


def _names_a_path(c: Contract) -> bool:
    """A read whose path has no literal segment (`GET **`) could be any route: it says nothing about which."""
    return any(part not in ("*", "**") for part in c.key_parts[1:])


def _changed_symbols(d: Delta) -> dict[str, Symbol]:
    """What a branch changed that can change an answer: a body, a default, or a signature (the new symbol)."""
    out: dict[str, Symbol] = {}
    for _, new in d.body_changed:
        out[new.id] = new
    for _, new, _ in d.defaults_changed:
        out[new.id] = new
    for _, new in d.interface_changed:
        out[new.id] = new
    return out


def _fingerprint(sym: Symbol) -> tuple[str, str, tuple[tuple[str, str], ...]]:
    return (sym.signature, sym.body_hash, sym.defaults)


def _within(inner: Span, outer: Span) -> bool:
    return inner.file == outer.file and (outer.line, outer.col) <= (inner.line, inner.col) and \
        (inner.end_line, inner.end_col) <= (outer.end_line, outer.end_col)


@dataclass(frozen=True)
class Answers:
    """The routes whose answer one branch's change can alter: each route target -> one define of it and the path from
    its handler to the nearest symbol the branch changed (the handler first). Computed once per branch.

    A handler whose span holds the registration itself is the declaration holding an inline handler (an MSW mock list
    holds many). For it only the registration's own code counts: its `body_hash` against the fork's define of the same
    route, and the calls and value reads inside its span. Without a hash, the holder's own change counts whole."""

    routes: Mapping[str, tuple[Contract, tuple[str, ...]]]
    changed: Mapping[str, Symbol]

    @classmethod
    def of(cls, a: Delta, fork: CommitGraph, head: CommitGraph, max_steps: int = MAX_STEPS) -> Answers:
        changed = _changed_symbols(a)
        if not changed:
            return cls({}, {})
        reach = DependencyGraph.from_commit(head, value_reads=True).paths_to(changed, max_steps)
        paths = {**reach, **{c: (c,) for c in changed}}
        # A route the branch adds had no answer before (one whose define only moved is removed somewhere, too).
        removed = {(c.owner_id, c.key_parts) for c in a.contracts_removed if c.kind == "route" and c.mode == "define"}
        new = {
            (c.owner_id, c.key_parts) for c in a.contracts_added if c.kind == "route" and c.mode == "define"
        } - removed
        before: dict[tuple[str, tuple[str, ...]], set[str]] = defaultdict(set)
        for facts in fork.files.values():
            for c in facts.contracts:
                if c.kind == "route" and c.mode == "define":
                    before[(c.owner_id, c.key_parts)].add(c.body_hash)
        spans = {sym.id: sym.span for facts in head.files.values() for sym in facts.symbols}
        uses: dict[str, list[Reference]] = defaultdict(list)
        for facts in head.files.values():
            for ref in facts.references:
                if ref.target_id and ref.confidence in EDGE_CONFIDENCE and \
                        (ref.kind in EDGE_KINDS or (ref.kind == "read" and ref.value_only)):
                    uses[ref.source_id].append(ref)

        def answered(c: Contract, handler: str) -> tuple[str, ...] | None:
            at = spans.get(handler)
            if at is None or not _within(c.span, at) or not c.body_hash:
                return paths.get(handler)
            if handler in changed and c.body_hash not in before[(c.owner_id, c.key_parts)]:
                return (handler,)
            inside = sorted(
                (paths[r.target_id] for r in uses.get(handler, ()) if _within(r.span, c.span)
                 and r.target_id in paths and len(paths[r.target_id]) <= max_steps),
                key=lambda p: (len(p), p),
            )
            return (handler, *inside[0]) if inside else None

        routes: dict[str, tuple[Contract, tuple[str, ...]]] = {}
        for path in sorted(head.files):
            for c in head.files[path].contracts:
                if c.kind != "route" or c.mode != "define" or (c.owner_id, c.key_parts) in new:
                    continue
                found = (answered(c, h) for h in c.handlers)
                reached = sorted((p for p in found if p is not None), key=lambda p: (len(p), p))
                if not reached:
                    continue
                target = route_target(c)
                if target not in routes or (len(reached[0]), reached[0]) < (len(routes[target][1]), routes[target][1]):
                    routes[target] = (c, reached[0])
        return cls(routes, changed)


def _holder(facts: FileFacts, span: Span) -> str | None:
    """The innermost symbol of a file whose span holds `span`: the code that makes a read."""
    def holds(s: Span) -> bool:
        return (s.line, s.col) <= (span.line, span.col) and (span.end_line, span.end_col) <= (s.end_line, s.end_col)

    inside = [sym for sym in facts.symbols if sym.span.file == span.file and holds(sym.span)]
    if not inside:
        return None
    inner = min(inside, key=lambda sym: (sym.span.end_line - sym.span.line, sym.span.end_col - sym.span.col, sym.id))
    return inner.id


@dataclass(frozen=True)
class Reads:
    """The route reads one branch newly makes: each with the place in that branch's code that makes it, and the path
    from that code to the symbol holding the read (empty for a read the branch wrote itself). Computed once per
    branch."""

    reads: tuple[tuple[Contract, Span, tuple[str, ...]], ...]
    symbols: Mapping[str, Symbol]

    @classmethod
    def of(cls, b: Delta, head: CommitGraph, max_steps: int = MAX_STEPS) -> Reads:
        def is_read(c: Contract) -> bool:
            return c.kind == "route" and c.mode == "read" and _names_a_path(c)

        none: tuple[str, ...] = ()
        out = [(c, c.span, none) for c in b.contracts_added if is_read(c)]
        calls = [r for r in b.refs_added if r.kind in EDGE_KINDS and r.target_id and r.confidence in EDGE_CONFIDENCE]
        symbols = {sym.id: sym for facts in head.files.values() for sym in facts.symbols}
        if calls:
            held: dict[str, list[Contract]] = defaultdict(list)
            for facts in head.files.values():
                for c in facts.contracts:
                    holder = _holder(facts, c.span) if is_read(c) else None
                    if holder is not None:
                        held[holder].append(c)
            callees: dict[str, set[str]] = defaultdict(set)
            for target, sources in DependencyGraph.from_commit(head).callers.items():
                for source in sources:
                    callees[source].add(target)
            for ref in calls:
                # Everything the called code reaches within `max_steps` calls, with its shortest path.
                assert ref.target_id is not None
                paths: dict[str, tuple[str, ...]] = {ref.target_id: (ref.target_id,)}
                frontier = [ref.target_id]
                for _ in range(max_steps):
                    nxt: list[str] = []
                    for node in frontier:
                        for callee in sorted(callees.get(node, ())):
                            if callee not in paths:
                                paths[callee] = (*paths[node], callee)
                                nxt.append(callee)
                    frontier = nxt
                for holder in sorted(paths):
                    out.extend((c, ref.span, (ref.source_id, *paths[holder])) for c in held.get(holder, ()))
        return cls(tuple(out), symbols)


def answer_meetings(a_ref: str, answers: Answers, b_ref: str, reads: Reads) -> list[Interaction]:
    """B's new reads of a route whose answer A's change can alter: one `behaviour` interaction per route (A on the
    left). Not when B's code already has the very symbol A changed, the same way."""
    out: list[Interaction] = []
    for target in sorted(answers.routes):
        define, a_path = answers.routes[target]
        changed = answers.changed[a_path[-1]]
        mine = reads.symbols.get(changed.id)
        if mine is not None and _fingerprint(mine) == _fingerprint(changed):
            continue
        found = sorted(
            ((span, b_path) for c, span, b_path in reads.reads if route_serves(define, c)),
            key=lambda item: (len(item[1]), _span_key(item[0]), item[1]),
        )
        if not found:
            continue
        b_path = found[0][1]
        route = f"{define.key_parts[0]} /{'/'.join(define.key_parts[1:])}"
        detail = f"{a_ref} changes what {route} answers: " + " -> ".join(a_path) + f"; {b_ref} reads it"
        if b_path:
            detail += " through " + " -> ".join(b_path)
        out.append(
            Interaction(
                left=a_ref,
                right=b_ref,
                kind="behaviour",
                target=target,
                detail=detail,
                left_spans=tuple(sorted({define.span, changed.span}, key=_span_key)),
                right_spans=tuple(sorted({span for span, _ in found}, key=_span_key)),
            )
        )
    return out


def route_meetings(a_ref: str, a: Delta, a_fork: CommitGraph, a_head: CommitGraph, b_ref: str, b: Delta,
                   b_head: CommitGraph) -> list[Interaction]:
    """`answer_meetings` from the deltas and graphs (one direction: A changes, B reads)."""
    return answer_meetings(a_ref, Answers.of(a, a_fork, a_head), b_ref, Reads.of(b, b_head))
