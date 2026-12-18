"""A dependency graph over one commit's compiler-resolved references, and indirect meetings between two branches.

Edges are the language tooling's `call` references with confidence `exact` or `candidate_set`: a source symbol runs a
target symbol. A `read` (a function passed as a value, such as a route handler being registered) is not an edge: it
does not run the target. An unresolved site is not an edge (it is already a scoped `Uncertainty`). Built from the IR
only, in pure Python, so the CLI runs it on any platform.

Indirect meetings start only from a function or method whose behaviour (body) changed. A type-level change is
carried along the chain by the compiler and met directly by the pair rules; a class's field changes are met field by
field. A dependent keeps one shortest path (to its nearest changed symbol), so a symbol reaching two changed symbols
is reported once per distinct target that B's calls reach through it.

Known limits: TypeScript references carry no `candidate_set`, so a call through an interface reaches the interface
member, not an implementation whose body changed; a call inside a callback is attributed to its enclosing declared
symbol, which can add a path that never runs (serialization only, never a hold); default and signature changes are
not followed through chains (types are the compiler's).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from rung.factory.delta import counted_references
from rung.factory.ir import CommitGraph, Delta, Interaction, Reference, Span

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
    def from_commit(cls, graph: CommitGraph) -> DependencyGraph:
        acc: dict[str, set[str]] = defaultdict(set)
        for facts in graph.files.values():
            for ref in facts.references:
                if (
                    ref.target_id
                    and ref.kind in EDGE_KINDS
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
