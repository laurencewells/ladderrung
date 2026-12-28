"""KxK semantic wave planner with stale-main detection and N-way merge checks."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence, Set
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from rung.factory.adapters import SemanticAdapter
from rung.factory.cache import GraphCache
from rung.factory.canon import enc, sha, truncate
from rung.factory.delta import compare_deltas, compute_delta
from rung.factory.git_ops import (
    BranchRef,
    changed_lines,
    changed_paths,
    discover_branches,
    merge_base,
    read_blobs,
    speculative_merge,
)
from rung.factory.graph import Answers, DependencyGraph, Reach, Reads, answer_meetings, indirect_meetings
from rung.factory.ir import (
    CommitGraph,
    Delta,
    Interaction,
    InteractionKind,
    Question,
    RepairTicket,
    Span,
    Wave,
    WavePlan,
)
from rung.factory.meetings import Shift, question, settle
from rung.factory.values import ValueIndex

# What to do about a value that changed between main and a branch that relies on it: ask the branch's agent, hold it
# when both values are known (ask otherwise), or only verify it on its own, with a note that says how it changed.
# `off` doesn't look at values at all: a changed body is a meeting even when it gives the same value.
ValueMode = Literal["ask", "strict", "note", "off"]

# Kinds that are proof for a hold. `behaviour` (a function's body changed and the other side calls it) is not: in
# the 2026-12-17 replays of 104 real factory attempts it held 2 real clashes and 2 harmless merges (policy (b),
# Policy 2026-12-17: a hold must be certain). It still meets, so the pair goes to serialized verification.
PROVEN_KINDS: frozenset[InteractionKind] = frozenset({"text_conflict", "interface", "contract"})
# Meetings that send a pair to serialized verification, named in the gate's note. Never proof (policy, 2026-12-19:
# "false holds are the enemy, cannot have any"; "uncertain is ok"):
# - `interface_unconfirmed` (an interface change the merged program still type-checks against): right 4 times in 5
#   in the 2026-12-18 replays.
# - `default` (a default changed that the other side relies on): the consumer's behaviour changes, but in the
#   2026-12-19 census no stop resting on a default alone was a real clash in the blind tasks (0 of 5 across four
#   replays and Run G live; 5 were false holds). Planted default pairs still break; they are now verified on
#   their own instead of held.
SERIALIZED_KINDS: frozenset[InteractionKind] = frozenset(
    {"uncertain", "behaviour", "interface_unconfirmed", "default", "value"}
)

_TICKET_DIAGNOSTICS_CAP = 4000
# TypeScript diagnostics that say the analysis environment couldn't resolve something (a module, a declaration file,
# a type package), not that the two branches disagree. They never confirm a hold (Run G live, 2026-12-18, seq 56:
# TS2307 "Cannot find module 'react-router'" held a safe attempt).
_ENVIRONMENT_DIAGNOSTICS: frozenset[str] = frozenset({"2307", "2792", "7016", "2688"})


def _confirms_a_hold(diagnostic: Mapping[str, Any]) -> bool:
    return str(diagnostic.get("code")) not in _ENVIRONMENT_DIAGNOSTICS


class _InterfaceChecker:
    """Confirms `interface` interactions by type-checking the speculative merge (adapters with `typecheck`).

    The whole program is checked, on the merge, on the base and on each side's own head. A diagnostic is new when
    the merge has more of it (same file, code and message) than the base and than each side alone: it comes from
    combining the two, not from either branch by itself. (A side's own errors, such as missing type packages in a
    file it adds, are left to that side's own CI: they don't confirm the hold.) Any new diagnostic anywhere keeps
    every `interface` interaction of the pair, and the RepairTicket carries the
    diagnostics. With none, an `interface` interaction whose files were all checked becomes `interface_unconfirmed`
    ("type-checks after merge"): serialized verification, never a hold. Unchecked files leave it as is.
    """

    def __init__(self, root: Path, adapter: SemanticAdapter, base_sha: str) -> None:
        self._root = root
        self._base_sha = base_sha
        fn = getattr(adapter, "typecheck", None)
        self._fn: Callable[..., dict[str, list[dict[str, Any]]]] | None = fn if callable(fn) else None
        self._memo: dict[str, dict[str, list[dict[str, Any]]]] = {}

    def _check(self, commit_sha: str) -> dict[str, list[dict[str, Any]]]:
        if commit_sha not in self._memo:
            assert self._fn is not None
            self._memo[commit_sha] = self._fn(self._root, commit_sha, None)
        return self._memo[commit_sha]

    @staticmethod
    def _key(f: str, d: dict[str, Any]) -> tuple[str, str, str]:
        return (f, str(d.get("code")), " ".join(str(d.get("message")).split()))

    @property
    def active(self) -> bool:
        return self._fn is not None

    def confirm(
        self, candidate: str | None, side_shas: Sequence[str], ixs: list[Interaction]
    ) -> tuple[list[Interaction], str | None]:
        iface = [ix for ix in ixs if ix.kind == "interface"]
        if not iface or candidate is None or self._fn is None:
            return ixs, None
        merged = self._check(candidate)
        if not merged:
            return ixs, None
        base_counts: Counter[tuple[str, str, str]] = Counter()
        for sha_ in {self._base_sha, *side_shas}:
            counts = Counter(self._key(f, d) for f, ds in self._check(sha_).items() for d in ds)
            for k, n in counts.items():
                base_counts[k] = max(base_counts[k], n)
        new: list[tuple[str, dict[str, Any]]] = []
        for f in sorted(merged):
            for d in merged[f]:
                k = self._key(f, d)
                if base_counts[k] > 0:
                    base_counts[k] -= 1
                else:
                    new.append((f, d))
        # Only a new error that isn't the environment's confirms a hold; once one does, the ticket shows them all.
        if any(_confirms_a_hold(d) for _, d in new):
            lines = sorted(
                {f"{f}:{d.get('line')}:{d.get('col')} TS{d.get('code')}: {self._key(f, d)[2]}" for f, d in new}
            )
            return ixs, truncate("\n".join(lines), _TICKET_DIAGNOSTICS_CAP)
        out: list[Interaction] = []
        for ix in ixs:
            ix_files = {sp.file for sp in (*ix.left_spans, *ix.right_spans)}
            if ix.kind == "interface" and ix_files <= merged.keys():
                out.append(replace(ix, kind="interface_unconfirmed", detail=f"type-checks after merge: {ix.detail}"))
            else:
                out.append(ix)
        return out, None


def _interaction_sort_key(ix: Interaction) -> tuple[str, str, str, str]:
    return (ix.kind, ix.target, ix.left, ix.right)


def _pair_key(a: str, b: str) -> frozenset[str]:
    return frozenset((a, b))


def _encode_span(tag: str, span: Span) -> bytes:
    return enc(tag, span.file, str(span.line), str(span.col), str(span.end_line), str(span.end_col))


def _compute_plan_hash(
    *,
    base_ref: str,
    base_sha: str,
    env_hash: str,
    mrs: Sequence[tuple[str, str]],
    waves: Sequence[Wave],
    held: Sequence[str],
    interactions: Sequence[Interaction],
    repair_tickets: Sequence[RepairTicket],
    questions: Sequence[Question] = (),
    value_notes: Sequence[Question] = (),
) -> str:
    chunks: list[bytes] = [enc("plan/1", base_ref, base_sha, env_hash)]
    for ref_name, ref_sha in sorted(mrs):
        chunks.append(enc("mr", ref_name, ref_sha))
    for wave in waves:
        chunks.append(enc("wave", str(wave.index), wave.mode, *wave.refs))
    for ref_name in held:
        chunks.append(enc("held", ref_name))
    for ix in interactions:
        chunks.append(
            enc(
                "ix",
                ix.left,
                ix.right,
                ix.kind,
                ix.target,
                ix.detail,
                str(len(ix.left_spans)),
                str(len(ix.right_spans)),
            )
        )
        for sp in ix.left_spans:
            chunks.append(_encode_span("ix-l", sp))
        for sp in ix.right_spans:
            chunks.append(_encode_span("ix-r", sp))
        if ix.path:  # only indirect meetings carry one, so every other plan hash is unchanged
            chunks.append(enc("ix-path", *ix.path))
        if ix.value is not None:
            chunks.append(enc("ix-value", ix.value.changed_by, ix.value.digest))
    for ticket in repair_tickets:
        chunks.append(enc("ticket", ticket.ref, ticket.base_sha, ticket.reason_kind, *ticket.blocked_by))
    for q in questions:
        chunks.append(enc("question", q.ref, q.id))
    for q in value_notes:
        chunks.append(enc("value-note", q.ref, q.id))
    return sha(b"".join(chunks))


def _paths_disjoint(a: set[str], b: set[str]) -> bool:
    """True when two sets of changed POSIX paths neither share a file nor have a file/dir prefix clash."""
    if not a or not b:
        return True
    if not a.isdisjoint(b):
        return False
    prefixes_a = {p.rsplit("/", i)[0] for p in a for i in range(1, p.count("/") + 1)}
    if not prefixes_a.isdisjoint(b):
        return False
    prefixes_b = {p.rsplit("/", i)[0] for p in b for i in range(1, p.count("/") + 1)}
    return prefixes_b.isdisjoint(a)


class _Routes:
    """Each side's changed route answers and new route reads, built once per delta (fork and head commit)."""

    def __init__(self, get_graph: Callable[[str], CommitGraph]) -> None:
        self._get_graph = get_graph
        self._answers: dict[tuple[str, str], Answers] = {}
        self._reads: dict[tuple[str, str], Reads] = {}

    def meet(self, left: tuple[str, Delta], right: tuple[str, Delta]) -> list[Interaction]:
        """A route one side's change answers differently, newly read by the other, in both directions."""
        out: list[Interaction] = []
        for (a_ref, a), (b_ref, b) in ((left, right), (right, left)):
            out.extend(answer_meetings(a_ref, self._answers_of(a), b_ref, self._reads_of(b)))
        return out

    def _answers_of(self, d: Delta) -> Answers:
        key = (d.fork_sha, d.head_sha)
        if key not in self._answers:
            self._answers[key] = Answers.of(d, self._get_graph(d.fork_sha), self._get_graph(d.head_sha))
        return self._answers[key]

    def _reads_of(self, d: Delta) -> Reads:
        key = (d.fork_sha, d.head_sha)
        if key not in self._reads:
            self._reads[key] = Reads.of(d, self._get_graph(d.head_sha))
        return self._reads[key]


class _Shifts:
    """Each side's change to the values, built once per pair of commits."""

    def __init__(self, get_graph: Callable[[str], CommitGraph]) -> None:
        self._get_graph = get_graph
        self._indexes: dict[str, ValueIndex] = {}
        self._shifts: dict[tuple[str, str], Shift] = {}

    def _index(self, commit_sha: str) -> ValueIndex:
        if commit_sha not in self._indexes:
            self._indexes[commit_sha] = ValueIndex.of(self._get_graph(commit_sha))
        return self._indexes[commit_sha]

    def of(self, delta: Delta) -> Shift:
        key = (delta.fork_sha, delta.head_sha)
        if key not in self._shifts:
            self._shifts[key] = Shift(self._index(delta.fork_sha), self._index(delta.head_sha))
        return self._shifts[key]

    def settle(
        self,
        left: tuple[str, Delta],
        right: tuple[str, Delta],
        met: Sequence[Interaction],
        root: Path,
        candidate: Callable[[], str | None],
        drop: bool,
    ) -> tuple[list[Interaction], list[Interaction]]:
        """Settle a pair's meetings in both directions. The second value is those that never decide placement (an
        indirect path, or a value no pair rule met), with `left` on their left. Without `drop`, none goes away."""
        def merged(paths: Sequence[str]) -> list[str] | None:
            sha_ = candidate()
            return None if sha_ is None else [
                blob.decode("utf-8", errors="replace") for blob in read_blobs(root, sha_, paths).values()
            ]

        for (a_ref, a), (b_ref, b) in ((left, right), (right, left)):
            met = settle(a_ref, a, self.of(a), b_ref, b, met, merged, drop, self.of(b).after)
        direct: list[Interaction] = []
        aside: list[Interaction] = []
        for ix in met:
            if not ix.path:
                direct.append(ix)
            elif ix.kind == "value" and ix.left == right[0]:
                aside.append(replace(ix, left=ix.right, right=ix.left, left_spans=ix.right_spans,
                                     right_spans=ix.left_spans))
            else:
                aside.append(ix)
        return direct, aside


def _evaluate_branches(
    root: Path,
    *,
    base: str,
    base_sha: str,
    branches: Sequence[BranchRef],
    get_graph: Callable[[str], CommitGraph],
    shifts: _Shifts,
    routes: _Routes,
    checker: _InterfaceChecker | None = None,
    mode_of: Callable[[str], ValueMode],
    accepted: Set[str],
) -> tuple[
    dict[str, Delta],
    dict[str, RepairTicket],
    dict[str, tuple[Question, ...]],
    set[str],
    list[Interaction],
    list[Interaction],
    dict[str, str],
    dict[str, set[str]],
]:
    """Compute per-branch deltas and check stale branches against changes on `base`. After the held branches come the
    questions of those with a changed value nobody accepted; the last values are indirect meetings with what main
    gained, per-branch fork SHAs, and per-branch changed path sets."""
    deltas_by_name: dict[str, Delta] = {}
    main_deltas_by_fork: dict[str, Delta] = {}
    main_changed_by_fork: dict[str, set[str]] = {}
    fork_by_name: dict[str, str] = {}
    changed_by_name: dict[str, set[str]] = {}
    held_tickets: dict[str, RepairTicket] = {}
    questions: dict[str, tuple[Question, ...]] = {}
    stale_uncertain: set[str] = set()
    indirect: list[Interaction] = []
    interactions: list[Interaction] = []
    base_graph: DependencyGraph | None = None
    main_reach: dict[str, Reach] = {}

    for b in branches:
        fork_sha = merge_base(root, base_sha, b.sha)
        b_changed = changed_paths(root, fork_sha, b.sha)
        fork_by_name[b.name] = fork_sha
        changed_by_name[b.name] = set(b_changed)
        b_delta = compute_delta(
            b.name,
            get_graph(fork_sha),
            get_graph(b.sha),
            b_changed,
            changed_lines=changed_lines(root, fork_sha, b.sha),
        )
        deltas_by_name[b.name] = b_delta

        if fork_sha == base_sha:
            continue

        main_delta = main_deltas_by_fork.get(fork_sha)
        if main_delta is None:
            m_changed = changed_paths(root, fork_sha, base_sha)
            main_changed_by_fork[fork_sha] = set(m_changed)
            main_delta = compute_delta(
                base,
                get_graph(fork_sha),
                get_graph(base_sha),
                m_changed,
                changed_lines=changed_lines(root, fork_sha, base_sha),
            )
            main_deltas_by_fork[fork_sha] = main_delta

        stale_ixs = compare_deltas(base, main_delta, b.name, b_delta)
        stale_ixs.extend(routes.meet((base, main_delta), (b.name, b_delta)))
        reached: list[Interaction] = []
        if not any(ix.kind in PROVEN_KINDS for ix in stale_ixs):
            # What main changed, reached by the branch's calls through other symbols. Kept out of the placement and
            # hold decisions entirely: only moved to serialized verification afterwards (`_route_indirect`).
            reach = main_reach.get(fork_sha)
            if reach is None:
                if base_graph is None:
                    base_graph = DependencyGraph.from_commit(get_graph(base_sha))
                reach = main_reach[fork_sha] = Reach.of(main_delta, base_graph)
            reached = indirect_meetings(base, reach, b.name, b_delta)
        needs_merge = (
            not _paths_disjoint(main_changed_by_fork[fork_sha], changed_by_name[b.name])
            or (checker is not None and checker.active and any(ix.kind == "interface" for ix in stale_ixs))
        )
        candidate: str | None = None
        if needs_merge:
            candidate, conflict = speculative_merge(root, base_sha, [b.sha])
            if candidate is None:
                stale_ixs.append(
                    Interaction(
                        left=base,
                        right=b.name,
                        kind="text_conflict",
                        target=b.name,
                        detail=conflict or "merge conflict with base",
                        left_spans=(),
                        right_spans=(),
                    )
                )

        diagnostics = None
        if checker is not None:
            stale_ixs, diagnostics = checker.confirm(candidate, (b.sha,), stale_ixs)
        if not any(ix.kind in PROVEN_KINDS for ix in stale_ixs):
            stale_ixs, reached = shifts.settle(
                (base, main_delta), (b.name, b_delta), [*stale_ixs, *reached], root,
                lambda c=candidate, s=b.sha: c or speculative_merge(root, base_sha, [s])[0],  # type: ignore[misc]
                mode_of(b.name) != "off",
            )
        indirect.extend(reached)

        mode = mode_of(b.name)
        valued = [ix for ix in (*stale_ixs, *reached) if ix.value is not None] if mode != "off" else []
        valued.sort(key=_interaction_sort_key)
        # A use that was there before is no proof for a hold (delta.counted_references), so it is only asked about.
        known = [ix for ix in valued if ix.value is not None and ix.value.known and ix.value.new_use]
        if mode == "strict" and known:
            interactions.extend(stale_ixs)
            held_tickets[b.name] = RepairTicket(
                ref=b.name, base_sha=base_sha, blocked_by=(base,), reason_kind=known[0].kind, interactions=tuple(known)
            )
            continue
        asked = [question(ix.value, base, b.name) for ix in valued if ix.value is not None]
        unanswered = {q.id: q for q in asked if q.id not in accepted}
        if unanswered:
            questions[b.name] = tuple(unanswered[i] for i in sorted(unanswered))

        if not stale_ixs:
            continue

        stale_ixs.sort(key=_interaction_sort_key)
        interactions.extend(stale_ixs)
        proven_stale = [ix for ix in stale_ixs if ix.kind in PROVEN_KINDS]
        if proven_stale:
            held_tickets[b.name] = RepairTicket(
                ref=b.name,
                base_sha=base_sha,
                blocked_by=(base,),
                reason_kind=proven_stale[0].kind,
                interactions=tuple(stale_ixs),
                diagnostics=diagnostics,
            )
        else:
            stale_uncertain.add(b.name)

    return (
        deltas_by_name,
        held_tickets,
        questions,
        stale_uncertain,
        interactions,
        indirect,
        fork_by_name,
        changed_by_name,
    )


def _collect_pair_interactions(
    root: Path,
    *,
    base_sha: str,
    active_branches: Sequence[BranchRef],
    deltas_by_name: dict[str, Delta],
    fork_by_name: dict[str, str],
    changed_by_name: dict[str, set[str]],
    get_graph: Callable[[str], CommitGraph],
    shifts: _Shifts,
    routes: _Routes,
    checker: _InterfaceChecker | None = None,
    mode_of: Callable[[str], ValueMode],
    pair_diagnostics: dict[frozenset[str], str] | None = None,
) -> tuple[dict[frozenset[str], tuple[Interaction, ...]], list[Interaction], list[Interaction]]:
    """Compute pairwise semantic and textual interactions across active branches. The last value is the indirect
    meetings between them (never part of a hold or of the placement)."""
    pair_interactions: dict[frozenset[str], tuple[Interaction, ...]] = {}
    all_pair_ixs: list[Interaction] = []
    reaches: dict[str, Reach] = {}
    indirect: list[Interaction] = []

    def reach_of(b: BranchRef, delta: Delta) -> Reach:
        if b.name not in reaches:
            reaches[b.name] = Reach.of(delta, DependencyGraph.from_commit(get_graph(b.sha)))
        return reaches[b.name]

    for i in range(len(active_branches)):
        b_i = active_branches[i]
        delta_i = deltas_by_name[b_i.name]
        for j in range(i + 1, len(active_branches)):
            b_j = active_branches[j]
            delta_j = deltas_by_name[b_j.name]
            ixs = compare_deltas(b_i.name, delta_i, b_j.name, delta_j)
            ixs.extend(routes.meet((b_i.name, delta_i), (b_j.name, delta_j)))
            reached: list[Interaction] = []
            if not any(ix.kind in PROVEN_KINDS for ix in ixs):
                reached = [
                    *indirect_meetings(b_i.name, reach_of(b_i, delta_i), b_j.name, delta_j),
                    *indirect_meetings(b_j.name, reach_of(b_j, delta_j), b_i.name, delta_i),
                ]
            needs_merge = (
                fork_by_name.get(b_i.name) != base_sha
                or fork_by_name.get(b_j.name) != base_sha
                or not _paths_disjoint(changed_by_name.get(b_i.name, set()), changed_by_name.get(b_j.name, set()))
                or (checker is not None and checker.active and any(ix.kind == "interface" for ix in ixs))
            )
            candidate: str | None = None
            if needs_merge:
                candidate, conflict = speculative_merge(root, base_sha, [b_i.sha, b_j.sha])
                if candidate is None:
                    ixs.append(
                        Interaction(
                            left=b_i.name,
                            right=b_j.name,
                            kind="text_conflict",
                            target=f"{b_i.name}+{b_j.name}",
                            detail=conflict or "textual merge conflict",
                            left_spans=(),
                            right_spans=(),
                        )
                    )
            if checker is not None:
                ixs, diagnostics = checker.confirm(candidate, (b_i.sha, b_j.sha), ixs)
                if diagnostics and pair_diagnostics is not None:
                    pair_diagnostics[_pair_key(b_i.name, b_j.name)] = diagnostics
            if not any(ix.kind in PROVEN_KINDS for ix in ixs):
                ixs, reached = shifts.settle(
                    (b_i.name, delta_i), (b_j.name, delta_j), [*ixs, *reached], root,
                    lambda c=candidate, s=(b_i.sha, b_j.sha): (  # type: ignore[misc]
                        c or speculative_merge(root, base_sha, s)[0]
                    ),
                    mode_of(b_i.name) != "off" or mode_of(b_j.name) != "off",
                )
            indirect.extend(reached)
            if ixs:
                ixs.sort(key=_interaction_sort_key)
                pair_interactions[_pair_key(b_i.name, b_j.name)] = tuple(ixs)
                all_pair_ixs.extend(ixs)

    return pair_interactions, all_pair_ixs, indirect


def _route_indirect(
    waves: list[Wave], stale_indirect: Sequence[Interaction], pair_indirect: Sequence[Interaction]
) -> list[Wave]:
    """Move branches that indirect meetings reach (`right`) out of the parallel wave into serialized verification,
    after placement and holds are decided, so these meetings never change who is held. Reaching what main gained
    always moves the branch; reaching another branch moves it only when both sit in the parallel wave."""
    if not waves or waves[0].mode != "parallel_batch":
        return waves
    batch = set(waves[0].refs)
    move = {ix.right for ix in stale_indirect if ix.right in batch}
    move |= {ix.right for ix in pair_indirect if ix.right in batch and ix.left in batch}
    if not move:
        return waves
    kept = tuple(r for r in waves[0].refs if r not in move)
    serial = next((w for w in waves if w.mode == "serialized_verify"), None)
    serial_refs = (*(serial.refs if serial else ()), *(r for r in waves[0].refs if r in move))
    out: list[Wave] = []
    if kept:
        out.append(Wave(index=1, refs=kept, mode="parallel_batch"))
    out.append(Wave(index=len(out) + 1, refs=serial_refs, mode="serialized_verify"))
    return out


def _schedule_waves(
    root: Path,
    *,
    base_sha: str,
    active_branches: Sequence[BranchRef],
    stale_uncertain: set[str],
    pair_interactions: dict[frozenset[str], tuple[Interaction, ...]],
    held_tickets: dict[str, RepairTicket],
    pair_diagnostics: dict[frozenset[str], str] | None = None,
) -> tuple[list[Wave], list[Interaction]]:
    """Greedily schedule parallel Wave 1 with N-way merge checks, then serialized Wave 2 and held."""
    wave1_refs: list[str] = []
    wave1_shas: list[str] = []
    placed: set[str] = set()
    extra_interactions: list[Interaction] = []

    for b in active_branches:
        if b.name in stale_uncertain:
            continue
        if any(pair_interactions.get(_pair_key(b.name, w_ref)) for w_ref in wave1_refs):
            continue
        if len(wave1_shas) >= 2:
            candidate, conflict = speculative_merge(root, base_sha, [*wave1_shas, b.sha])
            if candidate is None:
                batch_label = "+".join(wave1_refs)
                extra_interactions.append(
                    Interaction(
                        left=batch_label,
                        right=b.name,
                        kind="text_conflict",
                        target=f"{batch_label}+{b.name}",
                        detail=conflict or "N-way textual merge conflict",
                        left_spans=(),
                        right_spans=(),
                    )
                )
                continue
        wave1_refs.append(b.name)
        wave1_shas.append(b.sha)
        placed.add(b.name)

    waves: list[Wave] = []
    if wave1_refs:
        waves.append(Wave(index=1, refs=tuple(wave1_refs), mode="parallel_batch"))

    serialized_refs: list[str] = []
    for b in active_branches:
        if b.name in placed:
            continue
        proven_against_placed: list[Interaction] = []
        blockers: set[str] = set()
        for placed_ref in sorted(placed):
            ixs = pair_interactions.get(_pair_key(b.name, placed_ref), ())
            proven_ixs = [ix for ix in ixs if ix.kind in PROVEN_KINDS]
            if proven_ixs:
                blockers.add(placed_ref)
                proven_against_placed.extend(proven_ixs)

        if proven_against_placed:
            proven_against_placed.sort(key=_interaction_sort_key)
            diags = [
                (pair_diagnostics or {}).get(_pair_key(b.name, ref)) for ref in sorted(blockers)
            ]
            joined = "\n".join(d for d in diags if d)
            held_tickets[b.name] = RepairTicket(
                ref=b.name,
                base_sha=base_sha,
                blocked_by=tuple(sorted(blockers)),
                reason_kind=proven_against_placed[0].kind,
                interactions=tuple(proven_against_placed),
                diagnostics=truncate(joined, _TICKET_DIAGNOSTICS_CAP) if joined else None,
            )
        else:
            serialized_refs.append(b.name)
            placed.add(b.name)

    if serialized_refs:
        waves.append(Wave(index=len(waves) + 1, refs=tuple(serialized_refs), mode="serialized_verify"))

    return waves, extra_interactions


def build_plan(
    root: Path,
    *,
    base: str = "main",
    pattern: str | None = None,
    refs: Sequence[str] | None = None,
    adapter: SemanticAdapter,
    cache: GraphCache | None = None,
    value_changes: ValueMode = "off",
    value_refs: Set[str] | None = None,
    accepted: Set[str] = frozenset(),
) -> WavePlan:
    """Build a deterministic KxK `WavePlan` for open branches ahead of `base`.

    `value_changes` says what a changed value between `base` and a branch leads to; `value_refs` limits it to those
    branches (the others are as in `off`). A branch with a question whose id isn't in `accepted` is in no wave. In
    `note` nothing is asked: the branch is placed, and `value_notes` says what a question would have."""
    base_sha, branches = discover_branches(root, base=base, pattern=pattern, refs=refs)
    env_hash = adapter.env_hash(root, base_sha)

    if not branches:
        plan_hash = _compute_plan_hash(
            base_ref=base,
            base_sha=base_sha,
            env_hash=env_hash,
            mrs=(),
            waves=(),
            held=(),
            interactions=(),
            repair_tickets=(),
        )
        return WavePlan(
            base_ref=base,
            base_sha=base_sha,
            env_hash=env_hash,
            plan_hash=plan_hash,
            mrs=(),
            interactions=(),
            waves=(),
            held=(),
            repair_tickets=(),
        )

    mrs = tuple((b.name, b.sha) for b in branches)
    graphs_by_sha: dict[str, CommitGraph] = {}

    def get_graph(commit_sha: str) -> CommitGraph:
        cached = graphs_by_sha.get(commit_sha)
        if cached is not None:
            return cached
        if cache is not None:
            disk_cached = cache.get(commit_sha, env_hash)
            if disk_cached is not None:
                graphs_by_sha[commit_sha] = disk_cached
                return disk_cached
        extracted = adapter.extract(root, commit_sha)
        graphs_by_sha[commit_sha] = extracted
        if cache is not None:
            cache.put(extracted)
        return extracted

    def mode_of(name: str) -> ValueMode:
        return value_changes if value_refs is None or name in value_refs else "off"

    checker = _InterfaceChecker(root, adapter, base_sha)
    shifts = _Shifts(get_graph)
    routes = _Routes(get_graph)
    (
        deltas_by_name,
        held_tickets,
        questions_by_name,
        stale_uncertain,
        stale_ixs,
        stale_indirect,
        fork_by_name,
        changed_by_name,
    ) = _evaluate_branches(
        root,
        base=base,
        base_sha=base_sha,
        branches=branches,
        get_graph=get_graph,
        shifts=shifts,
        routes=routes,
        checker=checker,
        mode_of=mode_of,
        accepted=accepted,
    )

    active_branches = [b for b in branches if b.name not in held_tickets]
    pair_diagnostics: dict[frozenset[str], str] = {}
    pair_interactions, pair_ixs, pair_indirect = _collect_pair_interactions(
        root,
        base_sha=base_sha,
        active_branches=active_branches,
        deltas_by_name=deltas_by_name,
        fork_by_name=fork_by_name,
        changed_by_name=changed_by_name,
        get_graph=get_graph,
        shifts=shifts,
        routes=routes,
        checker=checker,
        mode_of=mode_of,
        pair_diagnostics=pair_diagnostics,
    )

    def schedule(names: Set[str]) -> tuple[list[Wave], list[Interaction], dict[str, RepairTicket]]:
        tickets: dict[str, RepairTicket] = {}
        placed, split = _schedule_waves(
            root,
            base_sha=base_sha,
            active_branches=[b for b in active_branches if b.name in names],
            stale_uncertain=stale_uncertain,
            pair_interactions=pair_interactions,
            held_tickets=tickets,
            pair_diagnostics=pair_diagnostics,
        )
        return placed, split, tickets

    active = {b.name for b in active_branches}
    waves, batch_split_ixs, pair_tickets = schedule(active)
    asked = {name for name in questions_by_name if mode_of(name) != "note"}
    if asked:
        # An asked branch is not about to land, so it holds nobody back. It is itself held as it would be without the
        # question, when work that can land blocks it.
        still_held = {n: t for n, t in pair_tickets.items() if n in asked and not set(t.blocked_by) <= asked}
        waves, batch_split_ixs, pair_tickets = schedule(active - asked)
        pair_tickets.update(still_held)
    held_tickets.update(pair_tickets)
    stated = [q for b in branches if b.name not in held_tickets for q in questions_by_name.get(b.name, ())]
    questions = tuple(q for q in stated if q.ref in asked)
    value_notes = tuple(q for q in stated if q.ref not in asked)
    waves = _route_indirect(waves, stale_indirect, pair_indirect)

    all_interactions = sorted(
        [*stale_ixs, *pair_ixs, *batch_split_ixs, *stale_indirect, *pair_indirect], key=_interaction_sort_key
    )
    held = tuple(b.name for b in branches if b.name in held_tickets)
    repair_tickets = tuple(held_tickets[name] for name in held)

    plan_hash = _compute_plan_hash(
        base_ref=base,
        base_sha=base_sha,
        env_hash=env_hash,
        mrs=mrs,
        waves=waves,
        held=held,
        interactions=all_interactions,
        repair_tickets=repair_tickets,
        questions=questions,
        value_notes=value_notes,
    )

    return WavePlan(
        base_ref=base,
        base_sha=base_sha,
        env_hash=env_hash,
        plan_hash=plan_hash,
        mrs=mrs,
        interactions=tuple(all_interactions),
        waves=tuple(waves),
        held=held,
        repair_tickets=repair_tickets,
        questions=questions,
        value_notes=value_notes,
    )
