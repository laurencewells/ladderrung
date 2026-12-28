"""Settles the meetings between two sides with the values that flow through them.

The pair rules and the call graph say where one side's code touches what the other side changed. Here each such use is
worked out before and after that change (values.py):

- the same value either way, or a part nobody reads: the meeting is dropped (or, with `drop` off, left as it was);
- another value: the meeting says which (`Interaction.value`), and a use no rule met, such as a constant, gets a `value`
  meeting of its own;
- code that can't be read: the meeting stays as it is and names the place.

Only meetings that never hold are touched, and only where both ends have value facts. Everything else is as it was.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence, Set
from dataclasses import dataclass, field, replace
from functools import cached_property

from rung.factory.canon import enc, sha
from rung.factory.delta import UNCHANGED_REFERENCE, counted_references
from rung.factory.ir import Delta, Interaction, InteractionKind, Question, Reference, Span, ValueChange
from rung.factory.values import Changed, Equal, Unread, ValueIndex, Verdict, compare, evaluate, reaching

_SETTLED: frozenset[InteractionKind] = frozenset({"default", "behaviour", "interface_unconfirmed"})
_SPOTS_SHOWN = 3


@dataclass(frozen=True)
class Shift:
    """One side's change to the values of the code: the graphs before and after it. Built once per side."""

    before: ValueIndex
    after: ValueIndex
    _own: dict[str, bool] = field(default_factory=dict, repr=False, compare=False)
    _reach: dict[str, frozenset[str]] = field(default_factory=dict, repr=False, compare=False)

    @cached_property
    def changed(self) -> frozenset[str]:
        return self.before.changed(self.after)

    @cached_property
    def paths(self) -> dict[str, tuple[str, ...]]:
        """Each symbol a change reaches -> its shortest path to a changed symbol."""
        return reaching(self.after, self.changed)

    @cached_property
    def paths_to_different(self) -> dict[str, tuple[str, ...]]:
        """The same, only to symbols that differ by themselves, not by a rewrite or by what they call."""
        return reaching(self.after, {c for c in self.changed if self.differs(c)})

    def reads(self, sid: str | None, target: str) -> bool:
        """Whether the value facts lead from a symbol to another. If they don't, they say nothing about it."""
        if sid is None:
            return False
        if sid not in self._reach:
            seen, todo = {sid}, [sid]
            while todo:
                at = todo.pop()
                for dep in self.before.dependencies(at) | self.after.dependencies(at):
                    if dep not in seen:
                        seen.add(dep)
                        todo.append(dep)
            self._reach[sid] = frozenset(seen)
        return target in self._reach[sid]

    def made_in(self, other: ValueIndex, target: str) -> bool:
        """Whether `other` already has this very change to everything a symbol rests on, so it was written with it.
        The same value is not enough: two different edits can each give it, and together give another."""
        return all(
            self.after.fingerprint(c) == other.fingerprint(c) for c in self.changed if self.reads(target, c)
        )

    def differs(self, sid: str) -> bool:
        """Whether this symbol's own change alone makes another value, with all it relies on as it was before."""
        if sid not in self._own:
            old, new = self.before, self.after
            if sid not in old.facts or sid not in new.facts:
                self._own[sid] = False
            else:
                added = {s: f for s, f in new.facts.items() if s not in old.facts}
                symbols = {**new.symbols, **old.symbols}
                if sid in new.symbols:
                    symbols[sid] = new.symbols[sid]
                alone = ValueIndex(old.graph, {**old.facts, **added, sid: new.facts[sid]}, symbols, old.lines)
                spot = Span("", 0, 0, 0, 0)
                read = Reference("", sid, "read", spot, (), (), "exact", "", "")
                was, now = evaluate(read, old), evaluate(read, alone)
                self._own[sid] = was is not None and now is not None and compare(was, now) != Equal()
        return self._own[sid]


@dataclass(frozen=True)
class _Use:
    ref: Reference
    verdict: Verdict
    path: tuple[str, ...]  # the used symbol first, the changed one last


def _look(ref: Reference, shift: Shift, user: ValueIndex | None) -> _Use | None:
    """What the change does to one use, or None when either end has no value facts. `user` is the code that uses it."""
    target = ref.target_id
    if target is None or target not in shift.before.facts or target not in shift.after.facts:
        return None
    path = shift.paths.get(target)
    if path is None:
        return _Use(ref, Equal(), (target,))
    if user is not None and shift.made_in(user, target):
        return _Use(ref, Equal(), path)
    was, now = evaluate(ref, shift.before), evaluate(ref, shift.after)
    if was is None or now is None:
        return None
    verdict = compare(was, now)
    if isinstance(verdict, Changed):
        path = shift.paths_to_different.get(target, path)
    return _Use(ref, verdict, path)


def _value_change(uses: Sequence[_Use], a_ref: str, span: Callable[[str], Span], added: Set[Reference],
                  ) -> tuple[ValueChange, _Use]:
    """One change for every use of one changed symbol, told through the plainest of them, `added` ones first."""
    def plainness(use: _Use) -> tuple[bool, bool, int, str, str, int, int]:
        assert isinstance(use.verdict, Changed)
        span = use.ref.span
        known = use.verdict.known
        proof = known and use.ref in added
        return (not proof, not known, len(use.path), use.ref.source_id, span.file, span.line, span.col)

    first = min(uses, key=plainness)
    assert isinstance(first.verdict, Changed)
    parts = sorted({(u.ref.source_id, u.verdict.digest) for u in uses if isinstance(u.verdict, Changed)})
    return (
        ValueChange(
            old=first.verdict.old,
            new=first.verdict.new,
            known=first.verdict.known,
            consumer_id=first.ref.source_id,
            changed_id=first.path[-1],
            path=(first.ref.source_id, *first.path),
            changed_by=a_ref,
            digest=sha(enc("uses/1", *[p for part in parts for p in part])),
            changed_at=span(first.path[-1]),
            used_at=first.ref.span,
            new_use=first.ref in added,
        ),
        first,
    )


def short_name(symbol_id: str) -> str:
    """A symbol as a person writes it: its name, or its file for code outside any function."""
    file, _, name = symbol_id.partition("#")
    return name if name and name != "<module>" else file.split(":", 1)[-1]


def question(change: ValueChange, base: str, ref: str) -> Question:
    """What the agent behind `ref` is asked. The id has no line numbers, so moved code isn't asked about again."""
    who = "Main" if change.changed_by == base else "Your branch"
    how = "changed it" if change.known else "changed how it is worked out:"
    used, changed = change.used_at, short_name(change.changed_id)
    return Question(
        id="v1:" + sha(enc("question/1", change.changed_id, change.consumer_id, change.digest)).removeprefix("sha256:"),
        ref=ref,
        text=f"{short_name(change.consumer_id)} uses {changed} at {used.file}:{used.line}. "
             f"{who} {how} from {change.old} to {change.new}.",
        change=change,
    )


def _ids(symbols: Iterable[object]) -> set[str]:
    return {str(getattr(s, "id", "")) for s in symbols}


def _changed_ids(d: Delta) -> set[str]:
    return (
        _ids(new for _, new in d.interface_changed)
        | _ids(new for _, new, _ in d.defaults_changed)
        | _ids(new for _, new in d.body_changed)
    )


def _refs_in(index: ValueIndex, source: str) -> set[str]:
    ff = index.graph.files.get(source.split("#", 1)[0].split(":", 1)[-1])
    return {r.target_id for r in ff.references if r.source_id == source and r.target_id} if ff is not None else set()


def _replaced_alike(target: str, uses: Sequence[Reference], shift: Shift) -> bool:
    """Whether everything the other side newly put in the places that used a removed symbol is worth the same."""
    old = Reference("", target, "read", Span("", 0, 0, 0, 0), (), (), "exact", "", "")
    was = evaluate(old, shift.before)
    for source in {u.source_id for u in uses}:
        if was is None or target in _refs_in(shift.after, source) or \
                shift.before.fingerprint(source) != "missing" == shift.after.fingerprint(source):
            return False
        for new in _refs_in(shift.after, source) - _refs_in(shift.before, source):
            now = evaluate(replace(old, target_id=new), shift.after)
            if now is None or compare(was, now) != Equal():
                return False
    return True


def _gone(target: str, b: Delta, uses: Sequence[Reference], merged: Callable[[Sequence[str]], Sequence[str] | None],
          ) -> bool:
    """Whether a removed symbol's name is nowhere in B's files once both sides are merged. It proves the uses gone only
    when each of them spells the name: one through an alias or a default import can still be there."""
    word = re.compile(rf"(?<![\w$]){re.escape(target.split('#', 1)[-1].rsplit('.', 1)[-1])}(?![\w$])")
    if not uses or not all(word.search(r.detail) for r in uses):
        return False
    texts = merged(b.changed_files)
    return texts is not None and not any(word.search(text) for text in texts)


def settle(
    a_ref: str,
    a: Delta,
    shift: Shift,
    b_ref: str,
    b: Delta,
    met: Sequence[Interaction],
    merged: Callable[[Sequence[str]], Sequence[str] | None],
    drop: bool = True,
    user: ValueIndex | None = None,
) -> list[Interaction]:
    """Settle the meetings `met` where B uses what A changed (`shift` is A's change). Call it once for each direction.
    `merged` gives those files' text with both sides together (None: git can't merge them); it is only called for a
    symbol A removed. With `drop` off no meeting goes away: what is found out is only added. `user` is B's own code: a
    use of something B changed in the very same way isn't a changed value."""
    if not shift.after.facts or not shift.before.facts:
        return list(met)
    refs = [
        r for r in counted_references(b)
        if r.target_id is not None and r.kind in ("call", "read") and r.confidence in ("exact", "candidate_set")
    ]
    added = frozenset(b.refs_added)
    looked: dict[int, _Use | None] = {}

    def look(ref: Reference) -> _Use | None:
        if id(ref) not in looked:
            looked[id(ref)] = _look(ref, shift, user)
        return looked[id(ref)]

    # Every use whose value changed, by the symbol that changed it. A function passed on as a value isn't one (nothing
    # says it runs), nor is a rendered component (nothing in code reads what it renders).
    by_changed: dict[str, list[_Use]] = {}
    for ref in refs:
        if ref.target_id not in shift.paths or ref.rendered:
            continue
        if ref.kind == "read" and "value" not in shift.after.facts.get(ref.target_id or "", {}):
            continue
        use = look(ref)
        if use is not None and isinstance(use.verdict, Changed):
            by_changed.setdefault(use.path[-1], []).append(use)

    a_changed, a_removed = _changed_ids(a), _ids(a.symbols_removed)
    b_changed = _changed_ids(b) | _ids(b.symbols_removed)
    b_uncertain = {u.scope_symbol for u in b.new_uncertainties} | {u.scope_symbol for u in a.new_uncertainties}
    out: list[Interaction] = []
    for ix in met:
        unchanged_ref = ix.kind == "uncertain" and not ix.path and ix.detail.startswith(UNCHANGED_REFERENCE)
        if not (ix.kind in _SETTLED or unchanged_ref or (ix.kind == "uncertain" and ix.path)) or ix.value is not None:
            out.append(ix)
            continue
        spans = set(ix.right_spans if ix.right == b_ref else ix.left_spans)
        # The other side may meet the same symbol the other way round, or be unsure about it: then it stays.
        also_met = ix.target in b_changed or ix.target in b_uncertain
        if unchanged_ref and ix.target in a_removed:
            named = [r for r in counted_references(b) if r.target_id == ix.target]
            if not drop or also_met or ix.target not in shift.before.facts or \
                    not _replaced_alike(ix.target, named, shift) or not _gone(ix.target, b, named, merged):
                out.append(ix)
            continue
        if ix.target not in a_changed:
            out.append(ix)
            continue
        uses = [
            look(r) for r in refs if r.span in spans and (r.kind == "call" if ix.path else r.target_id == ix.target)
        ]
        found = [u for u in uses if u is not None]
        if not found or len(found) < len(uses):
            out.append(ix)
            continue
        mine = by_changed.get(ix.target)
        if mine and any(u in mine for u in found):
            change, _ = _value_change(mine, a_ref, shift.after.span, added)
            del by_changed[ix.target]
            out.append(replace(ix, value=change))
            continue
        spots = list(dict.fromkeys(s for u in found if isinstance(u.verdict, Unread) for s in u.verdict.spots))
        if spots:
            more = f" and {len(spots) - _SPOTS_SHOWN} more" if len(spots) > _SPOTS_SHOWN else ""
            unread = ", ".join(spots[:_SPOTS_SHOWN]) + more
            out.append(replace(ix, detail=f"{ix.detail}; can't tell because of {unread}"))
        elif not drop or also_met or not all(shift.reads(u.ref.target_id, ix.target) for u in found):
            out.append(ix)
        elif any(isinstance(u.verdict, Changed) and (u.ref.rendered or shift.differs(ix.target))
                             for u in found):
            out.append(ix)
    for target in sorted(by_changed):
        change, first = _value_change(by_changed[target], a_ref, shift.after.span, added)
        used = tuple(sorted({u.ref.span for u in by_changed[target]}, key=lambda s: (s.file, s.line, s.col, s.end_col)))
        out.append(
            Interaction(
                left=a_ref,
                right=b_ref,
                kind="value",
                target=target,
                detail=f"{a_ref} changed {target} from {change.old} to {change.new}",
                left_spans=(shift.after.span(target),),
                right_spans=(first.ref.span, *[s for s in used if s != first.ref.span]),
                path=change.path,
                value=change,
            )
        )
    return out
