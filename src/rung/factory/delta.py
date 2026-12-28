"""Pure per-MR semantic delta computation and KxK pair comparison."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence, Set
from dataclasses import dataclass, field, replace

from rung.factory.canon import normalize_posix_path
from rung.factory.ir import (
    CommitGraph,
    Contract,
    Delta,
    Interaction,
    InteractionKind,
    Reference,
    Span,
    Symbol,
    Uncertainty,
)


def _norm_opt_path(path: str) -> str:
    return normalize_posix_path(path) if path else ""


def _ref_key(
    ref: Reference,
) -> tuple[str, str | None, str, tuple[str, ...], tuple[str, ...], str, str, str, int | None]:
    return (
        ref.source_id,
        ref.target_id,
        ref.kind,
        ref.explicit_args,
        ref.defaulted_args,
        ref.confidence,
        ref.scope,
        ref.detail,
        ref.arity,
    )


def _contract_key(ctr: Contract) -> tuple[str, str, tuple[str, ...], str, bool]:
    return (ctr.kind, ctr.owner_id, ctr.key_parts, ctr.mode, ctr.has_fallback)


def _uncertainty_key(unc: Uncertainty) -> tuple[str, str | None, str, str]:
    return (_norm_opt_path(unc.scope_file), unc.scope_symbol, unc.kind, unc.detail)


def _nearest_symbol(source_id: str, symbol_ids: set[str]) -> str:
    """`source_id`, or its nearest dotted ancestor that is a recorded symbol (`ts:f#api.get` -> `ts:f#api` when an
    adapter names a member it does not record as a symbol; TypeScript object-literal members are symbols).

    Unchanged when it is a symbol or no ancestor is (module-level code keeps its `#<module>` source).
    """
    if source_id in symbol_ids or "#" not in source_id:
        return source_id
    head, qual = source_id.split("#", 1)
    while "." in qual:
        qual = qual.rsplit(".", 1)[0]
        if f"{head}#{qual}" in symbol_ids:
            return f"{head}#{qual}"
    return source_id


def compute_delta(
    ref: str,
    fork_graph: CommitGraph,
    head_graph: CommitGraph,
    changed_paths: Sequence[str],
    *,
    changed_lines: Mapping[str, Set[int]] | None = None,
) -> Delta:
    """Compute a typed semantic `Delta` across `changed_paths` from `fork_graph` to `head_graph`.

    `changed_lines` (head-side lines the branch added or edited, per file) makes a pre-existing reference on such a
    line the branch's own (added): `Y = f(2)` -> `Y = f(2) + 1` leaves the call identical but is the branch's edit of
    it. Without it, only a reference that differs from every fork reference (caller, target, arguments) is added."""
    normalized_paths = tuple(sorted({normalize_posix_path(p) for p in changed_paths if p}))

    symbols_added: list[Symbol] = []
    symbols_removed: list[Symbol] = []
    interface_changed: list[tuple[Symbol, Symbol]] = []
    defaults_changed: list[tuple[Symbol, Symbol, tuple[str, ...]]] = []
    body_changed: list[tuple[Symbol, Symbol]] = []
    refs_added: list[Reference] = []
    refs_touched: list[Reference] = []
    contracts_added: list[Contract] = []
    contracts_removed: list[Contract] = []
    contracts_removed_in: list[str] = []
    new_uncertainties: list[Uncertainty] = []

    for path in normalized_paths:
        fork_ff = fork_graph.files.get(path)
        head_ff = head_graph.files.get(path)

        fork_syms = {s.id: s for s in fork_ff.symbols} if fork_ff is not None else {}
        head_syms = {s.id: s for s in head_ff.symbols} if head_ff is not None else {}

        for sid in sorted(head_syms.keys() - fork_syms.keys()):
            symbols_added.append(head_syms[sid])
        for sid in sorted(fork_syms.keys() - head_syms.keys()):
            symbols_removed.append(fork_syms[sid])
        for sid in sorted(fork_syms.keys() & head_syms.keys()):
            old_sym = fork_syms[sid]
            new_sym = head_syms[sid]
            if (
                old_sym.kind != new_sym.kind
                or old_sym.signature != new_sym.signature
                or old_sym.exports != new_sym.exports
            ):
                interface_changed.append((old_sym, new_sym))

            old_defaults = dict(old_sym.defaults)
            new_defaults = dict(new_sym.defaults)
            if old_defaults != new_defaults:
                all_params = old_defaults.keys() | new_defaults.keys()
                # A model field that disappears is an interface change (handled by refs to the field), not a
                # default change for callers that omit it. Classes list every field, so absence means removal.
                changed_params = tuple(
                    sorted(
                        p
                        for p in all_params
                        if (p in new_defaults or new_sym.kind != "class")
                        and (
                            p not in old_defaults
                            or p not in new_defaults
                            or old_defaults[p] != new_defaults[p]
                        )
                    )
                )
                if changed_params:
                    defaults_changed.append((old_sym, new_sym, changed_params))

            if old_sym.body_hash != new_sym.body_hash:
                body_changed.append((old_sym, new_sym))

        fork_ref_counts = Counter(
            _ref_key(r) for r in (fork_ff.references if fork_ff is not None else ())
        )
        head_sym_ids = {sym.id for sym in head_ff.symbols} if head_ff is not None else set()
        edited = (changed_lines or {}).get(path, frozenset())
        # An edited line is the branch's change only inside a symbol it changed: a comment-only edit or a move
        # leaves the symbol's hash (and so its code) as it was.
        changed_here = set(head_syms.keys() - fork_syms.keys()) | {
            sid for sid in fork_syms.keys() & head_syms.keys()
            if (fork_syms[sid].body_hash, fork_syms[sid].signature, fork_syms[sid].kind, fork_syms[sid].exports,
                fork_syms[sid].defaults)
            != (head_syms[sid].body_hash, head_syms[sid].signature, head_syms[sid].kind, head_syms[sid].exports,
                head_syms[sid].defaults)
        }
        for r in head_ff.references if head_ff is not None else ():
            r_key = _ref_key(r)
            if fork_ref_counts[r_key] > 0:
                fork_ref_counts[r_key] -= 1
                if (
                    edited
                    and _nearest_symbol(r.source_id, head_sym_ids) in changed_here
                    and any(ln in edited for ln in range(r.span.line, max(r.span.end_line, r.span.line) + 1))
                ):
                    refs_added.append(r)  # identical, but on a line the branch edited in changed code: its change
                    continue
                # Attribute a pre-existing reference to its nearest enclosing recorded symbol (a named member that is
                # no symbol, to its owner), so the pair rule can tell whether this branch changed that code.
                owner = _nearest_symbol(r.source_id, head_sym_ids)
                refs_touched.append(r if owner == r.source_id else replace(r, source_id=owner))
            else:
                refs_added.append(r)

        fork_ctr_counts = Counter(
            _contract_key(c) for c in (fork_ff.contracts if fork_ff is not None else ())
        )
        head_ctr_counts = Counter(
            _contract_key(c) for c in (head_ff.contracts if head_ff is not None else ())
        )
        for c in head_ff.contracts if head_ff is not None else ():
            c_key = _contract_key(c)
            if fork_ctr_counts[c_key] > 0:
                fork_ctr_counts[c_key] -= 1
            else:
                contracts_added.append(c)
        for c in fork_ff.contracts if fork_ff is not None else ():
            c_key = _contract_key(c)
            if head_ctr_counts[c_key] > 0:
                head_ctr_counts[c_key] -= 1
            else:
                contracts_removed.append(c)
                contracts_removed_in.append(path)

        # Baseline subtraction: exclude pre-existing uncertainties from fork.
        fork_unc_counts = Counter(
            _uncertainty_key(u) for u in (fork_ff.uncertainties if fork_ff is not None else ())
        )
        for u in head_ff.uncertainties if head_ff is not None else ():
            u_key = _uncertainty_key(u)
            if fork_unc_counts[u_key] > 0:
                fork_unc_counts[u_key] -= 1
            else:
                new_uncertainties.append(u)

    return Delta(
        ref=ref,
        fork_sha=fork_graph.commit_sha,
        head_sha=head_graph.commit_sha,
        changed_files=normalized_paths,
        symbols_added=tuple(symbols_added),
        symbols_removed=tuple(symbols_removed),
        interface_changed=tuple(interface_changed),
        defaults_changed=tuple(defaults_changed),
        body_changed=tuple(body_changed),
        refs_added=tuple(refs_added),
        refs_touched=tuple(refs_touched),
        contracts_added=tuple(contracts_added),
        contracts_removed=tuple(contracts_removed),
        new_uncertainties=tuple(new_uncertainties),
        contracts_removed_in=tuple(contracts_removed_in),
    )


def _span_sort_key(span: Span) -> tuple[str, int, int, int, int]:
    return (span.file, span.line, span.col, span.end_line, span.end_col)


@dataclass
class _InteractionAcc:
    left: str
    right: str
    kind: InteractionKind
    target: str
    detail: str
    left_spans: set[Span] = field(default_factory=set)
    right_spans: set[Span] = field(default_factory=set)

    def freeze(self) -> Interaction:
        return Interaction(
            left=self.left,
            right=self.right,
            kind=self.kind,
            target=self.target,
            detail=self.detail,
            left_spans=tuple(sorted(self.left_spans, key=_span_sort_key)),
            right_spans=tuple(sorted(self.right_spans, key=_span_sort_key)),
        )


def _record_interaction(
    acc: dict[tuple[str, str, InteractionKind, str], _InteractionAcc],
    a_ref: str,
    b_ref: str,
    kind: InteractionKind,
    target: str,
    detail: str,
    a_spans: Sequence[Span],
    b_spans: Sequence[Span],
) -> tuple[str, str]:
    if a_ref <= b_ref:
        left, right = a_ref, b_ref
        l_spans, r_spans = a_spans, b_spans
    else:
        left, right = b_ref, a_ref
        l_spans, r_spans = b_spans, a_spans

    key = (left, right, kind, target)
    entry = acc.get(key)
    if entry is None:
        entry = _InteractionAcc(left=left, right=right, kind=kind, target=target, detail=detail)
        acc[key] = entry
    entry.left_spans.update(l_spans)
    entry.right_spans.update(r_spans)
    return (left, right)


def _owners_compatible(a_owner: str, b_owner: str) -> bool:
    return a_owner == b_owner or a_owner == "*" or b_owner == "*"


def _segments_match(a_seg: str, b_seg: str) -> bool:
    return a_seg == b_seg or a_seg == "*" or b_seg == "*"


def _route_parts_match(a: Sequence[str], b: Sequence[str]) -> bool:
    """Segment-wise route key match: `*` equals any one segment, `**` any run of zero or more segments.

    Both sides may carry wildcards. The method (first part) must match exactly, like any other segment.
    """
    memo: dict[tuple[int, int], bool] = {}

    def match(i: int, j: int) -> bool:
        key = (i, j)
        if key in memo:
            return memo[key]
        if i == len(a) and j == len(b):
            result = True
        elif i < len(a) and a[i] == "**":
            result = match(i + 1, j) or (j < len(b) and match(i, j + 1))
        elif j < len(b) and b[j] == "**":
            result = match(i, j + 1) or (i < len(a) and match(i + 1, j))
        elif i < len(a) and j < len(b) and _segments_match(a[i], b[j]):
            result = match(i + 1, j + 1)
        else:
            result = False
        memo[key] = result
        return result

    return match(0, 0)


def route_serves(define: Contract, read: Contract) -> bool:
    """Whether a route define answers a route read: compatible owners, and keys that match segment by segment."""
    return _owners_compatible(define.owner_id, read.owner_id) and _route_parts_match(define.key_parts, read.key_parts)


def _contracts_collide(c_removed: Contract, c_consumer: Contract) -> bool:
    if c_removed.mode != "define" or c_removed.kind != c_consumer.kind:
        return False
    if c_consumer.has_fallback:
        return False

    if c_removed.kind == "query_key":
        if not _owners_compatible(c_removed.owner_id, c_consumer.owner_id):
            return False
        if c_consumer.mode in ("invalidate_exact", "read"):
            return len(c_removed.key_parts) == len(c_consumer.key_parts) and all(
                _segments_match(a_seg, b_seg)
                for a_seg, b_seg in zip(c_removed.key_parts, c_consumer.key_parts, strict=True)
            )
        if c_consumer.mode == "invalidate_prefix":
            return len(c_consumer.key_parts) <= len(c_removed.key_parts) and all(
                _segments_match(a_seg, b_seg)
                for a_seg, b_seg in zip(
                    c_removed.key_parts[: len(c_consumer.key_parts)],
                    c_consumer.key_parts,
                    strict=True,
                )
            )
        return False

    if c_removed.kind == "route":
        # Route keys are (METHOD, *segments): `*` is one segment (path parameter or dynamic field), `**` is
        # zero or more segments (`{p:path}`, or an unresolved prefix on a client read).
        return c_consumer.mode == "read" and route_serves(c_removed, c_consumer)

    # Non-query contracts: wire_field, env, db_column
    return (
        c_consumer.mode in ("read", "write")
        and c_removed.owner_id == c_consumer.owner_id
        and c_removed.key_parts == c_consumer.key_parts
    )


def _modified_symbol_spans(delta: Delta) -> dict[str, list[Span]]:
    spans_by_id: dict[str, list[Span]] = {}
    for sym in delta.symbols_added:
        spans_by_id.setdefault(sym.id, []).append(sym.span)
    for sym in delta.symbols_removed:
        spans_by_id.setdefault(sym.id, []).append(sym.span)
    for _, new_sym in delta.interface_changed:
        spans_by_id.setdefault(new_sym.id, []).append(new_sym.span)
    for _, new_sym, _ in delta.defaults_changed:
        spans_by_id.setdefault(new_sym.id, []).append(new_sym.span)
    for _, new_sym in delta.body_changed:
        spans_by_id.setdefault(new_sym.id, []).append(new_sym.span)
    return spans_by_id


# Uncertainties that only a contract change of one kind can resolve. They meet a branch that adds or
# removes a `define` of that kind and nothing else: no file- or symbol-level meeting applies to them.
_CONTRACT_SCOPED_UNCERTAINTY: dict[str, str] = {"dynamic_route_read": "route"}

_ALL_CONTRACT_KINDS = frozenset({"query_key", "route", "env", "wire_field", "db_column"})
# Uncertainties that say a file's defines of these contract kinds can no longer be read (R6/R13b, 2026-12-18): a
# define of that kind that vanished from such a file may still be there. Keyed on the facts file the define vanished
# from (`Delta.contracts_removed_in`): a route copied along a mount chain loses its copy in the mounting file, where the
# mount uncertainty is. Not here: TS/Go `unresolved_syntax` (one unresolved call; the file's defines still read) and
# `unresolved_alias` (its wildcard define may still serve the old key: still an open question, so it holds as before).
_DEFINE_OPACITY: dict[str, frozenset[str]] = {
    "unresolved_route_path": frozenset({"route"}),
    "unresolved_mount_path": frozenset({"route"}),
    "unresolved_include_router": frozenset({"route"}),
    "unresolved_method_router": frozenset({"route"}),
    "dynamic_route": frozenset({"route"}),  # Python: a non-literal route path
    "unresolved_env_prefix": frozenset({"env"}),  # Python: the settings' env names vanish with an unknown prefix
    "unresolved_serde_flatten": frozenset({"wire_field"}),
    "syntax_error": _ALL_CONTRACT_KINDS,  # Python: the file no longer parses, so none of it is read
    "internal_extract_error": _ALL_CONTRACT_KINDS,
    "go_unloaded_file": _ALL_CONTRACT_KINDS,
}


def _wildcard_symbol_file(scope_symbol: str) -> str | None:
    if not scope_symbol.endswith("#*"):
        return None
    prefix = scope_symbol[:-2]
    file_part = prefix.split(":", 1)[1] if ":" in prefix else prefix
    return _norm_opt_path(file_part) or None


def _omitted_changed_params(ref: Reference, callee: Symbol, changed: set[str]) -> set[str]:
    """Changed default-carrying parameters that `ref` leaves to their defaults.

    A caller's view of the callee may predate an added optional parameter, so an omission is also read from the
    call's positional arity: any changed parameter at or after the arguments actually passed.
    """
    omitted = (changed & set(ref.defaulted_args)) - set(ref.explicit_args)
    if ref.arity is not None:
        omitted |= {
            name
            for idx, name in enumerate(callee.positional)
            if idx >= ref.arity and name in changed
        }
    return omitted


_FILLS_MARKER = "<fills>"  # a class `defaults` entry: the class may fill fields (Python adapter)


def _changed_symbol_ids(d: Delta) -> set[str]:
    """Ids of the symbols a branch added or changed (body, interface or defaults)."""
    ids = {sym.id for sym in d.symbols_added}
    ids.update(new.id for _, new in d.body_changed)
    ids.update(new.id for _, new in d.interface_changed)
    ids.update(new.id for _, new, _ in d.defaults_changed)
    return ids


def unchanged_references_in_changed_code(d: Delta) -> tuple[Reference, ...]:
    """Pre-existing references the branch left unchanged, inside a symbol it changed (added or edited elsewhere)."""
    changed_ids = _changed_symbol_ids(d)
    return tuple(r for r in d.refs_touched if r.source_id in changed_ids)


def counted_references(d: Delta) -> tuple[Reference, ...]:
    """A branch's references that can meet another branch's changes: those it added, and pre-existing ones only
    inside a symbol it changed. A pre-existing reference in code the branch left alone was in the base, so the other
    branch's own verification covers it; it is not a collision between the two.

    Only an added reference (new, or changed: a reference is its caller, target and arguments) is proof for a hold.
    A pre-existing one inside a symbol the branch changed only meets as `uncertain`, so the pair goes to serialized
    verification (2026-12-17: a hold must be certain)."""
    return d.refs_added + unchanged_references_in_changed_code(d)


UNCHANGED_REFERENCE = "unchanged reference in code "  # starts the detail of a meeting on one


def _by_target(refs: Sequence[Reference]) -> dict[str, list[Reference]]:
    out: dict[str, list[Reference]] = {}
    for ref in refs:
        if ref.target_id is not None and not ref.value_only and ref.confidence in ("exact", "candidate_set"):
            out.setdefault(ref.target_id, []).append(ref)
    return out


def _compare_one_direction(
    a_ref: str,
    a: Delta,
    b_ref: str,
    b: Delta,
    acc: dict[tuple[str, str, InteractionKind, str], _InteractionAcc],
    suppressed_behaviour: set[tuple[str, str, str]],
    *,
    include_behaviour: bool,
) -> None:
    b_refs = counted_references(b)
    # Proof for a hold: references B added or changed (a `behaviour` meeting is never proof, whatever its references:
    # the planner's PROVEN_KINDS leaves it out, policy (b) 2026-12-17). B's unchanged references inside code it edited
    # meet as `uncertain` only (serialized verification), naming the rule they would have held on.
    b_added_by_target = _by_target(b.refs_added)
    b_unchanged_by_target = _by_target(unchanged_references_in_changed_code(b))

    def meet(
        kind: InteractionKind,
        target: str,
        detail: Callable[[list[Reference]], str],
        a_spans: Sequence[Span],
        keep: Callable[[Reference], bool],
    ) -> tuple[tuple[str, str], bool] | None:
        """Record the meeting: as `kind` on B's added references, else uncertain on its unchanged ones. The detail is
        built from the references the meeting rests on, so a hold names only what B's own change relies on."""
        added = [r for r in b_added_by_target.get(target, ()) if keep(r)]
        if added:
            pair = _record_interaction(acc, a_ref, b_ref, kind, target, detail(added), a_spans, [r.span for r in added])
            return pair, True
        unchanged = [r for r in b_unchanged_by_target.get(target, ()) if keep(r)]
        if unchanged:
            pair = _record_interaction(
                acc, a_ref, b_ref, "uncertain", target,
                f"{UNCHANGED_REFERENCE}{b_ref} edited meets {kind}: {detail(unchanged)}", a_spans,
                [r.span for r in unchanged],
            )
            return pair, False
        return None

    if not include_behaviour:
        # 1. interface: symbol removed or interface changed on A vs Reference on B
        iface_targets: list[tuple[str, Span, str]] = [
            (sym.id, sym.span, f"symbol {sym.id} removed") for sym in a.symbols_removed
        ]
        iface_targets.extend(
            (new_sym.id, new_sym.span, f"symbol {new_sym.id} interface changed")
            for _, new_sym in a.interface_changed
        )
        for sym_id, a_span, detail in iface_targets:
            # Ancestor reads a complete construction adds only for rule 2b (arity 0, nothing defaulted) never meet a
            # removed or reshaped symbol: the construction names the class it builds, not its bases.
            def fixed_detail(_refs: list[Reference], d: str = detail) -> str:
                return d

            met = meet(
                "interface", sym_id, fixed_detail, (a_span,),
                lambda r: not (r.kind == "read" and r.arity == 0 and not r.defaulted_args),
            )
            if met is not None and met[1]:  # a meeting on B's added references replaces its behaviour meeting
                suppressed_behaviour.add((met[0][0], met[0][1], sym_id))

        # 2. default: defaults changed on A vs call Reference relying on changed defaulted param on B
        for _, new_sym, changed_params in a.defaults_changed:
            changed_set = set(changed_params)

            # Any use that carries omitted defaults (a call, or a model use such as Annotated params).
            def relies(r: Reference, sym: Symbol = new_sym, cs: set[str] = changed_set) -> bool:
                return bool(_omitted_changed_params(r, sym, cs))

            def default_detail(refs: list[Reference], sym: Symbol = new_sym, cs: set[str] = changed_set) -> str:
                params: set[str] = set().union(*(_omitted_changed_params(r, sym, cs) for r in refs))
                return f"default changed for {', '.join(sorted(params))} on {sym.id}"

            met = meet("default", new_sym.id, default_detail, (new_sym.span,), relies)
            if met is not None and met[1]:
                suppressed_behaviour.add((met[0][0], met[0][1], new_sym.id))

        # 2b. required field added: a model class (or an ancestor) gains a field with no default on A, vs a complete
        # keyword construction on B (arity 0, see the Python adapter) that does not pass it. Raises at construction.
        # Not when A also adds something that may fill fields (a before-validator or `__init__`, marked in a class's
        # defaults), and a field some class of the construction gives a default (a subclass shadowing it) is covered.
        a_fills = any(
            _FILLS_MARKER in dict(new.defaults) and _FILLS_MARKER not in dict(old.defaults)
            for old, new, _ in a.defaults_changed
        ) or any(_FILLS_MARKER in dict(sym.defaults) for sym in a.symbols_added)
        covered_at: dict[tuple[str, str, int, int], set[str]] = {}
        for r in b_refs:
            if r.arity == 0:
                site = (r.source_id, r.span.file, r.span.line, r.span.col)
                covered_at.setdefault(site, set()).update(r.explicit_args, r.defaulted_args)
        for old_sym, new_sym, changed_params in () if a_fills else a.defaults_changed:
            if new_sym.kind != "class":
                continue
            old_d, new_d = dict(old_sym.defaults), dict(new_sym.defaults)
            added_required = {
                p for p in changed_params if p not in old_d and new_d.get(p) == "" and not p.startswith(("_", "<"))
            }
            if not added_required:
                continue
            def lacking(r: Reference, req: set[str] = added_required) -> set[str]:
                site = (r.source_id, r.span.file, r.span.line, r.span.col)
                return req - covered_at.get(site, set(r.explicit_args)) if r.arity == 0 else set()

            def required_detail(refs: list[Reference], sym_id: str = new_sym.id) -> str:
                missing: set[str] = set().union(*(lacking(r) for r in refs))
                return f"required field {', '.join(sorted(missing))} added to {sym_id}"

            meet("interface", new_sym.id, required_detail, (new_sym.span,), lambda r: bool(lacking(r)))

        # 4. contract: removed define on A vs matching consumer contract added on B. A define that vanished from a
        # file where A's own change made that kind of define unreadable (a new `_DEFINE_OPACITY` uncertainty in the
        # file; baseline ones are subtracted) may still be there, so it meets as `uncertain` (serialized
        # verification), never a certain hold (R6/R13b).
        removed_in = a.contracts_removed_in or tuple(c.span.file for c in a.contracts_removed)
        removed_defines = [(c, f) for c, f in zip(a.contracts_removed, removed_in, strict=True) if c.mode == "define"]
        if removed_defines and b.contracts_added:
            a_opaque: dict[tuple[str, str], list[str]] = {}
            for unc in a.new_uncertainties:
                for hidden_kind in _DEFINE_OPACITY.get(unc.kind, ()):
                    a_opaque.setdefault((_norm_opt_path(unc.scope_file), hidden_kind), []).append(unc.kind)
            # A target any of whose vanished copies sits in a now-unreadable file may still be defined: every removal
            # of that target meets as uncertain, so no copy elsewhere turns it into a certain hold (review N3).
            hidden: dict[str, tuple[str, list[str]]] = {}
            for c_old, in_file in removed_defines:
                kinds = a_opaque.get((_norm_opt_path(in_file), c_old.kind))
                if kinds:
                    hidden.setdefault(f"{c_old.kind}:{c_old.owner_id}:{'/'.join(c_old.key_parts)}", (in_file, kinds))
            for c_old, _in_file in removed_defines:
                for c_b in b.contracts_added:
                    if _contracts_collide(c_old, c_b):
                        target = f"{c_old.kind}:{c_old.owner_id}:{'/'.join(c_old.key_parts)}"
                        detail = (
                            f"{c_old.kind} contract removed ({'/'.join(c_old.key_parts)}) "
                            f"vs {c_b.mode}"
                        )
                        meeting: InteractionKind = "contract"
                        if target in hidden:
                            opaque_file, opaque_kinds = hidden[target]
                            meeting = "uncertain"
                            detail = (
                                f"{detail}, but {a_ref} made {opaque_file} unreadable "
                                f"({', '.join(sorted(set(opaque_kinds)))}): the define may still be there"
                            )
                        _record_interaction(
                            acc,
                            a_ref,
                            b_ref,
                            meeting,
                            target,
                            detail,
                            (c_old.span,),
                            (c_b.span,),
                        )

        # 5. uncertain: strictly scoped new_uncertainties on B vs changed symbols/files on A
        if b.new_uncertainties:
            a_changed_files = {_norm_opt_path(p) for p in a.changed_files if p}
            a_sym_spans = _modified_symbol_spans(a)
            for unc in b.new_uncertainties:
                u_file = _norm_opt_path(unc.scope_file)
                matched_spans: list[Span] = []
                matched = False

                scoped_kind = _CONTRACT_SCOPED_UNCERTAINTY.get(unc.kind)
                if scoped_kind is not None:
                    for ctr in (*a.contracts_removed, *a.contracts_added):
                        if ctr.kind == scoped_kind and ctr.mode == "define":
                            matched_spans.append(ctr.span)
                    if matched_spans:
                        detail = f"{unc.kind}: {unc.detail}" if unc.detail else unc.kind
                        _record_interaction(
                            acc,
                            a_ref,
                            b_ref,
                            "uncertain",
                            u_file,
                            detail,
                            matched_spans,
                            (unc.span,),
                        )
                    continue

                if unc.scope_symbol is not None:
                    if unc.scope_symbol in a_sym_spans:
                        matched = True
                        matched_spans.extend(a_sym_spans[unc.scope_symbol])
                    else:
                        wild_file = _wildcard_symbol_file(unc.scope_symbol)
                        if wild_file is not None and wild_file in a_changed_files:
                            matched = True
                            for spans in a_sym_spans.values():
                                matched_spans.extend(
                                    sp for sp in spans if _norm_opt_path(sp.file) == wild_file
                                )

                # A named symbol scope is precise: only a change to that symbol (above) meets it, not any
                # edit to the file that happens to hold the uncertain read.
                if u_file and u_file in a_changed_files and unc.scope_symbol is None:
                    matched = True
                    for spans in a_sym_spans.values():
                        matched_spans.extend(
                            sp for sp in spans if _norm_opt_path(sp.file) == u_file
                        )

                if matched:
                    target = unc.scope_symbol if unc.scope_symbol else u_file
                    detail = f"{unc.kind}: {unc.detail}" if unc.detail else unc.kind
                    _record_interaction(
                        acc,
                        a_ref,
                        b_ref,
                        "uncertain",
                        target,
                        detail,
                        matched_spans,
                        (unc.span,),
                    )
        return

    # 3. behaviour: body_hash changed on A vs call Reference on B (unless suppressed by interface/default)
    pair_key = (a_ref, b_ref) if a_ref <= b_ref else (b_ref, a_ref)
    for _, new_sym in a.body_changed:
        if (pair_key[0], pair_key[1], new_sym.id) in suppressed_behaviour:
            continue
        def behaviour_detail(_refs: list[Reference], sid: str = new_sym.id) -> str:
            return f"body changed on {sid}"

        meet("behaviour", new_sym.id, behaviour_detail, (new_sym.span,), lambda r: r.kind == "call")


def compare_deltas(
    left_ref: str,
    left: Delta,
    right_ref: str,
    right: Delta,
) -> list[Interaction]:
    """Compare two `Delta`s in both directions and return canonically deduplicated interactions."""
    if left_ref <= right_ref:
        first_ref, first, second_ref, second = left_ref, left, right_ref, right
    else:
        first_ref, first, second_ref, second = right_ref, right, left_ref, left

    acc: dict[tuple[str, str, InteractionKind, str], _InteractionAcc] = {}
    suppressed_behaviour: set[tuple[str, str, str]] = set()

    for include_behaviour in (False, True):
        _compare_one_direction(
            first_ref,
            first,
            second_ref,
            second,
            acc,
            suppressed_behaviour,
            include_behaviour=include_behaviour,
        )
        _compare_one_direction(
            second_ref,
            second,
            first_ref,
            first,
            acc,
            suppressed_behaviour,
            include_behaviour=include_behaviour,
        )

    interactions = [entry.freeze() for entry in acc.values()]
    interactions.sort(key=lambda i: (i.kind, i.target, i.left, i.right))
    return interactions
