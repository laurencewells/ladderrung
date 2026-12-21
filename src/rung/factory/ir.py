"""Versioned typed dependency IR dataclasses and JSON serialization helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from typing import Any, Literal, cast, get_args

SCHEMA_VERSION: int = 2

SymbolKind = Literal["fn", "method", "class", "field", "type", "const", "route", "env"]
RefKind = Literal["call", "read", "write", "type_ref"]
Confidence = Literal["exact", "candidate_set", "unknown"]
ContractKind = Literal["query_key", "route", "env", "wire_field", "db_column"]
ContractMode = Literal["define", "read", "write", "invalidate_prefix", "invalidate_exact"]
# `interface_unconfirmed`: an `interface` meeting whose merged program still type-checks (TypeScript). Not proof:
# it sends the pair to serialized verification (2026-12-19).
InteractionKind = Literal[
    "text_conflict", "interface", "interface_unconfirmed", "default", "behaviour", "contract", "uncertain"
]
WaveMode = Literal["parallel_batch", "serialized_verify"]

_SYMBOL_KINDS: frozenset[str] = frozenset(get_args(SymbolKind))
_REF_KINDS: frozenset[str] = frozenset(get_args(RefKind))
_CONFIDENCES: frozenset[str] = frozenset(get_args(Confidence))
_CONTRACT_KINDS: frozenset[str] = frozenset(get_args(ContractKind))
_CONTRACT_MODES: frozenset[str] = frozenset(get_args(ContractMode))


@dataclass(frozen=True)
class Span:
    file: str
    line: int
    col: int
    end_line: int
    end_col: int


@dataclass(frozen=True)
class Symbol:
    id: str
    kind: SymbolKind
    name: str
    span: Span
    signature: str
    defaults: tuple[tuple[str, str], ...]
    body_hash: str
    exports: tuple[str, ...]
    # Ordered positional parameter keys of a callable (empty otherwise). Lets a default change on an added
    # optional parameter meet a caller that passes fewer arguments than its position.
    positional: tuple[str, ...] = ()


@dataclass(frozen=True)
class Reference:
    source_id: str
    target_id: str | None
    kind: RefKind
    span: Span
    explicit_args: tuple[str, ...]
    defaulted_args: tuple[str, ...]
    confidence: Confidence
    scope: str
    detail: str
    # Positional argument count of a call or construction; None when unknown (a spread argument) or not a call.
    arity: int | None = None


@dataclass(frozen=True)
class Contract:
    id: str
    kind: ContractKind
    owner_id: str
    key_parts: tuple[str, ...]
    mode: ContractMode
    span: Span
    has_fallback: bool


@dataclass(frozen=True)
class Uncertainty:
    id: str
    scope_file: str
    scope_symbol: str | None
    kind: str
    detail: str
    span: Span


@dataclass(frozen=True)
class FileFacts:
    path: str
    blob_sha: str
    symbols: tuple[Symbol, ...]
    references: tuple[Reference, ...]
    contracts: tuple[Contract, ...]
    uncertainties: tuple[Uncertainty, ...]


@dataclass(frozen=True)
class CommitGraph:
    commit_sha: str
    env_hash: str
    adapter: str
    schema_version: int
    files: dict[str, FileFacts]


@dataclass(frozen=True)
class Delta:
    ref: str
    fork_sha: str
    head_sha: str
    changed_files: tuple[str, ...]
    symbols_added: tuple[Symbol, ...]
    symbols_removed: tuple[Symbol, ...]
    interface_changed: tuple[tuple[Symbol, Symbol], ...]
    defaults_changed: tuple[tuple[Symbol, Symbol, tuple[str, ...]], ...]
    body_changed: tuple[tuple[Symbol, Symbol], ...]
    refs_added: tuple[Reference, ...]
    refs_touched: tuple[Reference, ...]
    contracts_added: tuple[Contract, ...]
    contracts_removed: tuple[Contract, ...]
    new_uncertainties: tuple[Uncertainty, ...]
    # The facts file each `contracts_removed` entry vanished from (parallel to it). A define copied along a mount chain
    # keeps its route file's span, so the span alone does not say which file lost it.
    contracts_removed_in: tuple[str, ...] = ()


@dataclass(frozen=True)
class Interaction:
    left: str
    right: str
    kind: InteractionKind
    target: str
    detail: str
    left_spans: tuple[Span, ...]
    right_spans: tuple[Span, ...]
    # An indirect meeting's dependency path (symbol ids, the other side's code first, the changed symbol last);
    # empty for every other interaction. `detail` is the display string built from it.
    path: tuple[str, ...] = ()


@dataclass(frozen=True)
class RepairTicket:
    ref: str
    base_sha: str
    blocked_by: tuple[str, ...]
    reason_kind: str
    interactions: tuple[Interaction, ...]
    diagnostics: str | None = None


@dataclass(frozen=True)
class Wave:
    index: int
    refs: tuple[str, ...]
    mode: WaveMode


@dataclass(frozen=True)
class WavePlan:
    base_ref: str
    base_sha: str
    env_hash: str
    plan_hash: str
    mrs: tuple[tuple[str, str], ...]
    interactions: tuple[Interaction, ...]
    waves: tuple[Wave, ...]
    held: tuple[str, ...]
    repair_tickets: tuple[RepairTicket, ...]


def _to_json_value(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _to_json_value(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, (tuple, list)):
        return [_to_json_value(item) for item in value]
    if isinstance(value, dict):
        return {k: _to_json_value(v) for k, v in value.items()}
    return value


def to_dict(obj: Any) -> dict[str, Any]:
    """Convert any IR dataclass recursively into a JSON-safe dictionary."""
    if not is_dataclass(obj) or isinstance(obj, type):
        raise TypeError(f"expected dataclass instance, got {type(obj).__name__}")
    result = _to_json_value(obj)
    assert isinstance(result, dict)
    return result


def _require_mapping(val: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(val, Mapping):
        raise TypeError(f"{context} must be a mapping, got {type(val).__name__}")
    return val


def _require_field(mapping: Mapping[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise ValueError(f"{context} missing required field {key!r}")
    return mapping[key]


def _require_str(mapping: Mapping[str, Any], key: str, context: str) -> str:
    val = _require_field(mapping, key, context)
    if not isinstance(val, str):
        raise TypeError(f"{context}.{key} must be str, got {type(val).__name__}")
    return val


def _require_opt_str(mapping: Mapping[str, Any], key: str, context: str) -> str | None:
    val = _require_field(mapping, key, context)
    if val is not None and not isinstance(val, str):
        raise TypeError(f"{context}.{key} must be str | None, got {type(val).__name__}")
    return val


def _require_int(mapping: Mapping[str, Any], key: str, context: str) -> int:
    val = _require_field(mapping, key, context)
    if isinstance(val, bool) or not isinstance(val, int):
        raise TypeError(f"{context}.{key} must be int, got {type(val).__name__}")
    return val


def _require_bool(mapping: Mapping[str, Any], key: str, context: str) -> bool:
    val = _require_field(mapping, key, context)
    if not isinstance(val, bool):
        raise TypeError(f"{context}.{key} must be bool, got {type(val).__name__}")
    return val


def _require_seq(mapping: Mapping[str, Any], key: str, context: str) -> Sequence[Any]:
    val = _require_field(mapping, key, context)
    if isinstance(val, (str, bytes, bytearray)) or not isinstance(val, Sequence):
        raise TypeError(f"{context}.{key} must be a sequence, got {type(val).__name__}")
    return val


def _require_str_tuple(mapping: Mapping[str, Any], key: str, context: str) -> tuple[str, ...]:
    seq = _require_seq(mapping, key, context)
    out: list[str] = []
    for idx, item in enumerate(seq):
        if not isinstance(item, str):
            raise TypeError(f"{context}.{key}[{idx}] must be str, got {type(item).__name__}")
        out.append(item)
    return tuple(out)


def _require_literal(val: str, allowed: frozenset[str], context: str) -> str:
    if val not in allowed:
        raise ValueError(f"{context} invalid value {val!r}; expected one of {sorted(allowed)}")
    return val


def _span_from_dict(raw: Any, context: str) -> Span:
    m = _require_mapping(raw, context)
    return Span(
        file=_require_str(m, "file", context),
        line=_require_int(m, "line", context),
        col=_require_int(m, "col", context),
        end_line=_require_int(m, "end_line", context),
        end_col=_require_int(m, "end_col", context),
    )


def _symbol_from_dict(raw: Any, context: str) -> Symbol:
    m = _require_mapping(raw, context)
    kind = cast(SymbolKind, _require_literal(_require_str(m, "kind", context), _SYMBOL_KINDS, f"{context}.kind"))
    defaults_seq = _require_seq(m, "defaults", context)
    defaults: list[tuple[str, str]] = []
    for idx, pair in enumerate(defaults_seq):
        if isinstance(pair, (str, bytes, bytearray)) or not isinstance(pair, Sequence):
            raise TypeError(f"{context}.defaults[{idx}] must be a 2-element sequence")
        if len(pair) != 2:
            raise ValueError(f"{context}.defaults[{idx}] must have length 2, got {len(pair)}")
        name, val = pair[0], pair[1]
        if not isinstance(name, str) or not isinstance(val, str):
            raise TypeError(f"{context}.defaults[{idx}] elements must be str")
        defaults.append((name, val))
    return Symbol(
        id=_require_str(m, "id", context),
        kind=kind,
        name=_require_str(m, "name", context),
        span=_span_from_dict(_require_field(m, "span", context), f"{context}.span"),
        signature=_require_str(m, "signature", context),
        defaults=tuple(defaults),
        body_hash=_require_str(m, "body_hash", context),
        exports=_require_str_tuple(m, "exports", context),
        positional=_optional_str_tuple(m, "positional", context),
    )


def _reference_from_dict(raw: Any, context: str) -> Reference:
    m = _require_mapping(raw, context)
    kind = cast(RefKind, _require_literal(_require_str(m, "kind", context), _REF_KINDS, f"{context}.kind"))
    confidence = cast(
        Confidence,
        _require_literal(_require_str(m, "confidence", context), _CONFIDENCES, f"{context}.confidence"),
    )
    return Reference(
        source_id=_require_str(m, "source_id", context),
        target_id=_require_opt_str(m, "target_id", context),
        kind=kind,
        span=_span_from_dict(_require_field(m, "span", context), f"{context}.span"),
        explicit_args=_require_str_tuple(m, "explicit_args", context),
        defaulted_args=_require_str_tuple(m, "defaulted_args", context),
        confidence=confidence,
        scope=_require_str(m, "scope", context),
        detail=_require_str(m, "detail", context),
        arity=_optional_arity(m, context),
    )


def _optional_str_tuple(m: Mapping[str, Any], key: str, context: str) -> tuple[str, ...]:
    if key not in m or m[key] is None:
        return ()
    return _require_str_tuple(m, key, context)


def _optional_arity(m: Mapping[str, Any], context: str) -> int | None:
    raw = m.get("arity")
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise TypeError(f"{context}.arity must be a non-negative int or null")
    return raw


def _contract_from_dict(raw: Any, context: str) -> Contract:
    m = _require_mapping(raw, context)
    kind = cast(
        ContractKind,
        _require_literal(_require_str(m, "kind", context), _CONTRACT_KINDS, f"{context}.kind"),
    )
    mode = cast(
        ContractMode,
        _require_literal(_require_str(m, "mode", context), _CONTRACT_MODES, f"{context}.mode"),
    )
    return Contract(
        id=_require_str(m, "id", context),
        kind=kind,
        owner_id=_require_str(m, "owner_id", context),
        key_parts=_require_str_tuple(m, "key_parts", context),
        mode=mode,
        span=_span_from_dict(_require_field(m, "span", context), f"{context}.span"),
        has_fallback=_require_bool(m, "has_fallback", context),
    )


def _uncertainty_from_dict(raw: Any, context: str) -> Uncertainty:
    m = _require_mapping(raw, context)
    return Uncertainty(
        id=_require_str(m, "id", context),
        scope_file=_require_str(m, "scope_file", context),
        scope_symbol=_require_opt_str(m, "scope_symbol", context),
        kind=_require_str(m, "kind", context),
        detail=_require_str(m, "detail", context),
        span=_span_from_dict(_require_field(m, "span", context), f"{context}.span"),
    )


def _file_facts_from_dict(raw: Any, context: str) -> FileFacts:
    m = _require_mapping(raw, context)
    return FileFacts(
        path=_require_str(m, "path", context),
        blob_sha=_require_str(m, "blob_sha", context),
        symbols=tuple(
            _symbol_from_dict(item, f"{context}.symbols[{i}]")
            for i, item in enumerate(_require_seq(m, "symbols", context))
        ),
        references=tuple(
            _reference_from_dict(item, f"{context}.references[{i}]")
            for i, item in enumerate(_require_seq(m, "references", context))
        ),
        contracts=tuple(
            _contract_from_dict(item, f"{context}.contracts[{i}]")
            for i, item in enumerate(_require_seq(m, "contracts", context))
        ),
        uncertainties=tuple(
            _uncertainty_from_dict(item, f"{context}.uncertainties[{i}]")
            for i, item in enumerate(_require_seq(m, "uncertainties", context))
        ),
    )


def commit_graph_from_dict(data: Mapping[str, Any]) -> CommitGraph:
    """Validate schema and reconstruct a `CommitGraph` with exact tuple and dataclass types."""
    m = _require_mapping(data, "CommitGraph")
    schema_version = _require_int(m, "schema_version", "CommitGraph")
    if schema_version != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version {schema_version!r}; expected {SCHEMA_VERSION}")

    raw_files = _require_mapping(_require_field(m, "files", "CommitGraph"), "CommitGraph.files")
    files: dict[str, FileFacts] = {}
    for path, ff_raw in raw_files.items():
        if not isinstance(path, str):
            raise TypeError(f"CommitGraph.files key must be str, got {type(path).__name__}")
        files[path] = _file_facts_from_dict(ff_raw, f"CommitGraph.files[{path!r}]")

    return CommitGraph(
        commit_sha=_require_str(m, "commit_sha", "CommitGraph"),
        env_hash=_require_str(m, "env_hash", "CommitGraph"),
        adapter=_require_str(m, "adapter", "CommitGraph"),
        schema_version=schema_version,
        files=files,
    )
