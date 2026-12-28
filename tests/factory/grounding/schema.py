"""Typed schema, strict validators, and digest checks for the grounding suite."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

ORACLE_SCHEMA_VERSION = "grounding-oracle/1"
GAPS_SCHEMA_VERSION = "grounding-gaps/1"
WITNESS_SCHEMA_VERSION = "grounding-witness/1"

MANDATORY_CATEGORIES: frozenset[str] = frozenset(
    {
        "default_collision",
        "interface_break",
        "wire_contract",
        "route_contract",
        "behaviour_direct",
        "behaviour_indirect",
        "scoped_uncertain",
        "control_explicit_arg",
        "control_additive_optional",
        "control_sibling_route",
        "control_unrelated",
    }
)

GroundTruth = Literal["breaks_merged", "safe_merged"]
ExpectedOutcome = Literal["hold", "serialize", "ask", "clear"]
PairHoldsMode = Literal["block", "wait"]
GateDecision = Literal["allow", "block", "defer"]

_ALLOWED_GROUND_TRUTH: frozenset[str] = frozenset({"breaks_merged", "safe_merged"})
_ALLOWED_OUTCOMES: frozenset[str] = frozenset({"hold", "serialize", "ask", "clear"})
_ALLOWED_INTERACTION_KINDS: frozenset[str] = frozenset(
    {"text_conflict", "interface", "interface_unconfirmed", "default", "behaviour", "contract", "uncertain"}
)
_ALLOWED_PAIR_HOLDS: frozenset[str] = frozenset({"block", "wait"})
_ALLOWED_DECISIONS: frozenset[str] = frozenset({"allow", "block", "defer"})
_HEX_SHA_RE = re.compile(r"\A[0-9a-f]{40}(?:[0-9a-f]{24})?\Z")


@dataclass(frozen=True)
class OracleCase:
    id: str
    category: str
    left: str
    right: str
    ground_truth: GroundTruth
    expected_outcome: ExpectedOutcome
    expected_kind: str
    expected_target_substring: str
    unrelated_branch: str | None
    witness_test: str
    left_witness_test: str | None = None
    description: str = ""
    expected_old: str | None = None  # an `ask` case's old and new value, where both are known
    expected_new: str | None = None
    learned_from: str | None = None  # the recorded factory run a case repeats


@dataclass(frozen=True)
class QueueScenario:
    id: str
    refs: tuple[str, ...]
    expected_held: tuple[str, ...]
    expected_parallel_refs: tuple[str, ...]
    expected_serialized_refs: tuple[str, ...] = ()


@dataclass(frozen=True)
class GateScenarioPeer:
    id: str
    ref: str | None
    status: str


@dataclass(frozen=True)
class GateScenario:
    id: str
    kind: str
    main_ref: str
    candidate_ref: str
    peers: tuple[GateScenarioPeer, ...]
    pair_holds: PairHoldsMode
    expected_decision: GateDecision
    expected_held_by: tuple[str, ...]
    expected_wait_for: tuple[int, ...] = ()
    expected_reason_substring: str = ""
    candidate_id: str = ""


@dataclass(frozen=True)
class StackOracle:
    schema_version: str
    stack: str
    app: str
    license: str
    base_sha: str
    branches: dict[str, str]
    cases: tuple[OracleCase, ...]
    queue_scenarios: tuple[QueueScenario, ...]
    gate_scenarios: tuple[GateScenario, ...]


@dataclass(frozen=True)
class KnownGap:
    item_id: str
    reason: str
    note: str = ""


@dataclass(frozen=True)
class StackGaps:
    schema_version: str
    gaps: tuple[KnownGap, ...]

    def by_item_id(self) -> dict[str, KnownGap]:
        return {gap.item_id: gap for gap in self.gaps}


@dataclass(frozen=True)
class WitnessCaseRecord:
    case_id: str
    category: str
    left: str
    right: str
    ground_truth: GroundTruth
    left_alone_pass: bool
    right_alone_pass: bool
    clean_git_merge: bool
    merged_pass: bool
    verified: bool
    witness_test: str


@dataclass(frozen=True)
class WitnessSummary:
    schema_version: str
    stack: str
    base_sha: str
    oracle_sha256: str
    bundle_sha256: str
    generated_at: str
    cases: tuple[WitnessCaseRecord, ...]


def file_sha256(path: Path) -> str:
    """Return lowercase hex SHA-256 of the raw file bytes at `path`."""
    if not path.is_file():
        raise ValueError(f"missing required file for SHA-256 digest: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json_mapping(path: Path, context: str) -> Mapping[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"missing {context} file: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"{context} must be a JSON object: {path}")
    return raw


def _req_str(m: Mapping[str, Any], key: str, ctx: str, *, allow_empty: bool = False) -> str:
    if key not in m:
        raise ValueError(f"{ctx} missing required field {key!r}")
    val = m[key]
    if not isinstance(val, str):
        raise ValueError(f"{ctx}.{key} must be a string, got {type(val).__name__}")
    if not allow_empty and not val.strip():
        raise ValueError(f"{ctx}.{key} must not be empty")
    return val


def _opt_str(m: Mapping[str, Any], key: str, ctx: str, *, default: str | None = None) -> str | None:
    if key not in m or m[key] is None:
        return default
    val = m[key]
    if not isinstance(val, str):
        raise ValueError(f"{ctx}.{key} must be a string or null, got {type(val).__name__}")
    return val


def _req_bool(m: Mapping[str, Any], key: str, ctx: str) -> bool:
    if key not in m:
        raise ValueError(f"{ctx} missing required field {key!r}")
    val = m[key]
    if not isinstance(val, bool):
        raise ValueError(f"{ctx}.{key} must be a bool, got {type(val).__name__}")
    return val


def _req_seq(m: Mapping[str, Any], key: str, ctx: str) -> Sequence[Any]:
    if key not in m:
        raise ValueError(f"{ctx} missing required field {key!r}")
    val = m[key]
    if isinstance(val, (str, bytes, bytearray)) or not isinstance(val, Sequence):
        raise ValueError(f"{ctx}.{key} must be a list, got {type(val).__name__}")
    return val


def _req_str_tuple(m: Mapping[str, Any], key: str, ctx: str) -> tuple[str, ...]:
    seq = _req_seq(m, key, ctx)
    out: list[str] = []
    for idx, item in enumerate(seq):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{ctx}.{key}[{idx}] must be a non-empty string")
        out.append(item)
    return tuple(out)


def _opt_str_tuple(m: Mapping[str, Any], key: str, ctx: str) -> tuple[str, ...]:
    if key not in m or m[key] is None:
        return ()
    return _req_str_tuple(m, key, ctx)


def _opt_int_tuple(m: Mapping[str, Any], key: str, ctx: str) -> tuple[int, ...]:
    if key not in m or m[key] is None:
        return ()
    seq = _req_seq(m, key, ctx)
    out: list[int] = []
    for idx, item in enumerate(seq):
        if isinstance(item, bool) or not isinstance(item, int):
            raise ValueError(f"{ctx}.{key}[{idx}] must be an integer")
        out.append(item)
    return tuple(out)


def _req_literal(val: str, allowed: frozenset[str], ctx: str) -> str:
    if val not in allowed:
        raise ValueError(f"{ctx} has invalid value {val!r}; expected one of {sorted(allowed)}")
    return val


def _parse_case(raw: Any, idx: int, branches: Mapping[str, str]) -> OracleCase:
    ctx = f"oracle.cases[{idx}]"
    if not isinstance(raw, Mapping):
        raise ValueError(f"{ctx} must be an object")
    case_id = _req_str(raw, "id", ctx)
    category = _req_str(raw, "category", ctx)
    left = _req_str(raw, "left", ctx)
    right = _req_str(raw, "right", ctx)
    if left not in branches:
        raise ValueError(f"{ctx}.left {left!r} is not declared in oracle.branches")
    if right not in branches:
        raise ValueError(f"{ctx}.right {right!r} is not declared in oracle.branches")
    if left == right:
        raise ValueError(f"{ctx} left and right cannot be the same branch {left!r}")

    ground_truth = cast(
        GroundTruth,
        _req_literal(_req_str(raw, "ground_truth", ctx), _ALLOWED_GROUND_TRUTH, f"{ctx}.ground_truth"),
    )
    expected_outcome = cast(
        ExpectedOutcome,
        _req_literal(_req_str(raw, "expected_outcome", ctx), _ALLOWED_OUTCOMES, f"{ctx}.expected_outcome"),
    )
    expected_kind = _opt_str(raw, "expected_kind", ctx, default="") or ""
    if expected_outcome in ("hold", "serialize"):
        if not expected_kind:
            raise ValueError(f"{ctx}.expected_kind is required when expected_outcome is {expected_outcome!r}")
        _req_literal(expected_kind, _ALLOWED_INTERACTION_KINDS, f"{ctx}.expected_kind")
    elif expected_kind and expected_kind not in _ALLOWED_INTERACTION_KINDS:
        raise ValueError(f"{ctx}.expected_kind has invalid value {expected_kind!r}")

    expected_target_substring = _opt_str(raw, "expected_target_substring", ctx, default="") or ""
    unrelated_branch = _opt_str(raw, "unrelated_branch", ctx, default=None)
    if unrelated_branch is not None:
        if unrelated_branch not in branches:
            raise ValueError(f"{ctx}.unrelated_branch {unrelated_branch!r} is not declared in oracle.branches")
        if unrelated_branch in (left, right):
            raise ValueError(f"{ctx}.unrelated_branch {unrelated_branch!r} must be distinct from left/right")
    if category == "scoped_uncertain" and not unrelated_branch:
        raise ValueError(f"{ctx} has category 'scoped_uncertain' and must set a non-null unrelated_branch")

    witness_test = _req_str(raw, "witness_test", ctx)
    left_witness_test = _opt_str(raw, "left_witness_test", ctx, default=None)
    description = _opt_str(raw, "description", ctx, default="") or ""
    return OracleCase(
        id=case_id,
        category=category,
        left=left,
        right=right,
        ground_truth=ground_truth,
        expected_outcome=expected_outcome,
        expected_kind=expected_kind,
        expected_target_substring=expected_target_substring,
        unrelated_branch=unrelated_branch,
        witness_test=witness_test,
        left_witness_test=left_witness_test,
        description=description,
        expected_old=_opt_str(raw, "expected_old", ctx, default=None),
        expected_new=_opt_str(raw, "expected_new", ctx, default=None),
        learned_from=_opt_str(raw, "learned_from", ctx, default=None),
    )


def _parse_queue_scenario(raw: Any, idx: int, branches: Mapping[str, str]) -> QueueScenario:
    ctx = f"oracle.queue_scenarios[{idx}]"
    if not isinstance(raw, Mapping):
        raise ValueError(f"{ctx} must be an object")
    scenario_id = _req_str(raw, "id", ctx)
    refs = _req_str_tuple(raw, "refs", ctx)
    if not refs:
        raise ValueError(f"{ctx}.refs must not be empty")
    if len(set(refs)) != len(refs):
        raise ValueError(f"{ctx}.refs contains duplicate branch names")
    for ref in refs:
        if ref not in branches:
            raise ValueError(f"{ctx}.refs contains unknown branch {ref!r}")
    ref_set = set(refs)
    expected_held = _req_str_tuple(raw, "expected_held", ctx)
    expected_parallel_refs = _req_str_tuple(raw, "expected_parallel_refs", ctx)
    expected_serialized_refs = _opt_str_tuple(raw, "expected_serialized_refs", ctx)
    for field_name, items in (
        ("expected_held", expected_held),
        ("expected_parallel_refs", expected_parallel_refs),
        ("expected_serialized_refs", expected_serialized_refs),
    ):
        for ref in items:
            if ref not in ref_set:
                raise ValueError(f"{ctx}.{field_name} references {ref!r} which is not in refs")
    overlap = set(expected_held) & set(expected_parallel_refs)
    if overlap:
        raise ValueError(f"{ctx} has refs in both expected_held and expected_parallel_refs: {sorted(overlap)}")
    return QueueScenario(
        id=scenario_id,
        refs=refs,
        expected_held=expected_held,
        expected_parallel_refs=expected_parallel_refs,
        expected_serialized_refs=expected_serialized_refs,
    )


def _parse_gate_scenario(
    raw: Any, idx: int, branches: Mapping[str, str], base_sha: str
) -> GateScenario:
    ctx = f"oracle.gate_scenarios[{idx}]"
    if not isinstance(raw, Mapping):
        raise ValueError(f"{ctx} must be an object")
    scenario_id = _req_str(raw, "id", ctx)
    kind = _req_str(raw, "kind", ctx)
    main_ref = _req_str(raw, "main_ref", ctx)
    if main_ref != "main" and main_ref != base_sha and main_ref not in branches:
        raise ValueError(f"{ctx}.main_ref {main_ref!r} must be 'main', base_sha, or in oracle.branches")
    candidate_ref = _req_str(raw, "candidate_ref", ctx)
    if candidate_ref not in branches:
        raise ValueError(f"{ctx}.candidate_ref {candidate_ref!r} is not in oracle.branches")

    raw_peers = _req_seq(raw, "peers", ctx) if "peers" in raw else ()
    peers: list[GateScenarioPeer] = []
    for p_idx, p_raw in enumerate(raw_peers):
        p_ctx = f"{ctx}.peers[{p_idx}]"
        if not isinstance(p_raw, Mapping):
            raise ValueError(f"{p_ctx} must be an object")
        peer_id = _req_str(p_raw, "id", p_ctx)
        peer_ref = _opt_str(p_raw, "ref", p_ctx, default=None)
        if peer_ref is not None and peer_ref not in branches and peer_ref != "main" and peer_ref != base_sha:
            raise ValueError(f"{p_ctx}.ref {peer_ref!r} is not in oracle.branches")
        peer_status = _opt_str(p_raw, "status", p_ctx, default="submitted") or "submitted"
        peers.append(GateScenarioPeer(id=peer_id, ref=peer_ref, status=peer_status))

    pair_holds_raw = _opt_str(raw, "pair_holds", ctx, default="block") or "block"
    pair_holds = cast(PairHoldsMode, _req_literal(pair_holds_raw, _ALLOWED_PAIR_HOLDS, f"{ctx}.pair_holds"))
    expected_decision = cast(
        GateDecision,
        _req_literal(_req_str(raw, "expected_decision", ctx), _ALLOWED_DECISIONS, f"{ctx}.expected_decision"),
    )
    expected_held_by = _opt_str_tuple(raw, "expected_held_by", ctx)
    expected_wait_for = _opt_int_tuple(raw, "expected_wait_for", ctx)
    expected_reason_substring = _opt_str(raw, "expected_reason_substring", ctx, default="") or ""
    candidate_id = _opt_str(raw, "candidate_id", ctx, default="") or ""
    return GateScenario(
        id=scenario_id,
        kind=kind,
        main_ref=main_ref,
        candidate_ref=candidate_ref,
        peers=tuple(peers),
        pair_holds=pair_holds,
        expected_decision=expected_decision,
        expected_held_by=expected_held_by,
        expected_wait_for=expected_wait_for,
        expected_reason_substring=expected_reason_substring,
        candidate_id=candidate_id,
    )


def load_stack_oracle(stack_dir: Path, *, strict_matrix: bool = True) -> StackOracle:
    """Load and validate `<stack_dir>/oracle.json` against `grounding-oracle/1`."""
    raw = _load_json_mapping(stack_dir / "oracle.json", "oracle")
    schema_version = _req_str(raw, "schema_version", "oracle")
    if schema_version != ORACLE_SCHEMA_VERSION:
        raise ValueError(f"unsupported oracle schema_version {schema_version!r}; expected {ORACLE_SCHEMA_VERSION!r}")

    stack = _req_str(raw, "stack", "oracle")
    app = _req_str(raw, "app", "oracle")
    license_name = _req_str(raw, "license", "oracle")
    base_sha = _req_str(raw, "base_sha", "oracle")
    if not _HEX_SHA_RE.match(base_sha):
        raise ValueError(f"oracle.base_sha must be a 40- or 64-char hex SHA, got {base_sha!r}")

    raw_branches = raw.get("branches")
    if not isinstance(raw_branches, Mapping) or not raw_branches:
        raise ValueError("oracle.branches must be a non-empty object")
    branches: dict[str, str] = {}
    for b_name, desc in raw_branches.items():
        if not isinstance(b_name, str) or not b_name.strip():
            raise ValueError("oracle.branches keys must be non-empty strings")
        if not isinstance(desc, str):
            raise ValueError(f"oracle.branches[{b_name!r}] description must be a string")
        branches[b_name] = desc

    raw_cases = _req_seq(raw, "cases", "oracle")
    if not raw_cases:
        raise ValueError("oracle.cases must not be empty")
    cases = tuple(_parse_case(item, idx, branches) for idx, item in enumerate(raw_cases))
    case_ids = [c.id for c in cases]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("oracle.cases contains duplicate case IDs")

    if strict_matrix:
        present_cats = {c.category for c in cases}
        missing = sorted(MANDATORY_CATEGORIES - present_cats)
        if missing:
            raise ValueError(f"oracle.cases missing mandatory categories: {missing}")

    raw_queues = _req_seq(raw, "queue_scenarios", "oracle") if "queue_scenarios" in raw else ()
    queues = tuple(_parse_queue_scenario(item, idx, branches) for idx, item in enumerate(raw_queues))
    if len({q.id for q in queues}) != len(queues):
        raise ValueError("oracle.queue_scenarios contains duplicate IDs")

    raw_gates = _req_seq(raw, "gate_scenarios", "oracle") if "gate_scenarios" in raw else ()
    gates = tuple(_parse_gate_scenario(item, idx, branches, base_sha) for idx, item in enumerate(raw_gates))
    if len({g.id for g in gates}) != len(gates):
        raise ValueError("oracle.gate_scenarios contains duplicate IDs")

    return StackOracle(
        schema_version=schema_version,
        stack=stack,
        app=app,
        license=license_name,
        base_sha=base_sha,
        branches=branches,
        cases=cases,
        queue_scenarios=queues,
        gate_scenarios=gates,
    )


def load_stack_gaps(stack_dir: Path) -> StackGaps:
    """Load and validate `<stack_dir>/known_gaps.json` against `grounding-gaps/1`."""
    raw = _load_json_mapping(stack_dir / "known_gaps.json", "known_gaps")
    schema_version = _req_str(raw, "schema_version", "known_gaps")
    if schema_version != GAPS_SCHEMA_VERSION:
        raise ValueError(f"unsupported known_gaps schema_version {schema_version!r}; expected {GAPS_SCHEMA_VERSION!r}")

    raw_gaps = _req_seq(raw, "gaps", "known_gaps")
    gaps: list[KnownGap] = []
    seen: set[str] = set()
    for idx, item in enumerate(raw_gaps):
        ctx = f"known_gaps.gaps[{idx}]"
        if not isinstance(item, Mapping):
            raise ValueError(f"{ctx} must be an object")
        item_id = _req_str(item, "item_id", ctx)
        if item_id in seen:
            raise ValueError(f"duplicate item_id {item_id!r} in known_gaps")
        seen.add(item_id)
        reason = _req_str(item, "reason", ctx)
        note = _opt_str(item, "note", ctx, default="") or ""
        gaps.append(KnownGap(item_id=item_id, reason=reason, note=note))
    return StackGaps(schema_version=schema_version, gaps=tuple(gaps))


def load_witness_summary(stack_dir: Path) -> WitnessSummary:
    """Load and validate `<stack_dir>/witnesses/summary.json` against `grounding-witness/1`."""
    raw = _load_json_mapping(stack_dir / "witnesses" / "summary.json", "witness summary")
    schema_version = _req_str(raw, "schema_version", "witness")
    if schema_version != WITNESS_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported witness schema_version {schema_version!r}; expected {WITNESS_SCHEMA_VERSION!r}"
        )
    stack = _req_str(raw, "stack", "witness")
    base_sha = _req_str(raw, "base_sha", "witness")
    oracle_sha256 = _req_str(raw, "oracle_sha256", "witness")
    bundle_sha256 = _req_str(raw, "bundle_sha256", "witness")
    generated_at = _req_str(raw, "generated_at", "witness")

    raw_cases = _req_seq(raw, "cases", "witness")
    cases: list[WitnessCaseRecord] = []
    for idx, item in enumerate(raw_cases):
        ctx = f"witness.cases[{idx}]"
        if not isinstance(item, Mapping):
            raise ValueError(f"{ctx} must be an object")
        gt = cast(
            GroundTruth,
            _req_literal(_req_str(item, "ground_truth", ctx), _ALLOWED_GROUND_TRUTH, f"{ctx}.ground_truth"),
        )
        cases.append(
            WitnessCaseRecord(
                case_id=_req_str(item, "case_id", ctx),
                category=_req_str(item, "category", ctx),
                left=_req_str(item, "left", ctx),
                right=_req_str(item, "right", ctx),
                ground_truth=gt,
                left_alone_pass=_req_bool(item, "left_alone_pass", ctx),
                right_alone_pass=_req_bool(item, "right_alone_pass", ctx),
                clean_git_merge=_req_bool(item, "clean_git_merge", ctx),
                merged_pass=_req_bool(item, "merged_pass", ctx),
                verified=_req_bool(item, "verified", ctx),
                witness_test=_req_str(item, "witness_test", ctx),
            )
        )
    return WitnessSummary(
        schema_version=schema_version,
        stack=stack,
        base_sha=base_sha,
        oracle_sha256=oracle_sha256,
        bundle_sha256=bundle_sha256,
        generated_at=generated_at,
        cases=tuple(cases),
    )


def save_witness_summary(stack_dir: Path, summary: WitnessSummary) -> Path:
    """Serialize `summary` to `<stack_dir>/witnesses/summary.json` with deterministic UTF-8 formatting."""
    out_path = stack_dir / "witnesses" / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": summary.schema_version,
        "stack": summary.stack,
        "base_sha": summary.base_sha,
        "oracle_sha256": summary.oracle_sha256,
        "bundle_sha256": summary.bundle_sha256,
        "generated_at": summary.generated_at,
        "cases": [
            {
                "case_id": c.case_id,
                "category": c.category,
                "left": c.left,
                "right": c.right,
                "ground_truth": c.ground_truth,
                "left_alone_pass": c.left_alone_pass,
                "right_alone_pass": c.right_alone_pass,
                "clean_git_merge": c.clean_git_merge,
                "merged_pass": c.merged_pass,
                "verified": c.verified,
                "witness_test": c.witness_test,
            }
            for c in summary.cases
        ],
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return out_path


def verify_witness_digests(stack_dir: Path, summary: WitnessSummary) -> None:
    """Verify SHA-256 digests of `oracle.json` and `application.bundle` (ignoring `known_gaps.json`)."""
    actual_oracle = file_sha256(stack_dir / "oracle.json")
    if actual_oracle != summary.oracle_sha256:
        raise ValueError(
            f"{stack_dir.name}: oracle.json SHA-256 mismatch "
            f"(current {actual_oracle[:12]} != witnessed {summary.oracle_sha256[:12]}); re-run witness verifier"
        )
    actual_bundle = file_sha256(stack_dir / "application.bundle")
    if actual_bundle != summary.bundle_sha256:
        raise ValueError(
            f"{stack_dir.name}: application.bundle SHA-256 mismatch "
            f"(current {actual_bundle[:12]} != witnessed {summary.bundle_sha256[:12]}); re-run witness verifier"
        )


__all__ = [
    "GAPS_SCHEMA_VERSION",
    "MANDATORY_CATEGORIES",
    "ORACLE_SCHEMA_VERSION",
    "WITNESS_SCHEMA_VERSION",
    "ExpectedOutcome",
    "GateDecision",
    "GateScenario",
    "GateScenarioPeer",
    "GroundTruth",
    "KnownGap",
    "OracleCase",
    "PairHoldsMode",
    "QueueScenario",
    "StackGaps",
    "StackOracle",
    "WitnessCaseRecord",
    "WitnessSummary",
    "file_sha256",
    "load_stack_gaps",
    "load_stack_oracle",
    "load_witness_summary",
    "save_witness_summary",
    "verify_witness_digests",
]
