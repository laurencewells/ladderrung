"""Unified 4-stack deterministic grounding pytest gate over real MIT repositories."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from rung.factory.adapters import AdapterUnavailable
from rung.factory.adapters.pyright_lsp import resolve_pyright_langserver
from rung.factory.adapters.rust_analyzer_lsp import (
    resolve_cargo,
    resolve_rust_analyzer,
    resolve_rustc_version,
)
from tests.factory.grounding.runner import (
    CaseResult,
    GateResult,
    QueueResult,
    StackScorecard,
    evaluate_stack,
    resolve_ts_lib,
)
from tests.factory.grounding.schema import (
    StackGaps,
    StackOracle,
    load_stack_gaps,
    load_stack_oracle,
    load_witness_summary,
    verify_witness_digests,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_GROUNDING_ROOT = _REPO_ROOT / "tests" / "fixtures" / "grounding"

pytestmark = pytest.mark.slow

_STACK_DIRS: tuple[Path, ...] = tuple(
    sorted(
        (p for p in _GROUNDING_ROOT.iterdir() if p.is_dir() and (p / "oracle.json").is_file()),
        key=lambda p: p.name,
    )
)
if not _STACK_DIRS:
    raise RuntimeError(f"no grounding stack fixtures found under {_GROUNDING_ROOT}")

_STACK_NAMES: tuple[str, ...] = tuple(p.name for p in _STACK_DIRS)
_ORACLES: dict[str, StackOracle] = {p.name: load_stack_oracle(p) for p in _STACK_DIRS}
_GAPS: dict[str, StackGaps] = {p.name: load_stack_gaps(p) for p in _STACK_DIRS}

_STACK_PARAMS = [
    pytest.param(name, id=name, marks=pytest.mark.xdist_group(f"grounding-{name}"))
    for name in _STACK_NAMES
]


def _item_marks(stack_name: str, item_id: str) -> tuple[pytest.MarkDecorator, ...]:
    xdist_mark = pytest.mark.xdist_group(f"grounding-{stack_name}")
    gap = _GAPS[stack_name].by_item_id().get(item_id)
    if gap is None:
        return (xdist_mark,)
    return (
        xdist_mark,
        pytest.mark.xfail(strict=True, reason=gap.reason, raises=AssertionError),
    )


_CASE_PARAMS = [
    pytest.param(
        stack_name,
        case.id,
        id=f"{stack_name}-{case.id}",
        marks=_item_marks(stack_name, f"case:{case.id}"),
    )
    for stack_name in _STACK_NAMES
    for case in _ORACLES[stack_name].cases
]

_QUEUE_PARAMS = [
    pytest.param(
        stack_name,
        scenario.id,
        id=f"{stack_name}-{scenario.id}",
        marks=_item_marks(stack_name, f"queue:{scenario.id}"),
    )
    for stack_name in _STACK_NAMES
    for scenario in _ORACLES[stack_name].queue_scenarios
]

_GATE_PARAMS = [
    pytest.param(
        stack_name,
        scenario.id,
        id=f"{stack_name}-{scenario.id}",
        marks=_item_marks(stack_name, f"gate:{scenario.id}"),
    )
    for stack_name in _STACK_NAMES
    for scenario in _ORACLES[stack_name].gate_scenarios
]


def _ensure_stack_toolchain(stack_name: str) -> None:
    """Skip only when the stack's compiler binary is absent; fail loudly when Node is present without TS/Pyright."""
    if stack_name == "go-gin":
        if not (os.environ.get("RUNG_GO", "").strip() or shutil.which("go")):
            pytest.skip("Go toolchain (`go`) not found on PATH or $RUNG_GO")
    elif stack_name in ("ts-react", "ts-express"):
        if shutil.which("node") is None:
            pytest.skip(f"Node.js (`node`) not found on PATH for {stack_name}")
        if resolve_ts_lib() is None:
            pytest.fail(
                f"TypeScript package missing for {stack_name} while `node` is present; "
                "install .superpowers/ts-test-pkg or set $RUNG_TS_LIB",
                pytrace=False,
            )
    elif stack_name == "rust-axum":
        if resolve_cargo() is None or resolve_rustc_version() == "none":
            pytest.skip("Rust toolchain (`cargo`/`rustc`) not found on PATH, $RUNG_CARGO or ~/.cargo/bin")
        try:
            resolve_rust_analyzer()
        except AdapterUnavailable as exc:
            pytest.fail(
                f"rust-analyzer is required for {stack_name} while `rustc` is present: {exc}",
                pytrace=False,
            )
    elif stack_name == "py-fastapi":
        if shutil.which("node") is None:
            pytest.skip("Node.js (`node`) not found on PATH (required to run Pyright)")
        try:
            resolve_pyright_langserver(_GROUNDING_ROOT / stack_name)
        except AdapterUnavailable as exc:
            pytest.fail(
                f"Pyright is required for {stack_name} while `node` is present: {exc}",
                pytrace=False,
            )
    else:
        pytest.fail(f"Unknown grounding stack {stack_name!r}; add an explicit toolchain check", pytrace=False)


@pytest.fixture(scope="session")
def stack_scorecard() -> Callable[[str], StackScorecard]:
    """Evaluate each grounding stack at most once per pytest session."""
    cache: dict[str, StackScorecard] = {}
    errors: dict[str, BaseException] = {}

    def _get(stack_name: str) -> StackScorecard:
        if stack_name in errors:
            raise errors[stack_name]
        if stack_name not in cache:
            try:
                _ensure_stack_toolchain(stack_name)
                cache[stack_name] = evaluate_stack(_GROUNDING_ROOT / stack_name)
            except BaseException as exc:
                errors[stack_name] = exc
                raise
        return cache[stack_name]

    return _get


@pytest.mark.parametrize("stack_name", _STACK_PARAMS)
def test_witness_summary_matches_oracle_and_bundle(stack_name: str) -> None:
    stack_dir = _GROUNDING_ROOT / stack_name
    oracle = _ORACLES[stack_name]
    gaps = _GAPS[stack_name]

    summary = load_witness_summary(stack_dir)
    verify_witness_digests(stack_dir, summary)

    assert oracle.stack == stack_name
    assert summary.stack == oracle.stack
    assert summary.base_sha == oracle.base_sha
    assert {c.case_id for c in summary.cases} == {c.id for c in oracle.cases}
    unverified = [c.case_id for c in summary.cases if not c.verified]
    assert not unverified, f"{stack_name}: unverified witness case(s): {unverified}"

    valid_ids = (
        {f"case:{c.id}" for c in oracle.cases}
        | {f"queue:{q.id}" for q in oracle.queue_scenarios}
        | {f"gate:{g.id}" for g in oracle.gate_scenarios}
    )
    unknown_gap_ids = sorted(set(gaps.by_item_id()) - valid_ids)
    assert not unknown_gap_ids, f"{stack_name}: known_gaps.json references unknown item_id(s): {unknown_gap_ids}"


@pytest.mark.parametrize(("stack_name", "case_id"), _CASE_PARAMS)
def test_grounding_case(
    stack_scorecard: Callable[[str], StackScorecard], stack_name: str, case_id: str
) -> None:
    scorecard = stack_scorecard(stack_name)
    result: CaseResult | None = next((c for c in scorecard.cases if c.case_id == case_id), None)
    if result is None:
        raise RuntimeError(f"{stack_name}: missing case result for {case_id!r}")
    assert result.passed, (
        f"[{stack_name}] case:{case_id} ({result.category}) expected={result.expected_outcome} "
        f"actual={result.actual_outcome}: {result.detail}; interactions={list(result.interactions)}"
    )


@pytest.mark.parametrize(("stack_name", "scenario_id"), _QUEUE_PARAMS)
def test_grounding_queue_scenario(
    stack_scorecard: Callable[[str], StackScorecard], stack_name: str, scenario_id: str
) -> None:
    scorecard = stack_scorecard(stack_name)
    result: QueueResult | None = next((q for q in scorecard.queues if q.scenario_id == scenario_id), None)
    if result is None:
        raise RuntimeError(f"{stack_name}: missing queue result for {scenario_id!r}")
    assert result.passed, (
        f"[{stack_name}] queue:{scenario_id} failed: {result.detail} "
        f"(held={list(result.held)}, parallel={list(result.parallel_refs)}, "
        f"serialized={list(result.serialized_refs)})"
    )


@pytest.mark.parametrize(("stack_name", "scenario_id"), _GATE_PARAMS)
def test_grounding_gate_scenario(
    stack_scorecard: Callable[[str], StackScorecard], stack_name: str, scenario_id: str
) -> None:
    scorecard = stack_scorecard(stack_name)
    result: GateResult | None = next((g for g in scorecard.gates if g.scenario_id == scenario_id), None)
    if result is None:
        raise RuntimeError(f"{stack_name}: missing gate result for {scenario_id!r}")
    assert result.passed, (
        f"[{stack_name}] gate:{scenario_id} expected={result.expected_decision} "
        f"actual={result.actual_decision}: {result.detail} "
        f"(held_by={list(result.held_by)}, wait_for={list(result.wait_for)})"
    )


@pytest.mark.parametrize("stack_name", _STACK_PARAMS)
def test_grounding_repo_clean(stack_scorecard: Callable[[str], StackScorecard], stack_name: str) -> None:
    scorecard = stack_scorecard(stack_name)
    assert scorecard.repo_clean, f"[{stack_name}] extracted repository left dirty after evaluation"
