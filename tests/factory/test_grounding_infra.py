"""Unit and integration tests for the rapid grounding suite infrastructure (`tests.factory.grounding`)."""

from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import sys
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from rung.factory.cache import GraphCache
from rung.factory.gate import GateAnswer
from rung.factory.ir import (
    SCHEMA_VERSION,
    CommitGraph,
    Contract,
    FileFacts,
    Question,
    Reference,
    Span,
    Symbol,
    Uncertainty,
    ValueChange,
    Wave,
    WavePlan,
)
from tests.factory.grounding.runner import (
    CaseResult,
    FullScorecard,
    GateResult,
    QueueResult,
    StackScorecard,
    _bundle_heads,
    _ensure_extracted_repo,
    _evaluate_case,
    _evaluate_gate,
    _evaluate_queue,
    _repo_matches_bundle,
    evaluate_all,
    evaluate_stack,
    format_scorecard,
    resolve_ts_lib,
    scorecard_to_dict,
)
from tests.factory.grounding.runner import main as runner_main
from tests.factory.grounding.schema import (
    MANDATORY_CATEGORIES,
    GateScenario,
    QueueScenario,
    WitnessSummary,
    load_stack_gaps,
    load_stack_oracle,
    load_witness_summary,
    verify_witness_digests,
)
from tests.factory.grounding.witness import (
    _build_test_command,
    _link_dir,
    _prepare_stack_env,
    _unlink_dir,
    verify_stack_witnesses,
)


def _git(root: Path, *args: str, ts: int = 1_700_000_000) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test Author",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test Committer",
        "GIT_COMMITTER_EMAIL": "test@example.com",
        "GIT_AUTHOR_DATE": f"{ts} +0000",
        "GIT_COMMITTER_DATE": f"{ts} +0000",
    }
    proc = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=True,
    )
    return proc.stdout.strip()


def _commit_files(root: Path, files: Mapping[str, str], msg: str, ts: int) -> str:
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\n")
    _git(root, "add", "--", *sorted(files), ts=ts)
    _git(
        root,
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        msg,
        ts=ts,
    )
    return _git(root, "rev-parse", "HEAD")


def _branch(root: Path, name: str, base_sha: str, files: Mapping[str, str], ts: int) -> str:
    _git(root, "checkout", "-q", "-b", name, base_sha)
    sha = _commit_files(root, files, name, ts)
    _git(root, "checkout", "-q", "main")
    return sha


def _span(file: str, line: int = 1) -> Span:
    return Span(file=file, line=line, col=1, end_line=line, end_col=10)


class _SpyAdapter:
    """In-memory deterministic SemanticAdapter recording extract() calls per commit SHA."""

    def __init__(self, env_digest: str = "sha256:spy-env") -> None:
        self._env_digest = env_digest
        self._graphs: dict[str, dict[str, FileFacts]] = {}
        self.extract_calls: list[str] = []

    def register(self, commit_sha: str, files: dict[str, FileFacts]) -> None:
        self._graphs[commit_sha] = dict(files)

    def env_hash(self, repo_root: Path, commit_sha: str) -> str:
        return self._env_digest

    def extract(
        self,
        repo_root: Path,
        commit_sha: str,
        paths: Sequence[str] | None = None,
    ) -> CommitGraph:
        self.extract_calls.append(commit_sha)
        all_files = self._graphs.get(commit_sha, {})
        files = {p: ff for p, ff in all_files.items() if p in paths} if paths is not None else dict(all_files)
        return CommitGraph(
            commit_sha=commit_sha,
            env_hash=self._env_digest,
            adapter="spy",
            schema_version=SCHEMA_VERSION,
            files=files,
        )

    def __enter__(self) -> _SpyAdapter:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def close(self) -> None:
        return None


def _base_facts() -> dict[str, FileFacts]:
    return {
        "src/math.py": FileFacts(
            path="src/math.py",
            blob_sha="b0",
            symbols=(
                Symbol(
                    id="py:src/math.py#scale",
                    kind="fn",
                    name="scale",
                    span=_span("src/math.py", 1),
                    signature="(n: int, factor: int = 2) -> int",
                    defaults=(("factor", "2"),),
                    body_hash="sha256:scale-v0",
                    exports=("scale",),
                    positional=("n", "factor"),
                ),
                Symbol(
                    id="py:src/math.py#helper",
                    kind="fn",
                    name="helper",
                    span=_span("src/math.py", 5),
                    signature="(n: int) -> int",
                    defaults=(),
                    body_hash="sha256:helper-v0",
                    exports=("helper",),
                    positional=("n",),
                ),
                Symbol(
                    id="py:src/math.py#wrapper",
                    kind="fn",
                    name="wrapper",
                    span=_span("src/math.py", 9),
                    signature="(n: int) -> int",
                    defaults=(),
                    body_hash="sha256:wrapper-v0",
                    exports=("wrapper",),
                    positional=("n",),
                ),
            ),
            references=(
                Reference(
                    source_id="py:src/math.py#wrapper",
                    target_id="py:src/math.py#helper",
                    kind="call",
                    span=_span("src/math.py", 10),
                    explicit_args=("n",),
                    defaulted_args=(),
                    confidence="exact",
                    scope="src/math.py",
                    detail="helper(n)",
                    arity=1,
                ),
            ),
            contracts=(),
            uncertainties=(),
        ),
        "src/routes.py": FileFacts(
            path="src/routes.py",
            blob_sha="r0",
            symbols=(
                Symbol(
                    id="py:src/routes.py#list_items",
                    kind="fn",
                    name="list_items",
                    span=_span("src/routes.py", 1),
                    signature="() -> list[str]",
                    defaults=(),
                    body_hash="sha256:list-v0",
                    exports=("list_items",),
                ),
            ),
            references=(),
            contracts=(
                Contract(
                    id="ctr:items",
                    kind="route",
                    owner_id="http:app",
                    key_parts=("GET", "items"),
                    mode="define",
                    span=_span("src/routes.py", 1),
                    has_fallback=False,
                ),
            ),
            uncertainties=(),
        ),
        "src/model.py": FileFacts(
            path="src/model.py",
            blob_sha="m0",
            symbols=(
                Symbol(
                    id="py:src/model.py#Item",
                    kind="class",
                    name="Item",
                    span=_span("src/model.py", 1),
                    signature="class Item(name: str)",
                    defaults=(("name", ""),),
                    body_hash="sha256:item-v0",
                    exports=("Item",),
                ),
            ),
            references=(),
            contracts=(
                Contract(
                    id="ctr:wire-name",
                    kind="wire_field",
                    owner_id="Item",
                    key_parts=("name",),
                    mode="define",
                    span=_span("src/model.py", 2),
                    has_fallback=False,
                ),
            ),
            uncertainties=(),
        ),
        "src/other.py": FileFacts(
            path="src/other.py",
            blob_sha="o0",
            symbols=(),
            references=(),
            contracts=(),
            uncertainties=(),
        ),
    }


@dataclass(frozen=True)
class _BundleTemplate:
    bundle_bytes: bytes
    oracle_payload: dict[str, object]
    base_sha: str
    shas: dict[str, str]


@pytest.fixture(scope="module")
def full_bundle_template(tmp_path_factory: pytest.TempPathFactory) -> _BundleTemplate:
    """Build the 16-branch synthetic bundle once per module for fast isolated tests."""
    root = tmp_path_factory.mktemp("synthetic-src")
    src_repo = root / "demo-src"
    src_repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(src_repo)], check=True)
    base_files = {
        "src/math.py": (
            "def scale(n: int, factor: int = 2) -> int:\n    return n * factor\n\n"
            "def helper(n: int) -> int:\n    return n + 1\n\n"
            "def wrapper(n: int) -> int:\n    return helper(n)\n"
        ),
        "src/routes.py": "def list_items():\n    return ['a']\n",
        "src/model.py": "class Item:\n    name: str\n",
        "src/other.py": "def ping() -> str:\n    return 'pong'\n",
    }
    base_sha = _commit_files(src_repo, base_files, "base", 1_700_000_000)

    ts = 1_700_000_100
    branches_info: dict[str, tuple[str, dict[str, str], str]] = {
        "work/default-def": (
            "change default factor",
            {"src/math.py": base_files["src/math.py"].replace("factor: int = 2", "factor: int = 10")},
            "def",
        ),
        "work/default-use": (
            "call scale with default",
            {"src/use_default.py": "from src.math import scale\nx = scale(3)\n"},
            "default_use",
        ),
        "work/iface-def": (
            "rename scale param",
            {"src/math.py": base_files["src/math.py"].replace("n: int, factor", "val: int, factor")},
            "iface_def",
        ),
        "work/iface-use": (
            "call scale with n",
            {"src/use_iface.py": "from src.math import scale\nx = scale(3, 2)\n"},
            "iface_use",
        ),
        "work/wire-def": (
            "rename wire field name -> title",
            {"src/model.py": "class Item:\n    title: str\n"},
            "wire_def",
        ),
        "work/wire-use": (
            "read wire field name",
            {"src/use_wire.py": "def read_wire(d): return d['name']\n"},
            "wire_use",
        ),
        "work/route-def": (
            "move /items -> /catalog",
            {"src/routes.py": "def list_items():\n    return ['catalog']\n"},
            "route_def",
        ),
        "work/route-use": (
            "call /items",
            {"src/use_route.py": "URL = '/items'\n"},
            "route_use",
        ),
        "work/behav-def": (
            "change helper body",
            {"src/math.py": base_files["src/math.py"].replace("return n + 1", "return n + 100")},
            "behav_def",
        ),
        "work/behav-use": (
            "call helper directly",
            {"src/use_behav.py": "from src.math import helper\nx = helper(1)\n"},
            "behav_use",
        ),
        "work/indirect-use": (
            "call wrapper -> helper",
            {"src/use_indirect.py": "from src.math import wrapper\nx = wrapper(1)\n"},
            "indirect_use",
        ),
        "work/uncertain-use": (
            "dynamic call on helper",
            {"src/use_uncertain.py": "import src.math as m\nx = getattr(m, 'helper')(1)\n"},
            "uncertain_use",
        ),
        "work/explicit-arg": (
            "call scale with explicit arg",
            {"src/use_explicit.py": "from src.math import scale\nx = scale(3, 2)\n"},
            "explicit_arg",
        ),
        "work/additive-use": (
            "use Item cleanly",
            {"src/use_additive.py": "from src.model import Item\n"},
            "additive_use",
        ),
        "work/sibling-route": (
            "add sibling route /health",
            {"src/sibling.py": "HEALTH = '/health'\n"},
            "sibling_route",
        ),
        "work/unrelated": (
            "unrelated helper",
            {"src/other.py": "def ping() -> str:\n    return 'pong2'\n"},
            "unrelated",
        ),
    }

    shas: dict[str, str] = {}
    for b_name, (_desc, files, _tag) in branches_info.items():
        ts += 10
        shas[b_name] = _branch(src_repo, b_name, base_sha, files, ts)

    bundle_path = root / "application.bundle"
    _git(src_repo, "bundle", "create", str(bundle_path), "main", *branches_info.keys())

    cases = [
        {
            "id": "default_collision",
            "category": "default_collision",
            "left": "work/default-def",
            "right": "work/default-use",
            "ground_truth": "breaks_merged",
            "expected_outcome": "serialize",  # 2026-12-19 (policy: zero false holds): a default meeting is not proof
            "expected_kind": "default",
            "expected_target_substring": "scale",
            "unrelated_branch": None,
            "witness_test": "tests/test_default.py",
        },
        {
            "id": "interface_break",
            "category": "interface_break",
            "left": "work/iface-def",
            "right": "work/iface-use",
            "ground_truth": "breaks_merged",
            "expected_outcome": "hold",
            "expected_kind": "interface",
            "expected_target_substring": "scale",
            "unrelated_branch": None,
            "witness_test": "tests/test_iface.py",
        },
        {
            "id": "wire_contract",
            "category": "wire_contract",
            "left": "work/wire-def",
            "right": "work/wire-use",
            "ground_truth": "breaks_merged",
            "expected_outcome": "hold",
            "expected_kind": "contract",
            "expected_target_substring": "wire_field",
            "unrelated_branch": None,
            "witness_test": "tests/test_wire.py",
        },
        {
            "id": "route_contract",
            "category": "route_contract",
            "left": "work/route-def",
            "right": "work/route-use",
            "ground_truth": "breaks_merged",
            "expected_outcome": "hold",
            "expected_kind": "contract",
            "expected_target_substring": "route",
            "unrelated_branch": None,
            "witness_test": "tests/test_route.py",
        },
        {
            "id": "behaviour_direct",
            "category": "behaviour_direct",
            "left": "work/behav-def",
            "right": "work/behav-use",
            "ground_truth": "breaks_merged",
            "expected_outcome": "serialize",  # policy (b): a changed body met by a direct call is not proof
            "expected_kind": "behaviour",
            "expected_target_substring": "helper",
            "unrelated_branch": None,
            "witness_test": "tests/test_behav.py",
        },
        {
            "id": "behaviour_indirect",
            "category": "behaviour_indirect",
            "left": "work/behav-def",
            "right": "work/indirect-use",
            "ground_truth": "breaks_merged",
            "expected_outcome": "serialize",
            "expected_kind": "uncertain",
            "expected_target_substring": "helper",
            "unrelated_branch": None,
            "witness_test": "tests/test_indirect.py",
        },
        {
            "id": "scoped_uncertain",
            "category": "scoped_uncertain",
            "left": "work/behav-def",
            "right": "work/uncertain-use",
            "ground_truth": "breaks_merged",
            "expected_outcome": "serialize",
            "expected_kind": "uncertain",
            "expected_target_substring": "helper",
            "unrelated_branch": "work/unrelated",
            "witness_test": "tests/test_uncertain.py",
        },
        {
            "id": "control_explicit_arg",
            "category": "control_explicit_arg",
            "left": "work/default-def",
            "right": "work/explicit-arg",
            "ground_truth": "safe_merged",
            "expected_outcome": "clear",
            "expected_kind": "",
            "expected_target_substring": "",
            "unrelated_branch": None,
            "witness_test": "tests/test_explicit.py",
        },
        {
            "id": "control_additive_optional",
            "category": "control_additive_optional",
            "left": "work/iface-def",
            "right": "work/additive-use",
            "ground_truth": "safe_merged",
            "expected_outcome": "clear",
            "expected_kind": "",
            "expected_target_substring": "",
            "unrelated_branch": None,
            "witness_test": "tests/test_additive.py",
        },
        {
            "id": "control_sibling_route",
            "category": "control_sibling_route",
            "left": "work/route-def",
            "right": "work/sibling-route",
            "ground_truth": "safe_merged",
            "expected_outcome": "clear",
            "expected_kind": "",
            "expected_target_substring": "",
            "unrelated_branch": None,
            "witness_test": "tests/test_sibling.py",
        },
        {
            "id": "control_unrelated",
            "category": "control_unrelated",
            "left": "work/behav-def",
            "right": "work/unrelated",
            "ground_truth": "safe_merged",
            "expected_outcome": "clear",
            "expected_kind": "",
            "expected_target_substring": "",
            "unrelated_branch": None,
            "witness_test": "tests/test_unrelated.py",
        },
    ]

    oracle_payload: dict[str, object] = {
        "schema_version": "grounding-oracle/1",
        "stack": "demo",
        "app": "synthetic/demo",
        "license": "MIT",
        "base_sha": base_sha,
        "branches": {k: v[0] for k, v in branches_info.items()},
        "cases": cases,
        "queue_scenarios": [
            {
                "id": "safe_parallel_wave",
                "refs": ["work/explicit-arg", "work/additive-use", "work/sibling-route", "work/unrelated"],
                "expected_held": [],
                "expected_parallel_refs": [
                    "work/explicit-arg",
                    "work/additive-use",
                    "work/sibling-route",
                    "work/unrelated",
                ],
            },
            {
                "id": "mixed_collision_queue",
                "refs": [
                    "work/default-def",
                    "work/default-use",
                    "work/route-def",
                    "work/route-use",
                    "work/unrelated",
                ],
                "expected_held": ["work/route-use"],
                "expected_parallel_refs": ["work/default-def", "work/route-def", "work/unrelated"],
            },
        ],
        "gate_scenarios": [
            {
                "id": "stale_block_with_ticket",
                "kind": "stale_block",
                "main_ref": "work/route-def",
                "candidate_ref": "work/route-use",
                "peers": [],
                "pair_holds": "block",
                "expected_decision": "block",
                "expected_held_by": ["main"],
            },
            {
                "id": "pair_wait_mode",
                "kind": "pair_wait",
                "main_ref": "main",
                "candidate_ref": "work/route-use",
                "peers": [{"id": "pr-route-def", "ref": "work/route-def", "status": "submitted"}],
                "pair_holds": "wait",
                "expected_decision": "defer",
                "expected_held_by": ["PR 1"],
                "expected_wait_for": [1],
            },
            {
                "id": "parallel_allow",
                "kind": "parallel_allow",
                "main_ref": "main",
                "candidate_ref": "work/sibling-route",
                "peers": [{"id": "pr-unrelated", "ref": "work/unrelated", "status": "submitted"}],
                "pair_holds": "block",
                "expected_decision": "allow",
                "expected_held_by": [],
                "expected_wait_for": [],
            },
        ],
    }
    return _BundleTemplate(
        bundle_bytes=bundle_path.read_bytes(),
        oracle_payload=oracle_payload,
        base_sha=base_sha,
        shas=shas,
    )


def _materialize_stack(
    dest_root: Path,
    template: _BundleTemplate,
    *,
    stack_name: str = "demo",
    poison_unrelated_in_uncertain: bool = False,
) -> tuple[Path, _SpyAdapter]:
    stack_dir = dest_root / "grounding" / stack_name
    stack_dir.mkdir(parents=True, exist_ok=True)
    (stack_dir / "application.bundle").write_bytes(template.bundle_bytes)
    payload = dict(template.oracle_payload)
    payload["stack"] = stack_name
    (stack_dir / "oracle.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (stack_dir / "known_gaps.json").write_text(
        json.dumps({"schema_version": "grounding-gaps/1", "gaps": []}, indent=2) + "\n",
        encoding="utf-8",
    )

    base_sha = template.base_sha
    shas = template.shas

    base_map = _base_facts()
    spy = _SpyAdapter()
    spy.register(base_sha, base_map)

    def _with_file(path: str, ff: FileFacts) -> dict[str, FileFacts]:
        updated = dict(base_map)
        updated[path] = ff
        return updated

    spy.register(
        shas["work/default-def"],
        _with_file(
            "src/math.py",
            FileFacts(
                path="src/math.py",
                blob_sha="b1",
                symbols=(
                    Symbol(
                        id="py:src/math.py#scale",
                        kind="fn",
                        name="scale",
                        span=_span("src/math.py", 1),
                        signature="(n: int, factor: int = 2) -> int",
                        defaults=(("factor", "10"),),
                        body_hash="sha256:scale-v0",
                        exports=("scale",),
                        positional=("n", "factor"),
                    ),
                    *base_map["src/math.py"].symbols[1:],
                ),
                references=base_map["src/math.py"].references,
                contracts=(),
                uncertainties=(),
            ),
        ),
    )
    spy.register(
        shas["work/default-use"],
        _with_file(
            "src/use_default.py",
            FileFacts(
                path="src/use_default.py",
                blob_sha="du1",
                symbols=(),
                references=(
                    Reference(
                        source_id="py:src/use_default.py#<module>",
                        target_id="py:src/math.py#scale",
                        kind="call",
                        span=_span("src/use_default.py", 2),
                        explicit_args=(),
                        defaulted_args=("factor",),
                        confidence="exact",
                        scope="src/use_default.py",
                        detail="scale(3)",
                        arity=1,
                    ),
                ),
                contracts=(),
                uncertainties=(),
            ),
        ),
    )
    spy.register(
        shas["work/iface-def"],
        _with_file(
            "src/math.py",
            FileFacts(
                path="src/math.py",
                blob_sha="b2",
                symbols=(
                    Symbol(
                        id="py:src/math.py#scale",
                        kind="fn",
                        name="scale",
                        span=_span("src/math.py", 1),
                        signature="(val: int, factor: int = 2) -> int",
                        defaults=(("factor", "2"),),
                        body_hash="sha256:scale-v0",
                        exports=("scale",),
                        positional=("val", "factor"),
                    ),
                    *base_map["src/math.py"].symbols[1:],
                ),
                references=base_map["src/math.py"].references,
                contracts=(),
                uncertainties=(),
            ),
        ),
    )
    spy.register(
        shas["work/iface-use"],
        _with_file(
            "src/use_iface.py",
            FileFacts(
                path="src/use_iface.py",
                blob_sha="iu1",
                symbols=(),
                references=(
                    Reference(
                        source_id="py:src/use_iface.py#<module>",
                        target_id="py:src/math.py#scale",
                        kind="call",
                        span=_span("src/use_iface.py", 2),
                        explicit_args=("n", "factor"),
                        defaulted_args=(),
                        confidence="exact",
                        scope="src/use_iface.py",
                        detail="scale(3, 2)",
                        arity=2,
                    ),
                ),
                contracts=(),
                uncertainties=(),
            ),
        ),
    )
    spy.register(
        shas["work/wire-def"],
        _with_file(
            "src/model.py",
            FileFacts(
                path="src/model.py",
                blob_sha="m1",
                symbols=base_map["src/model.py"].symbols,
                references=(),
                contracts=(
                    Contract(
                        id="ctr:wire-title",
                        kind="wire_field",
                        owner_id="Item",
                        key_parts=("title",),
                        mode="define",
                        span=_span("src/model.py", 2),
                        has_fallback=False,
                    ),
                ),
                uncertainties=(),
            ),
        ),
    )
    spy.register(
        shas["work/wire-use"],
        _with_file(
            "src/use_wire.py",
            FileFacts(
                path="src/use_wire.py",
                blob_sha="wu1",
                symbols=(),
                references=(),
                contracts=(
                    Contract(
                        id="ctr:wire-read",
                        kind="wire_field",
                        owner_id="Item",
                        key_parts=("name",),
                        mode="read",
                        span=_span("src/use_wire.py", 1),
                        has_fallback=False,
                    ),
                ),
                uncertainties=(),
            ),
        ),
    )
    spy.register(
        shas["work/route-def"],
        _with_file(
            "src/routes.py",
            FileFacts(
                path="src/routes.py",
                blob_sha="r1",
                symbols=base_map["src/routes.py"].symbols,
                references=(),
                contracts=(
                    Contract(
                        id="ctr:catalog",
                        kind="route",
                        owner_id="http:app",
                        key_parts=("GET", "catalog"),
                        mode="define",
                        span=_span("src/routes.py", 1),
                        has_fallback=False,
                    ),
                ),
                uncertainties=(),
            ),
        ),
    )
    spy.register(
        shas["work/route-use"],
        _with_file(
            "src/use_route.py",
            FileFacts(
                path="src/use_route.py",
                blob_sha="ru1",
                symbols=(),
                references=(),
                contracts=(
                    Contract(
                        id="ctr:route-read",
                        kind="route",
                        owner_id="http:app",
                        key_parts=("GET", "items"),
                        mode="read",
                        span=_span("src/use_route.py", 1),
                        has_fallback=False,
                    ),
                ),
                uncertainties=(),
            ),
        ),
    )
    spy.register(
        shas["work/behav-def"],
        _with_file(
            "src/math.py",
            FileFacts(
                path="src/math.py",
                blob_sha="b3",
                symbols=(
                    base_map["src/math.py"].symbols[0],
                    Symbol(
                        id="py:src/math.py#helper",
                        kind="fn",
                        name="helper",
                        span=_span("src/math.py", 5),
                        signature="(n: int) -> int",
                        defaults=(),
                        body_hash="sha256:helper-v1",
                        exports=("helper",),
                        positional=("n",),
                    ),
                    base_map["src/math.py"].symbols[2],
                ),
                references=base_map["src/math.py"].references,
                contracts=(),
                uncertainties=(),
            ),
        ),
    )
    spy.register(
        shas["work/behav-use"],
        _with_file(
            "src/use_behav.py",
            FileFacts(
                path="src/use_behav.py",
                blob_sha="bu1",
                symbols=(),
                references=(
                    Reference(
                        source_id="py:src/use_behav.py#<module>",
                        target_id="py:src/math.py#helper",
                        kind="call",
                        span=_span("src/use_behav.py", 2),
                        explicit_args=("n",),
                        defaulted_args=(),
                        confidence="exact",
                        scope="src/use_behav.py",
                        detail="helper(1)",
                        arity=1,
                    ),
                ),
                contracts=(),
                uncertainties=(),
            ),
        ),
    )
    spy.register(
        shas["work/indirect-use"],
        _with_file(
            "src/use_indirect.py",
            FileFacts(
                path="src/use_indirect.py",
                blob_sha="ind1",
                symbols=(),
                references=(
                    Reference(
                        source_id="py:src/use_indirect.py#<module>",
                        target_id="py:src/math.py#wrapper",
                        kind="call",
                        span=_span("src/use_indirect.py", 2),
                        explicit_args=("n",),
                        defaulted_args=(),
                        confidence="exact",
                        scope="src/use_indirect.py",
                        detail="wrapper(1)",
                        arity=1,
                    ),
                ),
                contracts=(),
                uncertainties=(),
            ),
        ),
    )
    spy.register(
        shas["work/uncertain-use"],
        _with_file(
            "src/use_uncertain.py",
            FileFacts(
                path="src/use_uncertain.py",
                blob_sha="unc1",
                symbols=(),
                references=(),
                contracts=(),
                uncertainties=(
                    Uncertainty(
                        id="unc:getattr",
                        scope_file="src/math.py",
                        scope_symbol="py:src/math.py#helper",
                        kind="dynamic_call",
                        detail="getattr(m, 'helper')",
                        span=_span("src/use_uncertain.py", 2),
                    ),
                    *(
                        (
                            Uncertainty(
                                id="unc:poison-unrelated",
                                scope_file="src/other.py",
                                scope_symbol=None,
                                kind="dynamic_call",
                                detail="poison other.py",
                                span=_span("src/use_uncertain.py", 3),
                            ),
                        )
                        if poison_unrelated_in_uncertain
                        else ()
                    ),
                ),
            ),
        ),
    )
    spy.register(
        shas["work/explicit-arg"],
        _with_file(
            "src/use_explicit.py",
            FileFacts(
                path="src/use_explicit.py",
                blob_sha="ea1",
                symbols=(),
                references=(
                    Reference(
                        source_id="py:src/use_explicit.py#<module>",
                        target_id="py:src/math.py#scale",
                        kind="call",
                        span=_span("src/use_explicit.py", 2),
                        explicit_args=("factor",),
                        defaulted_args=(),
                        confidence="exact",
                        scope="src/use_explicit.py",
                        detail="scale(3, 2)",
                        arity=2,
                    ),
                ),
                contracts=(),
                uncertainties=(),
            ),
        ),
    )
    spy.register(
        shas["work/additive-use"],
        _with_file(
            "src/use_additive.py",
            FileFacts(
                path="src/use_additive.py",
                blob_sha="au1",
                symbols=(),
                references=(),
                contracts=(),
                uncertainties=(),
            ),
        ),
    )
    spy.register(
        shas["work/sibling-route"],
        _with_file(
            "src/sibling.py",
            FileFacts(
                path="src/sibling.py",
                blob_sha="sr1",
                symbols=(),
                references=(),
                contracts=(
                    Contract(
                        id="ctr:health",
                        kind="route",
                        owner_id="http:app",
                        key_parts=("GET", "health"),
                        mode="define",
                        span=_span("src/sibling.py", 1),
                        has_fallback=False,
                    ),
                ),
                uncertainties=(),
            ),
        ),
    )
    spy.register(
        shas["work/unrelated"],
        _with_file(
            "src/other.py",
            FileFacts(
                path="src/other.py",
                blob_sha="o1",
                symbols=(
                    Symbol(
                        id="py:src/other.py#ping",
                        kind="fn",
                        name="ping",
                        span=_span("src/other.py", 1),
                        signature="() -> str",
                        defaults=(),
                        body_hash="sha256:ping-v1",
                        exports=("ping",),
                    ),
                ),
                references=(),
                contracts=(),
                uncertainties=(),
            ),
        ),
    )
    return stack_dir, spy


def test_schema_rejects_missing_mandatory_category_or_unknown_branch(
    tmp_path: Path, full_bundle_template: _BundleTemplate
) -> None:
    assert len(MANDATORY_CATEGORIES) == 11
    stack_dir, _ = _materialize_stack(tmp_path, full_bundle_template)
    oracle = load_stack_oracle(stack_dir)
    assert oracle.stack == "demo"
    assert len(oracle.cases) == 11

    oracle_path = stack_dir / "oracle.json"
    raw = json.loads(oracle_path.read_text(encoding="utf-8"))

    # Missing mandatory category rejected under strict_matrix=True
    missing_cat = dict(raw)
    missing_cat["cases"] = [c for c in raw["cases"] if c["category"] != "route_contract"]
    oracle_path.write_text(json.dumps(missing_cat, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="route_contract"):
        load_stack_oracle(stack_dir)
    assert len(load_stack_oracle(stack_dir, strict_matrix=False).cases) == 10

    # Unknown branch rejected
    bad_branch = dict(raw)
    bad_cases = [dict(c) for c in raw["cases"]]
    bad_cases[0]["right"] = "work/nonexistent"
    bad_branch["cases"] = bad_cases
    oracle_path.write_text(json.dumps(bad_branch, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="work/nonexistent"):
        load_stack_oracle(stack_dir)

    # scoped_uncertain without unrelated_branch rejected
    no_unrelated = dict(raw)
    no_unrel_cases = [dict(c) for c in raw["cases"]]
    for c in no_unrel_cases:
        if c["category"] == "scoped_uncertain":
            c["unrelated_branch"] = None
    no_unrelated["cases"] = no_unrel_cases
    oracle_path.write_text(json.dumps(no_unrelated, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="unrelated_branch"):
        load_stack_oracle(stack_dir)


def test_witness_digest_fails_on_oracle_edit_but_allows_known_gaps_edit(
    tmp_path: Path, full_bundle_template: _BundleTemplate
) -> None:
    stack_dir, _ = _materialize_stack(tmp_path, full_bundle_template)
    oracle_path = stack_dir / "oracle.json"
    raw = json.loads(oracle_path.read_text(encoding="utf-8"))
    raw["cases"] = [c for c in raw["cases"] if c["id"] in ("default_collision", "control_explicit_arg")]
    oracle_path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")
    oracle = load_stack_oracle(stack_dir, strict_matrix=False)

    def _fake_runner(
        cmd: Sequence[str], cwd: Path, env: Mapping[str, str]
    ) -> subprocess.CompletedProcess[str]:
        has_left_math = "factor: int = 10" in (cwd / "src/math.py").read_text(encoding="utf-8")
        breaks = has_left_math and (cwd / "src/use_default.py").exists()
        return subprocess.CompletedProcess(cmd, 1 if breaks else 0, stdout="", stderr="")

    summary = verify_stack_witnesses(
        stack_dir,
        deps_root=tmp_path / "deps",
        worktree_root=tmp_path / "wt",
        strict_matrix=False,
        command_runner=_fake_runner,
    )
    assert summary.stack == oracle.stack
    assert len(summary.cases) == 2
    assert all(c.verified for c in summary.cases)

    loaded = load_witness_summary(stack_dir)
    verify_witness_digests(stack_dir, loaded)

    # Editing known_gaps.json must NOT invalidate witness digests
    (stack_dir / "known_gaps.json").write_text(
        json.dumps(
            {
                "schema_version": "grounding-gaps/1",
                "gaps": [{"item_id": "case:control_explicit_arg", "reason": "tracked"}],
            }
        ),
        encoding="utf-8",
    )
    gaps = load_stack_gaps(stack_dir)
    assert len(gaps.gaps) == 1
    verify_witness_digests(stack_dir, loaded)

    # Editing oracle.json MUST fail verify_witness_digests
    orig_oracle = oracle_path.read_text(encoding="utf-8")
    oracle_path.write_text(orig_oracle + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="oracle.json"):
        verify_witness_digests(stack_dir, loaded)
    oracle_path.write_text(orig_oracle, encoding="utf-8")
    verify_witness_digests(stack_dir, loaded)

    # Editing application.bundle MUST fail verify_witness_digests
    bundle_path = stack_dir / "application.bundle"
    bundle_path.write_bytes(bundle_path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="application.bundle"):
        verify_witness_digests(stack_dir, loaded)


def test_witness_rejects_textual_merge_conflict_as_invalid_collision(tmp_path: Path) -> None:
    src_repo = tmp_path / "conflict-src"
    src_repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(src_repo)], check=True)
    base_sha = _commit_files(src_repo, {"shared.py": "VALUE = 1\n"}, "base", 1_700_000_000)
    _branch(src_repo, "work/left", base_sha, {"shared.py": "VALUE = 2\n"}, 1_700_000_010)
    _branch(src_repo, "work/right", base_sha, {"shared.py": "VALUE = 3\n"}, 1_700_000_020)

    stack_dir = tmp_path / "grounding" / "conflict-stack"
    stack_dir.mkdir(parents=True)
    _git(src_repo, "bundle", "create", str(stack_dir / "application.bundle"), "main", "work/left", "work/right")
    (stack_dir / "oracle.json").write_text(
        json.dumps(
            {
                "schema_version": "grounding-oracle/1",
                "stack": "conflict-stack",
                "app": "synthetic/conflict",
                "license": "MIT",
                "base_sha": base_sha,
                "branches": {"work/left": "edits shared", "work/right": "also edits shared"},
                "cases": [
                    {
                        "id": "conflict_pair",
                        "category": "behaviour_direct",
                        "left": "work/left",
                        "right": "work/right",
                        "ground_truth": "breaks_merged",
                        "expected_outcome": "hold",
                        "expected_kind": "behaviour",
                        "expected_target_substring": "VALUE",
                        "unrelated_branch": None,
                        "witness_test": "tests/test_shared.py",
                    }
                ],
                "queue_scenarios": [],
                "gate_scenarios": [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    def _always_pass(
        cmd: Sequence[str], cwd: Path, env: Mapping[str, str]
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    with pytest.raises(RuntimeError, match="merge"):
        verify_stack_witnesses(
            stack_dir,
            deps_root=tmp_path / "deps",
            worktree_root=tmp_path / "wt",
            strict_matrix=False,
            command_runner=_always_pass,
        )


def test_runner_uses_fresh_graph_cache_per_invocation_and_warms_once_in_ok(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, full_bundle_template: _BundleTemplate
) -> None:
    stack_dir, spy = _materialize_stack(tmp_path, full_bundle_template)
    monkeypatch.setattr("rung.factory.gate.CompositeAdapter", lambda *_a, **_kw: spy)
    cache_root = tmp_path / "cache"

    score1 = evaluate_stack(stack_dir, cache_root=cache_root, adapter_factory=lambda _repo: spy)
    unique_commits = 1 + 16  # base_sha + 16 distinct branches
    assert len(spy.extract_calls) == unique_commits
    assert score1.repo_clean is True
    assert all(c.passed for c in score1.cases), [c for c in score1.cases if not c.passed]
    assert all(q.passed for q in score1.queues), [q for q in score1.queues if not q.passed]
    assert all(g.passed for g in score1.gates), [g for g in score1.gates if not g.passed]

    # Second invocation MUST re-extract O(K) commits into a fresh GraphCache (never stale disk IR)
    spy.extract_calls.clear()
    score2 = evaluate_stack(stack_dir, cache_root=cache_root, adapter_factory=lambda _repo: spy)
    assert len(spy.extract_calls) == unique_commits
    assert score2.repo_clean is True
    assert all(c.passed for c in score2.cases)


def test_runner_scoped_uncertain_verifies_unrelated_branch_stays_parallel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, full_bundle_template: _BundleTemplate
) -> None:
    stack_dir, spy = _materialize_stack(
        tmp_path, full_bundle_template, poison_unrelated_in_uncertain=True
    )
    raw = json.loads((stack_dir / "oracle.json").read_text(encoding="utf-8"))
    raw["cases"] = [c for c in raw["cases"] if c["id"] == "scoped_uncertain"]
    raw["queue_scenarios"] = []
    raw["gate_scenarios"] = []
    (stack_dir / "oracle.json").write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")

    monkeypatch.setattr("rung.factory.gate.CompositeAdapter", lambda *_a, **_kw: spy)
    score = evaluate_stack(
        stack_dir,
        cache_root=tmp_path / "cache",
        strict_matrix=False,
        adapter_factory=lambda _repo: spy,
    )
    unc_case = next(c for c in score.cases if c.case_id == "scoped_uncertain")
    assert unc_case.passed is False
    assert "unrelated" in unc_case.detail.lower() or "parallel" in unc_case.detail.lower()


def test_runner_scorecard_format_and_compare_markers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, full_bundle_template: _BundleTemplate
) -> None:
    def _trim_oracle(stack_dir: Path) -> None:
        raw = json.loads((stack_dir / "oracle.json").read_text(encoding="utf-8"))
        keep_ids = {"default_collision", "behaviour_indirect", "scoped_uncertain", "control_explicit_arg"}
        raw["cases"] = [c for c in raw["cases"] if c["id"] in keep_ids]
        raw["queue_scenarios"] = raw["queue_scenarios"][:1]
        raw["gate_scenarios"] = raw["gate_scenarios"][:1]
        (stack_dir / "oracle.json").write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")

    stack_dir, spy = _materialize_stack(
        tmp_path / "v1", full_bundle_template, poison_unrelated_in_uncertain=True
    )
    _trim_oracle(stack_dir)
    monkeypatch.setattr("rung.factory.gate.CompositeAdapter", lambda *_a, **_kw: spy)

    # Mark scoped_uncertain in known_gaps.json: raw count MUST still show it as missed (0/1), not 1/1!
    (stack_dir / "known_gaps.json").write_text(
        json.dumps(
            {
                "schema_version": "grounding-gaps/1",
                "gaps": [{"item_id": "case:scoped_uncertain", "reason": "poisoned unrelated"}],
            }
        ),
        encoding="utf-8",
    )

    baseline_full = evaluate_all(
        stack_dir.parent,
        stacks=["demo"],
        cache_root=tmp_path / "cache1",
        strict_matrix=False,
        adapter_factory=lambda _repo: spy,
    )
    baseline_dict = scorecard_to_dict(baseline_full)
    rendered_base = format_scorecard(baseline_full)
    # the counts are what happened, known gap or not; the gap is marked and explained
    assert "4 planted merges on 1 app: 3 as expected, 1 known gap, 0 surprises" in rendered_base
    for label in ("Merges that break", "stopped for certain", "sent to verification", "MISSED, nothing said"):
        assert label in rendered_base
    assert "FALSE ALARM, held or asked" in rendered_base
    assert "Queue scenarios right" in rendered_base
    assert "Gate scenarios right" in rendered_base
    assert "p95" in rendered_base
    assert "poisoned unrelated" in rendered_base

    # Now fix scoped_uncertain -> verify +FIXED and -REGRESSED markers
    fixed_stack_dir, fixed_spy = _materialize_stack(
        tmp_path / "v2", full_bundle_template, stack_name="demo", poison_unrelated_in_uncertain=False
    )
    _trim_oracle(fixed_stack_dir)
    monkeypatch.setattr("rung.factory.gate.CompositeAdapter", lambda *_a, **_kw: fixed_spy)
    current_full = evaluate_all(
        fixed_stack_dir.parent,
        stacks=["demo"],
        cache_root=tmp_path / "cache2",
        strict_matrix=False,
        adapter_factory=lambda _repo: fixed_spy,
    )
    rendered_diff = format_scorecard(current_full, baseline=baseline_dict)
    assert "+FIXED" in rendered_diff
    assert "scoped_uncertain" in rendered_diff

    passing_baseline = scorecard_to_dict(current_full)
    regressed_diff = format_scorecard(baseline_full, baseline=passing_baseline)
    assert "-REGRESSED" in regressed_diff
    assert "scoped_uncertain" in regressed_diff


def test_runner_leaves_extracted_repo_clean_and_resolves_ts_lib(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, full_bundle_template: _BundleTemplate
) -> None:
    stack_dir, spy = _materialize_stack(tmp_path, full_bundle_template)
    raw = json.loads((stack_dir / "oracle.json").read_text(encoding="utf-8"))
    raw["cases"] = [c for c in raw["cases"] if c["id"] == "default_collision"]
    raw["queue_scenarios"] = []
    raw["gate_scenarios"] = []
    (stack_dir / "oracle.json").write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")

    cache_root = tmp_path / "cache"
    score = evaluate_stack(
        stack_dir,
        cache_root=cache_root,
        strict_matrix=False,
        adapter_factory=lambda _repo: spy,
    )
    assert score.repo_clean is True

    repos_dir = cache_root / "grounding-repos"
    extracted = list(repos_dir.iterdir())
    assert len(extracted) == 1
    assert _git(extracted[0], "status", "--porcelain", "--ignored") == ""

    # ts_lib resolution order: explicit > RUNG_TS_LIB > .superpowers/ts-test-pkg fallback
    explicit = tmp_path / "custom-ts"
    explicit.mkdir()
    assert resolve_ts_lib(explicit) == explicit

    env_ts = tmp_path / "env-ts"
    env_ts.mkdir()
    monkeypatch.setenv("RUNG_TS_LIB", str(env_ts))
    assert resolve_ts_lib(None) == env_ts

    monkeypatch.delenv("RUNG_TS_LIB", raising=False)
    auto = resolve_ts_lib(None)
    repo_fallback = Path(__file__).resolve().parents[2] / ".superpowers" / "ts-test-pkg" / "node_modules" / "typescript"
    if (repo_fallback / "lib" / "typescript.js").is_file():
        assert auto == repo_fallback
    else:
        assert auto is None


def test_witness_ts_react_loads_env_example_without_writing_dot_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("VITE_APP_API_URL", raising=False)
    monkeypatch.delenv("VITE_APP_ENABLE_API_MOCKING", raising=False)
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / "package.json").write_text('{"name": "demo"}\n', encoding="utf-8")
    (wt / ".env.example").write_text(
        "# comment\nVITE_APP_API_URL=https://api.example.invalid\nVITE_APP_ENABLE_API_MOCKING=true\n",
        encoding="utf-8",
    )
    cwd, env, links = _prepare_stack_env("ts-react", wt, tmp_path / "deps", link_deps=False)
    assert cwd == wt
    assert links == []
    assert env["VITE_APP_API_URL"] == "https://api.example.invalid"
    assert env["VITE_APP_ENABLE_API_MOCKING"] == "true"
    assert not (wt / ".env").exists()


def test_format_scorecard_empty_stacks() -> None:
    rendered = format_scorecard(FullScorecard(stacks=(), total_duration_ms=0.0))
    assert "0 planted merges on 0 apps" in rendered
    assert "Merges that break" in rendered


def _case(case_id: str, truth: str, expected: str, actual: str, *, passed: bool, gap: str | None = None) -> CaseResult:
    return CaseResult(case_id, case_id, expected, actual, passed, gap, 1.0, "ok" if passed else "no meeting", (),
                      ground_truth=truth)


def _two_stack_report() -> str:
    breaks, safe = "breaks_merged", "safe_merged"
    first = replace(_stack_card(), stack="go-gin", cases=(
        _case("route_contract", breaks, "hold", "hold", passed=True),
        _case("behaviour_over_http", breaks, "serialize", "clear", passed=False, gap="routes carry no behaviour"),
        _case("control_unrelated", safe, "clear", "clear", passed=True),
    ))
    second = replace(_stack_card(), stack="ts-react", cases=(
        _case("route_contract", breaks, "hold", "clear", passed=False),
        _case("policy_by_key", breaks, "ask", "ask", passed=True),
        _case("control_unrelated", safe, "clear", "hold", passed=False),
    ))
    return format_scorecard(FullScorecard(stacks=(first, second), total_duration_ms=1.0))


def _row(rendered: str, label: str) -> list[str]:
    line = next(ln for ln in rendered.splitlines() if ln.strip().startswith(label))
    return line.strip()[len(label):].split()


def test_scorecard_counts_what_happened_to_breaking_and_safe_merges() -> None:
    rendered = _two_stack_report()
    assert "6 planted merges on 2 apps: 3 as expected, 1 known gap, 2 surprises" in rendered
    assert _row(rendered, "Merges that break") == ["2", "2", "4"]
    assert _row(rendered, "stopped for certain") == ["1", "0", "1"]
    assert _row(rendered, "agent asked") == ["0", "1", "1"]
    assert _row(rendered, "MISSED, nothing said") == ["1", "1", "2"]
    assert _row(rendered, "Merges that are safe") == ["1", "1", "2"]
    assert _row(rendered, "let through") == ["1", "0", "1"]
    assert _row(rendered, "FALSE ALARM, held or asked") == ["0", "1", "1"]


def test_scorecard_grid_says_what_each_planted_merge_got() -> None:
    rendered = _two_stack_report()
    assert _row(rendered, "route contract") == ["held", "MISSED!"]
    assert _row(rendered, "behaviour over http") == ["MISSED*", "-"]
    assert _row(rendered, "policy by key") == ["-", "asked"]
    assert _row(rendered, "unrelated") == ["let", "through", "HELD!"]


def test_scorecard_lists_surprises_apart_from_known_gaps() -> None:
    rendered = _two_stack_report()
    surprises, gaps = rendered.index("Surprises"), rendered.index("Known gaps")
    assert surprises < gaps
    assert "go-gin behaviour_over_http" in rendered[gaps:]
    assert "routes carry no behaviour" in rendered[gaps:]
    assert "ts-react route_contract: wanted hold, got clear" in rendered[surprises:gaps]
    assert rendered.isascii()  # a Windows console prints it as it is


def test_evaluate_queue_rejects_split_parallel_waves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, full_bundle_template: _BundleTemplate
) -> None:
    stack_dir, spy = _materialize_stack(tmp_path, full_bundle_template)
    oracle = load_stack_oracle(stack_dir)
    repo = _ensure_extracted_repo(stack_dir, oracle, tmp_path / "cache")
    cache = GraphCache(tmp_path / "ir")
    scenario = QueueScenario(
        id="split_wave_check",
        refs=("work/explicit-arg", "work/unrelated"),
        expected_held=(),
        expected_parallel_refs=("work/explicit-arg", "work/unrelated"),
    )

    monkeypatch.setattr(
        "tests.factory.grounding.runner.build_plan",
        lambda *_a, **_kw: WavePlan(
            base_ref="main",
            base_sha=oracle.base_sha,
            env_hash="sha256:spy-env",
            plan_hash="sha256:split",
            mrs=(),
            interactions=(),
            waves=(
                Wave(index=0, refs=("work/explicit-arg",), mode="parallel_batch"),
                Wave(index=1, refs=("work/unrelated",), mode="parallel_batch"),
            ),
            held=(),
            repair_tickets=(),
        ),
    )
    split_res = _evaluate_queue(repo, oracle, scenario, spy, cache, {})
    assert split_res.passed is False
    assert "single parallel_batch" in split_res.detail

    monkeypatch.setattr(
        "tests.factory.grounding.runner.build_plan",
        lambda *_a, **_kw: WavePlan(
            base_ref="main",
            base_sha=oracle.base_sha,
            env_hash="sha256:spy-env",
            plan_hash="sha256:single",
            mrs=(),
            interactions=(),
            waves=(
                Wave(index=0, refs=("work/explicit-arg", "work/unrelated"), mode="parallel_batch"),
            ),
            held=(),
            repair_tickets=(),
        ),
    )
    single_res = _evaluate_queue(repo, oracle, scenario, spy, cache, {})
    assert single_res.passed is True


def test_evaluate_stack_category_filter_warms_only_referenced_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, full_bundle_template: _BundleTemplate
) -> None:
    stack_dir, spy = _materialize_stack(tmp_path, full_bundle_template)
    monkeypatch.setattr("rung.factory.gate.CompositeAdapter", lambda *_a, **_kw: spy)

    score_default = evaluate_stack(
        stack_dir,
        cache_root=tmp_path / "cache1",
        categories=["default_collision"],
        adapter_factory=lambda _repo: spy,
    )
    assert [c.case_id for c in score_default.cases] == ["default_collision"]
    assert score_default.cases[0].passed is True
    assert score_default.queues == ()
    assert score_default.gates == ()
    assert set(spy.extract_calls) == {
        full_bundle_template.base_sha,
        full_bundle_template.shas["work/default-def"],
        full_bundle_template.shas["work/default-use"],
    }
    assert len(spy.extract_calls) == 3

    spy.extract_calls.clear()
    monkeypatch.setattr(
        "tests.factory.grounding.runner.CompositeAdapter",
        lambda *_a, **_kw: spy,
    )
    exit_code = runner_main(
        [
            "--root",
            str(stack_dir.parent),
            "--stack",
            "demo",
            "--category",
            "scoped_uncertain",
            "--cache-root",
            str(tmp_path / "cache2"),
        ]
    )
    assert exit_code == 0
    assert set(spy.extract_calls) == {
        full_bundle_template.base_sha,
        full_bundle_template.shas["work/behav-def"],
        full_bundle_template.shas["work/uncertain-use"],
        full_bundle_template.shas["work/unrelated"],
    }
    assert len(spy.extract_calls) == 4


def test_ensure_extracted_repo_concurrent_calls_and_refresh_leave_no_temp_dirs(
    tmp_path: Path, full_bundle_template: _BundleTemplate
) -> None:
    stack_dir, _ = _materialize_stack(tmp_path, full_bundle_template)
    oracle = load_stack_oracle(stack_dir)
    cache_root = tmp_path / "cache"
    bundle_heads = _bundle_heads(stack_dir / "application.bundle")

    def _run_concurrent_extract(workers: int = 6) -> list[Path]:
        barrier = threading.Barrier(workers)

        def _worker() -> Path:
            barrier.wait(timeout=15)
            return _ensure_extracted_repo(stack_dir, oracle, cache_root)

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_worker) for _ in range(workers)]
            return [f.result(timeout=60) for f in futures]

    results = _run_concurrent_extract()
    repo_dir = results[0]
    assert all(r == repo_dir for r in results)
    assert _repo_matches_bundle(repo_dir, oracle, bundle_heads) is True
    assert list((cache_root / "grounding-repos").iterdir()) == [repo_dir]

    # Missing declared branch in bundle_heads must fail validation rather than passing silently.
    incomplete_heads = {k: v for k, v in bundle_heads.items() if k != "refs/heads/work/unrelated"}
    assert _repo_matches_bundle(repo_dir, oracle, incomplete_heads) is False

    # Dirty checkout triggers safe locked refresh via staging dir with zero leftover temp dirs.
    (repo_dir / "dirty.txt").write_text("untracked\n", encoding="utf-8")
    assert _repo_matches_bundle(repo_dir, oracle, bundle_heads) is False
    refreshed = _run_concurrent_extract()
    assert all(r == repo_dir for r in refreshed)
    assert not (repo_dir / "dirty.txt").exists()
    assert _repo_matches_bundle(repo_dir, oracle, bundle_heads) is True
    assert list((cache_root / "grounding-repos").iterdir()) == [repo_dir]


def test_evaluate_gate_allow_checks_empty_held_by(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, full_bundle_template: _BundleTemplate
) -> None:
    stack_dir, _ = _materialize_stack(tmp_path, full_bundle_template)
    oracle = load_stack_oracle(stack_dir)
    repo = _ensure_extracted_repo(stack_dir, oracle, tmp_path / "cache")
    cache = GraphCache(tmp_path / "ir")
    scenario = GateScenario(
        id="allow_check",
        kind="parallel_allow",
        main_ref="main",
        candidate_ref="work/unrelated",
        peers=(),
        pair_holds="block",
        expected_decision="allow",
        expected_held_by=(),
        expected_wait_for=(),
    )

    monkeypatch.setattr(
        "tests.factory.grounding.runner.run_gate",
        lambda *_a, **_kw: GateAnswer(
            decision="allow",
            status="clear",
            pr=1,
            held_by=("PR 1",),
            wait_for=(),
        ),
    )
    res = _evaluate_gate(
        repo,
        oracle,
        scenario,
        cache,
        {},
        ts_lib=None,
        pyright_bin=None,
        go_bin=None,
    )
    assert res.passed is False
    assert "held_by mismatch" in res.detail


def test_witness_unlink_dir_removes_dangling_link(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.mkdir()
    link = tmp_path / "node_modules"
    _link_dir(target, link)
    target.rmdir()

    _unlink_dir(link)
    assert not link.exists()
    assert not link.is_symlink()
    if hasattr(link, "is_junction"):
        assert not link.is_junction()


def test_grounding_suite_deselected_by_not_slow_marker() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/factory/test_grounding.py",
            "-m",
            "not slow",
            "--collect-only",
            "-q",
        ],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 5, (proc.returncode, proc.stdout, proc.stderr)
    assert "no tests collected" in proc.stdout
    assert "deselected" in proc.stdout


def test_witness_rust_axum_env_uses_external_cargo_target_dir_and_builds_cargo_test_cmd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_cargo = tmp_path / "bin" / "cargo"
    fake_cargo.parent.mkdir()
    fake_cargo.write_text("", encoding="utf-8")
    monkeypatch.setenv("RUNG_CARGO", str(fake_cargo))
    wt = tmp_path / "wt"
    wt.mkdir()
    deps_root = tmp_path / "deps"
    cwd, env, links = _prepare_stack_env("rust-axum", wt, deps_root, link_deps=False)
    assert cwd == wt
    assert links == []
    target = Path(env["CARGO_TARGET_DIR"])
    assert target == deps_root / "rust-axum" / "target"
    assert wt not in target.parents
    assert not (wt / "target").exists()

    cargo_bin = str(fake_cargo)
    assert _build_test_command("rust-axum", cwd, wt, "witness_routes::test_status_endpoint", deps_root) == [
        cargo_bin,
        "test",
        "--test",
        "witness_routes",
        "test_status_endpoint",
        "--",
        "--exact",
    ]
    assert _build_test_command("rust-axum", cwd, wt, "lib::test_foo", deps_root) == [
        cargo_bin,
        "test",
        "--lib",
        "test_foo",
        "--",
        "--exact",
    ]


def test_grounding_toolchain_check_rust_axum_skips_without_cargo_and_fails_without_rust_analyzer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rung.factory.adapters import AdapterUnavailable
    from tests.factory import test_grounding as tg

    monkeypatch.setattr(tg, "resolve_cargo", lambda explicit=None: None)
    monkeypatch.setattr(tg, "resolve_rustc_version", lambda: "rustc 1.80.0")
    with pytest.raises(pytest.skip.Exception):
        tg._ensure_stack_toolchain("rust-axum")

    monkeypatch.setattr(tg, "resolve_cargo", lambda explicit=None: Path("cargo"))
    monkeypatch.setattr(tg, "resolve_rustc_version", lambda: "none")
    with pytest.raises(pytest.skip.Exception):
        tg._ensure_stack_toolchain("rust-axum")

    monkeypatch.setattr(tg, "resolve_rustc_version", lambda: "rustc 1.80.0")

    def _missing(explicit: str | None = None) -> tuple[Path, str]:
        raise AdapterUnavailable("rust-analyzer missing")

    monkeypatch.setattr(tg, "resolve_rust_analyzer", _missing)
    with pytest.raises(pytest.fail.Exception, match="rust-analyzer"):
        tg._ensure_stack_toolchain("rust-axum")

    monkeypatch.setattr(tg, "resolve_rust_analyzer", lambda explicit=None: (Path("ra"), "1.0"))
    tg._ensure_stack_toolchain("rust-axum")


def _stack_card(
    *, case_passed: bool = True, case_gap: str | None = None, queue_passed: bool = True, gate_passed: bool = True,
    repo_clean: bool = True,
) -> StackScorecard:
    return StackScorecard(
        stack="go-gin",
        base_sha="0" * 40,
        total_duration_ms=1.0,
        warm_duration_ms=1.0,
        p50_ms=1.0,
        p95_ms=1.0,
        repo_clean=repo_clean,
        cases=(CaseResult("c1", "collision", "hold", "hold" if case_passed else "clear", case_passed, case_gap, 1.0,
                          "", ()),),
        queues=(QueueResult("q1", queue_passed, None, 1.0, (), (), (), ""),),
        gates=(GateResult("g1", gate_passed, None, 1.0, "allow", "allow" if gate_passed else "hold", (), (), ""),),
    )


def test_scorecard_failures_names_every_result_that_misses_its_oracle() -> None:
    from tests.factory.grounding.runner import scorecard_failures

    def card(**kw: object) -> FullScorecard:
        return FullScorecard(stacks=(_stack_card(**kw),), total_duration_ms=1.0)  # type: ignore[arg-type]

    assert scorecard_failures(card()) == []
    assert scorecard_failures(card(case_passed=False)) == ["go-gin case c1: expected hold, got clear"]
    # a miss recorded in known_gaps.json is expected; a known gap that now passes must be removed from the file
    assert scorecard_failures(card(case_passed=False, case_gap="recorded")) == []
    assert scorecard_failures(card(case_gap="recorded")) == ["go-gin case c1: passes, remove its known gap"]
    assert scorecard_failures(card(queue_passed=False)) == ["go-gin queue q1: missed its oracle"]
    assert scorecard_failures(card(gate_passed=False)) == ["go-gin gate g1: expected allow, got hold"]
    assert scorecard_failures(card(repo_clean=False)) == ["go-gin: left the extracted repo dirty"]


def test_runner_check_flag_exits_nonzero_only_on_a_miss(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.factory.grounding import runner

    def fake(ok: bool) -> object:
        return lambda *a, **k: FullScorecard(stacks=(_stack_card(case_passed=ok),), total_duration_ms=1.0)

    monkeypatch.setattr(runner, "evaluate_all", fake(True))
    assert runner_main(["--check"]) == 0
    monkeypatch.setattr(runner, "evaluate_all", fake(False))
    assert runner_main([]) == 0  # without --check the runner only reports
    assert runner_main(["--check"]) == 1
    assert "go-gin case c1: expected hold, got clear" in capsys.readouterr().out


def _asked(raw: dict[str, object], **fields: object) -> dict[str, object]:
    """The demo oracle with its default case expecting a question."""
    cases = [dict(c) for c in raw["cases"]]  # type: ignore[attr-defined]
    for c in cases:
        if c["category"] == "default_collision":
            c.update(expected_outcome="ask", expected_kind="", expected_target_substring="lib.ts#size", **fields)
    return {**raw, "cases": cases}


def _question(old: str = "10", new: str = "25", target: str = "ts:src/lib.ts#size") -> Question:
    spot = Span("src/lib.ts", 1, 1, 1, 1)
    change = ValueChange(old=old, new=new, known=True, consumer_id="ts:src/use.ts#pages", changed_id=target,
                         path=("ts:src/use.ts#pages", target), changed_by="work/default-def", digest="sha256:d",
                         changed_at=spot, used_at=spot)
    return Question(id="v1:q", ref="work/default-use", text="t", change=change)


def test_an_ask_case_needs_exactly_its_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, full_bundle_template: _BundleTemplate
) -> None:
    stack_dir, spy = _materialize_stack(tmp_path, full_bundle_template)
    path = stack_dir / "oracle.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(_asked(raw, expected_old="10", expected_new="25")), encoding="utf-8")
    oracle = load_stack_oracle(stack_dir)
    case = next(c for c in oracle.cases if c.expected_outcome == "ask")
    assert (case.expected_old, case.expected_new) == ("10", "25")
    calls: list[dict[str, object]] = []

    def outcome(*questions: Question, held: tuple[str, ...] = ()) -> bool:
        def plan(*_a: object, **kw: object) -> WavePlan:
            calls.append(kw)
            return WavePlan(base_ref=case.left, base_sha=oracle.base_sha, env_hash="e", plan_hash="p", mrs=(),
                            interactions=(), waves=(), held=held, repair_tickets=(), questions=questions)

        monkeypatch.setattr("tests.factory.grounding.runner.build_plan", plan)
        res = _evaluate_case(tmp_path, oracle, case, spy, GraphCache(tmp_path / "ir"), {})
        assert res.actual_outcome == ("hold" if held else "ask" if questions else "clear")
        return res.passed

    assert outcome(_question())
    assert calls[-1]["base"] == case.left and calls[-1]["refs"] == [case.right]
    assert calls[-1]["value_changes"] == "ask"
    assert not outcome()
    assert not outcome(_question(), _question())
    assert not outcome(_question(new="50"))
    assert not outcome(_question(target="ts:src/other.ts#size"))
    assert not outcome(_question(), held=(case.right,))

    path.write_text(json.dumps(_asked(raw, expected_old=10)), encoding="utf-8")
    with pytest.raises(ValueError, match="expected_old"):
        load_stack_oracle(stack_dir)


def test_a_clear_case_with_a_question_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, full_bundle_template: _BundleTemplate
) -> None:
    stack_dir, spy = _materialize_stack(tmp_path, full_bundle_template)
    oracle = load_stack_oracle(stack_dir)
    case = next(c for c in oracle.cases if c.expected_outcome == "clear")

    def passes(*questions: Question) -> bool:
        def plan(*_a: object, **kw: object) -> WavePlan:
            asked = kw.get("value_changes") == "ask"
            return WavePlan(base_ref="main", base_sha=oracle.base_sha, env_hash="e", plan_hash="p", mrs=(),
                            interactions=(), waves=(Wave(1, (case.left, case.right), "parallel_batch"),), held=(),
                            repair_tickets=(), questions=questions if asked else ())

        monkeypatch.setattr("tests.factory.grounding.runner.build_plan", plan)
        res = _evaluate_case(tmp_path, oracle, case, spy, GraphCache(tmp_path / "ir"), {})
        assert questions == () or "question" in res.detail
        return res.passed

    assert passes()
    assert not passes(_question())


def test_the_witness_tool_passes_its_time_limit_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.factory.grounding import witness

    (tmp_path / "ts-react").mkdir()
    (tmp_path / "ts-react" / "oracle.json").write_text("{}", encoding="utf-8")
    seen: list[object] = []

    def verify(_stack_dir: Path, **kw: object) -> WitnessSummary:
        seen.append(kw.get("timeout_s"))
        return WitnessSummary("v", "ts-react", "b", "o", "a", "now", ())

    monkeypatch.setattr(witness, "verify_stack_witnesses", verify)
    args = ["--stack", "ts-react", "--root", str(tmp_path)]
    assert witness.main(args) == 0
    assert witness.main([*args, "--timeout", "900"]) == 0
    assert seen == [120.0, 900.0]
