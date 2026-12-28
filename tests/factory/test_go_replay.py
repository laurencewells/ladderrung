"""Live multi-MR replays on the frozen Go fixture (`go-evidence.tar.gz`, golang-gin-realworld-example-app, MIT).

Twelve branches `work/a..l` fork from one base. The pinned verdicts come from `go-evidence/oracle.json`,
where every collision pair fails `go test ./...` once merged and every control pair passes (witness log
`go-evidence/witnesses/summary.txt`). The module cache must already hold the app's dependencies (gin,
gorm, sqlite); `go list` downloads them otherwise.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tarfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from rung.factory.adapters.registry import CompositeAdapter
from rung.factory.cache import GraphCache
from rung.factory.ir import Interaction, WavePlan
from rung.factory.planner import build_plan
from rung.factory.runner import execute_plan

pytestmark = pytest.mark.skipif(shutil.which("go") is None, reason="the Go toolchain is required for Go replays")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_ARCHIVE = _REPO_ROOT / "tests" / "fixtures" / "replays" / "go-evidence.tar.gz"
_BUNDLE = "go-evidence/application.bundle"
_ORACLE = "go-evidence/oracle.json"


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


@dataclass(frozen=True)
class _Replay:
    repo: Path
    adapter: CompositeAdapter
    cache: GraphCache
    oracle: dict[str, object]


@pytest.fixture(scope="module")
def replay(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Replay]:
    extract_dir = tmp_path_factory.mktemp("go-evidence")
    with tarfile.open(_ARCHIVE, "r:gz") as tf:
        tf.extract(_BUNDLE, path=extract_dir, filter="data")
        tf.extract(_ORACLE, path=extract_dir, filter="data")
    oracle = json.loads((extract_dir / _ORACLE).read_text(encoding="utf-8"))
    repo = tmp_path_factory.mktemp("go-replay") / "gin-realworld"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    _git(repo, "fetch", "-q", "--update-head-ok", str(extract_dir / _BUNDLE), "refs/heads/*:refs/heads/*")
    _git(repo, "checkout", "-q", "-f", "main")
    assert _git(repo, "rev-parse", "main") == oracle["base_sha"]
    cache_root = tmp_path_factory.mktemp("go-replay-cache")
    with pytest.MonkeyPatch.context() as mp, CompositeAdapter(repo) as adapter:
        mp.setenv("RUNG_CACHE_DIR", str(cache_root))
        yield _Replay(repo=repo, adapter=adapter, cache=GraphCache(cache_root / "factory"), oracle=oracle)


def _plan(r: _Replay, pattern: str) -> WavePlan:
    return build_plan(r.repo, base="main", pattern=pattern, adapter=r.adapter, cache=r.cache)


def _pair(plan: WavePlan, a: str, b: str) -> list[Interaction]:
    return [ix for ix in plan.interactions if {ix.left, ix.right} == {a, b}]


def _assert_clean(repo: Path) -> None:
    assert _git(repo, "status", "--porcelain", "--ignored") == ""


# Pinned `clear` pairs that the route behaviour rule (docs/evidence/2026-12-23-route-behaviour) sends to verification:
# work/f changes `makeUniqueSlug`, which the POST /api/articles handler calls, and work/j's new test reads that route
# (one article, so the new numbering never shows, and the merged tests pass). Never held; A policy choice.
_VERIFIED_THROUGH_A_ROUTE = {frozenset({"work/f", "work/j"}): "route:http:app:POST/api/articles"}


def test_full_queue_matches_every_pinned_pair_verdict(replay: _Replay) -> None:
    plan = _plan(replay, "work/*")
    pairs = replay.oracle["pairs"]
    assert isinstance(pairs, list)
    for entry in pairs:
        assert isinstance(entry, dict)
        left, right, expect = entry["left"], entry["right"], entry["expect"]
        hits = _pair(plan, left, right)
        route = _VERIFIED_THROUGH_A_ROUTE.get(frozenset({left, right}))
        if expect == "clear" and route is not None:
            assert [(ix.kind, ix.target) for ix in hits] == [("behaviour", route)], (left, right, hits)
        elif expect == "clear":
            assert hits == [], (left, right, hits)
        else:
            assert any(ix.kind == expect and entry["target"] in ix.target for ix in hits), (left, right, hits)
    _assert_clean(replay.repo)


def test_safe_queue_lands_in_one_parallel_wave(replay: _Replay) -> None:
    plan = _plan(replay, "work/[acgijl]")
    assert plan.interactions == ()
    assert plan.held == ()
    assert [(w.mode, set(w.refs)) for w in plan.waves] == [
        ("parallel_batch", {"work/a", "work/c", "work/g", "work/i", "work/j", "work/l"})
    ]
    _assert_clean(replay.repo)


def test_collision_queue_holds_the_contract_dependants_and_serializes_the_default_one(replay: _Replay) -> None:
    plan = _plan(replay, "work/[abhikl]")
    # 2026-12-19 (zero false holds): work/b's default meeting with work/a is serialized, never held.
    assert set(plan.held) == {"work/i", "work/l"}
    assert [(w.mode, set(w.refs)) for w in plan.waves][0] == ("parallel_batch", {"work/a", "work/h", "work/k"})
    assert [r for w in plan.waves if w.mode == "serialized_verify" for r in w.refs] == ["work/b"]
    assert any(ix.kind == "default" and {ix.left, ix.right} == {"work/a", "work/b"} for ix in plan.interactions)
    tickets = {t.ref: t for t in plan.repair_tickets}
    assert {ref: (t.reason_kind, t.blocked_by) for ref, t in tickets.items()} == {
        "work/i": ("contract", ("work/h",)),
        "work/l": ("contract", ("work/k",)),
    }
    for t in tickets.values():
        assert t.base_sha == replay.oracle["base_sha"]
        assert all(ix.left_spans and ix.right_spans for ix in t.interactions)
    # The route ticket points at the registration line, not only at the moved prefix in main.go.
    route_ix = tickets["work/l"].interactions[0]
    assert route_ix.left_spans[0].file == "articles/routers.go"
    assert route_ix.right_spans[0].file == "articles/tags_endpoint_test.go"

    result = execute_plan(replay.repo, plan, dry_run=True)
    assert set(result.held) == {"work/i", "work/l"}
    assert set(result.landed) == {"work/a", "work/h", "work/k", "work/b"}
    assert result.failed == ()
    _assert_clean(replay.repo)
