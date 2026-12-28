"""Tests for the KxK wave planner, stale-main detection, and N-way merge checks."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest

from rung.factory.cache import GraphCache
from rung.factory.git_ops import BranchRef, discover_branches
from rung.factory.git_ops import speculative_merge as real_speculative_merge
from rung.factory.ir import (
    SCHEMA_VERSION,
    CommitGraph,
    FileFacts,
    Reference,
    RepairTicket,
    Span,
    Symbol,
    Uncertainty,
    Wave,
)
from rung.factory.planner import build_plan


def _git(root: Path, *args: str, env: dict[str, str] | None = None) -> str:
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    merged_env.setdefault("GIT_AUTHOR_NAME", "Test Author")
    merged_env.setdefault("GIT_AUTHOR_EMAIL", "test@example.com")
    merged_env.setdefault("GIT_COMMITTER_NAME", "Test Committer")
    merged_env.setdefault("GIT_COMMITTER_EMAIL", "test@example.com")
    proc = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=merged_env,
        check=True,
    )
    return proc.stdout.strip()


def _commit(root: Path, message: str, timestamp: int) -> str:
    env = {
        "GIT_AUTHOR_DATE": f"{timestamp} +0000",
        "GIT_COMMITTER_DATE": f"{timestamp} +0000",
    }
    _git(
        root,
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "--allow-empty",
        "-m",
        message,
        env=env,
    )
    return _git(root, "rev-parse", "HEAD")


def _init_repo(tmp_path: Path, name: str = "repo") -> Path:
    root = tmp_path / name
    root.mkdir()
    subprocess.run(["git", "init", "-b", "main", str(root)], check=True, capture_output=True)
    return root


def _span(file: str, line: int = 1) -> Span:
    return Span(file=file, line=line, col=1, end_line=line, end_col=10)


class _FakeAdapter:
    """Deterministic in-memory SemanticAdapter backed by per-commit FileFacts."""

    def __init__(self, env_digest: str = "sha256:fake-env") -> None:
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
        if paths is not None:
            wanted = set(paths)
            files = {p: ff for p, ff in all_files.items() if p in wanted}
        else:
            files = dict(all_files)
        return CommitGraph(
            commit_sha=commit_sha,
            env_hash=self._env_digest,
            adapter="fake",
            schema_version=SCHEMA_VERSION,
            files=files,
        )

    def close(self) -> None:
        return None


def _use_disclosure_sym(file: str, initial_default: str) -> Symbol:
    return Symbol(
        id=f"ts:{file}#useDisclosure",
        kind="fn",
        name="useDisclosure",
        span=_span(file, 3),
        signature="(initial?: boolean) => void",
        defaults=(("initial", initial_default),),
        body_hash="sha256:body-disclosure",
        exports=("useDisclosure",),
    )


def _call_ref(caller_file: str, caller_name: str, target_id: str, *, explicit: bool, line: int = 10) -> Reference:
    return Reference(
        source_id=f"ts:{caller_file}#{caller_name}",
        target_id=target_id,
        kind="call",
        span=_span(caller_file, line),
        explicit_args=("initial",) if explicit else (),
        defaulted_args=() if explicit else ("initial",),
        confidence="exact",
        scope=caller_file,
        detail="useDisclosure(false)" if explicit else "useDisclosure()",
    )


def test_disjoint_mrs_batch_into_wave_1_and_a_default_meeting_is_serialized(tmp_path: Path) -> None:
    root = _init_repo(tmp_path)
    hook_file = "src/hooks/use-disclosure.ts"
    dialog_file = "src/components/dialog.tsx"
    drawer_file = "src/components/drawer.tsx"
    util_file = "src/utils/format.ts"
    sym_id = f"ts:{hook_file}#useDisclosure"

    for rel, content in (
        (hook_file, "export function useDisclosure(initial = false) {}\n"),
        (dialog_file, "export function Dialog() {}\n"),
        (drawer_file, "export function Drawer() {}\n"),
        (util_file, "export function noop() {}\n"),
    ):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    _git(root, "add", ".")
    main_sha = _commit(root, "base", 1_700_000_000)

    # Branch a: changes default of useDisclosure (false -> true)
    _git(root, "checkout", "-b", "a", main_sha)
    (root / hook_file).write_text("export function useDisclosure(initial = true) {}\n", encoding="utf-8")
    _git(root, "add", hook_file)
    a_sha = _commit(root, "a changes default", 1_700_000_100)

    # Branch b: adds defaulted call to useDisclosure (collides with a)
    _git(root, "checkout", "-b", "b", main_sha)
    (root / dialog_file).write_text("export function Dialog() { return useDisclosure(); }\n", encoding="utf-8")
    _git(root, "add", dialog_file)
    b_sha = _commit(root, "b calls without explicit arg", 1_700_000_200)

    # Branch c: adds explicit call to useDisclosure(false) (clear with a)
    _git(root, "checkout", "-b", "c", main_sha)
    (root / drawer_file).write_text("export function Drawer() { return useDisclosure(false); }\n", encoding="utf-8")
    _git(root, "add", drawer_file)
    c_sha = _commit(root, "c passes explicit arg", 1_700_000_300)

    # Branch g: disjoint utility change
    _git(root, "checkout", "-b", "g", main_sha)
    (root / util_file).write_text("export function formatDate() { return '2026'; }\n", encoding="utf-8")
    _git(root, "add", util_file)
    g_sha = _commit(root, "g disjoint util", 1_700_000_400)
    _git(root, "checkout", "main")

    adapter = _FakeAdapter()
    adapter.register(
        main_sha,
        {
            hook_file: FileFacts(hook_file, "h0", (_use_disclosure_sym(hook_file, "false"),), (), (), ()),
            dialog_file: FileFacts(dialog_file, "d0", (), (), (), ()),
            drawer_file: FileFacts(drawer_file, "w0", (), (), (), ()),
            util_file: FileFacts(util_file, "u0", (), (), (), ()),
        },
    )
    adapter.register(
        a_sha,
        {hook_file: FileFacts(hook_file, "h1", (_use_disclosure_sym(hook_file, "true"),), (), (), ())},
    )
    adapter.register(
        b_sha,
        {
            dialog_file: FileFacts(
                dialog_file,
                "d1",
                (),
                (_call_ref(dialog_file, "Dialog", sym_id, explicit=False),),
                (),
                (),
            )
        },
    )
    adapter.register(
        c_sha,
        {
            drawer_file: FileFacts(
                drawer_file,
                "w1",
                (),
                (_call_ref(drawer_file, "Drawer", sym_id, explicit=True),),
                (),
                (),
            )
        },
    )
    adapter.register(
        g_sha,
        {
            util_file: FileFacts(
                util_file,
                "u1",
                (
                    Symbol(
                        id=f"ts:{util_file}#formatDate",
                        kind="fn",
                        name="formatDate",
                        span=_span(util_file, 1),
                        signature="() => string",
                        defaults=(),
                        body_hash="sha256:fmt",
                        exports=("formatDate",),
                    ),
                ),
                (),
                (),
                (),
            )
        },
    )

    plan = build_plan(root, base="main", adapter=adapter)

    assert plan.base_ref == "main"
    assert plan.base_sha == main_sha
    assert plan.mrs == (("a", a_sha), ("b", b_sha), ("c", c_sha), ("g", g_sha))
    # 2026-12-19 (policy: zero false holds): a default change met by a caller that relies on it is never a hold;
    # the meeting is kept and the branch goes to serialized verification.
    assert plan.held == () and plan.repair_tickets == ()
    assert plan.waves[0] == Wave(index=1, refs=("a", "c", "g"), mode="parallel_batch")
    assert any(w.mode == "serialized_verify" and "b" in w.refs for w in plan.waves)
    meeting = [ix for ix in plan.interactions if ix.kind == "default"]
    assert len(meeting) == 1 and {meeting[0].left, meeting[0].right} == {"a", "b"}
    assert meeting[0].target == sym_id
    assert meeting[0].left_spans == (_span(hook_file, 3),)
    assert meeting[0].right_spans == (_span(dialog_file, 10),)
    # Each unique SHA (main + 4 branch heads) extracted at most once
    assert len(adapter.extract_calls) == 5
    assert set(adapter.extract_calls) == {main_sha, a_sha, b_sha, c_sha, g_sha}


def test_scoped_uncertainty_routes_to_serialized_verify_without_blocking_unrelated(tmp_path: Path) -> None:
    root = _init_repo(tmp_path)
    hook_file = "src/hooks/use-disclosure.ts"
    dyn_file = "src/components/dynamic.tsx"
    util_file = "src/utils/format.ts"
    sym_id = f"ts:{hook_file}#useDisclosure"

    for rel, content in (
        (hook_file, "export function useDisclosure() {}\n"),
        (dyn_file, "export function Dynamic() {}\n"),
        (util_file, "export function noop() {}\n"),
    ):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    _git(root, "add", ".")
    main_sha = _commit(root, "base", 1_700_000_000)

    _git(root, "checkout", "-b", "a", main_sha)
    (root / hook_file).write_text("export function useDisclosure() { return 1; }\n", encoding="utf-8")
    _git(root, "add", hook_file)
    a_sha = _commit(root, "a edits disclosure", 1_700_000_100)

    _git(root, "checkout", "-b", "d", main_sha)
    (root / dyn_file).write_text(
        "export function Dynamic(name: string) { return disclosure[name](); }\n",
        encoding="utf-8",
    )
    _git(root, "add", dyn_file)
    d_sha = _commit(root, "d dynamic call", 1_700_000_200)

    _git(root, "checkout", "-b", "g", main_sha)
    (root / util_file).write_text("export function helper() {}\n", encoding="utf-8")
    _git(root, "add", util_file)
    g_sha = _commit(root, "g unrelated", 1_700_000_300)
    _git(root, "checkout", "main")

    adapter = _FakeAdapter()
    adapter.register(
        main_sha,
        {
            hook_file: FileFacts(hook_file, "h0", (_use_disclosure_sym(hook_file, "false"),), (), (), ()),
            dyn_file: FileFacts(dyn_file, "dy0", (), (), (), ()),
            util_file: FileFacts(util_file, "u0", (), (), (), ()),
        },
    )
    a_sym = Symbol(
        id=sym_id,
        kind="fn",
        name="useDisclosure",
        span=_span(hook_file, 1),
        signature="(initial?: boolean) => void",
        defaults=(("initial", "false"),),
        body_hash="sha256:body-changed",
        exports=("useDisclosure",),
    )
    adapter.register(a_sha, {hook_file: FileFacts(hook_file, "h1", (a_sym,), (), (), ())})
    adapter.register(
        d_sha,
        {
            dyn_file: FileFacts(
                dyn_file,
                "dy1",
                (),
                (),
                (),
                (
                    Uncertainty(
                        id="unc:1",
                        scope_file=hook_file,
                        scope_symbol=sym_id,
                        kind="computed_access",
                        detail="disclosure[name]",
                        span=_span(dyn_file, 1),
                    ),
                ),
            )
        },
    )
    adapter.register(
        g_sha,
        {
            util_file: FileFacts(
                util_file,
                "u1",
                (
                    Symbol(
                        id=f"ts:{util_file}#helper",
                        kind="fn",
                        name="helper",
                        span=_span(util_file, 1),
                        signature="() => void",
                        defaults=(),
                        body_hash="sha256:g",
                        exports=("helper",),
                    ),
                ),
                (),
                (),
                (),
            )
        },
    )

    plan = build_plan(root, base="main", adapter=adapter)

    assert plan.waves == (
        Wave(index=1, refs=("a", "g"), mode="parallel_batch"),
        Wave(index=2, refs=("d",), mode="serialized_verify"),
    )
    assert plan.held == ()
    assert plan.repair_tickets == ()
    assert len(plan.interactions) == 1
    assert plan.interactions[0].kind == "uncertain"
    assert {plan.interactions[0].left, plan.interactions[0].right} == {"a", "d"}


def test_stale_branch_meeting_main_on_a_default_is_serialized_even_alone(tmp_path: Path) -> None:
    root = _init_repo(tmp_path)
    hook_file = "src/hooks/use-disclosure.ts"
    dialog_file = "src/components/dialog.tsx"
    sym_id = f"ts:{hook_file}#useDisclosure"

    for rel, content in (
        (hook_file, "export function useDisclosure(initial = false) {}\n"),
        (dialog_file, "export function Dialog() {}\n"),
    ):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    _git(root, "add", ".")
    fork_sha = _commit(root, "fork base", 1_700_000_000)

    # Stale branch b forks from fork_sha and calls useDisclosure() relying on default
    _git(root, "checkout", "-b", "b", fork_sha)
    (root / dialog_file).write_text("export function Dialog() { return useDisclosure(); }\n", encoding="utf-8")
    _git(root, "add", dialog_file)
    b_sha = _commit(root, "b calls useDisclosure", 1_700_000_100)

    # Meanwhile main advances with a breaking default change
    _git(root, "checkout", "main")
    (root / hook_file).write_text("export function useDisclosure(initial = true) {}\n", encoding="utf-8")
    _git(root, "add", hook_file)
    main_tip = _commit(root, "main changes default", 1_700_000_200)

    adapter = _FakeAdapter()
    adapter.register(
        fork_sha,
        {
            hook_file: FileFacts(hook_file, "h0", (_use_disclosure_sym(hook_file, "false"),), (), (), ()),
            dialog_file: FileFacts(dialog_file, "d0", (), (), (), ()),
        },
    )
    adapter.register(
        b_sha,
        {
            dialog_file: FileFacts(
                dialog_file,
                "d1",
                (),
                (_call_ref(dialog_file, "Dialog", sym_id, explicit=False),),
                (),
                (),
            )
        },
    )
    adapter.register(
        main_tip,
        {hook_file: FileFacts(hook_file, "h1", (_use_disclosure_sym(hook_file, "true"),), (), (), ())},
    )

    plan = build_plan(root, base="main", adapter=adapter)

    # 2026-12-19 (policy: zero false holds): a default change met by a caller that relies on it is never a hold;
    # the meeting is kept and the branch goes to serialized verification.
    assert plan.held == () and plan.repair_tickets == ()
    assert plan.waves == (Wave(index=1, refs=("b",), mode="serialized_verify"),)
    assert [ix.kind for ix in plan.interactions if "main" in (ix.left, ix.right)] == ["default"]


def test_stale_branch_uncertain_with_main_routes_to_serialized_verify(tmp_path: Path) -> None:
    root = _init_repo(tmp_path)
    hook_file = "src/hooks/use-disclosure.ts"
    dyn_file = "src/components/dynamic.tsx"
    util_file = "src/utils/format.ts"
    sym_id = f"ts:{hook_file}#useDisclosure"

    for rel, content in (
        (hook_file, "export function useDisclosure() {}\n"),
        (dyn_file, "export function Dynamic() {}\n"),
        (util_file, "export function noop() {}\n"),
    ):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    _git(root, "add", ".")
    fork_sha = _commit(root, "fork base", 1_700_000_000)

    _git(root, "checkout", "-b", "d", fork_sha)
    (root / dyn_file).write_text("export function Dynamic(n: string) { return disclosure[n](); }\n", encoding="utf-8")
    _git(root, "add", dyn_file)
    d_sha = _commit(root, "d dynamic", 1_700_000_100)

    _git(root, "checkout", "main")
    (root / hook_file).write_text("export function useDisclosure() { return 2; }\n", encoding="utf-8")
    _git(root, "add", hook_file)
    main_tip = _commit(root, "main updates hook", 1_700_000_200)

    _git(root, "checkout", "-b", "g", main_tip)
    (root / util_file).write_text("export function ok() {}\n", encoding="utf-8")
    _git(root, "add", util_file)
    g_sha = _commit(root, "g clean", 1_700_000_300)
    _git(root, "checkout", "main")

    adapter = _FakeAdapter()
    adapter.register(
        fork_sha,
        {
            hook_file: FileFacts(hook_file, "h0", (_use_disclosure_sym(hook_file, "false"),), (), (), ()),
            dyn_file: FileFacts(dyn_file, "dy0", (), (), (), ()),
            util_file: FileFacts(util_file, "u0", (), (), (), ()),
        },
    )
    adapter.register(
        main_tip,
        {
            hook_file: FileFacts(
                hook_file,
                "h1",
                (
                    Symbol(
                        id=sym_id,
                        kind="fn",
                        name="useDisclosure",
                        span=_span(hook_file, 1),
                        signature="(initial?: boolean) => void",
                        defaults=(("initial", "false"),),
                        body_hash="sha256:body2",
                        exports=("useDisclosure",),
                    ),
                ),
                (),
                (),
                (),
            ),
            dyn_file: FileFacts(dyn_file, "dy0", (), (), (), ()),
            util_file: FileFacts(util_file, "u0", (), (), (), ()),
        },
    )
    adapter.register(
        d_sha,
        {
            dyn_file: FileFacts(
                dyn_file,
                "dy1",
                (),
                (),
                (),
                (
                    Uncertainty(
                        id="unc:stale",
                        scope_file=hook_file,
                        scope_symbol=sym_id,
                        kind="computed_access",
                        detail="disclosure[n]",
                        span=_span(dyn_file, 1),
                    ),
                ),
            )
        },
    )
    adapter.register(g_sha, {util_file: FileFacts(util_file, "u1", (), (), (), ())})

    plan = build_plan(root, base="main", adapter=adapter)

    assert plan.held == ()
    assert plan.repair_tickets == ()
    assert plan.waves == (
        Wave(index=1, refs=("g",), mode="parallel_batch"),
        Wave(index=2, refs=("d",), mode="serialized_verify"),
    )


def test_three_way_merge_conflict_splits_waves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _init_repo(tmp_path)
    for rel, content in (("f1.ts", "1\n"), ("f2.ts", "2\n"), ("f3.ts", "3\n")):
        (root / rel).write_text(content, encoding="utf-8")
    _git(root, "add", ".")
    main_sha = _commit(root, "base", 1_700_000_000)

    _git(root, "checkout", "-b", "b1", main_sha)
    (root / "f1.ts").write_text("1-b1\n", encoding="utf-8")
    _git(root, "add", "f1.ts")
    b1_sha = _commit(root, "b1", 1_700_000_100)

    _git(root, "checkout", "-b", "b2", main_sha)
    (root / "f2.ts").write_text("2-b2\n", encoding="utf-8")
    _git(root, "add", "f2.ts")
    b2_sha = _commit(root, "b2", 1_700_000_200)

    _git(root, "checkout", "-b", "b3", main_sha)
    (root / "f3.ts").write_text("3-b3\n", encoding="utf-8")
    _git(root, "add", "f3.ts")
    b3_sha = _commit(root, "b3", 1_700_000_300)
    _git(root, "checkout", "main")

    adapter = _FakeAdapter()
    for sha_val in (main_sha, b1_sha, b2_sha, b3_sha):
        adapter.register(sha_val, {})

    def fake_speculative_merge(
        repo_root: Path,
        base_sha: str,
        branch_shas: Sequence[str],
        message: str = "rung speculative merge",
    ) -> tuple[str | None, str | None]:
        if len(branch_shas) >= 3:
            return None, "CONFLICT (content): 3-way merge conflict"
        return real_speculative_merge(repo_root, base_sha, branch_shas, message=message)

    monkeypatch.setattr("rung.factory.planner.speculative_merge", fake_speculative_merge)

    plan = build_plan(root, base="main", adapter=adapter)

    assert plan.waves == (
        Wave(index=1, refs=("b1", "b2"), mode="parallel_batch"),
        Wave(index=2, refs=("b3",), mode="serialized_verify"),
    )
    assert plan.held == ()
    assert plan.repair_tickets == ()
    assert any(ix.kind == "text_conflict" and ix.right == "b3" for ix in plan.interactions)


def test_pairwise_text_conflict_holds_second_branch_with_repair_ticket(tmp_path: Path) -> None:
    root = _init_repo(tmp_path)
    (root / "shared.txt").write_text("line1\nline2\n", encoding="utf-8")
    _git(root, "add", "shared.txt")
    main_sha = _commit(root, "base", 1_700_000_000)

    _git(root, "checkout", "-b", "b1", main_sha)
    (root / "shared.txt").write_text("from-b1\nline2\n", encoding="utf-8")
    _git(root, "add", "shared.txt")
    b1_sha = _commit(root, "b1", 1_700_000_100)

    _git(root, "checkout", "-b", "b2", main_sha)
    (root / "shared.txt").write_text("from-b2\nline2\n", encoding="utf-8")
    _git(root, "add", "shared.txt")
    b2_sha = _commit(root, "b2", 1_700_000_200)
    _git(root, "checkout", "main")

    adapter = _FakeAdapter()
    for sha_val in (main_sha, b1_sha, b2_sha):
        adapter.register(sha_val, {})

    plan = build_plan(root, base="main", adapter=adapter)

    assert plan.waves == (Wave(index=1, refs=("b1",), mode="parallel_batch"),)
    assert plan.held == ("b2",)
    assert len(plan.repair_tickets) == 1
    assert plan.repair_tickets[0].ref == "b2"
    assert plan.repair_tickets[0].blocked_by == ("b1",)
    assert plan.repair_tickets[0].reason_kind == "text_conflict"


def test_plan_hash_is_deterministic_and_uses_cache(tmp_path: Path) -> None:
    root = _init_repo(tmp_path)
    (root / "a.ts").write_text("export const a = 1;\n", encoding="utf-8")
    _git(root, "add", "a.ts")
    main_sha = _commit(root, "base", 1_700_000_000)

    _git(root, "checkout", "-b", "b1", main_sha)
    (root / "b1.ts").write_text("export const b1 = 1;\n", encoding="utf-8")
    _git(root, "add", "b1.ts")
    b1_sha = _commit(root, "b1", 1_700_000_100)

    _git(root, "checkout", "-b", "b2", main_sha)
    (root / "b2.ts").write_text("export const b2 = 2;\n", encoding="utf-8")
    _git(root, "add", "b2.ts")
    b2_sha = _commit(root, "b2", 1_700_000_200)
    _git(root, "checkout", "main")

    adapter = _FakeAdapter()
    for sha_val in (main_sha, b1_sha, b2_sha):
        adapter.register(sha_val, {})

    cache_dir = tmp_path / "external_cache"
    cache = GraphCache(cache_dir)

    before_repo_entries = sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if ".git" not in p.relative_to(root).parts
    )
    plan1 = build_plan(root, base="main", adapter=adapter, cache=cache)
    after_repo_entries = sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if ".git" not in p.relative_to(root).parts
    )

    assert after_repo_entries == before_repo_entries
    assert _git(root, "status", "--porcelain") == ""
    assert any(cache_dir.glob("*.json"))
    assert plan1.plan_hash.startswith("sha256:")
    assert len(plan1.plan_hash) == 7 + 64
    assert len(adapter.extract_calls) == 3
    assert set(adapter.extract_calls) == {main_sha, b1_sha, b2_sha}

    adapter.extract_calls.clear()
    plan2 = build_plan(root, base="main", adapter=adapter, cache=cache)
    assert plan2 == plan1
    assert plan2.plan_hash == plan1.plan_hash
    assert adapter.extract_calls == []


def test_empty_branches_returns_valid_empty_plan(tmp_path: Path) -> None:
    root = _init_repo(tmp_path)
    (root / "README.md").write_text("hi\n", encoding="utf-8")
    _git(root, "add", "README.md")
    main_sha = _commit(root, "base", 1_700_000_000)

    adapter = _FakeAdapter()
    plan1 = build_plan(root, base="main", adapter=adapter)
    plan2 = build_plan(root, base="main", adapter=adapter)

    assert plan1 == plan2
    assert plan1.base_ref == "main"
    assert plan1.base_sha == main_sha
    assert plan1.mrs == ()
    assert plan1.interactions == ()
    assert plan1.waves == ()
    assert plan1.held == ()
    assert plan1.repair_tickets == ()
    assert plan1.plan_hash.startswith("sha256:")
    assert adapter.extract_calls == []


def test_stale_branch_text_conflict_with_main_held(tmp_path: Path) -> None:
    root = _init_repo(tmp_path)
    (root / "shared.txt").write_text("line1\nline2\n", encoding="utf-8")
    _git(root, "add", "shared.txt")
    fork_sha = _commit(root, "fork", 1_700_000_000)

    _git(root, "checkout", "-b", "b", fork_sha)
    (root / "shared.txt").write_text("from-b\nline2\n", encoding="utf-8")
    _git(root, "add", "shared.txt")
    b_sha = _commit(root, "b edit", 1_700_000_100)

    _git(root, "checkout", "main")
    (root / "shared.txt").write_text("from-main\nline2\n", encoding="utf-8")
    _git(root, "add", "shared.txt")
    main_tip = _commit(root, "main edit", 1_700_000_200)

    adapter = _FakeAdapter()
    for sha_val in (fork_sha, b_sha, main_tip):
        adapter.register(sha_val, {})

    plan = build_plan(root, base="main", adapter=adapter)

    assert plan.waves == ()
    assert plan.held == ("b",)
    assert len(plan.repair_tickets) == 1
    assert plan.repair_tickets[0].blocked_by == ("main",)
    assert plan.repair_tickets[0].base_sha == main_tip
    assert plan.repair_tickets[0].reason_kind == "text_conflict"


def test_remaining_branches_meeting_on_a_default_are_serialized_not_held(tmp_path: Path) -> None:
    root = _init_repo(tmp_path)
    hook_file = "src/hooks/use-disclosure.ts"
    d1_file = "src/components/d1.tsx"
    d2_file = "src/components/d2.tsx"
    hook_sym_id = f"ts:{hook_file}#useDisclosure"
    d1_sym_id = f"ts:{d1_file}#helper"

    for rel, content in (
        (hook_file, "export function useDisclosure() {}\n"),
        (d1_file, "export function helper(x = 1) {}\n"),
        (d2_file, "export function D2() {}\n"),
    ):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    _git(root, "add", ".")
    main_sha = _commit(root, "base", 1_700_000_000)

    _git(root, "checkout", "-b", "a", main_sha)
    (root / hook_file).write_text("export function useDisclosure() { return 1; }\n", encoding="utf-8")
    _git(root, "add", hook_file)
    a_sha = _commit(root, "a edits hook", 1_700_000_100)

    _git(root, "checkout", "-b", "d1", main_sha)
    (root / d1_file).write_text("export function helper(x = 2) { return disclosure[k](); }\n", encoding="utf-8")
    _git(root, "add", d1_file)
    d1_sha = _commit(root, "d1 uncertain with a and changes default", 1_700_000_200)

    _git(root, "checkout", "-b", "d2", main_sha)
    (root / d2_file).write_text("export function D2() { helper(); return disclosure[m](); }\n", encoding="utf-8")
    _git(root, "add", d2_file)
    d2_sha = _commit(root, "d2 uncertain with a and collides with d1", 1_700_000_300)
    _git(root, "checkout", "main")

    d1_fork_sym = Symbol(
        id=d1_sym_id,
        kind="fn",
        name="helper",
        span=_span(d1_file, 1),
        signature="(x?: number) => void",
        defaults=(("x", "1"),),
        body_hash="sha256:d1",
        exports=("helper",),
    )
    d1_head_sym = Symbol(
        id=d1_sym_id,
        kind="fn",
        name="helper",
        span=_span(d1_file, 1),
        signature="(x?: number) => void",
        defaults=(("x", "2"),),
        body_hash="sha256:d1",
        exports=("helper",),
    )

    adapter = _FakeAdapter()
    adapter.register(
        main_sha,
        {
            hook_file: FileFacts(hook_file, "h0", (_use_disclosure_sym(hook_file, "false"),), (), (), ()),
            d1_file: FileFacts(d1_file, "d1-0", (d1_fork_sym,), (), (), ()),
            d2_file: FileFacts(d2_file, "d2-0", (), (), (), ()),
        },
    )
    adapter.register(
        a_sha,
        {
            hook_file: FileFacts(
                hook_file,
                "h1",
                (
                    Symbol(
                        id=hook_sym_id,
                        kind="fn",
                        name="useDisclosure",
                        span=_span(hook_file, 1),
                        signature="(initial?: boolean) => void",
                        defaults=(("initial", "false"),),
                        body_hash="sha256:body-a",
                        exports=("useDisclosure",),
                    ),
                ),
                (),
                (),
                (),
            )
        },
    )
    adapter.register(
        d1_sha,
        {
            d1_file: FileFacts(
                d1_file,
                "d1-1",
                (d1_head_sym,),
                (),
                (),
                (
                    Uncertainty(
                        id="u-d1",
                        scope_file=hook_file,
                        scope_symbol=hook_sym_id,
                        kind="computed_access",
                        detail="disclosure[k]",
                        span=_span(d1_file, 1),
                    ),
                ),
            )
        },
    )
    adapter.register(
        d2_sha,
        {
            d2_file: FileFacts(
                d2_file,
                "d2-1",
                (),
                (
                    Reference(
                        source_id=f"ts:{d2_file}#D2",
                        target_id=d1_sym_id,
                        kind="call",
                        span=_span(d2_file, 1),
                        explicit_args=(),
                        defaulted_args=("x",),
                        confidence="exact",
                        scope=d2_file,
                        detail="helper()",
                    ),
                ),
                (),
                (
                    Uncertainty(
                        id="u-d2",
                        scope_file=hook_file,
                        scope_symbol=hook_sym_id,
                        kind="computed_access",
                        detail="disclosure[m]",
                        span=_span(d2_file, 1),
                    ),
                ),
            )
        },
    )

    plan = build_plan(root, base="main", adapter=adapter)

    # 2026-12-19 (policy: zero false holds): a default change met by a caller that relies on it is never a hold;
    # the meeting is kept and the branch goes to serialized verification.
    assert plan.held == () and plan.repair_tickets == ()
    assert plan.waves[0] == Wave(index=1, refs=("a",), mode="parallel_batch")
    serialized = [r for w in plan.waves if w.mode == "serialized_verify" for r in w.refs]
    assert {"d1", "d2"} <= set(serialized)
    assert any(ix.kind == "default" and {ix.left, ix.right} == {"d1", "d2"} for ix in plan.interactions)



def test_remaining_branches_colliding_on_an_interface_hold_the_later_one(tmp_path: Path) -> None:
    root = _init_repo(tmp_path)
    hook_file = "src/hooks/use-disclosure.ts"
    d1_file = "src/components/d1.tsx"
    d2_file = "src/components/d2.tsx"
    hook_sym_id = f"ts:{hook_file}#useDisclosure"
    d1_sym_id = f"ts:{d1_file}#helper"

    for rel, content in (
        (hook_file, "export function useDisclosure() {}\n"),
        (d1_file, "export function helper(x = 1) {}\n"),
        (d2_file, "export function D2() {}\n"),
    ):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    _git(root, "add", ".")
    main_sha = _commit(root, "base", 1_700_000_000)

    _git(root, "checkout", "-b", "a", main_sha)
    (root / hook_file).write_text("export function useDisclosure() { return 1; }\n", encoding="utf-8")
    _git(root, "add", hook_file)
    a_sha = _commit(root, "a edits hook", 1_700_000_100)

    _git(root, "checkout", "-b", "d1", main_sha)
    (root / d1_file).write_text("export function helper(x = 2) { return disclosure[k](); }\n", encoding="utf-8")
    _git(root, "add", d1_file)
    d1_sha = _commit(root, "d1 uncertain with a and changes default", 1_700_000_200)

    _git(root, "checkout", "-b", "d2", main_sha)
    (root / d2_file).write_text("export function D2() { helper(); return disclosure[m](); }\n", encoding="utf-8")
    _git(root, "add", d2_file)
    d2_sha = _commit(root, "d2 uncertain with a and collides with d1", 1_700_000_300)
    _git(root, "checkout", "main")

    d1_fork_sym = Symbol(
        id=d1_sym_id,
        kind="fn",
        name="helper",
        span=_span(d1_file, 1),
        signature="(x?: number) => void",
        defaults=(("x", "1"),),
        body_hash="sha256:d1",
        exports=("helper",),
    )
    d1_head_sym = Symbol(
        id=d1_sym_id,
        kind="fn",
        name="helper",
        span=_span(d1_file, 1),
        signature="(x: number, y: number) => void",
        defaults=(),
        body_hash="sha256:d1",
        exports=("helper",),
    )

    adapter = _FakeAdapter()
    adapter.register(
        main_sha,
        {
            hook_file: FileFacts(hook_file, "h0", (_use_disclosure_sym(hook_file, "false"),), (), (), ()),
            d1_file: FileFacts(d1_file, "d1-0", (d1_fork_sym,), (), (), ()),
            d2_file: FileFacts(d2_file, "d2-0", (), (), (), ()),
        },
    )
    adapter.register(
        a_sha,
        {
            hook_file: FileFacts(
                hook_file,
                "h1",
                (
                    Symbol(
                        id=hook_sym_id,
                        kind="fn",
                        name="useDisclosure",
                        span=_span(hook_file, 1),
                        signature="(initial?: boolean) => void",
                        defaults=(("initial", "false"),),
                        body_hash="sha256:body-a",
                        exports=("useDisclosure",),
                    ),
                ),
                (),
                (),
                (),
            )
        },
    )
    adapter.register(
        d1_sha,
        {
            d1_file: FileFacts(
                d1_file,
                "d1-1",
                (d1_head_sym,),
                (),
                (),
                (
                    Uncertainty(
                        id="u-d1",
                        scope_file=hook_file,
                        scope_symbol=hook_sym_id,
                        kind="computed_access",
                        detail="disclosure[k]",
                        span=_span(d1_file, 1),
                    ),
                ),
            )
        },
    )
    adapter.register(
        d2_sha,
        {
            d2_file: FileFacts(
                d2_file,
                "d2-1",
                (),
                (
                    Reference(
                        source_id=f"ts:{d2_file}#D2",
                        target_id=d1_sym_id,
                        kind="call",
                        span=_span(d2_file, 1),
                        explicit_args=(),
                        defaulted_args=("x",),
                        confidence="exact",
                        scope=d2_file,
                        detail="helper()",
                    ),
                ),
                (),
                (
                    Uncertainty(
                        id="u-d2",
                        scope_file=hook_file,
                        scope_symbol=hook_sym_id,
                        kind="computed_access",
                        detail="disclosure[m]",
                        span=_span(d2_file, 1),
                    ),
                ),
            )
        },
    )

    plan = build_plan(root, base="main", adapter=adapter)

    # A later wave still holds a branch against one placed before it, on a meeting that is proof (an interface
    # change); a default meeting here is serialized instead (the test above).
    assert plan.waves == (
        Wave(index=1, refs=("a",), mode="parallel_batch"),
        Wave(index=2, refs=("d1",), mode="serialized_verify"),
    )
    assert plan.held == ("d2",)
    assert len(plan.repair_tickets) == 1
    assert plan.repair_tickets[0].ref == "d2"
    assert plan.repair_tickets[0].blocked_by == ("d1",)
    assert plan.repair_tickets[0].reason_kind == "interface"

def test_shared_fork_extracts_each_sha_once_and_env_changes_plan_hash(tmp_path: Path) -> None:
    root = _init_repo(tmp_path)
    (root / "base.txt").write_text("v0\n", encoding="utf-8")
    _git(root, "add", "base.txt")
    fork_sha = _commit(root, "fork", 1_700_000_000)

    _git(root, "checkout", "-b", "s1", fork_sha)
    (root / "s1.txt").write_text("s1\n", encoding="utf-8")
    _git(root, "add", "s1.txt")
    s1_sha = _commit(root, "s1", 1_700_000_100)

    _git(root, "checkout", "-b", "s2", fork_sha)
    (root / "s2.txt").write_text("s2\n", encoding="utf-8")
    _git(root, "add", "s2.txt")
    s2_sha = _commit(root, "s2", 1_700_000_200)

    _git(root, "checkout", "main")
    (root / "main_only.txt").write_text("m1\n", encoding="utf-8")
    _git(root, "add", "main_only.txt")
    main_tip = _commit(root, "main ahead", 1_700_000_300)

    adapter1 = _FakeAdapter(env_digest="sha256:env-1")
    adapter2 = _FakeAdapter(env_digest="sha256:env-2")
    for ad in (adapter1, adapter2):
        for sha_val in (fork_sha, s1_sha, s2_sha, main_tip):
            ad.register(sha_val, {})

    plan1 = build_plan(root, base="main", adapter=adapter1)
    plan2 = build_plan(root, base="main", adapter=adapter2)

    assert len(adapter1.extract_calls) == 4
    assert set(adapter1.extract_calls) == {fork_sha, main_tip, s1_sha, s2_sha}
    assert plan1.waves == (Wave(index=1, refs=("s1", "s2"), mode="parallel_batch"),)
    assert plan1.plan_hash != plan2.plan_hash


def test_renamed_file_collides_with_branch_referencing_old_symbol(tmp_path: Path) -> None:
    root = _init_repo(tmp_path)
    old_file = "src/old.ts"
    new_file = "src/new.ts"
    caller_file = "src/caller.ts"
    old_sym_id = f"ts:{old_file}#helper"
    new_sym_id = f"ts:{new_file}#helper"

    for rel, content in (
        (old_file, "export function helper(): number {\n  return 1;\n}\n"),
        (caller_file, "export function caller(): number {\n  return 0;\n}\n"),
    ):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    _git(root, "add", ".")
    main_sha = _commit(root, "base", 1_700_000_000)

    # Branch a renames src/old.ts -> src/new.ts with identical contents
    _git(root, "checkout", "-b", "a", main_sha)
    _git(root, "mv", old_file, new_file)
    a_sha = _commit(root, "a renames old.ts to new.ts", 1_700_000_100)

    # Branch b adds a call referencing helper from src/old.ts
    _git(root, "checkout", "-b", "b", main_sha)
    (root / caller_file).write_text(
        "import { helper } from './old';\nexport function caller(): number {\n  return helper();\n}\n",
        encoding="utf-8",
    )
    _git(root, "add", caller_file)
    b_sha = _commit(root, "b calls old helper", 1_700_000_200)
    _git(root, "checkout", "main")

    old_sym = Symbol(
        id=old_sym_id,
        kind="fn",
        name="helper",
        span=_span(old_file, 1),
        signature="() => number",
        defaults=(),
        body_hash="sha256:helper",
        exports=("helper",),
    )
    new_sym = Symbol(
        id=new_sym_id,
        kind="fn",
        name="helper",
        span=_span(new_file, 1),
        signature="() => number",
        defaults=(),
        body_hash="sha256:helper",
        exports=("helper",),
    )
    caller_ref = Reference(
        source_id=f"ts:{caller_file}#caller",
        target_id=old_sym_id,
        kind="call",
        span=_span(caller_file, 3),
        explicit_args=(),
        defaulted_args=(),
        confidence="exact",
        scope=caller_file,
        detail="helper()",
    )

    adapter = _FakeAdapter()
    adapter.register(
        main_sha,
        {
            old_file: FileFacts(old_file, "o0", (old_sym,), (), (), ()),
            caller_file: FileFacts(caller_file, "c0", (), (), (), ()),
        },
    )
    adapter.register(
        a_sha,
        {
            new_file: FileFacts(new_file, "n1", (new_sym,), (), (), ()),
            caller_file: FileFacts(caller_file, "c0", (), (), (), ()),
        },
    )
    adapter.register(
        b_sha,
        {
            old_file: FileFacts(old_file, "o0", (old_sym,), (), (), ()),
            caller_file: FileFacts(caller_file, "c1", (), (caller_ref,), (), ()),
        },
    )

    plan = build_plan(root, base="main", adapter=adapter)

    assert plan.waves == (Wave(index=1, refs=("a",), mode="parallel_batch"),)
    assert plan.held == ("b",)
    assert len(plan.repair_tickets) == 1
    ticket = plan.repair_tickets[0]
    assert isinstance(ticket, RepairTicket)
    assert ticket.ref == "b"
    assert ticket.base_sha == main_sha
    assert ticket.blocked_by == ("a",)
    assert ticket.reason_kind == "interface"
    assert len(ticket.interactions) == 1
    assert ticket.interactions[0].target == old_sym_id
    assert ticket.interactions[0].left_spans == (_span(old_file, 1),)
    assert ticket.interactions[0].right_spans == (_span(caller_file, 3),)


def test_discover_branches_explicit_refs_subset_and_exclusivity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _init_repo(tmp_path)
    (root / "base.txt").write_text("base\n", encoding="utf-8")
    _git(root, "add", "base.txt")
    main_sha = _commit(root, "base", 1_700_000_000)

    _git(root, "checkout", "-b", "work/alpha", main_sha)
    (root / "alpha.txt").write_text("alpha\n", encoding="utf-8")
    _git(root, "add", "alpha.txt")
    alpha_sha = _commit(root, "alpha", 1_700_000_100)

    _git(root, "checkout", "-b", "work/beta", main_sha)
    (root / "beta.txt").write_text("beta\n", encoding="utf-8")
    _git(root, "add", "beta.txt")
    _commit(root, "beta", 1_700_000_200)

    _git(root, "checkout", "-b", "work/gamma", main_sha)
    (root / "gamma.txt").write_text("gamma\n", encoding="utf-8")
    _git(root, "add", "gamma.txt")
    gamma_sha = _commit(root, "gamma", 1_700_000_300)

    _git(root, "checkout", "main")
    _git(root, "branch", "work/merged", main_sha)
    _git(root, "branch", "work/zz-dup", alpha_sha)

    monkeypatch.setenv("GIT_DIR", str(tmp_path / "wrong.git"))

    base_sha, selected = discover_branches(root, base="main", refs=["work/gamma", "work/alpha"])
    assert base_sha == main_sha
    assert selected == [
        BranchRef(name="work/alpha", ref="refs/heads/work/alpha", sha=alpha_sha, committed_at=1_700_000_100),
        BranchRef(name="work/gamma", ref="refs/heads/work/gamma", sha=gamma_sha, committed_at=1_700_000_300),
    ]

    with pytest.raises(ValueError, match="pattern.*refs"):
        discover_branches(root, base="main", pattern="work/*", refs=["work/alpha"])

    _, skipped_merged = discover_branches(root, base="main", refs=["work/merged", "work/alpha"])
    assert [b.name for b in skipped_merged] == ["work/alpha"]

    _, deduped = discover_branches(root, base="main", refs=["work/zz-dup", "work/alpha"])
    assert [b.name for b in deduped] == ["work/alpha"]

    _, empty = discover_branches(root, base="main", refs=[])
    assert empty == []


def test_build_plan_explicit_refs_plans_only_selected_branches(tmp_path: Path) -> None:
    root = _init_repo(tmp_path)
    (root / "base.txt").write_text("base\n", encoding="utf-8")
    _git(root, "add", "base.txt")
    main_sha = _commit(root, "base", 1_700_000_000)

    _git(root, "checkout", "-b", "work/alpha", main_sha)
    (root / "alpha.txt").write_text("alpha\n", encoding="utf-8")
    _git(root, "add", "alpha.txt")
    alpha_sha = _commit(root, "alpha", 1_700_000_100)

    _git(root, "checkout", "-b", "work/beta", main_sha)
    (root / "beta.txt").write_text("beta\n", encoding="utf-8")
    _git(root, "add", "beta.txt")
    beta_sha = _commit(root, "beta", 1_700_000_200)

    _git(root, "checkout", "-b", "work/gamma", main_sha)
    (root / "gamma.txt").write_text("gamma\n", encoding="utf-8")
    _git(root, "add", "gamma.txt")
    gamma_sha = _commit(root, "gamma", 1_700_000_300)
    _git(root, "checkout", "main")

    adapter = _FakeAdapter()
    for sha_val in (main_sha, alpha_sha, beta_sha, gamma_sha):
        adapter.register(sha_val, {})

    plan = build_plan(root, base="main", refs=["work/gamma", "work/alpha"], adapter=adapter)

    assert plan.mrs == (("work/alpha", alpha_sha), ("work/gamma", gamma_sha))
    assert plan.waves == (Wave(index=1, refs=("work/alpha", "work/gamma"), mode="parallel_batch"),)
    assert plan.held == ()
    assert beta_sha not in adapter.extract_calls

    with pytest.raises(ValueError, match="pattern.*refs"):
        build_plan(root, base="main", pattern="work/*", refs=["work/alpha"], adapter=adapter)

    empty_plan = build_plan(root, base="main", refs=[], adapter=adapter)
    assert empty_plan.mrs == ()
    assert empty_plan.waves == ()


def test_disjoint_path_fast_path_skips_merge_but_catches_file_dir_conflicts(tmp_path: Path) -> None:
    from rung.factory.planner import _paths_disjoint

    assert _paths_disjoint({"a/x.ts"}, {"b/y.ts"})
    assert not _paths_disjoint({"a/x.ts"}, {"a/x.ts"})
    assert not _paths_disjoint({"a"}, {"a/x.ts"})
    assert not _paths_disjoint({"a/b/c.ts"}, {"a/b"})
    assert _paths_disjoint({"a/b.ts"}, {"a/b2.ts"})

    # End-to-end: file-vs-directory conflict on two branches forked from main must still be caught!
    root = _init_repo(tmp_path)
    (root / "base.txt").write_text("base\n", encoding="utf-8")
    _git(root, "add", "base.txt")
    main_sha = _commit(root, "base", 1_700_000_000)

    _git(root, "checkout", "-b", "work/file", main_sha)
    (root / "slot").write_text("file\n", encoding="utf-8")
    _git(root, "add", "slot")
    file_sha = _commit(root, "add file slot", 1_700_000_100)

    _git(root, "checkout", "-b", "work/dir", main_sha)
    (root / "slot").mkdir()
    (root / "slot" / "nested.txt").write_text("nested\n", encoding="utf-8")
    _git(root, "add", "slot/nested.txt")
    dir_sha = _commit(root, "add dir slot/nested.txt", 1_700_000_200)
    _git(root, "checkout", "main")

    adapter = _FakeAdapter()
    for sha_val in (main_sha, file_sha, dir_sha):
        adapter.register(sha_val, {})

    plan = build_plan(root, base="main", refs=["work/file", "work/dir"], adapter=adapter)
    assert any(ix.kind == "text_conflict" for ix in plan.interactions)
    assert plan.held == ("work/dir",)
