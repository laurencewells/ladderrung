"""Tests for the warm TypeScript semantic adapter and Tree-sitter completeness cross-check."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from rung.factory.adapters import AdapterUnavailable, SemanticAdapter
from rung.factory.adapters.typescript import TypeScriptAdapter, resolve_typescript_lib
from rung.factory.delta import compare_deltas, compute_delta
from rung.factory.ir import SCHEMA_VERSION, CommitGraph

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRATCH_TS_LIB = _REPO_ROOT / ".superpowers" / "ts-test-pkg" / "node_modules" / "typescript"


def _resolve_test_ts_lib() -> Path:
    if (_SCRATCH_TS_LIB / "lib" / "typescript.js").is_file():
        return _SCRATCH_TS_LIB
    env_lib = os.environ.get("RUNG_TS_LIB")
    if env_lib:
        candidate = Path(env_lib)
        if (candidate / "lib" / "typescript.js").is_file() or (
            candidate.is_file() and candidate.name == "typescript.js"
        ):
            return candidate
    pytest.skip("local TypeScript package not found in .superpowers/ts-test-pkg or $RUNG_TS_LIB")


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


def _commit_files(
    root: Path,
    files: dict[str, str | None],
    message: str,
    timestamp: int,
) -> str:
    for rel_path, content in files.items():
        target = root / rel_path
        if content is None:
            if target.exists():
                target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
    _git(root, "add", "-A")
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
        "-m",
        message,
        env=env,
    )
    return _git(root, "rev-parse", "HEAD")


def _init_ts_repo(tmp_path: Path, base_files: dict[str, str]) -> tuple[Path, str]:
    root = tmp_path / "ts-repo"
    root.mkdir()
    subprocess.run(["git", "init", "-b", "main", str(root)], check=True, capture_output=True)
    base_sha = _commit_files(root, base_files, "initial base", 1_700_000_000)
    return root, base_sha


_BASE_TSCONFIG = """{
  "compilerOptions": {
    "target": "ESNext",
    "module": "ESNext",
    "moduleResolution": "Bundler",
    "jsx": "Preserve",
    "allowJs": true,
    "strict": true,
    "noEmit": true,
    "baseUrl": ".",
    "paths": {
      "@/*": ["./src/*"]
    }
  },
  "include": ["src"]
}
"""

_VITEST_GLOBALS_DTS = """declare function test(name: string, fn: () => void): void;
declare function expect(actual: unknown): { toBe(expected: unknown): void };
"""

_TANSTACK_SHIM_DTS = """declare module '@tanstack/react-query' {
  export class QueryClient {
    invalidateQueries(options: { queryKey: readonly unknown[]; exact?: boolean }): Promise<void>;
    getQueryData<T = unknown>(queryKey: readonly unknown[]): T | undefined;
    setQueryData<T = unknown>(queryKey: readonly unknown[], updater: T): void;
  }
  export function queryOptions<T>(options: {
    queryKey: readonly unknown[];
    queryFn?: () => Promise<T>;
  }): { queryKey: readonly unknown[] };
  export function useQuery<T>(options: {
    queryKey: readonly unknown[];
    queryFn?: () => Promise<T>;
  }): { data: T | undefined };
}
"""


def test_missing_typescript_fails_closed_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RUNG_TS_LIB", raising=False)
    root, base_sha = _init_ts_repo(
        tmp_path,
        {
            "tsconfig.json": _BASE_TSCONFIG,
            "src/index.ts": "export const answer = (x = 42) => x;\n",
        },
    )

    with pytest.raises(AdapterUnavailable) as exc_info:
        resolve_typescript_lib(root)
    msg = str(exc_info.value)
    assert "typescript" in msg.lower()
    assert "npm install" in msg or "--ts-lib" in msg

    with pytest.raises(AdapterUnavailable) as adapter_exc:
        with TypeScriptAdapter(root) as adapter:
            adapter.extract(root, base_sha)
    assert "typescript" in str(adapter_exc.value).lower()

    # Invalid explicit ts_lib path must also fail closed cleanly
    missing_lib = tmp_path / "nonexistent-ts"
    with pytest.raises(AdapterUnavailable):
        resolve_typescript_lib(root, ts_lib=missing_lib)


def test_resolve_typescript_lib_precedence_and_env_hash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ts_lib = _resolve_test_ts_lib()
    root, base_sha = _init_ts_repo(
        tmp_path,
        {
            "tsconfig.json": _BASE_TSCONFIG,
            "package.json": '{"name": "demo", "version": "1.0.0"}\n',
            "package-lock.json": '{"lockfileVersion": 3}\n',
            "src/index.ts": "export const ping = () => 'pong';\n",
        },
    )

    monkeypatch.setenv("RUNG_TS_LIB", str(ts_lib))
    assert resolve_typescript_lib(root) == ts_lib.resolve()
    # Direct path to lib/typescript.js is also accepted
    ts_js = ts_lib / "lib" / "typescript.js"
    assert resolve_typescript_lib(root, ts_lib=ts_js) == ts_js.resolve()

    with TypeScriptAdapter(root, ts_lib=ts_lib) as adapter:
        assert isinstance(adapter, SemanticAdapter)
        env1 = adapter.env_hash(root, base_sha)
        assert env1.startswith("sha256:")
        assert adapter.env_hash(root, base_sha) == env1

        # Changing tsconfig.json changes env_hash; editing a source file does not
        _git(root, "checkout", "-b", "src-only", base_sha)
        src_only_sha = _commit_files(
            root,
            {"src/index.ts": "export const ping = () => 'pong2';\n"},
            "edit source only",
            1_700_000_050,
        )
        assert adapter.env_hash(root, src_only_sha) == env1

        _git(root, "checkout", "-b", "cfg-change", base_sha)
        cfg_sha = _commit_files(
            root,
            {"tsconfig.json": _BASE_TSCONFIG.replace('"strict": true', '"strict": false')},
            "change tsconfig",
            1_700_000_060,
        )
        assert adapter.env_hash(root, cfg_sha) != env1


def test_resolves_property_owners_globals_defaults_and_body_hash(tmp_path: Path) -> None:
    ts_lib = _resolve_test_ts_lib()
    root, fork_sha = _init_ts_repo(
        tmp_path,
        {
            "tsconfig.json": _BASE_TSCONFIG,
            "src/vitest-globals.d.ts": _VITEST_GLOBALS_DTS,
            "src/models.ts": (
                "export interface Room {\n"
                "  name: string;\n"
                "}\n"
                "export class Org {\n"
                "  name: string = 'Acme';\n"
                "}\n"
            ),
            "src/hooks/use-disclosure.ts": (
                "export const useDisclosure = (initial = false) => {\n"
                "  return { isOpen: initial };\n"
                "};\n"
            ),
            "src/views/summary.ts": (
                "import { Org, Room } from '@/models';\n"
                "export function formatNames(room: Room, org: Org): string {\n"
                "  return `${room.name}:${org.name}`;\n"
                "}\n"
            ),
            "src/hooks/use-disclosure.test.ts": (
                "import { useDisclosure } from '@/hooks/use-disclosure';\n"
                "test('respects default', () => {\n"
                "  const state = useDisclosure();\n"
                "  expect(state.isOpen).toBe(false);\n"
                "});\n"
            ),
        },
    )

    # work/a: changes default initial = false -> initial = true (no body/signature change)
    _git(root, "checkout", "-b", "work/a", fork_sha)
    head_a = _commit_files(
        root,
        {
            "src/hooks/use-disclosure.ts": (
                "export const useDisclosure = (initial = true) => {\n"
                "  return { isOpen: initial };\n"
                "};\n"
            ),
        },
        "flip default to true",
        1_700_000_100,
    )

    # work/b: adds caller relying on default argument
    _git(root, "checkout", "-b", "work/b", fork_sha)
    head_b = _commit_files(
        root,
        {
            "src/features/preview-default.ts": (
                "import { useDisclosure } from '@/hooks/use-disclosure';\n"
                "export const usePreviewDefault = () => useDisclosure();\n"
            ),
        },
        "call without explicit arg",
        1_700_000_200,
    )

    # work/c: adds caller passing explicit false + ambient vitest test() call
    _git(root, "checkout", "-b", "work/c", fork_sha)
    head_c = _commit_files(
        root,
        {
            "src/features/preview-explicit.ts": (
                "import { useDisclosure } from '@/hooks/use-disclosure';\n"
                "export const usePreviewExplicit = () => useDisclosure(false);\n"
                "test('explicit arg stays closed', () => {\n"
                "  expect(usePreviewExplicit().isOpen).toBe(false);\n"
                "});\n"
            ),
        },
        "call with explicit false and ambient test",
        1_700_000_300,
    )

    _git(root, "checkout", "main")
    before_repo_files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))

    with TypeScriptAdapter(root, ts_lib=ts_lib) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph_a = adapter.extract(root, head_a)
        graph_b = adapter.extract(root, head_b)
        graph_c = adapter.extract(root, head_c)

    # Zero files written inside target repository
    after_repo_files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))
    assert after_repo_files == before_repo_files
    assert fork_graph.adapter == "ts"
    assert fork_graph.schema_version == SCHEMA_VERSION

    # Distinct property owners: Room.name vs Org.name
    summary_refs = fork_graph.files["src/views/summary.ts"].references
    read_targets = {r.target_id for r in summary_refs if r.kind == "read"}
    assert "ts:src/models.ts#Room.name" in read_targets
    assert "ts:src/models.ts#Org.name" in read_targets

    # Ambient declare function test(...) / expect(...) resolves with zero Uncertainty
    assert fork_graph.files["src/hooks/use-disclosure.test.ts"].uncertainties == ()
    assert graph_c.files["src/features/preview-explicit.ts"].uncertainties == ()

    # Default change preserves signature and body_hash while updating defaults
    sym_fork = next(
        s
        for s in fork_graph.files["src/hooks/use-disclosure.ts"].symbols
        if s.id == "ts:src/hooks/use-disclosure.ts#useDisclosure"
    )
    sym_a = next(
        s
        for s in graph_a.files["src/hooks/use-disclosure.ts"].symbols
        if s.id == "ts:src/hooks/use-disclosure.ts#useDisclosure"
    )
    assert sym_fork.defaults == (("initial", "false"),)
    assert sym_a.defaults == (("initial", "true"),)
    assert sym_fork.signature == sym_a.signature
    assert sym_fork.body_hash == sym_a.body_hash

    # Explicit vs defaulted arguments
    call_b = next(
        r
        for r in graph_b.files["src/features/preview-default.ts"].references
        if r.kind == "call" and r.target_id == "ts:src/hooks/use-disclosure.ts#useDisclosure"
    )
    assert call_b.defaulted_args == ("initial",)
    assert call_b.explicit_args == ()

    call_c = next(
        r
        for r in graph_c.files["src/features/preview-explicit.ts"].references
        if r.kind == "call" and r.target_id == "ts:src/hooks/use-disclosure.ts#useDisclosure"
    )
    assert call_c.explicit_args == ("initial",)
    assert call_c.defaulted_args == ()

    # End-to-end collision check via compute_delta + compare_deltas
    delta_a = compute_delta("work/a", fork_graph, graph_a, ["src/hooks/use-disclosure.ts"])
    delta_b = compute_delta("work/b", fork_graph, graph_b, ["src/features/preview-default.ts"])
    delta_c = compute_delta("work/c", fork_graph, graph_c, ["src/features/preview-explicit.ts"])

    hits_ab = compare_deltas("work/a", delta_a, "work/b", delta_b)
    assert len(hits_ab) == 1
    assert hits_ab[0].kind == "default"
    assert hits_ab[0].target == "ts:src/hooks/use-disclosure.ts#useDisclosure"

    assert compare_deltas("work/a", delta_a, "work/c", delta_c) == []


def test_extracts_tanstack_query_keys_and_scoped_computed_uncertainty(tmp_path: Path) -> None:
    ts_lib = _resolve_test_ts_lib()
    root, fork_sha = _init_ts_repo(
        tmp_path,
        {
            "tsconfig.json": _BASE_TSCONFIG,
            "src/tanstack.d.ts": _TANSTACK_SHIM_DTS,
            "src/lib/react-query.ts": (
                "import { QueryClient } from '@tanstack/react-query';\n"
                "export const queryClient = new QueryClient();\n"
            ),
            "src/hooks/use-disclosure.ts": (
                "export const useDisclosure = (initial = false) => ({ isOpen: initial });\n"
            ),
            "src/features/discussions/api.ts": (
                "import { queryOptions, useQuery } from '@tanstack/react-query';\n"
                "export const getDiscussionsOptions = (page?: number) =>\n"
                "  queryOptions({\n"
                "    queryKey: page ? ['discussions', page] : ['discussions'],\n"
                "  });\n"
                "export const useList = () => useQuery({ queryKey: ['discussions'] });\n"
            ),
            "src/seo.ts": "export const defaultTitle = 'App';\n",
        },
    )

    # work/e: renames ['discussions'] -> ['discussion-list-v2'] (keeping ['discussions', '*'] detail)
    _git(root, "checkout", "-b", "work/e", fork_sha)
    head_e = _commit_files(
        root,
        {
            "src/features/discussions/api.ts": (
                "import { queryOptions, useQuery } from '@tanstack/react-query';\n"
                "export const getDiscussionsOptions = (page?: number) =>\n"
                "  queryOptions({\n"
                "    queryKey: page ? ['discussions', page] : ['discussion-list-v2'],\n"
                "  });\n"
                "export const useList = () => useQuery({ queryKey: ['discussion-list-v2'] });\n"
            ),
        },
        "rename discussion list key",
        1_700_000_100,
    )

    # work/f: invalidates prefix, exact, writes, and reads with fallback
    _git(root, "checkout", "-b", "work/f", fork_sha)
    head_f = _commit_files(
        root,
        {
            "src/features/discussions/mutations.ts": (
                "import { queryClient } from '@/lib/react-query';\n"
                "export function refreshAll(): void {\n"
                "  void queryClient.invalidateQueries({ queryKey: ['discussions'] });\n"
                "}\n"
                "export function refreshExact(): void {\n"
                "  void queryClient.invalidateQueries({ queryKey: ['discussions', '42'], exact: true });\n"
                "}\n"
                "export function readSafe(): unknown[] {\n"
                "  return queryClient.getQueryData<unknown[]>(['discussions']) ?? [];\n"
                "}\n"
                "export function writeItem(): void {\n"
                "  queryClient.setQueryData(['discussions'], []);\n"
                "}\n"
            ),
        },
        "add query client mutations and fallback read",
        1_700_000_200,
    )

    # work/d: computed access on namespace import disclosure[name]()
    _git(root, "checkout", "-b", "work/d", fork_sha)
    head_d = _commit_files(
        root,
        {
            "src/features/discussions/preview.ts": (
                "import * as disclosure from '@/hooks/use-disclosure';\n"
                "export function dynamicPreview(name: keyof typeof disclosure) {\n"
                "  return disclosure[name]();\n"
                "}\n"
            ),
        },
        "dynamic computed hook access",
        1_700_000_300,
    )

    # work/a_hook: modifies use-disclosure.ts
    _git(root, "checkout", "-b", "work/a_hook", fork_sha)
    head_a_hook = _commit_files(
        root,
        {
            "src/hooks/use-disclosure.ts": (
                "export const useDisclosure = (initial = true) => ({ isOpen: initial });\n"
            ),
        },
        "edit use-disclosure",
        1_700_000_400,
    )

    # work/g: modifies unrelated src/seo.ts
    _git(root, "checkout", "-b", "work/g", fork_sha)
    head_g = _commit_files(
        root,
        {"src/seo.ts": "export const defaultTitle = 'Discussions';\n"},
        "edit seo title",
        1_700_000_500,
    )

    _git(root, "checkout", "main")
    with TypeScriptAdapter(root, ts_lib=ts_lib) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph_e = adapter.extract(root, head_e)
        graph_f = adapter.extract(root, head_f)
        graph_d = adapter.extract(root, head_d)
        graph_a_hook = adapter.extract(root, head_a_hook)
        graph_g = adapter.extract(root, head_g)

    # Verify TanStack Contract extraction on fork and work/f
    api_contracts = fork_graph.files["src/features/discussions/api.ts"].contracts
    assert any(
        c.kind == "query_key"
        and c.mode == "define"
        and c.owner_id == "*"
        and c.key_parts == ("discussions",)
        for c in api_contracts
    )
    assert any(
        c.kind == "query_key"
        and c.mode == "define"
        and c.owner_id == "*"
        and c.key_parts == ("discussions", "*")
        for c in api_contracts
    )

    mut_contracts = graph_f.files["src/features/discussions/mutations.ts"].contracts
    assert any(
        c.mode == "invalidate_prefix"
        and c.owner_id == "ts:src/lib/react-query.ts#queryClient"
        and c.key_parts == ("discussions",)
        for c in mut_contracts
    )
    assert any(
        c.mode == "invalidate_exact"
        and c.owner_id == "ts:src/lib/react-query.ts#queryClient"
        and c.key_parts == ("discussions", "42")
        for c in mut_contracts
    )
    assert any(
        c.mode == "read"
        and c.owner_id == "ts:src/lib/react-query.ts#queryClient"
        and c.key_parts == ("discussions",)
        and c.has_fallback is True
        for c in mut_contracts
    )
    assert any(
        c.mode == "write"
        and c.owner_id == "ts:src/lib/react-query.ts#queryClient"
        and c.key_parts == ("discussions",)
        for c in mut_contracts
    )

    # work/e + work/f collides on prefix invalidation despite surviving ('discussions', '*')
    delta_e = compute_delta("work/e", fork_graph, graph_e, ["src/features/discussions/api.ts"])
    delta_f = compute_delta("work/f", fork_graph, graph_f, ["src/features/discussions/mutations.ts"])
    ef_hits = compare_deltas("work/e", delta_e, "work/f", delta_f)
    assert len(ef_hits) == 1
    assert ef_hits[0].kind == "contract"
    assert "discussions" in ef_hits[0].target

    # work/d computed uncertainty is strictly scoped to src/hooks/use-disclosure.ts
    d_uncs = graph_d.files["src/features/discussions/preview.ts"].uncertainties
    assert len(d_uncs) >= 1
    assert any(
        u.kind == "computed_access"
        and u.scope_file == "src/hooks/use-disclosure.ts"
        and u.scope_symbol == "ts:src/hooks/use-disclosure.ts#*"
        and "disclosure[name]" in u.detail
        for u in d_uncs
    )

    delta_d = compute_delta("work/d", fork_graph, graph_d, ["src/features/discussions/preview.ts"])
    delta_a_hook = compute_delta("work/a_hook", fork_graph, graph_a_hook, ["src/hooks/use-disclosure.ts"])
    delta_g = compute_delta("work/g", fork_graph, graph_g, ["src/seo.ts"])

    ad_hits = compare_deltas("work/a_hook", delta_a_hook, "work/d", delta_d)
    assert len(ad_hits) == 1
    assert ad_hits[0].kind == "uncertain"
    assert "disclosure[name]" in ad_hits[0].detail

    # Unrelated src/seo.ts edit stays completely clear
    assert compare_deltas("work/d", delta_d, "work/g", delta_g) == []


def test_baseline_any_uncertainty_subtracted_on_unrelated_edit(tmp_path: Path) -> None:
    ts_lib = _resolve_test_ts_lib()
    root, fork_sha = _init_ts_repo(
        tmp_path,
        {
            "tsconfig.json": _BASE_TSCONFIG,
            "src/legacy.ts": (
                "export function legacyDynamic(x: unknown): unknown {\n"
                "  return (x as any).frobnicate();\n"
                "}\n"
                "export function pureHelper(n: number): number {\n"
                "  return n + 1;\n"
                "}\n"
            ),
            "src/other.ts": "export const other = (): number => 1;\n",
        },
    )

    # Branch 1 edits pureHelper only; pre-existing (x as any).frobnicate() shifts lines
    _git(root, "checkout", "-b", "branch-1", fork_sha)
    head_1 = _commit_files(
        root,
        {
            "src/legacy.ts": (
                "// added header comment\n"
                "export function legacyDynamic(x: unknown): unknown {\n"
                "  return (x as any).frobnicate();\n"
                "}\n"
                "export function pureHelper(n: number): number {\n"
                "  return n + 2;\n"
                "}\n"
            ),
        },
        "edit unrelated helper in file with pre-existing any",
        1_700_000_100,
    )

    # Branch 2 also touches src/legacy.ts (e.g. adds a new exported helper)
    _git(root, "checkout", "-b", "branch-2", fork_sha)
    head_2 = _commit_files(
        root,
        {
            "src/legacy.ts": (
                "export function legacyDynamic(x: unknown): unknown {\n"
                "  return (x as any).frobnicate();\n"
                "}\n"
                "export function pureHelper(n: number): number {\n"
                "  return n + 1;\n"
                "}\n"
                "export function brandNew(): string {\n"
                "  return 'ok';\n"
                "}\n"
            ),
        },
        "add unrelated export in same file",
        1_700_000_200,
    )

    _git(root, "checkout", "main")
    with TypeScriptAdapter(root, ts_lib=ts_lib) as adapter:
        fork_graph: CommitGraph = adapter.extract(root, fork_sha)
        graph_1: CommitGraph = adapter.extract(root, head_1)
        graph_2: CommitGraph = adapter.extract(root, head_2)

    # Fork itself detects the pre-existing any_access uncertainty
    fork_uncs = fork_graph.files["src/legacy.ts"].uncertainties
    assert any(u.kind == "any_access" and "frobnicate" in u.detail for u in fork_uncs)

    # Baseline subtraction removes pre-existing uncertainty on both branches
    delta_1 = compute_delta("branch-1", fork_graph, graph_1, ["src/legacy.ts"])
    delta_2 = compute_delta("branch-2", fork_graph, graph_2, ["src/legacy.ts"])
    assert delta_1.new_uncertainties == ()
    assert delta_2.new_uncertainties == ()
    assert compare_deltas("branch-1", delta_1, "branch-2", delta_2) == []


def test_tree_sitter_cross_check_and_worker_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ts_lib = _resolve_test_ts_lib()
    root, base_sha = _init_ts_repo(
        tmp_path,
        {
            "tsconfig.json": _BASE_TSCONFIG,
            "src/vitest-globals.d.ts": _VITEST_GLOBALS_DTS,
            "src/calc.ts": (
                "export const add = (a: number, b: number): number => a + b;\n"
                "export function run(items: number[]): number {\n"
                "  test('works', () => expect(add(1, 2)).toBe(3));\n"
                "  return items[0] ?? 0;\n"
                "}\n"
            ),
        },
    )

    # Confirm valid resolved calls + numeric array access have zero uncertainties even with Tree-sitter
    with TypeScriptAdapter(root, ts_lib=ts_lib) as adapter:
        g1 = adapter.extract(root, base_sha)
        assert g1.files["src/calc.ts"].uncertainties == ()

        # Simulate worker death between calls -> adapter recovers cleanly
        proc = adapter._worker_proc  # type: ignore[attr-defined]
        assert proc is not None
        proc.kill()
        proc.wait()

        g2 = adapter.extract(root, base_sha)
        assert g2 == g1

    # Also verify Tree-sitter cross-check adds `unresolved_syntax` if worker omitted resolved_sites
    with TypeScriptAdapter(root, ts_lib=ts_lib) as adapter:
        orig_worker_extract = adapter._worker_extract  # type: ignore[attr-defined]

        def strip_resolved_sites(
            files_patch: dict[str, str | None],
            target_paths: list[str],
        ) -> dict[str, dict[str, object]]:
            res = orig_worker_extract(files_patch, target_paths)
            for payload in res.values():
                payload["resolved_sites"] = []
            return res

        monkeypatch.setattr(adapter, "_worker_extract", strip_resolved_sites)
        g_missing = adapter.extract(root, base_sha)
        uncs = g_missing.files["src/calc.ts"].uncertainties
        assert any(u.kind == "unresolved_syntax" for u in uncs)


def test_missing_node_binary_fails_closed(tmp_path: Path) -> None:
    ts_lib = _resolve_test_ts_lib()
    root, base_sha = _init_ts_repo(
        tmp_path,
        {
            "tsconfig.json": _BASE_TSCONFIG,
            "src/a.ts": "export const x = 1;\n",
        },
    )
    with pytest.raises(AdapterUnavailable, match="Node.js"):
        with TypeScriptAdapter(root, ts_lib=ts_lib, node_bin="nonexistent-node-executable-xyz") as adapter:
            adapter.extract(root, base_sha)


def test_tsx_tsconfig_extends_undefined_args_and_two_step_computed_access(tmp_path: Path) -> None:
    ts_lib = _resolve_test_ts_lib()
    root, fork_sha = _init_ts_repo(
        tmp_path,
        {
            "tsconfig.base.json": (
                '{"compilerOptions": {"strict": true, "baseUrl": ".", "paths": {"@/*": ["./src/*"]}}}\n'
            ),
            "tsconfig.json": (
                '{"extends": "./tsconfig.base.json", "compilerOptions": {"jsx": "Preserve"}, "include": ["src"]}\n'
            ),
            "src/hooks/use-disclosure.ts": (
                "export const useDisclosure = (initial = false) => ({ isOpen: initial });\n"
            ),
            "src/ui/badge.tsx": (
                "import { useDisclosure } from '@/hooks/use-disclosure';\n"
                "export const Badge = () => {\n"
                "  const a = useDisclosure(undefined);\n"
                "  const b = useDisclosure(void 0);\n"
                "  return a.isOpen || b.isOpen;\n"
                "};\n"
            ),
        },
    )

    _git(root, "checkout", "-b", "work/a", fork_sha)
    head_a = _commit_files(
        root,
        {
            "src/hooks/use-disclosure.ts": (
                "export const useDisclosure = (initial = true) => ({ isOpen: initial });\n"
            ),
        },
        "flip default",
        1_700_000_100,
    )

    _git(root, "checkout", "-b", "work/d2", fork_sha)
    head_d2 = _commit_files(
        root,
        {
            "src/ui/dynamic-hook.ts": (
                "import * as disclosure from '@/hooks/use-disclosure';\n"
                "export const useDynamic = (name: keyof typeof disclosure = 'useDisclosure') => {\n"
                "  const useSelected = disclosure[name];\n"
                "  return useSelected();\n"
                "};\n"
            ),
        },
        "two-step dynamic namespace lookup",
        1_700_000_200,
    )

    _git(root, "checkout", "main")
    with TypeScriptAdapter(root, ts_lib=ts_lib) as adapter:
        g_fork = adapter.extract(root, fork_sha)
        g_a = adapter.extract(root, head_a)
        g_d2 = adapter.extract(root, head_d2, paths=["src/ui/dynamic-hook.ts"])

    # Literally `undefined` and `void 0` count as defaulted_args, not explicit_args
    badge_calls = [
        r
        for r in g_fork.files["src/ui/badge.tsx"].references
        if r.kind == "call" and r.target_id == "ts:src/hooks/use-disclosure.ts#useDisclosure"
    ]
    assert len(badge_calls) == 2
    assert all(c.defaulted_args == ("initial",) and c.explicit_args == () for c in badge_calls)

    # Two-step `const useSelected = disclosure[name]; return useSelected();` produces ONLY scoped `uncertain`
    delta_a = compute_delta("work/a", g_fork, g_a, ["src/hooks/use-disclosure.ts"])
    delta_d2 = compute_delta("work/d2", g_fork, g_d2, ["src/ui/dynamic-hook.ts"])
    hits = compare_deltas("work/a", delta_a, "work/d2", delta_d2)
    assert len(hits) == 1
    assert hits[0].kind == "uncertain"
    assert hits[0].target == "ts:src/hooks/use-disclosure.ts#*"



# --- Route contracts (language-neutral `route` kind, shared with the Python adapter) -----------

_ROUTE_SHIMS_DTS = """declare module 'axios' {
  export interface AxiosInstance {
    get<T = unknown>(url: string, config?: unknown): Promise<T>;
    post<T = unknown>(url: string, data?: unknown, config?: unknown): Promise<T>;
    put<T = unknown>(url: string, data?: unknown, config?: unknown): Promise<T>;
    patch<T = unknown>(url: string, data?: unknown, config?: unknown): Promise<T>;
    delete<T = unknown>(url: string, config?: unknown): Promise<T>;
  }
  export interface AxiosStatic extends AxiosInstance {
    create(config?: { baseURL?: string }): AxiosInstance;
  }
  const Axios: AxiosStatic;
  export default Axios;
}
declare module 'msw' {
  export const http: {
    get(path: string, resolver: () => unknown): unknown;
    post(path: string, resolver: () => unknown): unknown;
    patch(path: string, resolver: () => unknown): unknown;
    delete(path: string, resolver: () => unknown): unknown;
  };
  export const HttpResponse: { json(body: unknown): unknown };
}
"""

_ROUTE_BASE: dict[str, str] = {
    "tsconfig.json": (
        '{\n  "compilerOptions": {\n    "target": "ESNext",\n    "module": "ESNext",\n'
        '    "moduleResolution": "Bundler",\n    "strict": true,\n    "noEmit": true\n  },\n'
        '  "include": ["src"]\n}\n'
    ),
    "src/shims.d.ts": _ROUTE_SHIMS_DTS,
    "src/config/env.ts": "export const env = { API_URL: '/api' as string };\n",
    "src/lib/api-client.ts": (
        "import Axios from 'axios';\n"
        "import { env } from '../config/env';\n"
        "export const api = Axios.create({ baseURL: env.API_URL });\n"
    ),
    "src/features/items/api.ts": (
        "import { api } from '../../lib/api-client';\n"
        "export const getItem = (id: string) => api.get(`/items/${id}`);\n"
    ),
    "src/testing/handlers.ts": (
        "import { http, HttpResponse } from 'msw';\n"
        "import { env } from '../config/env';\n"
        "export const handlers = [\n"
        "  http.get(`${env.API_URL}/items/:itemId`, () => HttpResponse.json({})),\n"
        "  http.get('/api/users', () => HttpResponse.json([])),\n"
        "];\n"
    ),
}

_ROUTE_HANDLERS = "src/testing/handlers.ts"
_ROUTE_CLIENT = "src/features/items/api.ts"


def _route_branch(root: Path, base_sha: str, branch: str, files: dict[str, str | None], ts: int) -> str:
    _git(root, "checkout", "-b", branch, base_sha)
    head = _commit_files(root, files, f"commit on {branch}", ts)
    _git(root, "checkout", "main")
    return head


def _route_reads(graph: CommitGraph, path: str) -> list[tuple[str, ...]]:
    return sorted(c.key_parts for c in graph.files[path].contracts if c.kind == "route" and c.mode == "read")


def _route_defines(graph: CommitGraph, path: str) -> list[tuple[str, ...]]:
    return sorted(c.key_parts for c in graph.files[path].contracts if c.kind == "route" and c.mode == "define")


def test_ts_route_defines_and_reads_resolve_base_templates_and_params(tmp_path: Path) -> None:
    ts_lib = _resolve_test_ts_lib()
    root, base_sha = _init_ts_repo(tmp_path, _ROUTE_BASE)

    with TypeScriptAdapter(root, ts_lib=ts_lib) as adapter:
        graph = adapter.extract(root, base_sha)

    # Config-based axios baseURL (`env.API_URL`) is treated as the app root; the template param is `*`.
    assert _route_reads(graph, _ROUTE_CLIENT) == [("GET", "items", "*")]
    # MSW handler: the same env base normalises identically; `:itemId` is `*`.
    assert _route_defines(graph, _ROUTE_HANDLERS) == [("GET", "api", "users"), ("GET", "items", "*")]
    for path in (_ROUTE_CLIENT, _ROUTE_HANDLERS):
        assert all(c.owner_id == "http:app" for c in graph.files[path].contracts if c.kind == "route")
        assert not [u for u in graph.files[path].uncertainties if u.kind == "dynamic_route_read"]


def test_ts_route_only_repo_rename_collides_with_client_and_stays_clear_for_unrelated(tmp_path: Path) -> None:
    ts_lib = _resolve_test_ts_lib()
    root, base_sha = _init_ts_repo(tmp_path, _ROUTE_BASE)
    head_rename = _route_branch(
        root,
        base_sha,
        "work/rename",
        {
            _ROUTE_HANDLERS: (
                "import { http, HttpResponse } from 'msw';\n"
                "import { env } from '../config/env';\n"
                "export const handlers = [\n"
                "  http.get(`${env.API_URL}/v2/items/:itemId`, () => HttpResponse.json({})),\n"
                "  http.get('/api/users', () => HttpResponse.json([])),\n"
                "];\n"
            )
        },
        1_700_000_100,
    )
    head_client = _route_branch(
        root,
        base_sha,
        "work/client",
        {
            "src/features/items/peek.ts": (
                "import { api } from '../../lib/api-client';\n"
                "export const peek = (id: string) => api.get(`/items/${id}`);\n"
            )
        },
        1_700_000_200,
    )
    head_clear = _route_branch(
        root,
        base_sha,
        "work/client_clear",
        {
            "src/features/users/me.ts": (
                "import { api } from '../../lib/api-client';\nexport const me = () => api.get('/users/me');\n"
            )
        },
        1_700_000_300,
    )

    with TypeScriptAdapter(root, ts_lib=ts_lib) as adapter:
        fork = adapter.extract(root, base_sha)
        g_rename = adapter.extract(root, head_rename)
        g_client = adapter.extract(root, head_client)
        g_clear = adapter.extract(root, head_clear)

    d_rename = compute_delta("work/rename", fork, g_rename, [_ROUTE_HANDLERS])
    d_client = compute_delta("work/client", fork, g_client, ["src/features/items/peek.ts"])
    d_clear = compute_delta("work/client_clear", fork, g_clear, ["src/features/users/me.ts"])

    hits = compare_deltas("work/client", d_client, "work/rename", d_rename)
    assert [(h.kind, h.target) for h in hits] == [("contract", "route:http:app:GET/items/*")]
    # Negative control: a client of an unrelated route stays clear of the same rename.
    assert compare_deltas("work/client_clear", d_clear, "work/rename", d_rename) == []


def test_ts_route_reads_cover_fetch_methods_absolute_urls_and_dynamic_scoped_uncertainty(tmp_path: Path) -> None:
    ts_lib = _resolve_test_ts_lib()
    base_files = dict(_ROUTE_BASE)
    root, base_sha = _init_ts_repo(tmp_path, base_files)
    head = _route_branch(
        root,
        base_sha,
        "work/fetch",
        {
            "src/features/items/fetch.ts": (
                "import { env } from '../../config/env';\n"
                "export const a = (id: string) => fetch(`${env.API_URL}/items/${id}`);\n"
                "export const b = (id: string) => fetch('/api/items/' + id, { method: 'DELETE' });\n"
                "export const c = () => fetch('https://api.example.com/items/1');\n"
            ),
        },
        1_700_000_400,
    )
    head_dyn = _route_branch(
        root,
        base_sha,
        "work/dynamic",
        {
            "src/features/items/dyn.ts": (
                "import { api } from '../../lib/api-client';\n"
                "export const d = (path: string) => api.get(path);\n"
            )
        },
        1_700_000_500,
    )

    with TypeScriptAdapter(root, ts_lib=ts_lib) as adapter:
        fork = adapter.extract(root, base_sha)
        g_fetch = adapter.extract(root, head)
        g_dyn = adapter.extract(root, head_dyn)

    fetch_reads = sorted(
        c.key_parts for c in g_fetch.files["src/features/items/fetch.ts"].contracts if c.kind == "route"
    )
    # External absolute URL emits nothing; env base is root-relative; DELETE comes from the options literal.
    assert fetch_reads == [("DELETE", "api", "items", "*"), ("GET", "items", "*")]

    # A non-literal URL is a scoped dynamic_route_read uncertainty, not a guessed route.
    dyn_uncs = [u for u in g_dyn.files["src/features/items/dyn.ts"].uncertainties if u.kind == "dynamic_route_read"]
    assert len(dyn_uncs) == 1
    assert dyn_uncs[0].scope_file == "src/features/items/dyn.ts"

    head_rename = _route_branch(
        root,
        base_sha,
        "work/rename",
        {
            _ROUTE_HANDLERS: (
                "import { http, HttpResponse } from 'msw';\n"
                "import { env } from '../config/env';\n"
                "export const handlers = [\n"
                "  http.get(`${env.API_URL}/v2/items/:itemId`, () => HttpResponse.json({})),\n"
                "  http.get('/api/users', () => HttpResponse.json([])),\n"
                "];\n"
            )
        },
        1_700_000_600,
    )
    with TypeScriptAdapter(root, ts_lib=ts_lib) as adapter:
        g_rename = adapter.extract(root, head_rename)

    d_dyn = compute_delta("work/dynamic", fork, g_dyn, ["src/features/items/dyn.ts"])
    d_fetch = compute_delta("work/fetch", fork, g_fetch, ["src/features/items/fetch.ts"])
    d_rename = compute_delta("work/rename", fork, g_rename, [_ROUTE_HANDLERS])
    # The scoped dynamic read meets the route rename (its only meeting point) ...
    hits = compare_deltas("work/dynamic", d_dyn, "work/rename", d_rename)
    assert [h.kind for h in hits] == ["uncertain"]
    # ... and stays clear of a branch that only adds literal fetch reads.
    assert compare_deltas("work/dynamic", d_dyn, "work/fetch", d_fetch) == []


def test_ts_route_contracts_are_deterministic_across_fresh_adapters(tmp_path: Path) -> None:
    from rung.factory.ir import to_dict

    ts_lib = _resolve_test_ts_lib()
    root, base_sha = _init_ts_repo(tmp_path, _ROUTE_BASE)
    with TypeScriptAdapter(root, ts_lib=ts_lib) as first, TypeScriptAdapter(root, ts_lib=ts_lib) as second:
        one = to_dict(first.extract(root, base_sha))
        two = to_dict(second.extract(root, base_sha))
        again = to_dict(first.extract(root, base_sha))
    assert one == two == again
    route_keys = [c["key_parts"] for f in one["files"].values() for c in f["contracts"] if c["kind"] == "route"]
    assert ["GET", "items", "*"] in route_keys
