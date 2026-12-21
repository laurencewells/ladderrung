"""Member-level TypeScript interface precision: pair tests over small local repos (compute_delta + compare_deltas)."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import pytest

from rung.factory.adapters.typescript import TypeScriptAdapter
from rung.factory.delta import compare_deltas, compute_delta
from rung.factory.ir import CommitGraph, Interaction

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRATCH_TS_LIB = _REPO_ROOT / ".superpowers" / "ts-test-pkg" / "node_modules" / "typescript"

_TSCONFIG = """{
  "compilerOptions": {
    "target": "ESNext",
    "module": "ESNext",
    "moduleResolution": "Bundler",
    "jsx": "Preserve",
    "allowJs": true,
    "strict": true,
    "noEmit": true,
    "baseUrl": ".",
    "paths": { "@/*": ["./src/*"] }
  },
  "include": ["src"]
}
"""

_ENTITY_TYPES = """export type BaseEntity = {
  id: string;
  createdAt: number;
};

export type Entity<T> = {
  [K in keyof T]: T[K];
} & BaseEntity;

export type User = Entity<{
  firstName: string;
  role: 'ADMIN' | 'USER';
  email: string;
}>;
"""

_USER_IFACE = """export interface User {
  id: string;
  role: 'ADMIN' | 'USER';
  email: string;
}
"""

_TEAM_IFACE = """export interface Team {
  id: string;
  name: string;
  description?: string;
}
"""


def _resolve_ts_lib() -> Path:
    if (_SCRATCH_TS_LIB / "lib" / "typescript.js").is_file():
        return _SCRATCH_TS_LIB
    env_lib = os.environ.get("RUNG_TS_LIB")
    if env_lib and Path(env_lib, "lib", "typescript.js").is_file():
        return Path(env_lib)
    pytest.skip("local TypeScript package not found in .superpowers/ts-test-pkg or $RUNG_TS_LIB")


def _git(root: Path, *args: str, env: dict[str, str] | None = None) -> str:
    merged = os.environ.copy()
    merged.update(env or {})
    merged.setdefault("GIT_AUTHOR_NAME", "Test Author")
    merged.setdefault("GIT_AUTHOR_EMAIL", "test@example.com")
    merged.setdefault("GIT_COMMITTER_NAME", "Test Committer")
    merged.setdefault("GIT_COMMITTER_EMAIL", "test@example.com")
    proc = subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=merged,
        check=True,
    )
    return proc.stdout.strip()


def _commit(root: Path, files: dict[str, str | None], message: str, ts: int) -> str:
    for rel, content in files.items():
        target = root / rel
        if content is None:
            if target.exists():
                target.unlink()
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
    _git(root, "add", "-A")
    stamp = {"GIT_AUTHOR_DATE": f"{ts} +0000", "GIT_COMMITTER_DATE": f"{ts} +0000"}
    _git(
        root,
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-m",
        message,
        env=stamp,
    )
    return _git(root, "rev-parse", "HEAD")


def _pair(
    tmp_path: Path,
    base: dict[str, str],
    left: dict[str, str | None],
    right: dict[str, str | None],
) -> list[Interaction]:
    """Interactions between two branches that each change `left` / `right` on top of `base`."""
    ts_lib = _resolve_ts_lib()
    root = Path(tempfile.mkdtemp(dir=tmp_path, prefix="repo-"))
    _git(root, "init", "-b", "main", str(root))
    base_sha = _commit(root, {"tsconfig.json": _TSCONFIG, **base}, "base", 1_700_000_000)
    refs: dict[str, str] = {}
    for name, files, ts in (("left", left, 1_700_000_100), ("right", right, 1_700_000_200)):
        _git(root, "checkout", "-q", "-b", name, base_sha)
        refs[name] = _commit(root, files, name, ts)
        _git(root, "checkout", "-q", "main")
    with TypeScriptAdapter(root, ts_lib=ts_lib) as adapter:
        base_g: CommitGraph = adapter.extract(root, base_sha)
        left_g: CommitGraph = adapter.extract(root, refs["left"])
        right_g: CommitGraph = adapter.extract(root, refs["right"])
    d_left = compute_delta("left", base_g, left_g, list(left))
    d_right = compute_delta("right", base_g, right_g, list(right))
    return compare_deltas("left", d_left, "right", d_right)


def _kinds(interactions: list[Interaction]) -> list[str]:
    return sorted(i.kind for i in interactions)


# --- Member-level interface collisions -------------------------------------------------------------


def test_retyped_member_is_clear_for_branch_reading_another_member(tmp_path: Path) -> None:
    base = {"src/types.ts": _USER_IFACE, "src/a.ts": "export const x = 1;\n"}
    left = {"src/types.ts": _USER_IFACE.replace("'ADMIN' | 'USER'", "'ADMIN' | 'MEMBER'")}
    right = {"src/read.ts": "import type { User } from './types';\nexport const mail = (u: User): string => u.email;\n"}
    assert _pair(tmp_path, base, left, right) == []


def test_retyped_member_collides_with_branch_reading_that_member(tmp_path: Path) -> None:
    base = {"src/types.ts": _USER_IFACE}
    left = {"src/types.ts": _USER_IFACE.replace("'ADMIN' | 'USER'", "'ADMIN' | 'MEMBER'")}
    right = {
        "src/read.ts": (
            "import type { User } from './types';\n"
            "export const isAdmin = (u: User): boolean => u.role === 'ADMIN';\n"
        )
    }
    interactions = _pair(tmp_path, base, left, right)
    assert _kinds(interactions) == ["interface"]
    assert interactions[0].target == "ts:src/types.ts#User.role"


def test_entity_alias_member_retype_is_precise(tmp_path: Path) -> None:
    """`User = Entity<{...}>` (the replay's shape): members still belong to `User`, the parent does not change."""
    base = {"src/types.ts": _ENTITY_TYPES}
    left = {"src/types.ts": _ENTITY_TYPES.replace("'ADMIN' | 'USER'", "'ADMIN' | 'MEMBER'")}
    clear_right = {
        "src/read.ts": "import type { User } from './types';\nexport const mail = (u: User): string => u.email;\n"
    }
    hit_right = {
        "src/read.ts": (
            "import type { User } from './types';\n"
            "export const isAdmin = (u: User): boolean => u.role === 'ADMIN';\n"
        )
    }
    assert _pair(tmp_path, base, left, clear_right) == []
    interactions = _pair(tmp_path, base, left, hit_right)
    assert _kinds(interactions) == ["interface"]
    assert interactions[0].target == "ts:src/types.ts#User.role"


def test_added_optional_member_is_clear_for_type_users(tmp_path: Path) -> None:
    base = {"src/types.ts": _USER_IFACE}
    left = {"src/types.ts": _USER_IFACE.replace("  email: string;\n", "  email: string;\n  bio?: string;\n")}
    right = {
        "src/make.ts": (
            "import type { User } from './types';\n"
            "export const make = (): User => ({ id: '1', role: 'USER', email: 'a@b.c' });\n"
        )
    }
    assert _pair(tmp_path, base, left, right) == []


def test_added_required_member_collides_with_object_literal_builder(tmp_path: Path) -> None:
    base = {"src/types.ts": _USER_IFACE}
    left = {"src/types.ts": _USER_IFACE.replace("  email: string;\n", "  email: string;\n  team: string;\n")}
    right = {
        "src/make.ts": (
            "import type { User } from './types';\n"
            "export const make = (): User => ({ id: '1', role: 'USER', email: 'a@b.c' });\n"
        )
    }
    interactions = _pair(tmp_path, base, left, right)
    assert _kinds(interactions) == ["interface"]
    assert interactions[0].target == "ts:src/types.ts#User"


def test_object_literal_write_of_retyped_member_collides(tmp_path: Path) -> None:
    """A literal contextually typed by the type writes `role`, so it meets the retyped member."""
    base = {"src/types.ts": _USER_IFACE}
    left = {"src/types.ts": _USER_IFACE.replace("'ADMIN' | 'USER'", "'ADMIN' | 'MEMBER'")}
    right = {
        "src/make.ts": (
            "import type { User } from './types';\n"
            "export const admin = (): User => ({ id: '1', role: 'ADMIN', email: 'a@b.c' });\n"
        )
    }
    interactions = _pair(tmp_path, base, left, right)
    assert _kinds(interactions) == ["interface"]
    assert interactions[0].target == "ts:src/types.ts#User.role"


def test_removed_member_collides_with_reader_and_clears_non_reader(tmp_path: Path) -> None:
    base = {"src/types.ts": _TEAM_IFACE}
    left = {"src/types.ts": _TEAM_IFACE.replace("  description?: string;\n", "")}
    reader = {
        "src/read.ts": (
            "import type { Team } from './types';\n"
            "export const about = (team: Team): string | undefined => team.description;\n"
        )
    }
    non_reader = {
        "src/read.ts": "import type { Team } from './types';\nexport const label = (team: Team): string => team.name;\n"
    }
    interactions = _pair(tmp_path, base, left, reader)
    assert _kinds(interactions) == ["interface"]
    assert interactions[0].target == "ts:src/types.ts#Team.description"
    assert _pair(tmp_path, base, left, non_reader) == []


def test_destructured_member_read_collides_with_removed_member(tmp_path: Path) -> None:
    base = {"src/types.ts": _TEAM_IFACE}
    left = {"src/types.ts": _TEAM_IFACE.replace("  description?: string;\n", "")}
    right = {
        "src/read.ts": (
            "import type { Team } from './types';\n"
            "export const about = ({ description }: Team): string | undefined => description;\n"
        )
    }
    interactions = _pair(tmp_path, base, left, right)
    assert _kinds(interactions) == ["interface"]
    assert interactions[0].target == "ts:src/types.ts#Team.description"


def test_jsx_prop_member_removed_collides_with_component_passing_it(tmp_path: Path) -> None:
    badge_props = "export interface BadgeProps {\n  label: string;\n  tone?: string;\n}\n"
    badge = (
        "import type { BadgeProps } from './types';\n"
        "export function Badge(props: BadgeProps) {\n"
        "  return <span>{props.label}</span>;\n"
        "}\n"
    )
    base = {"src/types.ts": badge_props, "src/Badge.tsx": badge}
    left = {"src/types.ts": badge_props.replace("  tone?: string;\n", "")}
    passing = {
        "src/Page.tsx": (
            "import { Badge } from './Badge';\n"
            "export const Page = () => <Badge label=\"a\" tone=\"warn\" />;\n"
        )
    }
    passing_only_label = {
        "src/Page.tsx": "import { Badge } from './Badge';\nexport const Page = () => <Badge label=\"a\" />;\n"
    }
    interactions = _pair(tmp_path, base, left, passing)
    assert _kinds(interactions) == ["interface"]
    assert interactions[0].target == "ts:src/types.ts#BadgeProps.tone"
    assert _pair(tmp_path, base, left, passing_only_label) == []


# --- Function signatures by parameter type, and optional parameters as defaults ---------------------


def test_destructured_param_with_same_named_type_has_same_signature(tmp_path: Path) -> None:
    options = "export interface ItemsOptions {\n  page?: number;\n  limit?: number;\n}\n"
    base = {
        "src/types.ts": options,
        "src/items.ts": (
            "import type { ItemsOptions } from './types';\n"
            "export const useItems = ({ page }: ItemsOptions) => page;\n"
        ),
    }
    left = {
        "src/items.ts": (
            "import type { ItemsOptions } from './types';\n"
            "export const useItems = ({ page, limit }: ItemsOptions) => page;\n"
        )
    }
    right = {
        "src/caller.ts": (
            "import { useItems } from './items';\nexport const load = () => useItems({ page: 1 });\n"
        )
    }
    assert _pair(tmp_path, base, left, right) == []


def test_renamed_param_with_same_type_is_clear(tmp_path: Path) -> None:
    base = {
        "src/types.ts": _USER_IFACE,
        "src/label.ts": "import type { User } from './types';\nexport const label = (u: User): string => 'label';\n",
    }
    left = {
        "src/label.ts": "import type { User } from './types';\nexport const label = (v: User): string => 'label';\n",
    }
    right = {
        "src/caller.ts": (
            "import type { User } from './types';\nimport { label } from './label';\n"
            "export const show = (u: User): string => label(u);\n"
        )
    }
    assert _pair(tmp_path, base, left, right) == []


def test_added_optional_param_is_default_for_omitting_caller_only(tmp_path: Path) -> None:
    base = {"src/format.ts": "export const format = (value: string): string => value.trim();\n"}
    left = {"src/format.ts": "export const format = (value: string, width?: number): string => value.trim();\n"}
    omitting = {"src/use.ts": "import { format } from './format';\nexport const shout = (): string => format('a');\n"}
    passing = {"src/use.ts": "import { format } from './format';\nexport const shout = (): string => format('a', 3);\n"}
    interactions = _pair(tmp_path, base, left, omitting)
    assert _kinds(interactions) == ["default"]
    assert interactions[0].target == "ts:src/format.ts#format"
    assert _pair(tmp_path, base, left, passing) == []
