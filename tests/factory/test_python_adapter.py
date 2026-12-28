"""Tests for the Python semantic adapter and FastAPI/Pydantic contract plugin."""

from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from rung.factory.adapters import SemanticAdapter
from rung.factory.adapters.python import PythonAdapter
from rung.factory.delta import compare_deltas, compute_delta
from rung.factory.ir import SCHEMA_VERSION, CommitGraph, to_dict

pytestmark = pytest.mark.usefixtures("pyright_langserver")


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
    _git(root, "add", "--", *sorted(files))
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


def _init_py_repo(tmp_path: Path, base_files: dict[str, str]) -> tuple[Path, str]:
    root = tmp_path / "py-repo"
    root.mkdir()
    subprocess.run(["git", "init", "-b", "main", str(root)], check=True, capture_output=True)
    base_sha = _commit_files(root, base_files, "initial base", 1_700_000_000)
    return root, base_sha


_BASE_FASTAPI_FILES: dict[str, str] = {
    "backend/pyproject.toml": ('[project]\nname = "demo-backend"\nversion = "0.1.0"\nrequires-python = ">=3.12"\n'),
    "backend/app/__init__.py": "",
    "backend/app/core/__init__.py": "",
    "backend/app/core/config.py": (
        "from pydantic_settings import BaseSettings\n\n\n"
        "class Settings(BaseSettings):\n"
        '    API_V1_STR: str = "/api/v1"\n'
        '    PROJECT_NAME: str = "Demo App"\n'
        "    FASTAPI_ENV: str | None = None\n"
        "    SENTRY_DSN: str | None = None\n"
        '    FRONTEND_HOST: str = "http://localhost:5173"\n\n\n'
        "settings = Settings()\n"
    ),
    "backend/app/models.py": (
        "import uuid\n"
        "from sqlmodel import Field, SQLModel\n\n\n"
        "class ItemBase(SQLModel):\n"
        "    title: str = Field(min_length=1, max_length=255)\n"
        "    description: str | None = Field(default=None, max_length=255)\n\n\n"
        "class ItemPublic(ItemBase):\n"
        "    id: uuid.UUID\n"
        "    owner_id: uuid.UUID\n\n\n"
        "class ItemsPublic(SQLModel):\n"
        "    data: list[ItemPublic]\n"
        "    count: int\n"
    ),
    "backend/app/api/__init__.py": "",
    "backend/app/api/routes/__init__.py": "",
    "backend/app/api/routes/items.py": (
        "from typing import Any\n"
        "from fastapi import APIRouter\n\n"
        "from app.models import ItemsPublic\n\n"
        'router = APIRouter(prefix="/items", tags=["items"])\n\n\n'
        '@router.get("/", response_model=ItemsPublic)\n'
        "def read_items(\n"
        "    session: str,\n"
        "    current_user: str,\n"
        "    skip: int = 0,\n"
        "    limit: int = 100,\n"
        ") -> Any:\n"
        "    return ItemsPublic(data=[], count=0)\n"
    ),
    "backend/app/api/main.py": (
        "from fastapi import APIRouter\n"
        "from app.api.routes import items\n\n"
        "api_router = APIRouter()\n"
        "api_router.include_router(items.router)\n"
    ),
    "backend/app/main.py": (
        "from fastapi import FastAPI\n"
        "from app.api.main import api_router\n"
        "from app.core.config import settings\n\n"
        "app = FastAPI(\n"
        "    title=settings.PROJECT_NAME,\n"
        '    openapi_url=f"{settings.API_V1_STR}/openapi.json",\n'
        ")\n\n"
        "app.include_router(api_router, prefix=settings.API_V1_STR)\n"
    ),
    "backend/app/seo.py": 'DEFAULT_TITLE = "Demo App"\n',
}


def test_default_change_vs_explicit_keyword_arg(tmp_path: Path) -> None:
    root, fork_sha = _init_py_repo(tmp_path, _BASE_FASTAPI_FILES)

    # work/a: changes default limit=100 -> limit=10 (signature & body_hash must stay identical)
    _git(root, "checkout", "-b", "work/a", fork_sha)
    head_a = _commit_files(
        root,
        {
            "backend/app/api/routes/items.py": _BASE_FASTAPI_FILES["backend/app/api/routes/items.py"].replace(
                "limit: int = 100,", "limit: int = 10,"
            ),
        },
        "lower default item limit to 10",
        1_700_000_100,
    )

    # work/b: omits `limit` at call site (relies on default) + splat call
    _git(root, "checkout", "-b", "work/b", fork_sha)
    head_b = _commit_files(
        root,
        {
            "backend/app/api/routes/reports.py": (
                "from app.api.routes.items import read_items\n\n"
                "def read_item_count(session: str, current_user: str) -> int:\n"
                "    return len(read_items(session=session, current_user=current_user).data)\n"
            ),
        },
        "add report caller omitting limit",
        1_700_000_200,
    )

    # work/c: passes explicit `limit=100` (and positional explicit limit via module import)
    _git(root, "checkout", "-b", "work/c", fork_sha)
    head_c = _commit_files(
        root,
        {
            "backend/app/api/routes/reports_explicit.py": (
                "from app.api.routes import items\n"
                "from app.api.routes.items import read_items\n\n"
                "def read_item_count_kw(session: str, current_user: str) -> int:\n"
                "    return len(read_items(session=session, current_user=current_user, limit=100).data)\n\n"
                "def read_item_count_pos(session: str, current_user: str) -> int:\n"
                "    return len(items.read_items(session, current_user, 0, 50).data)\n"
            ),
        },
        "add report callers with explicit limit",
        1_700_000_300,
    )

    # work/cfg: changes pyproject.toml -> must alter env_hash
    _git(root, "checkout", "-b", "work/cfg", fork_sha)
    head_cfg = _commit_files(
        root,
        {
            "backend/pyproject.toml": (
                '[project]\nname = "demo-backend"\nversion = "0.2.0"\nrequires-python = ">=3.12"\n'
            ),
        },
        "bump version in pyproject",
        1_700_000_400,
    )

    _git(root, "checkout", "main")
    before_repo_files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))

    with PythonAdapter(root) as adapter:
        assert isinstance(adapter, SemanticAdapter)
        env_fork = adapter.env_hash(root, fork_sha)
        assert env_fork.startswith("sha256:")
        assert adapter.env_hash(root, head_a) == env_fork
        assert adapter.env_hash(root, head_cfg) != env_fork

        fork_graph: CommitGraph = adapter.extract(root, fork_sha)
        graph_a: CommitGraph = adapter.extract(root, head_a)
        graph_b: CommitGraph = adapter.extract(root, head_b)
        graph_c: CommitGraph = adapter.extract(
            root,
            head_c,
            paths=["backend/app/api/routes/reports_explicit.py"],
        )

    after_repo_files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*"))
    assert after_repo_files == before_repo_files
    assert fork_graph.adapter == "py"
    assert fork_graph.schema_version == SCHEMA_VERSION
    assert list(graph_c.files.keys()) == ["backend/app/api/routes/reports_explicit.py"]

    sym_fork = next(
        s
        for s in fork_graph.files["backend/app/api/routes/items.py"].symbols
        if s.id == "py:backend/app/api/routes/items.py#read_items"
    )
    sym_a = next(
        s
        for s in graph_a.files["backend/app/api/routes/items.py"].symbols
        if s.id == "py:backend/app/api/routes/items.py#read_items"
    )
    assert sym_fork.defaults == (("limit", "100"), ("skip", "0"))
    assert sym_a.defaults == (("limit", "10"), ("skip", "0"))
    assert sym_fork.signature == sym_a.signature
    assert sym_fork.body_hash == sym_a.body_hash

    call_b = next(
        r
        for r in graph_b.files["backend/app/api/routes/reports.py"].references
        if r.kind == "call" and r.target_id == "py:backend/app/api/routes/items.py#read_items"
    )
    assert call_b.confidence == "exact"
    assert "limit" in call_b.defaulted_args
    assert "limit" not in call_b.explicit_args

    calls_c = [
        r
        for r in graph_c.files["backend/app/api/routes/reports_explicit.py"].references
        if r.kind == "call" and r.target_id == "py:backend/app/api/routes/items.py#read_items"
    ]
    assert len(calls_c) == 2
    assert all("limit" in c.explicit_args and "limit" not in c.defaulted_args for c in calls_c)

    delta_a = compute_delta("work/a", fork_graph, graph_a, ["backend/app/api/routes/items.py"])
    delta_b = compute_delta("work/b", fork_graph, graph_b, ["backend/app/api/routes/reports.py"])
    delta_c = compute_delta(
        "work/c",
        fork_graph,
        graph_c,
        ["backend/app/api/routes/reports_explicit.py"],
    )

    assert delta_a.interface_changed == ()
    assert delta_a.body_changed == ()
    assert len(delta_a.defaults_changed) == 1
    # Scoped: pure default/callsite edits introduce no uncertainty anywhere.
    assert delta_a.new_uncertainties == ()
    assert delta_b.new_uncertainties == ()
    assert delta_c.new_uncertainties == ()

    hits_ab = compare_deltas("work/a", delta_a, "work/b", delta_b)
    assert len(hits_ab) == 1
    assert hits_ab[0].kind == "default"
    assert hits_ab[0].target == "py:backend/app/api/routes/items.py#read_items"

    assert compare_deltas("work/a", delta_a, "work/c", delta_c) == []


def test_closed_callable_map_resolves_and_mutated_map_emits_scoped_uncertainty(
    tmp_path: Path,
) -> None:
    root, fork_sha = _init_py_repo(tmp_path, _BASE_FASTAPI_FILES)

    _git(root, "checkout", "-b", "work/a", fork_sha)
    head_a = _commit_files(
        root,
        {
            "backend/app/api/routes/items.py": _BASE_FASTAPI_FILES["backend/app/api/routes/items.py"].replace(
                "limit: int = 100,", "limit: int = 10,"
            ),
        },
        "change read_items limit default",
        1_700_000_100,
    )

    # work/d: closed literal callable map + both variable key and literal key calls
    _git(root, "checkout", "-b", "work/d", fork_sha)
    head_d = _commit_files(
        root,
        {
            "backend/app/api/routes/items.py": (
                _BASE_FASTAPI_FILES["backend/app/api/routes/items.py"]
                + '\n\n_ITEM_READERS = {"default": read_items}\n\n\n'
                '@router.get("/summary/count", response_model=int)\n'
                "def read_item_count(\n"
                "    session: str,\n"
                "    current_user: str,\n"
                '    reader: str = "default",\n'
                ") -> int:\n"
                "    selected = _ITEM_READERS[reader]\n"
                "    return len(selected(session=session, current_user=current_user).data)\n\n\n"
                "def read_item_count_literal(session: str, current_user: str) -> int:\n"
                '    return len(_ITEM_READERS["default"](session=session, current_user=current_user, limit=25).data)\n'
            ),
        },
        "dispatch via closed literal callable map",
        1_700_000_200,
    )

    # work/mut: mutated callable map + dynamic getattr call -> scoped Uncertainty on items.py
    _git(root, "checkout", "-b", "work/mut", fork_sha)
    head_mut = _commit_files(
        root,
        {
            "backend/app/api/routes/dynamic_dispatch.py": (
                "from app.api.routes import items\n"
                "from app.api.routes.items import read_items\n\n"
                '_READERS = {"default": read_items}\n'
                '_READERS["other"] = read_items\n\n\n'
                "def dispatch_mutated(reader: str, session: str, current_user: str) -> int:\n"
                "    fn = _READERS[reader]\n"
                "    return len(fn(session=session, current_user=current_user).data)\n\n\n"
                "def dispatch_getattr(name: str, session: str, current_user: str) -> int:\n"
                "    fn = getattr(items, name)\n"
                "    return len(fn(session=session, current_user=current_user).data)\n"
            ),
        },
        "mutated callable map and dynamic getattr",
        1_700_000_300,
    )

    # work/g: unrelated edit in seo.py
    _git(root, "checkout", "-b", "work/g", fork_sha)
    head_g = _commit_files(
        root,
        {"backend/app/seo.py": 'DEFAULT_TITLE = "Updated Title"\n'},
        "edit unrelated seo module",
        1_700_000_400,
    )

    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph_a = adapter.extract(root, head_a)
        graph_d = adapter.extract(root, head_d)
        graph_mut = adapter.extract(root, head_mut)
        graph_g = adapter.extract(root, head_g)

    items_d_facts = graph_d.files["backend/app/api/routes/items.py"]
    assert items_d_facts.uncertainties == ()

    candidate_calls = [
        r
        for r in items_d_facts.references
        if r.kind == "call"
        and r.target_id == "py:backend/app/api/routes/items.py#read_items"
        and r.confidence == "candidate_set"
    ]
    assert len(candidate_calls) == 1
    assert "limit" in candidate_calls[0].defaulted_args
    assert "limit" not in candidate_calls[0].explicit_args

    exact_calls = [
        r
        for r in items_d_facts.references
        if r.kind == "call"
        and r.target_id == "py:backend/app/api/routes/items.py#read_items"
        and r.confidence == "exact"
    ]
    assert len(exact_calls) == 1
    assert "limit" in exact_calls[0].explicit_args

    delta_a = compute_delta("work/a", fork_graph, graph_a, ["backend/app/api/routes/items.py"])
    delta_d = compute_delta("work/d", fork_graph, graph_d, ["backend/app/api/routes/items.py"])
    delta_mut = compute_delta(
        "work/mut",
        fork_graph,
        graph_mut,
        ["backend/app/api/routes/dynamic_dispatch.py"],
    )
    delta_g = compute_delta("work/g", fork_graph, graph_g, ["backend/app/seo.py"])

    hits_ad = compare_deltas("work/a", delta_a, "work/d", delta_d)
    assert any(ix.kind == "default" and ix.target == "py:backend/app/api/routes/items.py#read_items" for ix in hits_ad)

    mut_uncs = graph_mut.files["backend/app/api/routes/dynamic_dispatch.py"].uncertainties
    assert any(u.kind == "dynamic_call" and u.scope_file == "backend/app/api/routes/items.py" for u in mut_uncs)

    hits_amut = compare_deltas("work/a", delta_a, "work/mut", delta_mut)
    assert len(hits_amut) >= 1
    assert any(ix.kind == "uncertain" for ix in hits_amut)

    # Scoped uncertainty must never poison unrelated backend/app/seo.py
    assert compare_deltas("work/mut", delta_mut, "work/g", delta_g) == []


def test_pydantic_serialization_alias_collides_with_model_dump_not_attribute_read(
    tmp_path: Path,
) -> None:
    root, fork_sha = _init_py_repo(tmp_path, _BASE_FASTAPI_FILES)

    # work/e: overrides ItemPublic.description with PydanticField(serialization_alias="summary")
    _git(root, "checkout", "-b", "work/e", fork_sha)
    head_e = _commit_files(
        root,
        {
            "backend/app/models.py": (
                "import uuid\n"
                "from pydantic import Field as PydanticField\n"
                "from sqlmodel import Field, SQLModel\n\n\n"
                "class ItemBase(SQLModel):\n"
                "    title: str = Field(min_length=1, max_length=255)\n"
                "    description: str | None = Field(default=None, max_length=255)\n\n\n"
                "class ItemPublic(ItemBase):\n"
                '    description: str | None = PydanticField(default=None, serialization_alias="summary")\n'
                "    id: uuid.UUID\n"
                "    owner_id: uuid.UUID\n\n\n"
                "class ItemsPublic(SQLModel):\n"
                "    data: list[ItemPublic]\n"
                "    count: int\n"
            ),
        },
        "serialize ItemPublic.description as summary",
        1_700_000_100,
    )

    # work/f: consumes serialized wire dict via result.model_dump(by_alias=True)["data"]
    _git(root, "checkout", "-b", "work/f", fork_sha)
    head_f = _commit_files(
        root,
        {
            "backend/app/api/routes/items.py": (
                _BASE_FASTAPI_FILES["backend/app/api/routes/items.py"]
                + '\n\n@router.get("/summary/descriptions", response_model=list[str])\n'
                "def read_item_descriptions(session: str, current_user: str) -> list[str]:\n"
                "    result = read_items(session=session, current_user=current_user, limit=100)\n"
                "    return [\n"
                '        str(entry["description"] or "")\n'
                '        for entry in result.model_dump(by_alias=True)["data"]\n'
                "    ]\n"
            ),
        },
        "read serialized description key from model_dump",
        1_700_000_200,
    )

    # work/f_fallback: uses entry.get("description", "") fallback -> must stay clear
    _git(root, "checkout", "-b", "work/f_fallback", fork_sha)
    head_f_fb = _commit_files(
        root,
        {
            "backend/app/api/routes/items.py": (
                _BASE_FASTAPI_FILES["backend/app/api/routes/items.py"]
                + '\n\n@router.get("/summary/descriptions-safe", response_model=list[str])\n'
                "def read_item_descriptions_safe(session: str, current_user: str) -> list[str]:\n"
                "    result = read_items(session=session, current_user=current_user, limit=100)\n"
                "    return [\n"
                '        str(entry.get("description", ""))\n'
                '        for entry in result.model_dump(by_alias=True)["data"]\n'
                "    ]\n"
            ),
        },
        "read serialized description with safe .get fallback",
        1_700_000_250,
    )

    # work/h: direct Python attribute read entry.description -> must stay clear
    _git(root, "checkout", "-b", "work/h", fork_sha)
    head_h = _commit_files(
        root,
        {
            "backend/app/api/routes/items.py": (
                _BASE_FASTAPI_FILES["backend/app/api/routes/items.py"]
                + '\n\n@router.get("/summary/descriptions", response_model=list[str])\n'
                "def read_item_descriptions(session: str, current_user: str) -> list[str]:\n"
                "    result = read_items(session=session, current_user=current_user, limit=100)\n"
                '    return [entry.description or "" for entry in result.data]\n'
            ),
        },
        "read Python attribute description directly",
        1_700_000_300,
    )

    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph_e = adapter.extract(root, head_e)
        graph_f = adapter.extract(root, head_f)
        graph_f_fb = adapter.extract(root, head_f_fb)
        graph_h = adapter.extract(root, head_h)

    # Scoped: the alias flip is a wire-key change, not an opaque key, so no uncertainty anywhere.
    for facts in graph_e.files.values():
        assert facts.uncertainties == ()
    delta_e_scoped = compute_delta("work/e", fork_graph, graph_e, ["backend/app/models.py"])
    delta_h_scoped = compute_delta("work/h", fork_graph, graph_h, ["backend/app/api/routes/items.py"])
    assert compare_deltas("work/e", delta_e_scoped, "work/h", delta_h_scoped) == []

    # work/e emits ItemPublic@alias wire_field ("summary") and keeps field symbol signature
    e_models_facts = graph_e.files["backend/app/models.py"]
    desc_sym = next(s for s in e_models_facts.symbols if s.id == "py:backend/app/models.py#ItemPublic.description")
    assert desc_sym.kind == "field"
    assert desc_sym.signature == "str | None"
    assert any(
        c.kind == "wire_field"
        and c.owner_id == "py:backend/app/models.py#ItemPublic@alias"
        and c.key_parts == ("summary",)
        and c.mode == "define"
        for c in e_models_facts.contracts
    )

    # work/f emits wire_field read on ItemPublic@alias ("description") with has_fallback=False
    f_items_facts = graph_f.files["backend/app/api/routes/items.py"]
    assert any(
        c.kind == "wire_field"
        and c.owner_id == "py:backend/app/models.py#ItemPublic@alias"
        and c.key_parts == ("description",)
        and c.mode == "read"
        and c.has_fallback is False
        for c in f_items_facts.contracts
    )

    # work/f_fallback emits has_fallback=True
    fb_items_facts = graph_f_fb.files["backend/app/api/routes/items.py"]
    assert any(
        c.kind == "wire_field"
        and c.owner_id == "py:backend/app/models.py#ItemPublic@alias"
        and c.key_parts == ("description",)
        and c.mode == "read"
        and c.has_fallback is True
        for c in fb_items_facts.contracts
    )

    # work/h emits exact attribute read on ItemBase.description and ZERO @alias wire_field contracts
    h_items_facts = graph_h.files["backend/app/api/routes/items.py"]
    assert any(
        r.kind == "read" and r.target_id == "py:backend/app/models.py#ItemBase.description"
        for r in h_items_facts.references
    )
    assert not any(c.kind == "wire_field" and c.owner_id.endswith("@alias") for c in h_items_facts.contracts)

    delta_e = compute_delta("work/e", fork_graph, graph_e, ["backend/app/models.py"])
    delta_f = compute_delta("work/f", fork_graph, graph_f, ["backend/app/api/routes/items.py"])
    delta_f_fb = compute_delta(
        "work/f_fallback",
        fork_graph,
        graph_f_fb,
        ["backend/app/api/routes/items.py"],
    )
    delta_h = compute_delta("work/h", fork_graph, graph_h, ["backend/app/api/routes/items.py"])

    hits_ef = compare_deltas("work/e", delta_e, "work/f", delta_f)
    assert len(hits_ef) == 1
    assert hits_ef[0].kind == "contract"
    assert hits_ef[0].target == "wire_field:py:backend/app/models.py#ItemPublic@alias:description"

    assert compare_deltas("work/e", delta_e, "work/f_fallback", delta_f_fb) == []
    assert compare_deltas("work/e", delta_e, "work/h", delta_h) == []


_LEGACY_PREFIX_PATH = "backend/app/api/routes/legacy.py"
_LEGACY_FILES: dict[str, str] = {
    _LEGACY_PREFIX_PATH: (
        "import os\n\n"
        "from fastapi import APIRouter\n\n"
        'router = APIRouter(prefix=os.environ["LEGACY_PREFIX"])\n\n\n'
        '@router.get("/status")\n'
        "def legacy_status() -> str:\n"
        '    return "ok"\n'
    ),
    "backend/app/api/main.py": (
        "from fastapi import APIRouter\n"
        "from app.api.routes import items, legacy\n\n"
        "api_router = APIRouter()\n"
        "api_router.include_router(items.router)\n"
        "api_router.include_router(legacy.router)\n"
    ),
}


def test_fastapi_settings_prefix_resolved_without_false_uncertainty(tmp_path: Path) -> None:
    base = {**_BASE_FASTAPI_FILES, **_LEGACY_FILES}
    root, fork_sha = _init_py_repo(tmp_path, base)

    # work/g: edits FastAPI(summary=...) in main.py
    _git(root, "checkout", "-b", "work/g", fork_sha)
    head_g = _commit_files(
        root,
        {
            "backend/app/main.py": (
                "from fastapi import FastAPI\n"
                "from app.api.main import api_router\n"
                "from app.core.config import settings\n\n"
                "app = FastAPI(\n"
                "    title=settings.PROJECT_NAME,\n"
                '    summary="Application API",\n'
                '    openapi_url=f"{settings.API_V1_STR}/openapi.json",\n'
                ")\n\n"
                "app.include_router(api_router, prefix=settings.API_V1_STR)\n"
            ),
        },
        "add FastAPI summary metadata",
        1_700_000_100,
    )

    # work/c: adds a route in items.py with explicit limit=100
    _git(root, "checkout", "-b", "work/c", fork_sha)
    head_c = _commit_files(
        root,
        {
            "backend/app/api/routes/items.py": (
                _BASE_FASTAPI_FILES["backend/app/api/routes/items.py"]
                + '\n\n@router.get("/summary/count", response_model=int)\n'
                "def read_item_count(session: str, current_user: str) -> int:\n"
                "    return len(read_items(session=session, current_user=current_user, limit=100).data)\n"
            ),
        },
        "add /summary/count route",
        1_700_000_200,
    )

    # work/route_move: changes /items/ route path to /items/list
    _git(root, "checkout", "-b", "work/route_move", fork_sha)
    head_move = _commit_files(
        root,
        {
            "backend/app/api/routes/items.py": _BASE_FASTAPI_FILES["backend/app/api/routes/items.py"].replace(
                '@router.get("/", response_model=ItemsPublic)',
                '@router.get("/list", response_model=ItemsPublic)',
            ),
        },
        "rename route path",
        1_700_000_300,
    )

    # work/legacy: adds a route under the unresolved (env-driven) prefix
    _git(root, "checkout", "-b", "work/legacy", fork_sha)
    head_legacy = _commit_files(
        root,
        {
            _LEGACY_PREFIX_PATH: _LEGACY_FILES[_LEGACY_PREFIX_PATH]
            + '\n\n@router.get("/extra")\ndef legacy_extra() -> str:\n    return "x"\n'
        },
        "add legacy route",
        1_700_000_400,
    )

    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph_g = adapter.extract(root, head_g)
        graph_c = adapter.extract(root, head_c)
        graph_move = adapter.extract(root, head_move)
        graph_legacy = adapter.extract(root, head_legacy)

    # Every file, not only main.py: the only baseline uncertainty is the unresolved legacy prefix.
    for path, facts in fork_graph.files.items():
        if path == _LEGACY_PREFIX_PATH:
            assert [u.kind for u in facts.uncertainties] == ["dynamic_route"]
        else:
            assert facts.uncertainties == (), path
    # A branch never adds uncertainty to a file it does not touch (baseline is subtracted per file).
    for path in fork_graph.files:
        assert graph_g.files[path].uncertainties == fork_graph.files[path].uncertainties, path

    fork_items_contracts = fork_graph.files["backend/app/api/routes/items.py"].contracts
    assert any(
        c.kind == "route"
        and c.owner_id == "http:app"
        and c.key_parts == ("GET", "api", "v1", "items")
        and c.mode == "define"
        for c in fork_items_contracts
    )

    c_items_contracts = graph_c.files["backend/app/api/routes/items.py"].contracts
    assert any(
        c.kind == "route"
        and c.owner_id == "http:app"
        and c.key_parts == ("GET", "api", "v1", "items", "summary", "count")
        and c.mode == "define"
        for c in c_items_contracts
    )

    delta_g = compute_delta("work/g", fork_graph, graph_g, ["backend/app/main.py"])
    delta_c = compute_delta("work/c", fork_graph, graph_c, ["backend/app/api/routes/items.py"])
    delta_move = compute_delta(
        "work/route_move",
        fork_graph,
        graph_move,
        ["backend/app/api/routes/items.py"],
    )
    delta_legacy = compute_delta("work/legacy", fork_graph, graph_legacy, [_LEGACY_PREFIX_PATH])

    # Baseline subtraction: the pre-existing unresolved prefix does not leak into an unrelated main.py edit.
    assert delta_g.new_uncertainties == ()
    assert delta_g.contracts_removed == ()
    assert compare_deltas("work/g", delta_g, "work/c", delta_c) == []
    assert compare_deltas("work/g", delta_g, "work/legacy", delta_legacy) == []

    assert any(
        c.kind == "route" and c.key_parts == ("GET", "api", "v1", "items") and c.mode == "define"
        for c in delta_move.contracts_removed
    )


def test_syntax_error_emits_scoped_uncertainty_not_crash(tmp_path: Path) -> None:
    root, fork_sha = _init_py_repo(
        tmp_path,
        {
            "app/__init__.py": "",
            "app/ok.py": "def add(a: int, b: int) -> int:\n    return a + b\n",
            "app/broken.py": "def valid() -> int:\n    return 1\n",
        },
    )

    _git(root, "checkout", "-b", "work/bad_syntax", fork_sha)
    head_bad = _commit_files(
        root,
        {"app/broken.py": "def valid(:\n    return 1\n"},
        "introduce syntax error",
        1_700_000_100,
    )

    _git(root, "checkout", "-b", "work/ok_edit", fork_sha)
    head_ok = _commit_files(
        root,
        {"app/ok.py": "def add(a: int, b: int) -> int:\n    return a + b + 1\n"},
        "edit unrelated ok.py",
        1_700_000_200,
    )

    _git(root, "checkout", "-b", "work/broken_other", fork_sha)
    head_other = _commit_files(
        root,
        {"app/broken.py": "def valid() -> int:\n    return 2\n"},
        "valid edit to broken.py",
        1_700_000_300,
    )

    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph_bad = adapter.extract(root, head_bad)
        graph_ok = adapter.extract(root, head_ok)
        graph_other = adapter.extract(root, head_other)

    bad_uncs = graph_bad.files["app/broken.py"].uncertainties
    assert len(bad_uncs) == 1
    assert bad_uncs[0].kind == "syntax_error"
    assert bad_uncs[0].scope_file == "app/broken.py"
    assert bad_uncs[0].scope_symbol is None
    assert bad_uncs[0].span.file == "app/broken.py"
    assert bad_uncs[0].span.line >= 1

    delta_bad = compute_delta("work/bad_syntax", fork_graph, graph_bad, ["app/broken.py"])
    delta_ok = compute_delta("work/ok_edit", fork_graph, graph_ok, ["app/ok.py"])
    delta_other = compute_delta("work/broken_other", fork_graph, graph_other, ["app/broken.py"])

    assert compare_deltas("work/bad_syntax", delta_bad, "work/ok_edit", delta_ok) == []

    hits_same_file = compare_deltas("work/bad_syntax", delta_bad, "work/broken_other", delta_other)
    assert len(hits_same_file) == 1
    assert hits_same_file[0].kind == "uncertain"
    assert hits_same_file[0].target == "app/broken.py"


def test_src_layout_relative_imports_init_reexports_and_edge_cases(tmp_path: Path) -> None:
    root, fork_sha = _init_py_repo(
        tmp_path,
        {
            "src/mypkg/__init__.py": "from .core import compute\n",
            "src/mypkg/core.py": (
                "from pydantic import BaseModel, Field\n\n"
                "class Widget(BaseModel):\n"
                '    label: str = Field(default="ok", serialization_alias="wire_label")\n\n'
                "def compute(x: int, factor: int = 2) -> int:\n"
                "    try:\n"
                "        return x * factor\n"
                "    except ValueError, TypeError:\n"
                "        return 0\n"
            ),
            "src/mypkg/sub/__init__.py": "",
            "src/mypkg/sub/worker.py": (
                "from ..core import Widget\n"
                "from mypkg import compute\n\n"
                "def run_splat(args: tuple[int, ...], kw: dict[str, int]) -> int:\n"
                "    return compute(*args, **kw)\n\n"
                "def dump_python(w: Widget) -> str:\n"
                "    payload = w.model_dump()\n"
                '    return str(payload["label"])\n\n'
                "def dump_alias_or_fallback(w: Widget) -> str:\n"
                "    payload = w.model_dump(by_alias=True)\n"
                '    return str(payload.get("wire_label") or "")\n\n'
                "def unsafe_eval(expr: str) -> object:\n"
                "    return eval(expr)\n"
            ),
        },
    )

    _git(root, "checkout", "-b", "work/default", fork_sha)
    head_def = _commit_files(
        root,
        {
            "src/mypkg/core.py": (
                "from pydantic import BaseModel, Field\n\n"
                "class Widget(BaseModel):\n"
                '    label: str = Field(default="ok", serialization_alias="wire_label")\n\n'
                "def compute(x: int, factor: int = 3) -> int:\n"
                "    try:\n"
                "        return x * factor\n"
                "    except ValueError, TypeError:\n"
                "        return 0\n"
            ),
        },
        "change compute default factor",
        1_700_000_100,
    )

    _git(root, "checkout", "-b", "work/alias_flip", fork_sha)
    head_alias = _commit_files(
        root,
        {
            "src/mypkg/core.py": (
                "from pydantic import BaseModel, Field\n\n"
                "class Widget(BaseModel):\n"
                '    label: str = Field(default="ok", serialization_alias="wire_name")\n\n'
                "def compute(x: int, factor: int = 2) -> int:\n"
                "    try:\n"
                "        return x * factor\n"
                "    except ValueError, TypeError:\n"
                "        return 0\n"
            ),
        },
        "change Widget.label serialization_alias in place",
        1_700_000_200,
    )

    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph_def = adapter.extract(root, head_def)
        graph_alias = adapter.extract(root, head_alias)

    # PEP 758 `except ValueError, TypeError:` parses cleanly with zero syntax_error
    assert fork_graph.files["src/mypkg/core.py"].uncertainties == ()

    worker_facts = fork_graph.files["src/mypkg/sub/worker.py"]
    splat_call = next(
        r for r in worker_facts.references if r.kind == "call" and r.target_id == "py:src/mypkg/core.py#compute"
    )
    assert "factor" in splat_call.defaulted_args

    assert any(
        c.kind == "wire_field"
        and c.owner_id == "py:src/mypkg/core.py#Widget@python"
        and c.key_parts == ("label",)
        and c.mode == "read"
        for c in worker_facts.contracts
    )
    assert any(
        c.kind == "wire_field"
        and c.owner_id == "py:src/mypkg/core.py#Widget@alias"
        and c.key_parts == ("wire_label",)
        and c.mode == "read"
        and c.has_fallback is True
        for c in worker_facts.contracts
    )
    assert any(
        u.kind == "dynamic_call" and u.scope_file == "src/mypkg/sub/worker.py" for u in worker_facts.uncertainties
    )

    delta_def = compute_delta("work/default", fork_graph, graph_def, ["src/mypkg/core.py"])
    delta_alias = compute_delta("work/alias_flip", fork_graph, graph_alias, ["src/mypkg/core.py"])
    assert delta_alias.interface_changed == ()
    assert any(
        c.kind == "wire_field" and c.owner_id == "py:src/mypkg/core.py#Widget@alias" and c.key_parts == ("wire_label",)
        for c in delta_alias.contracts_removed
    )
    assert delta_def.defaults_changed != ()

    # A strict by-alias consumer of the old wire key collides with the alias flip (fallback readers do not).
    _git(root, "checkout", "-b", "work/reader", fork_sha)
    head_reader = _commit_files(
        root,
        {
            "src/mypkg/sub/reader.py": (
                "from ..core import Widget\n\n"
                "def wire_label_strict(w: Widget) -> str:\n"
                "    payload = w.model_dump(by_alias=True)\n"
                '    return str(payload["wire_label"])\n'
            )
        },
        "strict by-alias reader of wire_label",
        1_700_000_300,
    )
    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        graph_reader = adapter.extract(root, head_reader)
    delta_reader = compute_delta("work/reader", fork_graph, graph_reader, ["src/mypkg/sub/reader.py"])
    hits_reader = compare_deltas("work/alias_flip", delta_alias, "work/reader", delta_reader)
    assert [(ix.kind, ix.target) for ix in hits_reader] == [
        ("contract", "wire_field:py:src/mypkg/core.py#Widget@alias:wire_label")
    ]
    assert compare_deltas("work/default", delta_def, "work/reader", delta_reader) == []


_SPLIT_MODEL_FILES: dict[str, str] = {
    "backend/pyproject.toml": '[project]\nname = "split"\nversion = "0.1.0"\n',
    "backend/app/__init__.py": "",
    "backend/app/models/__init__.py": "",
    "backend/app/models/base.py": (
        "from sqlmodel import Field, SQLModel\n\n\n"
        "class ItemBase(SQLModel):\n"
        "    title: str = Field(min_length=1)\n"
        "    description: str | None = Field(default=None)\n"
    ),
    "backend/app/models/public.py": (
        "import uuid\n"
        "from sqlmodel import SQLModel\n\n"
        "from app.models.base import ItemBase\n\n\n"
        "class ItemPublic(ItemBase):\n"
        "    id: uuid.UUID\n"
        "    owner_id: uuid.UUID\n\n\n"
        "class ItemsPublic(SQLModel):\n"
        "    data: list[ItemPublic]\n"
        "    count: int\n"
    ),
    "backend/app/api/__init__.py": "",
    "backend/app/api/routes/__init__.py": "",
    "backend/app/api/routes/items.py": (
        "from fastapi import APIRouter\n"
        "from app.models.public import ItemsPublic\n\n"
        'router = APIRouter(prefix="/items")\n\n\n'
        '@router.get("/", response_model=ItemsPublic)\n'
        "def read_items(session: str, limit: int = 100) -> ItemsPublic:\n"
        "    return ItemsPublic(data=[], count=0)\n"
    ),
}

_SPLIT_READER: str = (
    "from app.api.routes.items import read_items\n\n"
    "def read_descriptions(session: str) -> list[str]:\n"
    "    result = read_items(session=session, limit=10)\n"
    '    return [str(entry["description"] or "") for entry in result.model_dump(by_alias=True)["data"]]\n'
)


def test_inherited_alias_change_in_base_file_collides_with_subclass_by_alias_reader(
    tmp_path: Path,
) -> None:
    root, fork_sha = _init_py_repo(tmp_path, _SPLIT_MODEL_FILES)
    base_path = "backend/app/models/base.py"
    reader_path = "backend/app/api/routes/reader.py"
    public_owner = "py:backend/app/models/public.py#ItemPublic@alias"

    _git(root, "checkout", "-b", "work/alias", fork_sha)
    head_alias = _commit_files(
        root,
        {
            base_path: (
                "from sqlmodel import Field, SQLModel\n\n\n"
                "class ItemBase(SQLModel):\n"
                "    title: str = Field(min_length=1)\n"
                '    description: str | None = Field(default=None, serialization_alias="summary")\n'
            )
        },
        "serialize ItemBase.description as summary",
        1_700_000_100,
    )

    _git(root, "checkout", "-b", "work/reader", fork_sha)
    head_reader = _commit_files(
        root,
        {reader_path: _SPLIT_READER},
        "read description key from by_alias dump",
        1_700_000_200,
    )

    # Negative control: an unrelated edit to base.py must not collide with the reader.
    _git(root, "checkout", "-b", "work/unrelated", fork_sha)
    head_unrel = _commit_files(
        root,
        {base_path: _SPLIT_MODEL_FILES[base_path] + "\n\ndef helper() -> int:\n    return 1\n"},
        "add unrelated helper to base.py",
        1_700_000_300,
    )

    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph_alias = adapter.extract(root, head_alias)
        graph_reader = adapter.extract(root, head_reader)
        graph_unrel = adapter.extract(root, head_unrel)

    # The subclass-owned derived wire contract is emitted into the base file that contributes to it.
    assert any(
        c.kind == "wire_field" and c.owner_id == public_owner and c.key_parts == ("description",) and c.mode == "define"
        for c in fork_graph.files[base_path].contracts
    )

    delta_alias = compute_delta("work/alias", fork_graph, graph_alias, [base_path])
    delta_reader = compute_delta("work/reader", fork_graph, graph_reader, [reader_path])
    delta_unrel = compute_delta("work/unrelated", fork_graph, graph_unrel, [base_path])

    assert any(c.owner_id == public_owner and c.key_parts == ("description",) for c in delta_alias.contracts_removed)
    assert any(c.owner_id == public_owner and c.key_parts == ("summary",) for c in delta_alias.contracts_added)

    hits = compare_deltas("work/alias", delta_alias, "work/reader", delta_reader)
    contract_hits = [ix for ix in hits if ix.kind == "contract"]
    assert len(contract_hits) == 1
    assert contract_hits[0].target == f"wire_field:{public_owner}:description"
    assert compare_deltas("work/unrelated", delta_unrel, "work/reader", delta_reader) == []


_BASE_ROUTE_CFG_PATH = "backend/app/core/config.py"


def test_settings_prefix_change_in_config_file_changes_route_contracts(tmp_path: Path) -> None:
    root, fork_sha = _init_py_repo(tmp_path, _BASE_FASTAPI_FILES)
    _git(root, "checkout", "-b", "work/cfg_prefix", fork_sha)
    head_cfg = _commit_files(
        root,
        {
            _BASE_ROUTE_CFG_PATH: _BASE_FASTAPI_FILES[_BASE_ROUTE_CFG_PATH].replace(
                'API_V1_STR: str = "/api/v1"', 'API_V1_STR: str = "/api/v2"'
            )
        },
        "bump API_V1_STR only",
        1_700_000_100,
    )
    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph_cfg = adapter.extract(root, head_cfg)

    # The route's full path depends on Settings.API_V1_STR, so config.py carries the derived contract.
    assert any(
        c.kind == "route" and c.key_parts == ("GET", "api", "v1", "items") and c.mode == "define"
        for c in fork_graph.files[_BASE_ROUTE_CFG_PATH].contracts
    )

    delta_cfg = compute_delta("work/cfg_prefix", fork_graph, graph_cfg, [_BASE_ROUTE_CFG_PATH])
    assert any(
        c.kind == "route" and c.key_parts == ("GET", "api", "v1", "items") and c.mode == "define"
        for c in delta_cfg.contracts_removed
    )
    assert any(
        c.kind == "route" and c.key_parts == ("GET", "api", "v2", "items") and c.mode == "define"
        for c in delta_cfg.contracts_added
    )


_DEPS_PATH = "backend/app/core/deps.py"
_DEPS_SRC = (
    "def get_current_user(session: str) -> str:\n"
    "    return session\n\n\n"
    "def get_other_user(session: str) -> str:\n"
    "    return session.upper()\n"
)


def test_non_call_uses_import_default_and_callback_refs_collide_with_rename(tmp_path: Path) -> None:
    base = {**_BASE_FASTAPI_FILES, _DEPS_PATH: _DEPS_SRC}
    root, fork_sha = _init_py_repo(tmp_path, base)
    target = "py:backend/app/core/deps.py#get_current_user"

    _git(root, "checkout", "-b", "work/rename", fork_sha)
    head_rename = _commit_files(
        root,
        {_DEPS_PATH: _DEPS_SRC.replace("def get_current_user(", "def current_user(")},
        "rename get_current_user",
        1_700_000_100,
    )

    _git(root, "checkout", "-b", "work/depends", fork_sha)
    head_depends = _commit_files(
        root,
        {
            "backend/app/api/routes/secured.py": (
                "from fastapi import Depends\n"
                "from app.core.deps import get_current_user\n\n"
                "def whoami(user: str = Depends(get_current_user)) -> str:\n"
                "    return user\n"
            )
        },
        "depend on get_current_user via Depends default",
        1_700_000_200,
    )

    _git(root, "checkout", "-b", "work/callback", fork_sha)
    head_cb = _commit_files(
        root,
        {
            "backend/app/api/routes/callbacks.py": (
                "from app.core.deps import get_current_user\n\n"
                "def authenticate_all(sessions: list[str]) -> list[str]:\n"
                "    return list(map(get_current_user, sessions))\n"
            )
        },
        "pass get_current_user as callback",
        1_700_000_300,
    )

    _git(root, "checkout", "-b", "work/import_only", fork_sha)
    head_imp = _commit_files(
        root,
        {"backend/app/api/routes/imports_only.py": ("from app.core.deps import get_current_user\n")},
        "import get_current_user without using it",
        1_700_000_400,
    )

    # Negative control: imports a different symbol from the same module.
    _git(root, "checkout", "-b", "work/other", fork_sha)
    head_other = _commit_files(
        root,
        {
            "backend/app/api/routes/other.py": (
                "from app.core.deps import get_other_user\n\ndef upper(s: str) -> str:\n    return get_other_user(s)\n"
            )
        },
        "use the other symbol from deps",
        1_700_000_500,
    )

    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph_rename = adapter.extract(root, head_rename)
        graph_depends = adapter.extract(root, head_depends)
        graph_cb = adapter.extract(root, head_cb)
        graph_imp = adapter.extract(root, head_imp)
        graph_other = adapter.extract(root, head_other)

    # Read refs come from parameter defaults (Depends), callbacks, and import aliases.
    depends_refs = graph_depends.files["backend/app/api/routes/secured.py"].references
    assert any(r.target_id == target and r.kind == "read" and r.confidence == "exact" for r in depends_refs)
    cb_refs = graph_cb.files["backend/app/api/routes/callbacks.py"].references
    assert any(r.target_id == target and r.kind == "read" for r in cb_refs)
    imp_refs = graph_imp.files["backend/app/api/routes/imports_only.py"].references
    assert any(r.target_id == target and r.kind == "read" for r in imp_refs)

    delta_rename = compute_delta("work/rename", fork_graph, graph_rename, [_DEPS_PATH])
    delta_depends = compute_delta("work/depends", fork_graph, graph_depends, ["backend/app/api/routes/secured.py"])
    delta_cb = compute_delta("work/callback", fork_graph, graph_cb, ["backend/app/api/routes/callbacks.py"])
    delta_imp = compute_delta("work/import_only", fork_graph, graph_imp, ["backend/app/api/routes/imports_only.py"])
    delta_other = compute_delta("work/other", fork_graph, graph_other, ["backend/app/api/routes/other.py"])

    for other_ref, other_delta in (
        ("work/depends", delta_depends),
        ("work/callback", delta_cb),
        ("work/import_only", delta_imp),
    ):
        hits = compare_deltas("work/rename", delta_rename, other_ref, other_delta)
        assert [(ix.kind, ix.target) for ix in hits] == [("interface", target)], other_ref

    assert compare_deltas("work/rename", delta_rename, "work/other", delta_other) == []


def test_parameter_default_change_does_not_collide_with_non_call_reads(tmp_path: Path) -> None:
    fork_src = _DEPS_SRC.replace("def get_current_user(session: str)", 'def get_current_user(session: str = "anon")')
    base = {**_BASE_FASTAPI_FILES, _DEPS_PATH: fork_src}
    root, fork_sha = _init_py_repo(tmp_path, base)

    _git(root, "checkout", "-b", "work/default_change", fork_sha)
    head_default = _commit_files(
        root,
        {_DEPS_PATH: fork_src.replace('session: str = "anon"', 'session: str = "guest"')},
        "change default session for get_current_user",
        1_700_000_100,
    )

    _git(root, "checkout", "-b", "work/depends", fork_sha)
    head_depends = _commit_files(
        root,
        {
            "backend/app/api/routes/secured.py": (
                "from fastapi import Depends\n"
                "from app.core.deps import get_current_user\n\n"
                "def whoami(user: str = Depends(get_current_user)) -> str:\n"
                "    return user\n"
            )
        },
        "depend on get_current_user",
        1_700_000_200,
    )

    _git(root, "checkout", "-b", "work/callback", fork_sha)
    head_cb = _commit_files(
        root,
        {
            "backend/app/api/routes/callbacks.py": (
                "from app.core.deps import get_current_user\n\n"
                "def authenticate_all(sessions: list[str]) -> list[str]:\n"
                "    return list(map(get_current_user, sessions))\n"
            )
        },
        "pass get_current_user as callback",
        1_700_000_300,
    )

    _git(root, "checkout", "-b", "work/partial_explicit", fork_sha)
    head_pe = _commit_files(
        root,
        {
            "backend/app/api/routes/bound.py": (
                "from functools import partial\n"
                "from app.core.deps import get_current_user\n\n"
                'bound = partial(get_current_user, session="x")\n'
            )
        },
        "partial with explicit session",
        1_700_000_400,
    )

    _git(root, "checkout", "-b", "work/partial_implicit", fork_sha)
    head_pi = _commit_files(
        root,
        {
            "backend/app/api/routes/bound_implicit.py": (
                "from functools import partial\n"
                "from app.core.deps import get_current_user\n\n"
                "bound = partial(get_current_user)\n"
            )
        },
        "partial relying on default session",
        1_700_000_500,
    )

    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph_default = adapter.extract(root, head_default)
        graph_depends = adapter.extract(root, head_depends)
        graph_cb = adapter.extract(root, head_cb)
        graph_pe = adapter.extract(root, head_pe)
        graph_pi = adapter.extract(root, head_pi)

    delta_default = compute_delta("work/default_change", fork_graph, graph_default, [_DEPS_PATH])
    delta_depends = compute_delta("work/depends", fork_graph, graph_depends, ["backend/app/api/routes/secured.py"])
    delta_cb = compute_delta("work/callback", fork_graph, graph_cb, ["backend/app/api/routes/callbacks.py"])
    delta_pe = compute_delta("work/partial_explicit", fork_graph, graph_pe, ["backend/app/api/routes/bound.py"])
    delta_pi = compute_delta(
        "work/partial_implicit", fork_graph, graph_pi, ["backend/app/api/routes/bound_implicit.py"]
    )

    # A read ref (Depends default or callback) never triggers a default collision.
    assert compare_deltas("work/default_change", delta_default, "work/depends", delta_depends) == []
    assert compare_deltas("work/default_change", delta_default, "work/callback", delta_cb) == []
    # functools.partial with the defaulted param explicitly bound is clear; relying on the default collides.
    assert compare_deltas("work/default_change", delta_default, "work/partial_explicit", delta_pe) == []
    hits_pi = compare_deltas("work/default_change", delta_default, "work/partial_implicit", delta_pi)
    assert [(ix.kind, ix.target) for ix in hits_pi] == [("default", "py:backend/app/core/deps.py#get_current_user")]


_CATALOG_PATH = "backend/app/services/catalog.py"
_CATALOG_SRC = (
    "class Catalog:\n"
    "    def lookup(key: str) -> str:\n"
    "        return key.upper()\n\n\n"
    "def normalize(value: str) -> str:\n"
    "    return value.strip()\n"
)


def test_decorator_edits_are_behaviour_and_static_method_is_interface(tmp_path: Path) -> None:
    base = {
        **_BASE_FASTAPI_FILES,
        "backend/app/services/__init__.py": "",
        _CATALOG_PATH: _CATALOG_SRC,
    }
    root, fork_sha = _init_py_repo(tmp_path, base)
    read_items_id = "py:backend/app/api/routes/items.py#read_items"
    lookup_id = f"py:{_CATALOG_PATH}#Catalog.lookup"
    models_path = "backend/app/models.py"
    items_path = "backend/app/api/routes/items.py"

    models_with_page = _BASE_FASTAPI_FILES[models_path] + (
        "\n\nclass ItemsPage(SQLModel):\n    data: list[ItemPublic]\n    count: int\n"
    )
    items_page = (
        _BASE_FASTAPI_FILES[items_path]
        .replace("from app.models import ItemsPublic", "from app.models import ItemsPage, ItemsPublic")
        .replace('@router.get("/", response_model=ItemsPublic)', '@router.get("/", response_model=ItemsPage)')
    )

    _git(root, "checkout", "-b", "work/response_model", fork_sha)
    head_rm = _commit_files(
        root,
        {models_path: models_with_page, items_path: items_page},
        "response_model ItemsPublic -> ItemsPage",
        1_700_000_100,
    )
    _git(root, "checkout", "-b", "work/static", fork_sha)
    head_static = _commit_files(
        root,
        {
            _CATALOG_PATH: _CATALOG_SRC.replace(
                "    def lookup(key: str)", "    @staticmethod\n    def lookup(key: str)"
            )
        },
        "make Catalog.lookup a staticmethod",
        1_700_000_200,
    )
    _git(root, "checkout", "-b", "work/comment", fork_sha)
    head_comment = _commit_files(
        root,
        {
            _CATALOG_PATH: _CATALOG_SRC.replace(
                "    return value.strip()\n", "    # trim surrounding whitespace\n    return value.strip()\n"
            )
        },
        "comment-only edit to normalize",
        1_700_000_300,
    )
    _git(root, "checkout", "-b", "work/caller_items", fork_sha)
    head_c_items = _commit_files(
        root,
        {
            "backend/app/api/routes/reports.py": (
                "from app.api.routes.items import read_items\n\n"
                "def count_items(session: str) -> int:\n"
                '    return len(read_items(session=session, current_user="u", limit=5).data)\n'
            )
        },
        "caller of read_items",
        1_700_000_400,
    )
    _git(root, "checkout", "-b", "work/caller_lookup", fork_sha)
    head_c_lookup = _commit_files(
        root,
        {
            "backend/app/api/routes/lookup_caller.py": (
                "from app.services.catalog import Catalog\n\ndef find(k: str) -> str:\n    return Catalog.lookup(k)\n"
            )
        },
        "caller of Catalog.lookup",
        1_700_000_500,
    )
    _git(root, "checkout", "-b", "work/caller_norm", fork_sha)
    head_c_norm = _commit_files(
        root,
        {
            "backend/app/services/normalize_caller.py": (
                "from app.services.catalog import normalize\n\ndef clean(v: str) -> str:\n    return normalize(v)\n"
            )
        },
        "caller of normalize",
        1_700_000_600,
    )

    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        g_rm = adapter.extract(root, head_rm)
        g_static = adapter.extract(root, head_static)
        g_comment = adapter.extract(root, head_comment)
        g_c_items = adapter.extract(root, head_c_items)
        g_c_lookup = adapter.extract(root, head_c_lookup)
        g_c_norm = adapter.extract(root, head_c_norm)

    delta_rm = compute_delta("work/response_model", fork_graph, g_rm, [models_path, items_path])
    assert any(new.id == read_items_id for _, new in delta_rm.body_changed)
    assert [
        (ix.kind, ix.target)
        for ix in compare_deltas(
            "work/response_model",
            delta_rm,
            "work/caller_items",
            compute_delta("work/caller_items", fork_graph, g_c_items, ["backend/app/api/routes/reports.py"]),
        )
    ] == [("behaviour", read_items_id)]

    delta_static = compute_delta("work/static", fork_graph, g_static, [_CATALOG_PATH])
    assert any(new.id == lookup_id for _, new in delta_static.interface_changed)
    assert [
        (ix.kind, ix.target)
        for ix in compare_deltas(
            "work/static",
            delta_static,
            "work/caller_lookup",
            compute_delta("work/caller_lookup", fork_graph, g_c_lookup, ["backend/app/api/routes/lookup_caller.py"]),
        )
    ] == [("interface", lookup_id)]

    # Negative control: a body-identical, decorator-free edit (comment only) stays clear.
    delta_comment = compute_delta("work/comment", fork_graph, g_comment, [_CATALOG_PATH])
    assert delta_comment.body_changed == ()
    assert (
        compare_deltas(
            "work/comment",
            delta_comment,
            "work/caller_norm",
            compute_delta("work/caller_norm", fork_graph, g_c_norm, ["backend/app/services/normalize_caller.py"]),
        )
        == []
    )


_PUBLIC_PATH = "backend/app/models/public.py"
_BASE_MODEL_PATH = "backend/app/models/base.py"
_PUBLIC_SRC: str = _SPLIT_MODEL_FILES[_PUBLIC_PATH]
_BASE_MODEL_SRC: str = _SPLIT_MODEL_FILES[_BASE_MODEL_PATH]
_CTOR_CALLER: str = (
    "import uuid\n"
    "from app.models.public import ItemPublic\n\n\n"
    "def make(owner: uuid.UUID) -> ItemPublic:\n"
    '    return ItemPublic(id=uuid.uuid4(), owner_id=owner, title="t")\n'
)
_DUMP_BY_ALIAS_READER: str = (
    "import uuid\n"
    "from app.models.public import ItemPublic\n\n\n"
    "def owner_key(owner: uuid.UUID) -> str:\n"
    '    payload = ItemPublic(id=uuid.uuid4(), owner_id=owner, title="t").model_dump(by_alias=True)\n'
    '    return str(payload["owner_id"])\n'
)


def _fork_and_heads(
    tmp_path: Path,
    base_files: dict[str, str],
    branches: dict[str, dict[str, str]],
) -> tuple[Path, str, dict[str, str]]:
    root, fork_sha = _init_py_repo(tmp_path, base_files)
    heads: dict[str, str] = {}
    for idx, (name, files) in enumerate(branches.items()):
        _git(root, "checkout", "-b", name, fork_sha)
        heads[name] = _commit_files(root, files, f"{name} commit", 1_700_001_000 + idx * 100)
    _git(root, "checkout", "main")
    return root, fork_sha, heads


def test_constructor_kwargs_write_refs_collide_with_field_removal(tmp_path: Path) -> None:
    drop_title = _BASE_MODEL_SRC.replace("    title: str = Field(min_length=1)\n", "")
    drop_desc = _BASE_MODEL_SRC.replace("    description: str | None = Field(default=None)\n", "")
    root, fork_sha, heads = _fork_and_heads(
        tmp_path,
        _SPLIT_MODEL_FILES,
        {
            "work/drop_title": {_BASE_MODEL_PATH: drop_title},
            "work/drop_desc": {_BASE_MODEL_PATH: drop_desc},
            "work/ctor": {"backend/app/api/routes/builder.py": _CTOR_CALLER},
        },
    )
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        g = {name: adapter.extract(root, sha) for name, sha in heads.items()}

    title_id = "py:backend/app/models/base.py#ItemBase.title"
    ctor_refs = g["work/ctor"].files["backend/app/api/routes/builder.py"].references
    assert any(r.kind == "write" and r.target_id == title_id for r in ctor_refs)

    delta_ctor = compute_delta("work/ctor", fork_graph, g["work/ctor"], ["backend/app/api/routes/builder.py"])
    delta_title = compute_delta("work/drop_title", fork_graph, g["work/drop_title"], [_BASE_MODEL_PATH])
    delta_desc = compute_delta("work/drop_desc", fork_graph, g["work/drop_desc"], [_BASE_MODEL_PATH])

    assert [(ix.kind, ix.target) for ix in compare_deltas("work/drop_title", delta_title, "work/ctor", delta_ctor)] == [
        ("interface", title_id)
    ]
    # Negative control: the constructor never passes `description`, so removing it stays clear.
    assert compare_deltas("work/drop_desc", delta_desc, "work/ctor", delta_ctor) == []


def test_annotated_serialization_alias_collides_with_by_alias_dump_read(tmp_path: Path) -> None:
    annotated_base = _BASE_MODEL_SRC.replace(
        "from sqlmodel import Field, SQLModel\n",
        "from typing import Annotated\n\nfrom pydantic import Field\nfrom sqlmodel import SQLModel\n",
    ).replace(
        "    description: str | None = Field(default=None)\n",
        '    description: Annotated[str | None, Field(default=None, serialization_alias="summary")]\n',
    )
    reader = (
        "from app.models.public import ItemPublic\n"
        "import uuid\n\n\n"
        "def description_key(owner: uuid.UUID) -> str:\n"
        '    payload = ItemPublic(id=uuid.uuid4(), owner_id=owner, title="t").model_dump(by_alias=True)\n'
        '    return str(payload["description"])\n'
    )
    attr_reader = (
        "from app.models.public import ItemPublic\n"
        "import uuid\n\n\n"
        "def description_attr(owner: uuid.UUID) -> str:\n"
        '    item = ItemPublic(id=uuid.uuid4(), owner_id=owner, title="t")\n'
        '    return str(item.description or "")\n'
    )
    root, fork_sha, heads = _fork_and_heads(
        tmp_path,
        _SPLIT_MODEL_FILES,
        {
            "work/annotated": {_BASE_MODEL_PATH: annotated_base},
            "work/reader": {"backend/app/api/routes/dump_reader.py": reader},
            "work/attr_reader": {"backend/app/api/routes/attr_reader.py": attr_reader},
        },
    )
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        g_ann = adapter.extract(root, heads["work/annotated"])
        g_reader = adapter.extract(root, heads["work/reader"])
        g_attr = adapter.extract(root, heads["work/attr_reader"])

    delta_ann = compute_delta("work/annotated", fork_graph, g_ann, [_BASE_MODEL_PATH])
    # The Annotated wrapper is not a signature change: the field keeps its type text.
    assert not any(new.name == "description" for _, new in delta_ann.interface_changed)
    delta_reader = compute_delta("work/reader", fork_graph, g_reader, ["backend/app/api/routes/dump_reader.py"])
    delta_attr = compute_delta("work/attr_reader", fork_graph, g_attr, ["backend/app/api/routes/attr_reader.py"])

    assert [ix.kind for ix in compare_deltas("work/annotated", delta_ann, "work/reader", delta_reader)] == ["contract"]
    assert compare_deltas("work/annotated", delta_ann, "work/attr_reader", delta_attr) == []


def test_alias_generator_collides_with_by_alias_reader_and_clears_python_mode(tmp_path: Path) -> None:
    gen_public = _PUBLIC_SRC.replace(
        "from sqlmodel import SQLModel\n",
        "from pydantic import ConfigDict\n"
        "from pydantic.alias_generators import to_camel\n"
        "from sqlmodel import SQLModel\n",
    ).replace(
        "class ItemPublic(ItemBase):\n",
        "class ItemPublic(ItemBase):\n    model_config = ConfigDict(alias_generator=to_camel)\n\n",
    )
    python_reader = (
        "from app.models.public import ItemPublic\n\n\n"
        "def owner_py(item: ItemPublic) -> str:\n"
        "    payload = item.model_dump()\n"
        '    return str(payload["owner_id"])\n'
    )
    root, fork_sha, heads = _fork_and_heads(
        tmp_path,
        _SPLIT_MODEL_FILES,
        {
            "work/gen": {_PUBLIC_PATH: gen_public},
            "work/by_alias": {"backend/app/api/routes/owner_reader.py": _DUMP_BY_ALIAS_READER},
            "work/py_mode": {"backend/app/api/routes/owner_py.py": python_reader},
        },
    )
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        g_gen = adapter.extract(root, heads["work/gen"])
        g_alias = adapter.extract(root, heads["work/by_alias"])
        g_py = adapter.extract(root, heads["work/py_mode"])

    delta_gen = compute_delta("work/gen", fork_graph, g_gen, [_PUBLIC_PATH])
    assert any(c.key_parts == ("owner_id",) and c.mode == "define" for c in delta_gen.contracts_removed)
    assert any(c.key_parts == ("ownerId",) and c.mode == "define" for c in delta_gen.contracts_added)
    delta_alias = compute_delta("work/by_alias", fork_graph, g_alias, ["backend/app/api/routes/owner_reader.py"])
    delta_py = compute_delta("work/py_mode", fork_graph, g_py, ["backend/app/api/routes/owner_py.py"])
    kinds_gen = [ix.kind for ix in compare_deltas("work/gen", delta_gen, "work/by_alias", delta_alias)]
    # Adding alias_generator also changes constructor kwarg names (pydantic), so `behaviour` is real here.
    assert "contract" in kinds_gen
    assert compare_deltas("work/gen", delta_gen, "work/py_mode", delta_py) == []


def test_unknown_alias_generator_is_opaque_and_scoped_uncertainty(tmp_path: Path) -> None:
    opaque_public = _PUBLIC_SRC.replace(
        "class ItemPublic(ItemBase):\n",
        "class ItemPublic(ItemBase):\n    model_config = ConfigDict(alias_generator=lambda name: name.upper())\n\n",
    ).replace("from sqlmodel import SQLModel\n", "from pydantic import ConfigDict\nfrom sqlmodel import SQLModel\n")
    root, fork_sha, heads = _fork_and_heads(
        tmp_path,
        _SPLIT_MODEL_FILES,
        {
            "work/opaque": {_PUBLIC_PATH: opaque_public},
            "work/by_alias": {"backend/app/api/routes/owner_reader.py": _DUMP_BY_ALIAS_READER},
            "work/unrelated": {"backend/app/api/routes/unrelated.py": "def ping() -> int:\n    return 1\n"},
        },
    )
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        g_op = adapter.extract(root, heads["work/opaque"])
        g_alias = adapter.extract(root, heads["work/by_alias"])
        g_unrel = adapter.extract(root, heads["work/unrelated"])

    delta_op = compute_delta("work/opaque", fork_graph, g_op, [_PUBLIC_PATH])
    assert any(c.key_parts == ("*",) and c.mode == "define" for c in delta_op.contracts_added)
    assert any(u.kind == "unresolved_alias" and u.scope_file == _PUBLIC_PATH for u in delta_op.new_uncertainties)
    delta_alias = compute_delta("work/by_alias", fork_graph, g_alias, ["backend/app/api/routes/owner_reader.py"])
    # Opaque constructor kwarg names also make the by-alias constructor caller a behaviour hit.
    kinds_op = [ix.kind for ix in compare_deltas("work/opaque", delta_op, "work/by_alias", delta_alias)]
    assert "contract" in kinds_op
    delta_unrel = compute_delta("work/unrelated", fork_graph, g_unrel, ["backend/app/api/routes/unrelated.py"])
    assert compare_deltas("work/opaque", delta_op, "work/unrelated", delta_unrel) == []


def test_non_literal_by_alias_flag_reads_both_modes(tmp_path: Path) -> None:
    annotated_owner = _PUBLIC_SRC.replace(
        "from sqlmodel import SQLModel\n",
        "from typing import Annotated\n\nfrom pydantic import Field\nfrom sqlmodel import SQLModel\n",
    ).replace(
        "    owner_id: uuid.UUID\n",
        '    owner_id: Annotated[uuid.UUID, Field(serialization_alias="ownerRef")]\n',
    )
    flag_reader = (
        "import uuid\n"
        "from app.models.public import ItemPublic\n\n\n"
        "def owner_flag(owner: uuid.UUID, flag: bool) -> str:\n"
        '    payload = ItemPublic(id=uuid.uuid4(), owner_id=owner, title="t").model_dump(by_alias=flag)\n'
        '    return str(payload["owner_id"])\n'
    )
    root, fork_sha, heads = _fork_and_heads(
        tmp_path,
        _SPLIT_MODEL_FILES,
        {
            "work/annotated_owner": {_PUBLIC_PATH: annotated_owner},
            "work/flag": {"backend/app/api/routes/owner_flag.py": flag_reader},
            "work/py_mode": {
                "backend/app/api/routes/owner_py.py": (
                    "from app.models.public import ItemPublic\n\n\n"
                    "def owner_py(item: ItemPublic) -> str:\n"
                    '    return str(item.model_dump(by_alias=False)["owner_id"])\n'
                )
            },
        },
    )
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        g_ann = adapter.extract(root, heads["work/annotated_owner"])
        g_flag = adapter.extract(root, heads["work/flag"])
        g_py = adapter.extract(root, heads["work/py_mode"])

    delta_ann = compute_delta("work/annotated_owner", fork_graph, g_ann, [_PUBLIC_PATH])
    delta_flag = compute_delta("work/flag", fork_graph, g_flag, ["backend/app/api/routes/owner_flag.py"])
    delta_py = compute_delta("work/py_mode", fork_graph, g_py, ["backend/app/api/routes/owner_py.py"])
    kinds_flag = [ix.kind for ix in compare_deltas("work/annotated_owner", delta_ann, "work/flag", delta_flag)]
    assert "contract" in kinds_flag
    # Explicit by_alias=False reads the python key, which the alias change does not remove.
    assert compare_deltas("work/annotated_owner", delta_ann, "work/py_mode", delta_py) == []


def _graph_digest(graph: CommitGraph) -> str:
    return hashlib.sha256(json.dumps(to_dict(graph), sort_keys=True).encode("utf-8")).hexdigest()


def test_handler_fallback_counts_only_key_and_lookup_errors_that_do_not_reraise(tmp_path: Path) -> None:
    fallbacks_path = "backend/app/api/routes/fallbacks.py"
    fallbacks_src = (
        "from app.models.public import ItemPublic\n\n\n"
        "def by_exception(item: ItemPublic) -> str:\n"
        "    payload = item.model_dump(by_alias=True)\n"
        "    try:\n"
        '        return str(payload["description"])\n'
        "    except Exception:\n"
        '        return ""\n\n\n'
        "def by_key_error(item: ItemPublic) -> str:\n"
        "    payload = item.model_dump(by_alias=True)\n"
        "    try:\n"
        '        return str(payload["description"])\n'
        "    except KeyError:\n"
        '        return ""\n\n\n'
        "def by_reraise(item: ItemPublic) -> str:\n"
        "    payload = item.model_dump(by_alias=True)\n"
        "    try:\n"
        '        return str(payload["description"])\n'
        "    except KeyError:\n"
        "        raise\n"
    )
    root, fork_sha = _init_py_repo(tmp_path, _SPLIT_MODEL_FILES)
    _git(root, "checkout", "-b", "work/fallbacks", fork_sha)
    head = _commit_files(root, {fallbacks_path: fallbacks_src}, "three handler shapes", 1_700_000_100)
    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        graph = adapter.extract(root, head)
    reads = sorted(
        (
            c
            for c in graph.files[fallbacks_path].contracts
            if c.kind == "wire_field" and c.key_parts == ("description",)
        ),
        key=lambda c: c.span.line,
    )
    assert [c.has_fallback for c in reads] == [False, True, False]


_DYN_PLUGINS_PATH = "backend/app/plugins.py"
_DYN_PLUGINS_SRC = (
    "import importlib\n"
    "from app.api.routes import items\n\n\n"
    "def load_plugin(name: str):\n"
    "    return importlib.import_module(name)\n\n\n"
    "def patch_reader(name: str, fn) -> None:\n"
    "    setattr(items, name, fn)\n\n\n"
    "def lookup_global(name: str):\n"
    "    return globals()[name]\n"
)


def test_dynamic_import_globals_and_module_setattr_emit_scoped_uncertainty(tmp_path: Path) -> None:
    root, fork_sha = _init_py_repo(tmp_path, _BASE_FASTAPI_FILES)
    _git(root, "checkout", "-b", "work/dyn", fork_sha)
    head_dyn = _commit_files(root, {_DYN_PLUGINS_PATH: _DYN_PLUGINS_SRC}, "dynamic plugin loading", 1_700_000_100)
    _git(root, "checkout", "-b", "work/a", fork_sha)
    head_a = _commit_files(
        root,
        {
            "backend/app/api/routes/items.py": _BASE_FASTAPI_FILES["backend/app/api/routes/items.py"].replace(
                "limit: int = 100,", "limit: int = 10,"
            )
        },
        "lower default",
        1_700_000_200,
    )
    _git(root, "checkout", "-b", "work/seo", fork_sha)
    head_seo = _commit_files(root, {"backend/app/seo.py": 'DEFAULT_TITLE = "X"\n'}, "unrelated", 1_700_000_300)
    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        g_dyn = adapter.extract(root, head_dyn)
        g_a = adapter.extract(root, head_a)
        g_seo = adapter.extract(root, head_seo)

    uncs = g_dyn.files[_DYN_PLUGINS_PATH].uncertainties
    assert any(u.kind == "dynamic_import" and u.scope_file == _DYN_PLUGINS_PATH for u in uncs)
    assert any(u.kind == "dynamic_call" and u.scope_file == _DYN_PLUGINS_PATH for u in uncs)
    # setattr on a module object is scoped to that module's file.
    assert any(u.kind == "dynamic_call" and u.scope_file == "backend/app/api/routes/items.py" for u in uncs)

    delta_dyn = compute_delta("work/dyn", fork_graph, g_dyn, [_DYN_PLUGINS_PATH])
    delta_a = compute_delta("work/a", fork_graph, g_a, ["backend/app/api/routes/items.py"])
    delta_seo = compute_delta("work/seo", fork_graph, g_seo, ["backend/app/seo.py"])
    # Items.py is the setattr target, so a branch editing items.py meets this branch's uncertainty.
    assert any(ix.kind == "uncertain" for ix in compare_deltas("work/a", delta_a, "work/dyn", delta_dyn))
    assert compare_deltas("work/seo", delta_seo, "work/dyn", delta_dyn) == []


def test_mapping_escape_through_alias_is_open_not_closed(tmp_path: Path) -> None:
    root, fork_sha = _init_py_repo(tmp_path, _BASE_FASTAPI_FILES)
    dispatch_path = "backend/app/api/routes/dispatch_alias.py"
    _git(root, "checkout", "-b", "work/escape", fork_sha)
    head = _commit_files(
        root,
        {
            dispatch_path: (
                "from app.api.routes.items import read_items\n\n"
                '_READERS = {"default": read_items}\n'
                "_alias = _READERS\n"
                '_alias["other"] = read_items\n\n\n'
                "def dispatch(session: str, current_user: str) -> int:\n"
                '    return len(_READERS["default"](session=session, current_user=current_user).data)\n'
            )
        },
        "alias the map then mutate through the alias",
        1_700_000_100,
    )
    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        graph = adapter.extract(root, head)
    assert any(u.kind == "dynamic_call" for u in graph.files[dispatch_path].uncertainties) or any(
        u.kind == "dynamic_call" for u in graph.files["backend/app/api/routes/items.py"].uncertainties
    )
    exact_calls = [
        r
        for r in graph.files[dispatch_path].references
        if r.kind == "call"
        and r.target_id == "py:backend/app/api/routes/items.py#read_items"
        and r.confidence == "exact"
    ]
    assert exact_calls == []


def test_unresolved_include_router_edge_emits_scoped_uncertainty(tmp_path: Path) -> None:
    root, fork_sha = _init_py_repo(tmp_path, _BASE_FASTAPI_FILES)
    extra_path = "backend/app/api/extra.py"
    _git(root, "checkout", "-b", "work/inc", fork_sha)
    head = _commit_files(
        root,
        {
            extra_path: (
                "from fastapi import APIRouter\n"
                "from external_pkg import legacy_router\n\n"
                "api_router = APIRouter()\n"
                "api_router.include_router(legacy_router)\n"
            )
        },
        "include a router we cannot resolve",
        1_700_000_100,
    )
    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph = adapter.extract(root, head)
    assert fork_graph.files["backend/app/main.py"].uncertainties == ()
    assert any(
        u.kind == "unresolved_include_router" and u.scope_file == extra_path
        for u in graph.files[extra_path].uncertainties
    )


_WIDGET_PATH = "backend/app/core/widget.py"
_WIDGET_SRC = (
    "class Widget:\n"
    "    def __init__(self, x: int, factor: int = 2) -> None:\n"
    "        self.value = x * factor\n\n"
    "    def area(self) -> int:\n"
    "        return self.value\n"
)


def test_class_hash_ignores_method_bodies_and_constructor_calls_reach_init(tmp_path: Path) -> None:
    base = {**_BASE_FASTAPI_FILES, _WIDGET_PATH: _WIDGET_SRC}
    root, fork_sha = _init_py_repo(tmp_path, base)
    caller_path = "backend/app/api/routes/widgets.py"
    caller = "from app.core.widget import Widget\n\n\ndef make(x: int) -> Widget:\n    return Widget(x)\n"
    init_id = f"py:{_WIDGET_PATH}#Widget.__init__"
    cls_id = f"py:{_WIDGET_PATH}#Widget"
    _git(root, "checkout", "-b", "work/area_body", fork_sha)
    head_area = _commit_files(
        root,
        {_WIDGET_PATH: _WIDGET_SRC.replace("return self.value", "return self.value + 1")},
        "method body only",
        1_700_000_100,
    )
    _git(root, "checkout", "-b", "work/doc_only", fork_sha)
    head_doc = _commit_files(
        root,
        {
            _WIDGET_PATH: _WIDGET_SRC.replace(
                "    def area(self) -> int:\n", '    def area(self) -> int:\n        """Return the area."""\n'
            ).replace(
                "        self.value = x * factor\n",
                '        """Build a widget."""\n        self.value = x * factor\n',
            )
        },
        "docstring-only edits",
        1_700_000_200,
    )
    _git(root, "checkout", "-b", "work/init_default", fork_sha)
    head_def = _commit_files(
        root,
        {_WIDGET_PATH: _WIDGET_SRC.replace("factor: int = 2", "factor: int = 3")},
        "change __init__ default factor",
        1_700_000_300,
    )
    _git(root, "checkout", "-b", "work/init_body", fork_sha)
    head_body = _commit_files(
        root,
        {_WIDGET_PATH: _WIDGET_SRC.replace("self.value = x * factor", "self.value = x * factor + 1")},
        "change __init__ body",
        1_700_000_400,
    )
    _git(root, "checkout", "-b", "work/caller", fork_sha)
    head_caller = _commit_files(root, {caller_path: caller}, "construct Widget", 1_700_000_500)
    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        g_area = adapter.extract(root, head_area)
        g_doc = adapter.extract(root, head_doc)
        g_def = adapter.extract(root, head_def)
        g_body = adapter.extract(root, head_body)
        g_caller = adapter.extract(root, head_caller)

    fork_cls = next(s for s in fork_graph.files[_WIDGET_PATH].symbols if s.id == cls_id)
    area_cls = next(s for s in g_area.files[_WIDGET_PATH].symbols if s.id == cls_id)
    assert fork_cls.body_hash == area_cls.body_hash
    delta_area = compute_delta("work/area_body", fork_graph, g_area, [_WIDGET_PATH])
    assert [new.id for _, new in delta_area.body_changed] == [f"py:{_WIDGET_PATH}#Widget.area"]

    # Docstrings are documentation: docstring-only edits change no body hash.
    delta_doc = compute_delta("work/doc_only", fork_graph, g_doc, [_WIDGET_PATH])
    assert delta_doc.body_changed == ()

    delta_caller = compute_delta("work/caller", fork_graph, g_caller, [caller_path])
    delta_def = compute_delta("work/init_default", fork_graph, g_def, [_WIDGET_PATH])
    delta_body = compute_delta("work/init_body", fork_graph, g_body, [_WIDGET_PATH])
    hits_def = compare_deltas("work/init_default", delta_def, "work/caller", delta_caller)
    assert [(ix.kind, ix.target) for ix in hits_def] == [("default", init_id)]
    hits_body = compare_deltas("work/init_body", delta_body, "work/caller", delta_caller)
    assert [(ix.kind, ix.target) for ix in hits_body] == [("behaviour", init_id)]
    assert compare_deltas("work/area_body", delta_area, "work/caller", delta_caller) == []


def test_env_hash_fingerprints_lock_setup_and_python_version_files(tmp_path: Path) -> None:
    root, fork_sha = _init_py_repo(tmp_path, _BASE_FASTAPI_FILES)
    extras = {
        "poetry.lock": "# poetry lock v1\n",
        "Pipfile.lock": '{"_meta": {}}\n',
        "setup.py": "from setuptools import setup\nsetup()\n",
        ".python-version": "3.12\n",
    }
    with PythonAdapter(root) as adapter:
        env_fork = adapter.env_hash(root, fork_sha)
        assert adapter.env_hash(root, fork_sha) == env_fork
    for idx, (name, content) in enumerate(extras.items()):
        _git(root, "checkout", "-b", f"work/env{idx}", fork_sha)
        head = _commit_files(root, {name: content}, f"add {name}", 1_700_000_100 + idx)
        with PythonAdapter(root) as adapter:
            assert adapter.env_hash(root, head) != env_fork, name
        _git(root, "checkout", "main")


def test_extract_is_deterministic_and_unchanged_files_keep_identical_facts(tmp_path: Path) -> None:
    root, fork_sha = _init_py_repo(tmp_path, _BASE_FASTAPI_FILES)
    _git(root, "checkout", "-b", "work/new_file", fork_sha)
    head = _commit_files(
        root,
        {"backend/app/extra_mod.py": "def f() -> int:\n    return 1\n"},
        "add unrelated module",
        1_700_000_100,
    )
    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        first = adapter.extract(root, fork_sha)
        second = adapter.extract(root, fork_sha)
        head_graph = adapter.extract(root, head)
    assert _graph_digest(first) == _graph_digest(second)
    for path, facts in first.files.items():
        assert head_graph.files[path] == facts, path


def test_parsed_modules_are_cached_across_commits(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    root, fork_sha = _init_py_repo(tmp_path, _BASE_FASTAPI_FILES)
    _git(root, "checkout", "-b", "work/one_edit", fork_sha)
    head = _commit_files(
        root,
        {"backend/app/seo.py": 'DEFAULT_TITLE = "Changed"\n'},
        "edit one module",
        1_700_000_100,
    )
    _git(root, "checkout", "main")
    real_parse = ast.parse
    calls: list[str] = []

    def counting_parse(source: str, filename: str = "<unknown>", *args: object, **kwargs: object) -> ast.AST:
        calls.append(filename)
        return real_parse(source, filename, *args, **kwargs)  # type: ignore[arg-type]

    with PythonAdapter(root) as adapter:
        monkeypatch.setattr(ast, "parse", counting_parse)
        adapter.extract(root, fork_sha)
        assert len(calls) == sum(1 for k in _BASE_FASTAPI_FILES if k.endswith(".py"))
        calls.clear()
        adapter.extract(root, head)
    assert calls == ["backend/app/seo.py"]


# --- Pyright resolver (Task 4 Part A): re-exports, C3, import roots, shadowing, scratch hygiene ---


def _pair_hits(
    tmp_path: Path,
    base_files: dict[str, str],
    changed: dict[str, str],
    consumer: dict[str, str],
    changed_paths: list[str],
    consumer_path: str,
) -> list:  # type: ignore[type-arg]
    """Fork at `base_files`, one branch changes `changed`, another adds `consumer`; return collisions."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    root, fork_sha = _init_py_repo(tmp_path, base_files)
    _git(root, "checkout", "-b", "work/change", fork_sha)
    head_change = _commit_files(root, changed, "change", 1_700_000_100)
    _git(root, "checkout", "-b", "work/consumer", fork_sha)
    head_consumer = _commit_files(root, consumer, "consume", 1_700_000_200)
    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        change_graph = adapter.extract(root, head_change)
        consumer_graph = adapter.extract(root, head_consumer)
    delta_change = compute_delta("work/change", fork_graph, change_graph, changed_paths)
    delta_consumer = compute_delta("work/consumer", fork_graph, consumer_graph, [consumer_path])
    return compare_deltas("work/change", delta_change, "work/consumer", delta_consumer)


_IMPL_SRC = "def shout(s: str) -> str:\n    return s.upper()\n"
_REEXPORT_INIT = "from app.pkgx.impl import shout as shout\n"


def test_reexport_through_init_collides_with_signature_change_in_impl(tmp_path: Path) -> None:
    base = {
        **_BASE_FASTAPI_FILES,
        "backend/app/pkgx/__init__.py": _REEXPORT_INIT,
        "backend/app/pkgx/impl.py": _IMPL_SRC,
    }
    hits = _pair_hits(
        tmp_path,
        base,
        changed={"backend/app/pkgx/impl.py": "def shout(s: str, loud: bool) -> str:\n    return s.upper()\n"},
        consumer={
            "backend/app/use_shout.py": "from app.pkgx import shout\n\ndef run() -> str:\n    return shout('x')\n"
        },
        changed_paths=["backend/app/pkgx/impl.py"],
        consumer_path="backend/app/use_shout.py",
    )
    assert [(h.kind, h.target) for h in hits] == [("interface", "py:backend/app/pkgx/impl.py#shout")]


def test_diamond_override_resolves_through_pyright_mro_not_dfs(tmp_path: Path) -> None:
    """Pyright-backed (review gate 1, item 1): `D().m()` is answered by Pyright's MRO, not a hand C3 walk."""
    diamond = (
        "class A:\n    def m(self) -> int:\n        return 1\n\n"
        "class B(A):\n    pass\n\n"
        "class C(A):\n    def m(self) -> int:\n        return 3\n\n"
        "class D(B, C):\n    pass\n"
    )
    consumer = {"backend/app/use_d.py": "from app.diamond import D\n\ndef run() -> int:\n    return D().m()\n"}
    base = {**_BASE_FASTAPI_FILES, "backend/app/diamond.py": diamond}
    # Pyright's MRO is D, B, C, A, so C.m wins: editing A.m must not reach the caller (DFS would say A.m).
    a_hits = _pair_hits(
        tmp_path / "a",
        base,
        changed={"backend/app/diamond.py": diamond.replace("        return 1", "        return 10")},
        consumer=consumer,
        changed_paths=["backend/app/diamond.py"],
        consumer_path="backend/app/use_d.py",
    )
    assert a_hits == []
    # Control: editing the winner C.m does reach the caller.
    c_hits = _pair_hits(
        tmp_path / "b",
        base,
        changed={"backend/app/diamond.py": diamond.replace("        return 3", "        return 30")},
        consumer=consumer,
        changed_paths=["backend/app/diamond.py"],
        consumer_path="backend/app/use_d.py",
    )
    assert [h.target for h in c_hits] == ["py:backend/app/diamond.py#C.m"]


def test_import_email_does_not_hit_nested_local_package(tmp_path: Path) -> None:
    base = {
        **_BASE_FASTAPI_FILES,
        "backend/app/email/__init__.py": "def send(to: str) -> None:\n    return None\n",
    }
    edit = {"backend/app/email/__init__.py": "def send(to: str, cc: str) -> None:\n    return None\n"}
    stdlib_user = {"backend/app/use_email.py": "import email\n\ndef run() -> None:\n    email.send('x')\n"}
    assert (
        _pair_hits(
            tmp_path / "a",
            base,
            changed=edit,
            consumer=stdlib_user,
            changed_paths=["backend/app/email/__init__.py"],
            consumer_path="backend/app/use_email.py",
        )
        == []
    )
    # Negative control: a consumer importing the local package by its real dotted path does collide.
    local_user = {"backend/app/use_local_email.py": "from app.email import send\n\ndef run() -> None:\n    send('x')\n"}
    hits = _pair_hits(
        tmp_path / "b",
        base,
        changed=edit,
        consumer=local_user,
        changed_paths=["backend/app/email/__init__.py"],
        consumer_path="backend/app/use_local_email.py",
    )
    assert [h.target for h in hits] == ["py:backend/app/email/__init__.py#send"]


def test_parameter_shadowing_module_import_gives_no_ref(tmp_path: Path) -> None:
    root, sha = _init_py_repo(tmp_path, _BASE_FASTAPI_FILES)
    src = (
        "from app.models import ItemPublic\n\n"
        "def g(ItemPublic: int) -> int:\n"
        "    return ItemPublic\n\n"
        "def h() -> object:\n"
        "    return ItemPublic\n"
    )
    head = _commit_files(root, {"backend/app/shadow.py": src}, "shadow", 1_700_000_100)
    with PythonAdapter(root) as adapter:
        graph = adapter.extract(root, head)
    refs = graph.files["backend/app/shadow.py"].references
    target = "py:backend/app/models.py#ItemPublic"
    # Line 4 is `return ItemPublic` inside g (parameter shadows); line 7 is inside h (the import).
    assert not any(r.target_id == target and r.span.line == 4 for r in refs)
    assert any(r.target_id == target and r.span.line == 7 for r in refs)


def test_star_import_and_all_reexport_resolve_through_pyright(tmp_path: Path) -> None:
    base = {
        **_BASE_FASTAPI_FILES,
        "backend/app/star_src.py": "from app.models import ItemPublic\n\n__all__ = ['ItemPublic']\n",
    }
    root, sha = _init_py_repo(tmp_path, base)
    head = _commit_files(
        root,
        {"backend/app/use_star.py": "from app.star_src import *\n\ndef mk() -> object:\n    return ItemPublic\n"},
        "star",
        1_700_000_100,
    )
    with PythonAdapter(root) as adapter:
        graph = adapter.extract(root, head)
    refs = graph.files["backend/app/use_star.py"].references
    assert any(r.target_id == "py:backend/app/models.py#ItemPublic" and r.kind == "read" for r in refs)


def test_unresolved_project_local_import_emits_scoped_uncertainty(tmp_path: Path) -> None:
    root, sha = _init_py_repo(tmp_path, _BASE_FASTAPI_FILES)
    head = _commit_files(
        root,
        {"backend/app/broken_use.py": "from app.does_not_exist import thing\n\ndef f() -> object:\n    return thing\n"},
        "broken",
        1_700_000_100,
    )
    with PythonAdapter(root) as adapter:
        graph = adapter.extract(root, head)
    uncs = graph.files["backend/app/broken_use.py"].uncertainties
    assert [u.kind for u in uncs] == ["unresolved_local_import"]
    assert uncs[0].scope_file == "backend/app/broken_use.py"
    assert uncs[0].scope_symbol is None


def test_stdlib_import_is_external_not_uncertain(tmp_path: Path) -> None:
    root, sha = _init_py_repo(tmp_path, _BASE_FASTAPI_FILES)
    head = _commit_files(
        root,
        {"backend/app/std_use.py": "import json\nfrom fastapi import APIRouter\n\nr = APIRouter()\n"},
        "std",
        1_700_000_100,
    )
    with PythonAdapter(root) as adapter:
        graph = adapter.extract(root, head)
    assert graph.files["backend/app/std_use.py"].uncertainties == ()


def test_extraction_leaves_repo_clean_and_writes_only_to_cache(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    cache = tmp_path / "cache"
    monkeypatch.setenv("RUNG_CACHE_DIR", str(cache))
    root, sha = _init_py_repo(tmp_path, _BASE_FASTAPI_FILES)
    with PythonAdapter(root) as adapter:
        adapter.extract(root, sha)
    assert _git(root, "status", "--porcelain", "--ignored") == ""
    assert any((cache / "factory" / "py-scratch").rglob("app/main.py"))


def test_explicit_pyright_bin_wins_over_env_and_reads_version(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from rung.factory.adapters.pyright_lsp import resolve_pyright_langserver

    fake = tmp_path / "fake" / "node_modules"
    (fake / "pyright").mkdir(parents=True)
    (fake / "pyright" / "package.json").write_text('{"name": "pyright", "version": "9.9.9"}', encoding="utf-8")
    (fake / "pyright" / "langserver.index.js").write_text("", encoding="utf-8")
    (fake / ".bin").mkdir()
    langserver = fake / ".bin" / "pyright-langserver"
    langserver.symlink_to(fake / "pyright" / "langserver.index.js")
    monkeypatch.setenv("RUNG_PYRIGHT", str(tmp_path / "does-not-exist"))
    found, version = resolve_pyright_langserver(tmp_path, explicit=langserver)
    assert found == langserver
    assert version == "9.9.9"


def test_missing_pyright_fails_closed_with_install_hint(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import pytest

    from rung.factory.adapters import AdapterUnavailable, pyright_lsp

    monkeypatch.delenv("RUNG_PYRIGHT", raising=False)
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(pyright_lsp, "_TOOL_CACHE_ROOT", tmp_path / "no-tools")
    with pytest.raises(AdapterUnavailable, match="npm install --prefix"):
        pyright_lsp.resolve_pyright_langserver(tmp_path)


# --- Case 19: environment reads (os.environ / os.getenv / BaseSettings fields) ---

_SETTINGS_SRC = (
    "from pydantic_settings import BaseSettings\n\n\n"
    "class Settings(BaseSettings):\n"
    "    DATABASE_URL: str = 'sqlite://'\n"
    "    DEBUG_MODE: bool = False\n\n\n"
    "settings = Settings()\n"
)


def _env_graph(tmp_path: Path, files: dict[str, str]) -> CommitGraph:
    root, sha = _init_py_repo(tmp_path, {**_BASE_FASTAPI_FILES, **files})
    with PythonAdapter(root) as adapter:
        return adapter.extract(root, sha)


def test_env_subscript_getenv_and_settings_emit_env_contracts(tmp_path: Path) -> None:
    graph = _env_graph(
        tmp_path,
        {
            "backend/app/cfg.py": _SETTINGS_SRC,
            "backend/app/env_reads.py": (
                "import os\n"
                "from app.cfg import settings\n\n"
                "def f() -> str:\n"
                "    a = os.environ['DATABASE_URL']\n"
                "    b = os.getenv('OTHER_KEY')\n"
                "    c = os.getenv('FALLBACK_KEY', 'x')\n"
                "    return f'{a}{b}{c}{settings.DEBUG_MODE}'\n"
            ),
        },
    )
    contracts = graph.files["backend/app/env_reads.py"].contracts
    env = {(c.key_parts, c.mode, c.has_fallback) for c in contracts if c.kind == "env"}
    assert (("DATABASE_URL",), "read", False) in env
    assert (("OTHER_KEY",), "read", False) in env
    assert (("FALLBACK_KEY",), "read", True) in env
    assert (("DEBUG_MODE",), "read", False) in env


def test_dynamic_env_key_emits_scoped_uncertainty_not_contract(tmp_path: Path) -> None:
    graph = _env_graph(
        tmp_path,
        {"backend/app/dyn_env.py": ("import os\n\ndef f(name: str) -> str:\n    return os.environ[name]\n")},
    )
    facts = graph.files["backend/app/dyn_env.py"]
    assert [c for c in facts.contracts if c.kind == "env"] == []
    assert [u.kind for u in facts.uncertainties] == ["dynamic_env"]
    assert facts.uncertainties[0].scope_file == "backend/app/dyn_env.py"


def test_removing_settings_field_collides_with_settings_attribute_reader(tmp_path: Path) -> None:
    base = {**_BASE_FASTAPI_FILES, "backend/app/cfg.py": _SETTINGS_SRC}
    root, fork = _init_py_repo(tmp_path, base)
    _git(root, "checkout", "-b", "work/drop", fork)
    head_drop = _commit_files(
        root,
        {"backend/app/cfg.py": _SETTINGS_SRC.replace("    DEBUG_MODE: bool = False\n", "")},
        "drop field",
        1_700_000_100,
    )
    _git(root, "checkout", "-b", "work/reader", fork)
    head_reader = _commit_files(
        root,
        {
            "backend/app/reads_debug.py": (
                "from app.cfg import settings\n\ndef dbg() -> bool:\n    return settings.DEBUG_MODE\n"
            )
        },
        "read debug",
        1_700_000_200,
    )
    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork)
        drop_graph = adapter.extract(root, head_drop)
        reader_graph = adapter.extract(root, head_reader)
    delta_drop = compute_delta("work/drop", fork_graph, drop_graph, ["backend/app/cfg.py"])
    delta_reader = compute_delta("work/reader", fork_graph, reader_graph, ["backend/app/reads_debug.py"])
    hits = compare_deltas("work/drop", delta_drop, "work/reader", delta_reader)
    # The removed field is both an env contract (DEBUG_MODE) and a settings interface change.
    assert {h.kind for h in hits} >= {"contract"}

    # Negative control: a reader of a field that is kept (DATABASE_URL) does not collide with the removal.
    _git(root, "checkout", "-b", "work/keep_reader", fork)
    head_keep = _commit_files(
        root,
        {
            "backend/app/reads_url.py": (
                "from app.cfg import settings\n\ndef url() -> str:\n    return settings.DATABASE_URL\n"
            )
        },
        "read url",
        1_700_000_300,
    )
    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        keep_graph = adapter.extract(root, head_keep)
    delta_keep = compute_delta("work/keep_reader", fork_graph, keep_graph, ["backend/app/reads_url.py"])
    assert compare_deltas("work/drop", delta_drop, "work/keep_reader", delta_keep) == []


# --- Prior-engine cases 12, 13, 15, 17 (ported as pair tests) ---


def test_case12_newly_raising_function_collides_with_caller_without_try(tmp_path: Path) -> None:
    base = {**_BASE_FASTAPI_FILES, "backend/app/risky.py": "def check(x: int) -> int:\n    return x\n"}
    changed = {
        "backend/app/risky.py": (
            "def check(x: int) -> int:\n    if x < 0:\n        raise ValueError('neg')\n    return x\n"
        )
    }
    caller = {
        "backend/app/uses_check.py": (
            "from app.risky import check\n\ndef ok() -> bool:\n    return check(1) is not None\n"
        )
    }
    hits = _pair_hits(
        tmp_path / "bare",
        base,
        changed=changed,
        consumer=caller,
        changed_paths=["backend/app/risky.py"],
        consumer_path="backend/app/uses_check.py",
    )
    assert [(h.kind, h.target) for h in hits] == [("behaviour", "py:backend/app/risky.py#check")]
    # Control: a caller that catches the exact exception still collides as behaviour. That over-holds by design,
    # because the body hash cannot see the handler; recorded as a known gap, not a silent miss.
    caught = {
        "backend/app/uses_check_try.py": (
            "from app.risky import check\n\n"
            "def ok() -> bool:\n"
            "    try:\n        return check(1) is not None\n"
            "    except ValueError:\n        return False\n"
        )
    }
    hits_caught = _pair_hits(
        tmp_path / "caught",
        base,
        changed=changed,
        consumer=caught,
        changed_paths=["backend/app/risky.py"],
        consumer_path="backend/app/uses_check_try.py",
    )
    assert [h.kind for h in hits_caught] == ["behaviour"]


def test_case13_module_constant_read_as_parameter_default_collides(tmp_path: Path) -> None:
    base = {
        **_BASE_FASTAPI_FILES,
        "backend/app/limits.py": (
            "THRESHOLD = 5\n\n\n"
            "class Worker:\n"
            "    def __init__(self, t: int = THRESHOLD) -> None:\n"
            "        self.t = t\n"
        ),
    }
    hits = _pair_hits(
        tmp_path,
        base,
        changed={"backend/app/limits.py": "THRESHOLD = 9\n" + base["backend/app/limits.py"].split("\n", 1)[1]},
        consumer={
            "backend/app/mk_worker.py": "from app.limits import Worker\n\ndef mk() -> object:\n    return Worker()\n"
        },
        changed_paths=["backend/app/limits.py"],
        consumer_path="backend/app/mk_worker.py",
    )
    assert [(h.kind, h.target) for h in hits] == [("default", "py:backend/app/limits.py#Worker.__init__")]


def test_case15_namespace_package_handler_body_change_collides_with_caller(tmp_path: Path) -> None:
    # `app/nsp/` has no __init__.py (PEP 420 namespace package under a regular package).
    base = {**_BASE_FASTAPI_FILES, "backend/app/nsp/handlers.py": "def ping() -> str:\n    return 'pong'\n"}
    hits = _pair_hits(
        tmp_path,
        base,
        changed={"backend/app/nsp/handlers.py": "def ping() -> str:\n    return 'pong!'\n"},
        consumer={
            "backend/app/nsp_caller.py": "from app.nsp.handlers import ping\n\ndef run() -> str:\n    return ping()\n"
        },
        changed_paths=["backend/app/nsp/handlers.py"],
        consumer_path="backend/app/nsp_caller.py",
    )
    assert [(h.kind, h.target) for h in hits] == [("behaviour", "py:backend/app/nsp/handlers.py#ping")]


def test_case17_non_literal_getattr_call_is_scoped_uncertainty(tmp_path: Path) -> None:
    graph = _env_graph(
        tmp_path,
        {
            "backend/app/queries.py": "def run(conn: object) -> None:\n    return None\n",
            "backend/app/dispatch.py": (
                "import app.queries as queries\n\n"
                "def go(name: str, conn: object) -> None:\n"
                "    return getattr(queries, name)(conn)\n"
            ),
        },
    )
    # The open namespace is the receiver module (`queries`), so the uncertainty is scoped to queries.py only.
    dyn = [(path, u) for path, f in graph.files.items() for u in f.uncertainties if u.kind == "dynamic_call"]
    assert [(path, u.scope_file, u.scope_symbol) for path, u in dyn] == [
        ("backend/app/dispatch.py", "backend/app/queries.py", "py:backend/app/queries.py#*")
    ]


# --- Routes and HTTP clients (language-neutral `http:app` route contracts) -----------------------

_HTTP_ITEMS = "backend/app/api/routes/items.py"
_HTTP_CLIENT = "backend/app/client.py"
_HTTP_BASE: dict[str, str] = {
    "backend/pyproject.toml": '[project]\nname = "http-demo"\nversion = "0.1.0"\nrequires-python = ">=3.12"\n',
    "backend/app/__init__.py": "",
    "backend/app/constants.py": 'BASE = "/api"\n',
    "backend/app/core/__init__.py": "",
    "backend/app/core/config.py": (
        "from pydantic_settings import BaseSettings\n\n\n"
        "class Settings(BaseSettings):\n"
        '    API_V1_STR: str = "/api/v1"\n'
        "    BACKEND_URL: str\n\n\n"
        "settings = Settings()\n"
    ),
    "backend/app/api/__init__.py": "",
    "backend/app/api/routes/__init__.py": "",
    _HTTP_ITEMS: (
        "from fastapi import APIRouter\n\n"
        'router = APIRouter(prefix="/items")\n\n\n'
        '@router.get("/{item_id}")\n'
        "def read_item(item_id: str) -> str:\n"
        "    return item_id\n\n\n"
        '@router.post("/")\n'
        "def create_item() -> str:\n"
        '    return "ok"\n\n\n'
        "def helper() -> int:\n"
        "    return 1\n"
    ),
    "backend/app/main.py": (
        "from fastapi import FastAPI\n"
        "from app.api.routes.items import router\n"
        "from app.constants import BASE\n\n"
        "app = FastAPI()\n"
        "app.include_router(router, prefix=BASE)\n"
    ),
}
_HTTP_CLIENT_ALL = (
    "import httpx\n\n\n"
    "def fetch_item(item_id: str) -> object:\n"
    '    return httpx.get(f"/api/items/{item_id}")\n\n\n'
    "def fetch_user(uid: str) -> object:\n"
    '    return httpx.get(f"/api/users/{uid}")\n\n\n'
    "def fetch_remote() -> object:\n"
    '    return httpx.get("https://api.example.com/api/items/1")\n'
)
_HTTP_CLIENT_UNRELATED = (
    "import httpx\n\n\n"
    "def fetch_user(uid: str) -> object:\n"
    '    return httpx.get(f"/api/users/{uid}")\n'
)


def test_http_client_reads_collide_with_route_rename_and_stay_clear_for_unrelated_and_external(
    tmp_path: Path,
) -> None:
    root, fork_sha = _init_py_repo(tmp_path, _HTTP_BASE)
    _git(root, "checkout", "-b", "work/rename", fork_sha)
    head_rename = _commit_files(
        root,
        {
            _HTTP_ITEMS: _HTTP_BASE[_HTTP_ITEMS].replace(
                '@router.get("/{item_id}")', '@router.get("/by-id/{item_id}")'
            ),
        },
        "rename item read route",
        1_700_000_100,
    )
    _git(root, "checkout", "-b", "work/client", fork_sha)
    head_client = _commit_files(root, {_HTTP_CLIENT: _HTTP_CLIENT_ALL}, "add client calls", 1_700_000_200)
    _git(root, "checkout", "-b", "work/client_clear", fork_sha)
    head_clear = _commit_files(root, {_HTTP_CLIENT: _HTTP_CLIENT_UNRELATED}, "add unrelated client", 1_700_000_300)
    _git(root, "checkout", "main")

    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph_rename = adapter.extract(root, head_rename)
        graph_client = adapter.extract(root, head_client)
        graph_clear = adapter.extract(root, head_clear)

    # Positive: the f-string client reads the route key with its path parameter as `*`.
    # The external absolute URL emits no read at all (it is not an in-app route).
    reads = sorted(
        c.key_parts
        for c in graph_client.files[_HTTP_CLIENT].contracts
        if c.kind == "route" and c.mode == "read"
    )
    assert reads == [("GET", "api", "items", "*"), ("GET", "api", "users", "*")]

    d_rename = compute_delta("work/rename", fork_graph, graph_rename, [_HTTP_ITEMS])
    d_client = compute_delta("work/client", fork_graph, graph_client, [_HTTP_CLIENT])
    d_clear = compute_delta("work/client_clear", fork_graph, graph_clear, [_HTTP_CLIENT])

    hits = compare_deltas("work/client", d_client, "work/rename", d_rename)
    assert [(h.kind, h.target) for h in hits] == [("contract", "route:http:app:GET/api/items/*")]
    # Negative control: a client of an unrelated path stays clear of the same rename.
    assert compare_deltas("work/client_clear", d_clear, "work/rename", d_rename) == []


def test_imported_http_client_module_read_collides_with_route_rename(tmp_path: Path) -> None:
    files = {
        **_HTTP_BASE,
        "backend/app/http_clients.py": 'import httpx\n\napi = httpx.Client(base_url="http://localhost:8000/api")\n',
    }
    root, fork_sha = _init_py_repo(tmp_path, files)
    _git(root, "checkout", "-b", "work/rename", fork_sha)
    head_rename = _commit_files(
        root,
        {_HTTP_ITEMS: files[_HTTP_ITEMS].replace('@router.get("/{item_id}")', '@router.get("/by-id/{item_id}")')},
        "rename item read route",
        1_700_000_100,
    )
    _git(root, "checkout", "-b", "work/checkout", fork_sha)
    head_checkout = _commit_files(
        root,
        {
            "backend/app/checkout.py": (
                "from app.http_clients import api\n\n\n"
                "def pay() -> object:\n"
                '    return api.get("/items/9")\n'
            ),
        },
        "add checkout that uses the imported client",
        1_700_000_200,
    )
    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph_rename = adapter.extract(root, head_rename)
        graph_checkout = adapter.extract(root, head_checkout)

    reads = [
        c.key_parts
        for c in graph_checkout.files["backend/app/checkout.py"].contracts
        if c.kind == "route" and c.mode == "read"
    ]
    assert reads == [("GET", "api", "items", "9")]
    d_rename = compute_delta("work/rename", fork_graph, graph_rename, [_HTTP_ITEMS])
    d_checkout = compute_delta("work/checkout", fork_graph, graph_checkout, ["backend/app/checkout.py"])
    hits = compare_deltas("work/checkout", d_checkout, "work/rename", d_rename)
    assert [h.kind for h in hits] == ["contract"]


def test_base_constant_route_change_collides_with_concatenated_client_path(tmp_path: Path) -> None:
    root, fork_sha = _init_py_repo(tmp_path, _HTTP_BASE)
    _git(root, "checkout", "-b", "work/base", fork_sha)
    head_base = _commit_files(root, {"backend/app/constants.py": 'BASE = "/v2"\n'}, "move API base", 1_700_000_100)
    _git(root, "checkout", "-b", "work/client", fork_sha)
    head_client = _commit_files(
        root,
        {
            _HTTP_CLIENT: (
                "import httpx\n"
                "from app.constants import BASE\n\n\n"
                "def create() -> object:\n"
                '    return httpx.post(BASE + "/items")\n\n\n'
                "def list_users() -> object:\n"
                '    return httpx.get(BASE + "/users")\n'
            ),
        },
        "client posts through BASE",
        1_700_000_200,
    )
    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph_base = adapter.extract(root, head_base)
        graph_client = adapter.extract(root, head_client)

    # The route is mounted at BASE, so the BASE change moves it: its define sits in constants.py.
    assert any(
        c.kind == "route" and c.key_parts == ("POST", "api", "items") and c.mode == "define"
        for c in fork_graph.files["backend/app/constants.py"].contracts
    )
    d_base = compute_delta("work/base", fork_graph, graph_base, ["backend/app/constants.py"])
    d_client = compute_delta("work/client", fork_graph, graph_client, [_HTTP_CLIENT])
    hits = compare_deltas("work/client", d_client, "work/base", d_base)
    assert [(h.kind, h.target) for h in hits] == [("contract", "route:http:app:POST/api/items")]


def test_non_literal_client_base_is_scoped_uncertainty_meeting_route_change_only(tmp_path: Path) -> None:
    root, fork_sha = _init_py_repo(tmp_path, _HTTP_BASE)
    _git(root, "checkout", "-b", "work/rename", fork_sha)
    head_rename = _commit_files(
        root,
        {_HTTP_ITEMS: _HTTP_BASE[_HTTP_ITEMS].replace('@router.get("/{item_id}")', '@router.get("/by-id/{item_id}")')},
        "rename item read route",
        1_700_000_100,
    )
    _git(root, "checkout", "-b", "work/helper", fork_sha)
    head_helper = _commit_files(
        root,
        {
            _HTTP_ITEMS: _HTTP_BASE[_HTTP_ITEMS].replace(
                "def helper() -> int:\n    return 1", "def helper() -> int:\n    return 2"
            )
        },
        "change unrelated helper body",
        1_700_000_200,
    )
    _git(root, "checkout", "-b", "work/client", fork_sha)
    head_client = _commit_files(
        root,
        {
            _HTTP_CLIENT: (
                "import httpx\n"
                "from app.core.config import settings\n\n\n"
                "def ping() -> object:\n"
                "    api = httpx.Client(base_url=settings.BACKEND_URL)\n"
                '    return api.get("/api/items/1")\n'
            ),
        },
        "client with env-driven base",
        1_700_000_300,
    )
    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph_rename = adapter.extract(root, head_rename)
        graph_helper = adapter.extract(root, head_helper)
        graph_client = adapter.extract(root, head_client)

    # Review gate 1, item 6: an unreadable base is an unresolved prefix, so the read is `GET/**/api/items/1`
    # (zero or more segments), not a dropped read or a file-wide uncertainty.
    assert graph_client.files[_HTTP_CLIENT].uncertainties == ()
    reads = [c.key_parts for c in graph_client.files[_HTTP_CLIENT].contracts if c.kind == "route" and c.mode == "read"]
    assert ("GET", "**", "api", "items", "1") in reads
    d_rename = compute_delta("work/rename", fork_graph, graph_rename, [_HTTP_ITEMS])
    d_helper = compute_delta("work/helper", fork_graph, graph_helper, [_HTTP_ITEMS])
    d_client = compute_delta("work/client", fork_graph, graph_client, [_HTTP_CLIENT])
    # Positive: the route rename meets the `**` read through the route matcher.
    assert [h.kind for h in compare_deltas("work/client", d_client, "work/rename", d_rename)] == ["contract"]
    # Negative control: an unrelated function change in the route file does not meet it.
    assert compare_deltas("work/client", d_client, "work/helper", d_helper) == []


def test_requests_session_and_testclient_calls_emit_route_reads(tmp_path: Path) -> None:
    root, fork_sha = _init_py_repo(tmp_path, _HTTP_BASE)
    _git(root, "checkout", "-b", "work/clients", fork_sha)
    head = _commit_files(
        root,
        {
            "backend/app/clients_mix.py": (
                "import requests\n"
                "from fastapi.testclient import TestClient\n"
                "from app.main import app\n\n\n"
                "def by_requests() -> object:\n"
                '    return requests.get("http://localhost:8000/api/items/1")\n\n\n'
                "def by_session() -> object:\n"
                '    return requests.Session().post("/api/items/2")\n\n\n'
                "def by_testclient() -> object:\n"
                '    return TestClient(app).delete("/api/items/3")\n'
            ),
        },
        "requests, session and testclient calls",
        1_700_000_100,
    )
    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        graph = adapter.extract(root, head)
    reads = sorted(
        (c.key_parts)
        for c in graph.files["backend/app/clients_mix.py"].contracts
        if c.kind == "route" and c.mode == "read"
    )
    assert reads == [
        ("DELETE", "api", "items", "3"),
        ("GET", "api", "items", "1"),
        ("POST", "api", "items", "2"),
    ]


_DEPS_FILE = "backend/app/deps.py"
_DEPS_BASE = (
    "def get_db() -> str:\n    return 'db'\n\n\n"
    "def audit(msg: str) -> None:\n    return None\n\n\n"
    "def warm() -> None:\n    return None\n"
)
_FRAMEWORK_REGISTRATIONS: dict[str, str] = {
    "depends": (
        "from fastapi import Depends\nfrom app.deps import get_db\n\n\n"
        "def read(db: str = Depends(get_db)) -> str:\n    return db\n"
    ),
    "security": (
        "from fastapi import Security\nfrom app.deps import get_db\n\n\n"
        "def read(db: str = Security(get_db)) -> str:\n    return db\n"
    ),
    "annotated_depends": (
        "from typing import Annotated\nfrom fastapi import Depends\nfrom app.deps import get_db\n\n\n"
        "def read(db: Annotated[str, Depends(get_db)]) -> str:\n    return db\n"
    ),
    "background_task": (
        "from fastapi import BackgroundTasks\nfrom app.deps import get_db\n\n\n"
        "def job(bg: BackgroundTasks) -> None:\n    bg.add_task(get_db, 'x')\n"
    ),
    "api_route": (
        "from fastapi import FastAPI\nfrom app.deps import get_db\n\n"
        'app = FastAPI()\napp.add_api_route("/x", get_db)\n'
    ),
    "event_handler": (
        "from fastapi import FastAPI\nfrom app.deps import get_db\n\n"
        'app = FastAPI()\napp.add_event_handler("startup", get_db)\n'
    ),
}


def test_body_change_collides_with_framework_registrations_and_import_only_stays_clear(tmp_path: Path) -> None:
    base = {"backend/app/__init__.py": "", _DEPS_FILE: _DEPS_BASE}
    root, fork_sha = _init_py_repo(tmp_path, base)
    _git(root, "checkout", "-b", "work/body", fork_sha)
    head_body = _commit_files(
        root,
        {_DEPS_FILE: _DEPS_BASE.replace("return 'db'", "return 'db2'")},
        "change get_db body",
        1_700_000_100,
    )
    head_regs: dict[str, str] = {}
    ts = 1_700_000_200
    import_only = "from app.deps import get_db\n\nVALUE = 1\n"
    for name, source in {**_FRAMEWORK_REGISTRATIONS, "import_only": import_only}.items():
        _git(root, "checkout", "-b", f"work/{name}", fork_sha)
        head_regs[name] = _commit_files(root, {f"backend/app/use_{name}.py": source}, f"use {name}", ts)
        ts += 100
    # on_event: the decorator is added to `warm` itself, and a body change to `warm` is the other branch.
    _git(root, "checkout", "-b", "work/on_event", fork_sha)
    head_on_event = _commit_files(
        root,
        {
            _DEPS_FILE: _DEPS_BASE.replace(
                "def warm() -> None:",
                "from fastapi import FastAPI\n\napp = FastAPI()\n\n\n@app.on_event('startup')\ndef warm() -> None:",
            )
        },
        "register warm on startup",
        ts,
    )
    _git(root, "checkout", "-b", "work/warm_body", fork_sha)
    head_warm_body = _commit_files(
        root,
        {
            _DEPS_FILE: _DEPS_BASE.replace(
                "def warm() -> None:\n    return None", "def warm() -> None:\n    print('warm')\n    return None"
            )
        },
        "change warm body",
        ts + 100,
    )
    _git(root, "checkout", "main")

    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph_body = adapter.extract(root, head_body)
        graph_on_event = adapter.extract(root, head_on_event)
        graph_warm = adapter.extract(root, head_warm_body)
        graph_regs = {name: adapter.extract(root, sha_) for name, sha_ in head_regs.items()}

    d_body = compute_delta("work/body", fork_graph, graph_body, [_DEPS_FILE])
    get_db_id = f"py:{_DEPS_FILE}#get_db"
    for name in _FRAMEWORK_REGISTRATIONS:
        d_reg = compute_delta(f"work/{name}", fork_graph, graph_regs[name], [f"backend/app/use_{name}.py"])
        hits = compare_deltas("work/body", d_body, f"work/{name}", d_reg)
        assert [(h.kind, h.target) for h in hits] == [("behaviour", get_db_id)], name

    # Negative control: importing get_db without registering it leaves a body change clear.
    d_import = compute_delta(
        "work/import_only", fork_graph, graph_regs["import_only"], ["backend/app/use_import_only.py"]
    )
    assert compare_deltas("work/body", d_body, "work/import_only", d_import) == []

    # Decorator registration: a body change to `warm` collides with the on_event registration.
    d_warm = compute_delta("work/warm_body", fork_graph, graph_warm, [_DEPS_FILE])
    d_on_event = compute_delta("work/on_event", fork_graph, graph_on_event, [_DEPS_FILE])
    hits = compare_deltas("work/warm_body", d_warm, "work/on_event", d_on_event)
    assert [(h.kind, h.target) for h in hits] == [("behaviour", f"py:{_DEPS_FILE}#warm")]


def test_alias_constructor_kwarg_writes_field_and_unrelated_model_stays_clear(tmp_path: Path) -> None:
    base = {
        "backend/app/__init__.py": "",
        "backend/app/schemas.py": (
            "from pydantic import BaseModel, ConfigDict, Field\n\n\n"
            "class Item(BaseModel):\n"
            "    model_config = ConfigDict(populate_by_name=True)\n"
            '    description: str | None = Field(default=None, alias="summary")\n\n\n'
            "class Other(BaseModel):\n"
            "    summary: str\n"
        ),
    }
    root, fork_sha = _init_py_repo(tmp_path, base)
    _git(root, "checkout", "-b", "work/rename_field", fork_sha)
    head_rename = _commit_files(
        root,
        {
            "backend/app/schemas.py": base["backend/app/schemas.py"].replace(
                "    description: str | None", "    details: str | None"
            ),
        },
        "rename description to details",
        1_700_000_100,
    )
    _git(root, "checkout", "-b", "work/alias_caller", fork_sha)
    head_alias = _commit_files(
        root,
        {
            "backend/app/caller.py": (
                "from app.schemas import Item\n\n\n"
                "def make() -> Item:\n"
                '    return Item(summary="hello")\n'
            ),
        },
        "construct Item through its alias",
        1_700_000_200,
    )
    _git(root, "checkout", "-b", "work/other_caller", fork_sha)
    head_other = _commit_files(
        root,
        {
            "backend/app/other_caller.py": (
                "from app.schemas import Other\n\n\n"
                "def make() -> Other:\n"
                '    return Other(summary="hello")\n'
            ),
        },
        "construct an unrelated model with summary",
        1_700_000_300,
    )
    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph_rename = adapter.extract(root, head_rename)
        graph_alias = adapter.extract(root, head_alias)
        graph_other = adapter.extract(root, head_other)

    writes = [
        r for r in graph_alias.files["backend/app/caller.py"].references if r.kind == "write"
    ]
    assert [(r.target_id, r.explicit_args) for r in writes] == [
        ("py:backend/app/schemas.py#Item.description", ("summary",))
    ]
    d_rename = compute_delta("work/rename_field", fork_graph, graph_rename, ["backend/app/schemas.py"])
    d_alias = compute_delta("work/alias_caller", fork_graph, graph_alias, ["backend/app/caller.py"])
    d_other = compute_delta("work/other_caller", fork_graph, graph_other, ["backend/app/other_caller.py"])
    hits = compare_deltas("work/alias_caller", d_alias, "work/rename_field", d_rename)
    assert ("interface", "py:backend/app/schemas.py#Item.description") in [(h.kind, h.target) for h in hits]
    assert compare_deltas("work/other_caller", d_other, "work/rename_field", d_rename) == []


_FEED_MODELS = "backend/app/feed_models.py"
_FEED_BASE = (
    "from pydantic import BaseModel\n\n\n"
    "class FeedQuery(BaseModel):\n"
    "    limit: int = 20\n"
    "    include_notes: bool = True\n"
)


def test_annotated_model_default_flip_collides_and_explicit_kwarg_stays_clear(tmp_path: Path) -> None:
    base = {"backend/app/__init__.py": "", _FEED_MODELS: _FEED_BASE}
    root, fork_sha = _init_py_repo(tmp_path, base)
    _git(root, "checkout", "-b", "work/flip", fork_sha)
    head_flip = _commit_files(
        root,
        {_FEED_MODELS: _FEED_BASE.replace("include_notes: bool = True", "include_notes: bool = False")},
        "flip include_notes default",
        1_700_000_100,
    )
    _git(root, "checkout", "-b", "work/route", fork_sha)
    head_route = _commit_files(
        root,
        {
            "backend/app/routes_feed.py": (
                "from typing import Annotated\n"
                "from fastapi import Query\n"
                "from app.feed_models import FeedQuery\n\n\n"
                "def route(q: Annotated[FeedQuery, Query()]) -> FeedQuery:\n"
                "    return q\n"
            ),
        },
        "add feed route using FeedQuery as query model",
        1_700_000_200,
    )
    _git(root, "checkout", "-b", "work/explicit", fork_sha)
    head_explicit = _commit_files(
        root,
        {
            "backend/app/caller_feed.py": (
                "from app.feed_models import FeedQuery\n\n\n"
                "def make() -> FeedQuery:\n"
                "    return FeedQuery(include_notes=True)\n"
            ),
        },
        "construct FeedQuery with include_notes given explicitly",
        1_700_000_300,
    )
    _git(root, "checkout", "-b", "work/omitted", fork_sha)
    head_omitted = _commit_files(
        root,
        {
            "backend/app/caller_omitted.py": (
                "from app.feed_models import FeedQuery\n\n\n"
                "def make() -> FeedQuery:\n"
                "    return FeedQuery(limit=5)\n"
            ),
        },
        "construct FeedQuery relying on include_notes default",
        1_700_000_400,
    )
    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph_flip = adapter.extract(root, head_flip)
        graph_route = adapter.extract(root, head_route)
        graph_explicit = adapter.extract(root, head_explicit)
        graph_omitted = adapter.extract(root, head_omitted)

    model_id = f"py:{_FEED_MODELS}#FeedQuery"
    d_flip = compute_delta("work/flip", fork_graph, graph_flip, [_FEED_MODELS])
    assert [(d[2]) for d in d_flip.defaults_changed] == [("include_notes",)]
    d_route = compute_delta("work/route", fork_graph, graph_route, ["backend/app/routes_feed.py"])
    d_explicit = compute_delta("work/explicit", fork_graph, graph_explicit, ["backend/app/caller_feed.py"])
    d_omitted = compute_delta("work/omitted", fork_graph, graph_omitted, ["backend/app/caller_omitted.py"])

    # Positive: the route's Annotated query model relies on the flipped default.
    hits = compare_deltas("work/flip", d_flip, "work/route", d_route)
    assert [(h.kind, h.target) for h in hits] == [("default", model_id)]
    # Positive: a caller that omits the flipped field relies on it too.
    assert [h.kind for h in compare_deltas("work/flip", d_flip, "work/omitted", d_omitted)] == ["default"]
    # Negative control: passing include_notes explicitly does not depend on its default.
    assert compare_deltas("work/flip", d_flip, "work/explicit", d_explicit) == []


_ORM_FILE = "backend/app/orm.py"
_ORM_BASE = (
    "class ItemRow:\n    title: str\n\n    def __init__(self, title: str) -> None:\n        self.title = title\n"
)
_SCHEMA_FILE = "backend/app/out_schema.py"
_SCHEMA_BASE = (
    "from pydantic import BaseModel, ConfigDict\n\n\n"
    "class ItemOut(BaseModel):\n"
    "    model_config = ConfigDict(from_attributes=True)\n"
    "    title: str\n"
)


def test_model_validate_from_attributes_reads_source_attribute_and_dict_input_stays_clear(tmp_path: Path) -> None:
    base = {"backend/app/__init__.py": "", _ORM_FILE: _ORM_BASE, _SCHEMA_FILE: _SCHEMA_BASE}
    root, fork_sha = _init_py_repo(tmp_path, base)
    _git(root, "checkout", "-b", "work/rename_source", fork_sha)
    head_rename = _commit_files(
        root,
        {
            _ORM_FILE: (
                "class ItemRow:\n    name: str\n\n"
                "    def __init__(self, name: str) -> None:\n        self.name = name\n"
            ),
        },
        "rename ItemRow.title to name",
        1_700_000_100,
    )
    _git(root, "checkout", "-b", "work/validate", fork_sha)
    head_validate = _commit_files(
        root,
        {
            "backend/app/reader.py": (
                "from app.orm import ItemRow\n"
                "from app.out_schema import ItemOut\n\n\n"
                "def read(row: ItemRow) -> ItemOut:\n"
                "    return ItemOut.model_validate(row)\n"
            ),
        },
        "validate ORM rows with from_attributes",
        1_700_000_200,
    )
    _git(root, "checkout", "-b", "work/dict_input", fork_sha)
    head_dict = _commit_files(
        root,
        {
            "backend/app/dict_reader.py": (
                "from app.out_schema import ItemOut\n\n\n"
                "def read_dict() -> ItemOut:\n"
                '    return ItemOut.model_validate({"title": "x"})\n'
            ),
        },
        "validate a plain dict",
        1_700_000_300,
    )
    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph_rename = adapter.extract(root, head_rename)
        graph_validate = adapter.extract(root, head_validate)
        graph_dict = adapter.extract(root, head_dict)

    title_id = f"py:{_ORM_FILE}#ItemRow.title"
    reads = [r for r in graph_validate.files["backend/app/reader.py"].references if r.kind == "read"]
    assert title_id in [r.target_id for r in reads]
    d_rename = compute_delta("work/rename_source", fork_graph, graph_rename, [_ORM_FILE])
    d_validate = compute_delta("work/validate", fork_graph, graph_validate, ["backend/app/reader.py"])
    d_dict = compute_delta("work/dict_input", fork_graph, graph_dict, ["backend/app/dict_reader.py"])
    hits = compare_deltas("work/validate", d_validate, "work/rename_source", d_rename)
    assert ("interface", title_id) in [(h.kind, h.target) for h in hits]
    assert compare_deltas("work/dict_input", d_dict, "work/rename_source", d_rename) == []


_SETTINGS_PREFIX_BASE = (
    "from pydantic_settings import BaseSettings, SettingsConfigDict\n\n\n"
    "class Settings(BaseSettings):\n"
    '    model_config = SettingsConfigDict(env_prefix="APP_")\n'
    '    BACKEND: str = "x"\n\n\n'
    "settings = Settings()\n"
)


def test_settings_env_prefix_applies_to_env_keys_and_collides_with_reader(tmp_path: Path) -> None:
    base = {"backend/app/__init__.py": "", "backend/app/config.py": _SETTINGS_PREFIX_BASE}
    root, fork_sha = _init_py_repo(tmp_path, base)
    _git(root, "checkout", "-b", "work/prefix", fork_sha)
    head_prefix = _commit_files(
        root,
        {"backend/app/config.py": _SETTINGS_PREFIX_BASE.replace('env_prefix="APP_"', 'env_prefix="SVC_"')},
        "rename env prefix",
        1_700_000_100,
    )
    _git(root, "checkout", "-b", "work/reader", fork_sha)
    head_reader = _commit_files(
        root,
        {
            "backend/app/use_backend.py": (
                "from app.config import settings\n\n\n"
                "def backend() -> str:\n"
                "    return settings.BACKEND\n"
            ),
        },
        "read settings.BACKEND",
        1_700_000_200,
    )
    _git(root, "checkout", "-b", "work/other_env", fork_sha)
    head_other = _commit_files(
        root,
        {"backend/app/other_env.py": 'import os\n\n\ndef flag() -> str:\n    return os.environ["OTHER_FLAG"]\n'},
        "read an unrelated env var",
        1_700_000_300,
    )
    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph_prefix = adapter.extract(root, head_prefix)
        graph_reader = adapter.extract(root, head_reader)
        graph_other = adapter.extract(root, head_other)

    defines = [
        c.key_parts
        for c in fork_graph.files["backend/app/config.py"].contracts
        if c.kind == "env" and c.mode == "define"
    ]
    assert defines == [("APP_BACKEND",)]
    d_prefix = compute_delta("work/prefix", fork_graph, graph_prefix, ["backend/app/config.py"])
    d_reader = compute_delta("work/reader", fork_graph, graph_reader, ["backend/app/use_backend.py"])
    d_other = compute_delta("work/other_env", fork_graph, graph_other, ["backend/app/other_env.py"])
    hits = compare_deltas("work/reader", d_reader, "work/prefix", d_prefix)
    assert [(h.kind, h.target) for h in hits] == [("contract", "env:env:APP_BACKEND")]
    assert compare_deltas("work/other_env", d_other, "work/prefix", d_prefix) == []


_MODES_FILE = "backend/app/modes.py"
_MODES_BASE = (
    "import os\n\n\n"
    'if os.environ.get("MODE") == "a":\n'
    "    def handler() -> int:\n"
    "        return 1\n"
    "else:\n"
    "    def handler() -> int:\n"
    "        return 2\n"
)


def test_conditional_duplicate_definition_and_candidate_targets_are_not_silent(tmp_path: Path) -> None:
    base = {"backend/app/__init__.py": "", _MODES_FILE: _MODES_BASE}
    root, fork_sha = _init_py_repo(tmp_path, base)
    _git(root, "checkout", "-b", "work/else_body", fork_sha)
    head_body = _commit_files(
        root,
        {_MODES_FILE: _MODES_BASE.replace("        return 2", "        return 3")},
        "change the else-branch handler body",
        1_700_000_100,
    )
    _git(root, "checkout", "-b", "work/caller", fork_sha)
    head_caller = _commit_files(
        root,
        {
            "backend/app/new_caller.py": (
                "from app.modes import handler\n\n\n"
                "def go() -> int:\n"
                "    return handler()\n"
            ),
        },
        "call the imported handler",
        1_700_000_200,
    )
    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph_body = adapter.extract(root, head_body)
        graph_caller = adapter.extract(root, head_caller)

    handlers = [s for s in graph_body.files[_MODES_FILE].symbols if s.name == "handler"]
    assert len(handlers) == 2, "both conditional definitions must be symbols"
    else_handler = next(s for s in handlers if s.span.line == 8)
    d_body = compute_delta("work/else_body", fork_graph, graph_body, [_MODES_FILE])
    d_caller = compute_delta("work/caller", fork_graph, graph_caller, ["backend/app/new_caller.py"])
    hits = compare_deltas("work/else_body", d_body, "work/caller", d_caller)
    assert [(h.kind, h.target) for h in hits] == [("behaviour", else_handler.id)]
    # The caller's reference is a candidate set over both definitions, not an exact bind to the first.
    refs = graph_caller.files["backend/app/new_caller.py"].references
    assert sorted(
        {(r.confidence, r.target_id) for r in refs if r.kind == "call" and r.target_id and "handler" in r.target_id}
    ) == sorted(
        [("candidate_set", s.id) for s in handlers]
    )


_UNRES_FILE = "backend/app/dynamic_rows.py"


def test_unresolved_receiver_read_meets_rename_of_the_attribute_in_another_file(tmp_path: Path) -> None:
    """Review gate 1, item 5: an untyped `.title` read is scoped to every project `title` symbol.

    The reader lives in another file, so the rename must meet it across files (the old same-file scope
    made this test vacuous). Once per (file, attr), baseline-subtracted, and an unrelated rename stays clear.
    """
    base = {
        "backend/app/__init__.py": "",
        "backend/app/rows.py": "class Row:\n    title: str = ''\n",
        "backend/app/legacy.py": "def show(obj):\n    return obj.title\n",
    }
    root, fork_sha = _init_py_repo(tmp_path, base)
    _git(root, "checkout", "-b", "work/dyn", fork_sha)
    head_dyn = _commit_files(
        root,
        {_UNRES_FILE: "def a(obj):\n    return obj.title\n\n\ndef b(obj):\n    return (obj.title, obj.other)\n"},
        "untyped receivers reading .title",
        1_700_000_100,
    )
    _git(root, "checkout", "-b", "work/legacy_edit", fork_sha)
    head_legacy = _commit_files(
        root,
        {"backend/app/legacy.py": "def show(obj):\n    return obj.title\n\n\ndef other() -> int:\n    return 1\n"},
        "edit legacy module with the same pre-existing untyped read",
        1_700_000_200,
    )
    _git(root, "checkout", "-b", "work/rename_title", fork_sha)
    head_rename = _commit_files(
        root,
        {"backend/app/rows.py": "class Row:\n    heading: str = ''\n"},
        "rename Row.title to Row.heading",
        1_700_000_300,
    )
    _git(root, "checkout", "-b", "work/unrelated", fork_sha)
    head_unrelated = _commit_files(
        root,
        {"backend/app/other_rows.py": "class Other:\n    count: int = 0\n"},
        "unrelated new module",
        1_700_000_400,
    )
    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph_dyn = adapter.extract(root, head_dyn)
        graph_legacy = adapter.extract(root, head_legacy)
        graph_rename = adapter.extract(root, head_rename)
        graph_unrelated = adapter.extract(root, head_unrelated)

    # One uncertainty per (file, attr) scoped to each project symbol named `title`; none for `.other`.
    dyn_uncs = sorted(
        (u.kind, u.detail, u.scope_file, u.scope_symbol or "") for u in graph_dyn.files[_UNRES_FILE].uncertainties
    )
    assert dyn_uncs == [("unresolved_receiver", ".title", _UNRES_FILE, "py:backend/app/rows.py#Row.title")]
    # Baseline: the legacy file already had the same uncertainty at fork, so editing it adds none.
    d_legacy = compute_delta("work/legacy_edit", fork_graph, graph_legacy, ["backend/app/legacy.py"])
    assert d_legacy.new_uncertainties == ()
    # Positive: renaming Row.title in rows.py meets the untyped read in a different file.
    d_dyn = compute_delta("work/dyn", fork_graph, graph_dyn, [_UNRES_FILE])
    d_rename = compute_delta("work/rename_title", fork_graph, graph_rename, ["backend/app/rows.py"])
    assert [h.kind for h in compare_deltas("work/dyn", d_dyn, "work/rename_title", d_rename)] == ["uncertain"]
    # Negative control: an unrelated new module meets nothing.
    d_unrelated = compute_delta("work/unrelated", fork_graph, graph_unrelated, ["backend/app/other_rows.py"])
    assert compare_deltas("work/dyn", d_dyn, "work/unrelated", d_unrelated) == []

def test_getattr_literal_follows_reexport_through_pyright_and_collides_with_signature_change(tmp_path: Path) -> None:
    base = {
        "backend/app/__init__.py": "",
        "backend/app/pkg/__init__.py": "from app.pkg.impl import run\n",
        "backend/app/pkg/impl.py": "def run(x: int) -> int:\n    return x\n",
    }
    root, fork_sha = _init_py_repo(tmp_path, base)
    _git(root, "checkout", "-b", "work/signature", fork_sha)
    head_sig = _commit_files(
        root,
        {"backend/app/pkg/impl.py": "def run(x: int, y: int) -> int:\n    return x + y\n"},
        "add a required parameter to run",
        1_700_000_100,
    )
    _git(root, "checkout", "-b", "work/dispatch", fork_sha)
    head_dispatch = _commit_files(
        root,
        {
            "backend/app/dispatch.py": (
                "import app.pkg as pkg\n\n\n"
                "def go() -> int:\n"
                "    return getattr(pkg, 'run')(1)\n"
            ),
        },
        "dispatch through a literal getattr",
        1_700_000_200,
    )
    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph_sig = adapter.extract(root, head_sig)
        graph_dispatch = adapter.extract(root, head_dispatch)

    run_id = "py:backend/app/pkg/impl.py#run"
    assert any(
        r.kind == "read" and r.target_id == run_id for r in graph_dispatch.files["backend/app/dispatch.py"].references
    )
    d_sig = compute_delta("work/signature", fork_graph, graph_sig, ["backend/app/pkg/impl.py"])
    d_dispatch = compute_delta("work/dispatch", fork_graph, graph_dispatch, ["backend/app/dispatch.py"])
    assert [(h.kind, h.target) for h in compare_deltas("work/dispatch", d_dispatch, "work/signature", d_sig)] == [
        ("interface", run_id)
    ]


_PERF_BASE = {
    "backend/app/__init__.py": "",
    "backend/app/core.py": "def helper(x: int) -> int:\n    return x + 1\n\n\nLIMIT = 10\n",
    "backend/app/use.py": (
        "from app.core import helper, LIMIT\n\n\n"
        "def run(n: int) -> int:\n"
        "    return helper(n) + LIMIT\n"
    ),
}


def test_batched_definitions_match_sequential_queries(tmp_path: Path) -> None:
    from rung.factory.adapters.pyright_lsp import PyrightSession, ScratchTree, resolve_pyright_langserver

    root, _ = _init_py_repo(tmp_path, _PERF_BASE)
    langserver, _ = resolve_pyright_langserver(root)
    scratch = ScratchTree(root, cache_root=tmp_path / "cache")
    files = {p: raw for p, raw in _PERF_BASE.items()}
    scratch.sync({p: t.encode("utf-8") for p, t in files.items()})
    session = PyrightSession(langserver, scratch)
    try:
        session.set_extra_paths([str(scratch.root)])
        session.sync_documents(files)
        queries = [
            ("backend/app/use.py", files["backend/app/use.py"], 4, 11),
            ("backend/app/use.py", files["backend/app/use.py"], 4, 22),
            ("backend/app/use.py", files["backend/app/use.py"], 0, 22),
            ("backend/app/core.py", files["backend/app/core.py"], 0, 4),
        ]
        sequential = [session.definition(rel, text, line0, col) for rel, text, line0, col in queries]
        batched = session.definitions(queries)
        assert batched == sequential
        assert any(batched), "the batch must resolve at least one site"
    finally:
        session.close()


def test_env_hash_changes_when_pyright_analysis_settings_change(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    import rung.factory.adapters.python as py_mod

    root, sha = _init_py_repo(tmp_path, _PERF_BASE)
    with PythonAdapter(root) as adapter:
        base_hash = adapter.env_hash(root, sha)
    original = py_mod.pyright_settings

    def with_library_types(extra_paths, version_pin):  # type: ignore[no-untyped-def]
        settings = original(extra_paths, version_pin)
        settings["python"]["analysis"]["useLibraryCodeForTypes"] = True
        return settings

    monkeypatch.setattr(py_mod, "pyright_settings", with_library_types)
    with PythonAdapter(root) as adapter:
        assert adapter.env_hash(root, sha) != base_hash


def _fake_langserver(tmp_path: Path, body: str) -> Path:
    """A fake `pyright-langserver` outside the repo: a shell script beside a package.json that names Pyright."""
    bin_dir = tmp_path / "fake-pyright" / "node_modules" / ".bin"
    bin_dir.mkdir(parents=True)
    (tmp_path / "fake-pyright" / "package.json").write_text(
        '{"name": "pyright", "version": "1.1.414"}', encoding="utf-8"
    )
    script = bin_dir / "pyright-langserver"
    script.write_text("#!/bin/sh\n" + body, encoding="utf-8")
    script.chmod(0o755)
    return script


def test_pyright_that_never_answers_fails_closed_with_adapter_unavailable(tmp_path: Path) -> None:
    import time

    from rung.factory.adapters import AdapterUnavailable

    root, sha = _init_py_repo(tmp_path, _PERF_BASE)
    fake = _fake_langserver(tmp_path, "sleep 120\n")
    started = time.monotonic()
    with PythonAdapter(root, pyright_bin=str(fake), pyright_timeout_s=1.0) as adapter:
        with pytest.raises(AdapterUnavailable, match="did not answer"):
            adapter.extract(root, sha)
    assert time.monotonic() - started < 60


def test_pyright_that_crashes_on_every_start_fails_closed_with_adapter_unavailable(tmp_path: Path) -> None:
    from rung.factory.adapters import AdapterUnavailable

    root, sha = _init_py_repo(tmp_path, _PERF_BASE)
    fake = _fake_langserver(tmp_path, "echo 'boom' >&2\nexit 3\n")
    with PythonAdapter(root, pyright_bin=str(fake), pyright_timeout_s=5.0) as adapter:
        with pytest.raises(AdapterUnavailable):
            adapter.extract(root, sha)


def test_killed_pyright_is_restarted_and_next_extract_still_resolves(tmp_path: Path) -> None:
    root, sha = _init_py_repo(tmp_path, _PERF_BASE)
    with PythonAdapter(root) as adapter:
        first = adapter.extract(root, sha)
        assert adapter._session is not None
        proc = adapter._session._client._proc
        assert proc is not None
        proc.kill()
        proc.wait(timeout=10)
        second = adapter.extract(root, sha)
    assert to_dict(first) == to_dict(second)


def test_route_client_and_model_facts_are_identical_across_fresh_adapters_and_sorted(tmp_path: Path) -> None:
    files = {
        **_HTTP_BASE,
        _HTTP_CLIENT: _HTTP_CLIENT_ALL,
        _FEED_MODELS: _FEED_BASE,
        "backend/app/routes_feed.py": (
            "from typing import Annotated\n"
            "from fastapi import Depends, Query\n"
            "from app.feed_models import FeedQuery\n"
            "from app.core.config import settings\n"
            "from app.api.routes.items import read_item\n\n\n"
            "def route(q: Annotated[FeedQuery, Query()], item: str = Depends(read_item)) -> str:\n"
            "    return settings.API_V1_STR\n"
        ),
    }
    root, sha = _init_py_repo(tmp_path, files)
    with PythonAdapter(root) as first_adapter:
        first = first_adapter.extract(root, sha)
    with PythonAdapter(root) as second_adapter:
        second = second_adapter.extract(root, sha)
        third = second_adapter.extract(root, sha)
    assert _graph_digest(first) == _graph_digest(second) == _graph_digest(third)
    def span_key(span):  # type: ignore[no-untyped-def]
        return (span.line, span.col, span.end_line, span.end_col)

    for facts in first.files.values():
        refs = [(span_key(r.span), r.kind, r.source_id, r.target_id or "", r.detail) for r in facts.references]
        assert refs == sorted(refs)
        ctrs = [(span_key(c.span), c.kind, c.owner_id, c.key_parts, c.mode, c.has_fallback) for c in facts.contracts]
        assert ctrs == sorted(ctrs)


def test_settings_resolved_client_base_and_pydantic_v1_config_env_prefix(tmp_path: Path) -> None:
    files = {
        "backend/app/__init__.py": "",
        "backend/app/settings_mix.py": (
            "import httpx\n"
            "from pydantic_settings import BaseSettings\n\n\n"
            "class ApiSettings(BaseSettings):\n"
            '    API_BASE: str = "https://api.example.com"\n'
            '    LOCAL_BASE: str = "http://localhost:8000/api/v1"\n\n\n'
            "class LegacySettings(BaseSettings):\n"
            "    class Config:\n"
            '        env_prefix = "LEG_"\n'
            '    TOKEN: str = "x"\n\n\n'
            "api_settings = ApiSettings()\n"
            "legacy = LegacySettings()\n\n\n"
            "def remote() -> object:\n"
            '    return httpx.Client(base_url=api_settings.API_BASE).get("/api/v1/items/1")\n\n\n'
            "def local() -> object:\n"
            '    return httpx.Client(base_url=api_settings.LOCAL_BASE).get("/items/2")\n\n\n'
            "def token() -> str:\n"
            "    return legacy.TOKEN\n"
        ),
    }
    root, sha = _init_py_repo(tmp_path, files)
    with PythonAdapter(root) as adapter:
        graph = adapter.extract(root, sha)
    facts = graph.files["backend/app/settings_mix.py"]
    # The external base clears the request; the localhost base reads its path under the settings value.
    reads = sorted(c.key_parts for c in facts.contracts if c.kind == "route" and c.mode == "read")
    assert reads == [("GET", "api", "v1", "items", "2")]
    assert facts.uncertainties == ()
    env = sorted(c.key_parts for c in facts.contracts if c.kind == "env")
    assert ("LEG_TOKEN",) in env
    assert ("LEG_TOKEN",) in [c.key_parts for c in facts.contracts if c.kind == "env" and c.mode == "define"]


# --- Review gate 1, item 0 and 8: timeouts, stdin watchdog, LSP error handling, scratch tree ---


def test_batch_timeout_scales_with_batch_size_and_honours_env_floor(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from rung.factory.adapters import pyright_lsp

    monkeypatch.delenv("RUNG_PYRIGHT_TIMEOUT_S", raising=False)
    assert pyright_lsp.batch_timeout_s(10) == 120.0
    assert pyright_lsp.batch_timeout_s(10_000) == 500.0
    monkeypatch.setenv("RUNG_PYRIGHT_TIMEOUT_S", "7")
    assert pyright_lsp.batch_timeout_s(10) == 7.0
    assert pyright_lsp.batch_timeout_s(1_000) == 50.0
    monkeypatch.setenv("RUNG_PYRIGHT_TIMEOUT_S", "not-a-number")
    assert pyright_lsp.batch_timeout_s(10) == 120.0


def test_timeout_and_env_never_change_env_hash(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    root, sha = _init_py_repo(tmp_path, _PERF_BASE)
    with PythonAdapter(root) as plain:
        base_hash = plain.env_hash(root, sha)
    monkeypatch.setenv("RUNG_PYRIGHT_TIMEOUT_S", "3")
    with PythonAdapter(root, pyright_timeout_s=2.0) as tuned:
        assert tuned.env_hash(root, sha) == base_hash


def test_stdin_write_past_deadline_kills_process_group_and_fails_closed(tmp_path: Path) -> None:
    import time

    from rung.factory.adapters import AdapterUnavailable
    from rung.factory.adapters.pyright_lsp import _LspClient

    client = _LspClient(tmp_path / "unused")
    # A server that never reads stdin: a 4 MB message fills the pipe and the write blocks.
    client._proc = subprocess.Popen(
        ["sleep", "60"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    client.write_timeout_s = 0.5
    started = time.monotonic()
    with pytest.raises(AdapterUnavailable, match="stdin write"):
        client.send({"jsonrpc": "2.0", "method": "big", "params": {"text": "x" * (4 * 1024 * 1024)}})
    assert time.monotonic() - started < 20
    assert client._proc is None or client._proc.poll() is not None


_FAKE_LSP_ERROR_SERVER = """\
import json, sys
def read():
    length = None
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        text = line.decode().strip()
        if not text:
            break
        if text.lower().startswith("content-length"):
            length = int(text.split(":", 1)[1])
    return json.loads(sys.stdin.buffer.read(length).decode())
def write(obj):
    body = json.dumps(obj).encode()
    sys.stdout.buffer.write(b"Content-Length: %d\\r\\n\\r\\n" % len(body) + body)
    sys.stdout.buffer.flush()
while True:
    msg = read()
    if msg is None:
        break
    if "id" not in msg:
        continue
    if msg["method"] == "initialize":
        write({"jsonrpc": "2.0", "id": msg["id"], "result": {"capabilities": {}}})
    elif msg["method"] == "textDocument/definition":
        write({"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32603, "message": "boom from fake"}})
    elif msg["method"] == "shutdown":
        write({"jsonrpc": "2.0", "id": msg["id"], "result": None})
    else:
        write({"jsonrpc": "2.0", "id": msg["id"], "result": None})
"""


def test_lsp_error_response_fails_the_commit_and_closes_the_session(tmp_path: Path) -> None:
    import sys

    from rung.factory.adapters import AdapterUnavailable

    root, sha = _init_py_repo(tmp_path, _PERF_BASE)
    server_py = tmp_path / "fake_lsp.py"
    server_py.write_text(_FAKE_LSP_ERROR_SERVER, encoding="utf-8")
    fake = _fake_langserver(tmp_path, f"exec {sys.executable} -I {server_py}\n")
    with PythonAdapter(root, pyright_bin=str(fake), pyright_timeout_s=10.0) as adapter:
        with pytest.raises(AdapterUnavailable, match="boom from fake"):
            adapter.extract(root, sha)
        assert adapter._session is not None
        assert not adapter._session._client.alive


def test_first_scratch_sync_removes_stale_files_not_in_commit(tmp_path: Path) -> None:
    from rung.factory.adapters.pyright_lsp import ScratchTree

    first = ScratchTree(tmp_path / "repo", cache_root=tmp_path / "cache")
    first.sync({"pkg/a.py": b"x = 1\n"})
    first.close()
    stale = tmp_path / "cache" / "py-scratch"
    stale_files = list(stale.rglob("pyrightconfig.json"))
    assert stale_files == []
    # A previous process left a stale config and a stale module behind.
    leftovers = {"pyrightconfig.json": b'{"include": ["nope"]}', "old/gone.py": b"y = 2\n"}
    for rel, content in leftovers.items():
        target = first.root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    second = ScratchTree(tmp_path / "repo", cache_root=tmp_path / "cache")
    assert second.root == first.root
    second.sync({"pkg/a.py": b"x = 1\n"})
    assert not (second.root / "pyrightconfig.json").exists()
    assert not (second.root / "old" / "gone.py").exists()
    assert (second.root / "pkg" / "a.py").read_bytes() == b"x = 1\n"
    second.close()


def test_two_live_scratch_trees_on_one_repo_do_not_clobber_each_other(tmp_path: Path) -> None:
    from rung.factory.adapters.pyright_lsp import ScratchTree

    a = ScratchTree(tmp_path / "repo", cache_root=tmp_path / "cache")
    b = ScratchTree(tmp_path / "repo", cache_root=tmp_path / "cache")
    try:
        assert a.root != b.root
        a.sync({"m.py": b"A = 1\n"})
        b.sync({"m.py": b"B = 2\n"})
        assert (a.root / "m.py").read_bytes() == b"A = 1\n"
        assert (b.root / "m.py").read_bytes() == b"B = 2\n"
    finally:
        a.close()
        b.close()


def test_annotation_only_module_const_and_class_body_alias_do_not_crash_and_stay_scoped(tmp_path: Path) -> None:
    """Review gate 1, item 2: synthetic Name nodes without lineno must never reach Pyright.

    `engine: Engine` (no value) imported elsewhere used to build an `ast.Name` with no position and
    crash `resolve_attr_chain`; a class body alias `b = a` hit the same path. Neither may crash the
    commit, and an unexpected per-file failure becomes a scoped uncertainty for that file only.
    """
    base = {
        "app/__init__.py": "",
        "app/db.py": "class Engine:\n    echo: bool = False\n\n\nengine: Engine\n",
        "app/user.py": "from app.db import engine\n\n\ndef show():\n    return engine.echo\n",
        "app/cls.py": "class Holder:\n    a: int = 1\n    b = a\n",
    }
    root, sha = _init_py_repo(tmp_path, base)
    with PythonAdapter(root) as adapter:
        graph = adapter.extract(root, sha)
    assert set(graph.files) == set(base)
    for rel in ("app/db.py", "app/user.py", "app/cls.py"):
        assert graph.files[rel].uncertainties == ()
    # Positive: the annotation-only constant still resolves its attribute read to Engine.echo.
    reads = [r.target_id for r in graph.files["app/user.py"].references if r.kind == "read"]
    assert "py:app/db.py#Engine.echo" in reads


def test_per_file_internal_error_becomes_scoped_uncertainty_not_a_crashed_commit(
    tmp_path: Path, monkeypatch
) -> None:  # type: ignore[no-untyped-def]
    from rung.factory.adapters import python as py_mod

    base = {
        "app/__init__.py": "",
        "app/good.py": "def ok() -> int:\n    return 1\n",
        "app/bad.py": "def bad() -> int:\n    return 2\n",
    }
    root, sha = _init_py_repo(tmp_path, base)
    original = py_mod._FileExtractor.extract

    def boom(self):  # type: ignore[no-untyped-def]
        if self.mod.rel_path == "app/bad.py":
            raise RuntimeError("synthetic extractor bug")
        return original(self)

    monkeypatch.setattr(py_mod._FileExtractor, "extract", boom)
    with PythonAdapter(root) as adapter:
        graph = adapter.extract(root, sha)
    bad = graph.files["app/bad.py"]
    assert [(u.kind, u.scope_file, u.scope_symbol) for u in bad.uncertainties] == [
        ("internal_extract_error", "app/bad.py", None)
    ]
    assert bad.references == () and bad.contracts == ()
    assert graph.files["app/good.py"].uncertainties == ()
    assert any(s.name == "ok" for s in graph.files["app/good.py"].symbols)


_UNION_MODELS = "class Cat:\n    name: str = 'cat'\n\n\nclass Dog:\n    name: str = 'dog'\n"
_UNION_SHOW = "from app.models import Cat, Dog\n\n\ndef show(p: Cat | Dog) -> str:\n    return p.name\n"


def test_union_attribute_read_resolves_through_pyright_to_every_member(tmp_path: Path) -> None:
    """Review gate 1, item 1: attribute sites take Pyright's targets, not the hand first-type-only pick."""
    base = {"backend/app/__init__.py": "", "backend/app/models.py": _UNION_MODELS, "backend/app/show.py": _UNION_SHOW}
    root, sha = _init_py_repo(tmp_path, base)
    with PythonAdapter(root) as adapter:
        graph = adapter.extract(root, sha)
    reads = [r for r in graph.files["backend/app/show.py"].references if r.kind == "read" and r.detail == "p.name"]
    assert sorted(r.target_id for r in reads) == [
        "py:backend/app/models.py#Cat.name",
        "py:backend/app/models.py#Dog.name",
    ]
    assert {r.confidence for r in reads} == {"candidate_set"}


def test_union_member_rename_collides_with_attribute_reader_and_other_member_stays_clear(tmp_path: Path) -> None:
    renamed = {"backend/app/models.py": "class Cat:\n    name: str = 'cat'\n\n\nclass Dog:\n    label: str = 'dog'\n"}
    # B edits the reader itself; a pre-existing read in code B left alone is A's own CI's (shared delta rule).
    # Same-line edit: the read keeps its key, only the enclosing function's body changes.
    edited_show = _UNION_SHOW.replace("    return p.name", "    return p.name or ''")
    touched_reader = {"backend/app/show.py": edited_show}
    hits = _pair_hits(
        tmp_path / "hit",
        {"backend/app/__init__.py": "", "backend/app/models.py": _UNION_MODELS, "backend/app/show.py": _UNION_SHOW},
        changed=renamed,
        consumer=touched_reader,
        changed_paths=["backend/app/models.py"],
        consumer_path="backend/app/show.py",
    )
    assert "py:backend/app/models.py#Dog.name" in [h.target for h in hits]

    # Negative control: the reader only ever sees `Cat`, so removing `Dog.name` must stay clear.
    cat_only_show = "from app.models import Cat\n\n\ndef show(p: Cat) -> str:\n    return p.name\n"
    clear = _pair_hits(
        tmp_path / "clear",
        {"backend/app/__init__.py": "", "backend/app/models.py": _UNION_MODELS, "backend/app/show.py": cat_only_show},
        changed=renamed,
        consumer={"backend/app/show.py": cat_only_show.replace("    return p.name", "    return p.name or ''")},
        changed_paths=["backend/app/models.py"],
        consumer_path="backend/app/show.py",
    )
    assert [h for h in clear if h.target == "py:backend/app/models.py#Dog.name"] == []


_DC_CFG = "from dataclasses import dataclass\n\n\n@dataclass\nclass Cfg:\n    retries: int = 3\n"
_DC_CFG_5 = _DC_CFG.replace("retries: int = 3", "retries: int = 5")
_DC_USE_OMIT = "from app.cfg import Cfg\n\n\ndef make() -> Cfg:\n    return Cfg()\n"
_DC_USE_EXPLICIT = "from app.cfg import Cfg\n\n\ndef make() -> Cfg:\n    return Cfg(retries=3)\n"


def test_dataclass_field_default_change_collides_with_omitted_constructor_only(tmp_path: Path) -> None:
    """Review gate 1, item 4: generated __init__ (dataclass) omitted args are field defaults."""
    base = {"backend/app/__init__.py": "", "backend/app/cfg.py": _DC_CFG}
    changed = {"backend/app/cfg.py": _DC_CFG_5}
    hits = _pair_hits(
        tmp_path / "omit",
        base,
        changed=changed,
        consumer={"backend/app/use.py": _DC_USE_OMIT},
        changed_paths=["backend/app/cfg.py"],
        consumer_path="backend/app/use.py",
    )
    assert [(h.kind, h.target) for h in hits] == [("default", "py:backend/app/cfg.py#Cfg")]

    clear = _pair_hits(
        tmp_path / "explicit",
        base,
        changed=changed,
        consumer={"backend/app/use.py": _DC_USE_EXPLICIT},
        changed_paths=["backend/app/cfg.py"],
        consumer_path="backend/app/use.py",
    )
    assert clear == []


_PLAIN_CLASS_FIELD_6 = (
    "class Plain:\n    retries: int = 6\n\n    def __init__(self, retries=3):\n        self.retries = retries\n"
)
_PLAIN_CLASS = _PLAIN_CLASS_FIELD_6.replace("retries: int = 6", "retries: int = 5")


def test_class_field_default_never_false_holds_against_init_parameter_default(tmp_path: Path) -> None:
    """Review gate 1, item 4: class `defaults` (field defaults) and __init__ defaults are separate namespaces."""
    base = {"backend/app/__init__.py": "", "backend/app/plain.py": _PLAIN_CLASS}
    hits = _pair_hits(
        tmp_path / "plain",
        base,
        changed={"backend/app/plain.py": _PLAIN_CLASS_FIELD_6},
        consumer={"backend/app/use.py": "from app.plain import Plain\n\n\ndef make():\n    return Plain()\n"},
        changed_paths=["backend/app/plain.py"],
        consumer_path="backend/app/use.py",
    )
    assert [h for h in hits if h.kind == "default"] == []


_DEP_FN = "def get_current_user() -> str:\n    return 'alice'\n"
_DEP_ALIAS = (
    "from typing import Annotated\n\nfrom fastapi import Depends\n\nfrom app.deps import get_current_user\n\n"
    "CurrentUser = Annotated[str, Depends(get_current_user)]\n"
)
_DEP_ROUTE_ALIAS = (
    "from app.types import CurrentUser\n\n\ndef me(current_user: CurrentUser) -> str:\n    return current_user\n"
)


def test_annotation_alias_of_depends_collides_with_dependency_body_change(tmp_path: Path) -> None:
    """Review gate 1, item 7: `current: CurrentUser` (alias of Annotated[..., Depends(f)]) calls f."""
    base = {
        "backend/app/__init__.py": "",
        "backend/app/deps.py": _DEP_FN,
        "backend/app/types.py": _DEP_ALIAS,
        "backend/app/routes.py": "def unrelated() -> int:\n    return 1\n",
    }
    hits = _pair_hits(
        tmp_path / "alias",
        base,
        changed={"backend/app/deps.py": _DEP_FN.replace("'alice'", "'bob'")},
        consumer={"backend/app/routes.py": _DEP_ROUTE_ALIAS},
        changed_paths=["backend/app/deps.py"],
        consumer_path="backend/app/routes.py",
    )
    assert [(h.kind, h.target) for h in hits] == [("behaviour", "py:backend/app/deps.py#get_current_user")]

    clear = _pair_hits(
        tmp_path / "alias-clear",
        base,
        changed={"backend/app/deps.py": _DEP_FN.replace("'alice'", "'bob'")},
        consumer={"backend/app/routes.py": "def unrelated() -> int:\n    return 2\n"},
        changed_paths=["backend/app/deps.py"],
        consumer_path="backend/app/routes.py",
    )
    assert clear == []


_DEP_CLASS = "class Deps:\n    def __init__(self, limit: int = 10) -> None:\n        self.limit = limit\n"
_DEP_CLASS_20 = _DEP_CLASS.replace("limit: int = 10", "limit: int = 20")


def test_depends_without_argument_constructs_the_annotated_class(tmp_path: Path) -> None:
    """Review gate 1, item 7: `x: Deps = Depends()` makes FastAPI construct Deps with its defaults."""
    base = {"backend/app/__init__.py": "", "backend/app/deps.py": _DEP_CLASS}
    route = (
        "from fastapi import Depends\n\nfrom app.deps import Deps\n\n\n"
        "def run(d: Deps = Depends()) -> int:\n    return d.limit\n"
    )
    hits = _pair_hits(
        tmp_path / "ctor",
        base,
        changed={"backend/app/deps.py": _DEP_CLASS_20},
        consumer={"backend/app/routes.py": route},
        changed_paths=["backend/app/deps.py"],
        consumer_path="backend/app/routes.py",
    )
    assert [(h.kind, h.target) for h in hits] == [("default", "py:backend/app/deps.py#Deps.__init__")]


_HTTP_QUERY_CLIENT = (
    "from fastapi.testclient import TestClient\n\n\n"
    "def test_read_item(client: TestClient) -> None:\n"
    '    item_id = "5"\n'
    '    client.get(f"/api/items/{item_id}?limit=1#top")\n'
)
_HTTP_UNKNOWN_RECEIVER = (
    "def load(session) -> object:\n"
    '    return session.get("/api/items/9")\n'
)
_HTTP_REQUEST_VERB = (
    "import httpx\n\n\n"
    "def load(item_id: str) -> object:\n"
    '    return httpx.request("GET", f"/api/items/{item_id}")\n'
)


def test_testclient_annotation_query_string_and_request_verb_read_the_route(tmp_path: Path) -> None:
    """Review gate 1, item 6: annotation receivers, `?query`/`#frag` stripped, `.request("GET", url)`."""
    root, fork_sha = _init_py_repo(tmp_path, _HTTP_BASE)
    _git(root, "checkout", "-b", "work/rename", fork_sha)
    head_rename = _commit_files(
        root,
        {_HTTP_ITEMS: _HTTP_BASE[_HTTP_ITEMS].replace('@router.get("/{item_id}")', '@router.get("/by-id/{item_id}")')},
        "rename item read route",
        1_700_000_100,
    )
    _git(root, "checkout", "-b", "work/client", fork_sha)
    head_client = _commit_files(
        root,
        {"backend/tests/test_items.py": _HTTP_QUERY_CLIENT, _HTTP_CLIENT: _HTTP_REQUEST_VERB},
        "client reads with query string and request verb",
        1_700_000_200,
    )
    _git(root, "checkout", "-b", "work/unknown", fork_sha)
    head_unknown = _commit_files(root, {_HTTP_CLIENT: _HTTP_UNKNOWN_RECEIVER}, "unknown receiver", 1_700_000_300)
    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork_graph = adapter.extract(root, fork_sha)
        graph_rename = adapter.extract(root, head_rename)
        graph_client = adapter.extract(root, head_client)
        graph_unknown = adapter.extract(root, head_unknown)

    reads = sorted(
        c.key_parts
        for path in ("backend/tests/test_items.py", _HTTP_CLIENT)
        for c in graph_client.files[path].contracts
        if c.kind == "route" and c.mode == "read"
    )
    # `item_id = "5"` is bound once, so the f-string reads `/api/items/5` (2026-12-22), still the `{item_id}` route.
    assert set(reads) == {("GET", "api", "items", "*"), ("GET", "api", "items", "5")}
    d_rename = compute_delta("work/rename", fork_graph, graph_rename, [_HTTP_ITEMS])
    d_client = compute_delta("work/client", fork_graph, graph_client, ["backend/tests/test_items.py", _HTTP_CLIENT])
    hits = compare_deltas("work/client", d_client, "work/rename", d_rename)
    assert [(h.kind, h.target) for h in hits] == [("contract", "route:http:app:GET/api/items/*")]
    # An unknown receiver with a URL-like first argument is a scoped dynamic route read, not silence.
    unc = [u.kind for u in graph_unknown.files[_HTTP_CLIENT].uncertainties]
    assert unc == ["dynamic_route_read"]


# A URL bound once to a local (2026-12-22): `url = f"..."` then `client.post(url, ...)` reads the route. A name that
# may carry another value (rebound, a parameter, shadowed in a nested scope, global) stays a scoped uncertainty.
_HTTP_BOUND_TEST = "backend/tests/test_bound.py"


def _bound_client(body: str) -> str:
    return (
        "from fastapi.testclient import TestClient\n\n"
        "from app.core.config import settings\n\n\n"
        f"def test_it(client: TestClient, other: str) -> None:\n{body}"
    )


_BOUND_URL = '    url = f"{settings.API_V1_STR}/items/"\n    client.post(url, json={})\n    client.post(url, json={})\n'
_BOUND_CHAIN = '    base = "/api/items"\n    url = base + "/7"\n    client.get(url)\n'


def _route_reads_and_uncertainties(tmp_path: Path, body: str) -> tuple[set[tuple[str, ...]], list[str]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    root, sha = _init_py_repo(tmp_path, {**_HTTP_BASE, _HTTP_BOUND_TEST: _bound_client(body)})
    with PythonAdapter(root) as adapter:
        facts = adapter.extract(root, sha).files[_HTTP_BOUND_TEST]
    reads = {c.key_parts for c in facts.contracts if c.kind == "route" and c.mode == "read"}
    return reads, [u.kind for u in facts.uncertainties]


def test_url_bound_once_to_a_local_reads_the_route(tmp_path: Path) -> None:
    assert _route_reads_and_uncertainties(tmp_path / "one", _BOUND_URL) == ({("POST", "api", "v1", "items")}, [])
    assert _route_reads_and_uncertainties(tmp_path / "chain", _BOUND_CHAIN) == ({("GET", "api", "items", "7")}, [])


@pytest.mark.parametrize(
    "why, body",
    [
        ("rebound", '    url = "/api/items/"\n    url = other\n    client.post(url)\n'),
        ("augmented", '    url = "/api/items/"\n    url += other\n    client.post(url)\n'),
        ("loop target", '    url = "/api/items/"\n    for url in [other]:\n        pass\n    client.post(url)\n'),
        ("parameter", "    client.post(other)\n"),
        ("nested scope", '    url = "/api/items/"\n    [client.post(url) for url in [other]]\n'),
        ("lambda", '    url = "/api/items/"\n    f = lambda url: client.post(url)\n    f(other)\n'),
        ("global", '    global url\n    url = "/api/items/"\n    client.post(url)\n'),
        ("walrus", '    url = "/api/items/"\n    if (url := other):\n        pass\n    client.post(url)\n'),
        ("deleted", '    url = "/api/items/"\n    del url\n    client.post(url)\n'),
    ],
)
def test_a_name_that_may_carry_another_url_stays_a_scoped_uncertainty(tmp_path: Path, why: str, body: str) -> None:
    reads, unc = _route_reads_and_uncertainties(tmp_path, body)
    assert "dynamic_route_read" in unc, why


@pytest.mark.parametrize(
    "why, body",
    [
        ("parameter shadows a module constant", '    url = API + "/7"\n    client.get(url)\n'),
        ("direct use of the shadowing parameter", '    client.get(API + "/7")\n'),
        (
            "local bound in both branches",
            '    if other:\n        BASE = "/api/other"\n    else:\n        BASE = "/api/third"\n'
            '    client.get(BASE + "/7")\n',
        ),
        ("f-string with a conversion", '    BASE2 = other\n    client.get(f"{BASE2!s}/7")\n'),
        (
            "nested function reads an enclosing rebound name",
            '    if other:\n        BASE = "/api/other"\n    else:\n        BASE = "/api/third"\n'
            "    def go() -> None:\n        client.get(BASE)\n    go()\n",
        ),
    ],
)
def test_a_name_the_function_binds_never_reads_the_module_constant(tmp_path: Path, why: str, body: str) -> None:
    """A name bound in the function (or an enclosing one) is not the module's constant of that name (2026-12-22
    review): its read is a scoped uncertainty, never the module value."""
    root, sha = _init_py_repo(
        tmp_path,
        {
            **_HTTP_BASE,
            _HTTP_BOUND_TEST: (
                "from fastapi.testclient import TestClient\n\n"
                'API = "/api/items"\nBASE = "/api/items"\nBASE2 = "/api/items"\n\n\n'
                f"def test_it(client: TestClient, other: str, API: str) -> None:\n{body}"
            ),
        },
    )
    with PythonAdapter(root) as adapter:
        facts = adapter.extract(root, sha).files[_HTTP_BOUND_TEST]
    reads = {c.key_parts for c in facts.contracts if c.kind == "route" and c.mode == "read"}
    assert ("GET", "api", "items", "7") not in reads and ("GET", "api", "items") not in reads, why
    # Never a `**` wildcard read either: a wildcard can meet an unrelated route (2026-12-22 review round 4).
    assert reads == set(), why
    assert "dynamic_route_read" in [u.kind for u in facts.uncertainties], why


@pytest.mark.parametrize(
    "why, module",
    [
        (
            "module-level loop rebinds an imported constant",
            "from app.constants import BASE\n\nfor BASE in ['/x', '/y']:\n    client.get(f'{BASE}/items/7')\n",
        ),
        (
            "module-level loop rebinds settings",
            "from app.core.config import settings\n\nfor settings in [None]:\n"
            "    client.get(f'{settings.API_V1_STR}/items/7')\n",
        ),
        ("module constant bound twice", "BASE = '/api'\nBASE = '/other'\nclient.get(BASE + '/items/7')\n"),
        (
            "a function writes the module name through global",
            "BASE = '/api'\n\n\ndef set_base() -> None:\n    global BASE\n    BASE = '/other'\n\n\n"
            "def f() -> None:\n    url = f'{BASE}/items/7'\n    client.get(url)\n",
        ),
        (
            "a star import may rebind the module name",
            "BASE = '/api'\nfrom app.star import *  # noqa\n\n\n"
            "def f() -> None:\n    url = f'{BASE}/items/7'\n    client.get(url)\n",
        ),
        (
            "a walrus in a module-level comprehension rebinds the module name",
            "BASE = '/api'\n_ = [(BASE := '/other') for _ in range(1)]\n\n\n"
            "def f() -> None:\n    url = f'{BASE}/items/7'\n    client.get(url)\n",
        ),
        (
            "client base from a parameter shadowing a module constant",
            "import httpx\n\nBASE = '/api'\n\n\ndef f(BASE: str) -> None:\n"
            "    c = httpx.Client(base_url=f'{BASE}')\n    c.get('/items/7')\n",
        ),
        (
            "client base from a local rebinding a module constant",
            "import httpx\n\nBASE = '/api'\n\n\ndef f(other: str) -> None:\n    BASE = other\n"
            "    c = httpx.Client(base_url=BASE)\n    c.get('/items/7')\n",
        ),
    ],
)
def test_a_rebound_module_name_never_reads_its_constant(tmp_path: Path, why: str, module: str) -> None:
    """Review round 2: module-level rebinding and the client constructor's base honour shadowing too."""
    head = "import httpx\n\nclient = httpx.Client()\n"
    star = {"backend/app/star.py": "BASE = '/other'\n"}
    root, sha = _init_py_repo(tmp_path, {**_HTTP_BASE, **star, _HTTP_BOUND_TEST: head + module})
    with PythonAdapter(root) as adapter:
        facts = adapter.extract(root, sha).files[_HTTP_BOUND_TEST]
    reads = {c.key_parts for c in facts.contracts if c.kind == "route" and c.mode == "read"}
    assert not reads & {("GET", "api", "items", "7"), ("GET", "api", "v1", "items", "7")}, (why, reads)
    assert not any("**" in r for r in reads), (why, reads)  # never a wildcard read (review round 4)


def test_a_bound_url_with_an_unknown_head_is_a_scoped_uncertainty_not_a_wildcard_read(tmp_path: Path) -> None:
    """Review round 3: through a bound local, an unreadable head is an uncertainty, never a `**` read."""
    root, sha = _init_py_repo(
        tmp_path,
        {
            **_HTTP_BASE,
            "backend/app/twice.py": "BASE = '/api'\nBASE = '/other'\n",
            _HTTP_BOUND_TEST: _bound_client(
                "    from app.twice import BASE\n    url = f'{BASE}/7'\n    client.get(url)\n"
            ),
        },
    )
    with PythonAdapter(root) as adapter:
        facts = adapter.extract(root, sha).files[_HTTP_BOUND_TEST]
    assert [c.key_parts for c in facts.contracts if c.kind == "route" and c.mode == "read"] == []
    assert [u.kind for u in facts.uncertainties] == ["dynamic_route_read"]


def test_a_star_import_never_turns_a_client_read_into_a_wildcard_that_meets_another_route(tmp_path: Path) -> None:
    """Review round 4: a client whose base may be rebound is a scoped uncertainty; it never holds against an
    unrelated route removal through a `**` read."""
    detail = (
        _HTTP_BASE[_HTTP_ITEMS]
        + '\n\n@router.get("/detail/{item_id}")\ndef detail(item_id: str) -> str:\n    return item_id\n'
    )
    base = {**_HTTP_BASE, _HTTP_ITEMS: detail, "backend/app/star.py": "OTHER = 1\n"}
    consumer = (
        "import httpx\n\nBASE = '/api/items'\nfrom app.star import *  # noqa\n\n\n"
        "def f() -> None:\n    c = httpx.Client(base_url=BASE)\n    c.get('/7')\n"
    )
    hits = _pair_hits(
        tmp_path,
        base,
        changed={_HTTP_ITEMS: _HTTP_BASE[_HTTP_ITEMS]},
        consumer={_HTTP_BOUND_TEST: consumer},
        changed_paths=[_HTTP_ITEMS],
        consumer_path=_HTTP_BOUND_TEST,
    )
    assert [h for h in hits if h.kind == "contract"] == []


def test_route_rename_meets_a_read_through_a_bound_url_and_not_another_route(tmp_path: Path) -> None:
    rename = {
        _HTTP_ITEMS: _HTTP_BASE[_HTTP_ITEMS].replace('@router.get("/{item_id}")', '@router.get("/by-id/{item_id}")')
    }
    hits = _pair_hits(
        tmp_path / "hit",
        _HTTP_BASE,
        changed=rename,
        consumer={_HTTP_BOUND_TEST: _bound_client(_BOUND_CHAIN)},
        changed_paths=[_HTTP_ITEMS],
        consumer_path=_HTTP_BOUND_TEST,
    )
    assert [(h.kind, h.target) for h in hits] == [("contract", "route:http:app:GET/api/items/*")]
    clear = _pair_hits(
        tmp_path / "clear",
        _HTTP_BASE,
        changed=rename,
        consumer={_HTTP_BOUND_TEST: _bound_client(_BOUND_CHAIN.replace("client.get(url)", "client.post(url)"))},
        changed_paths=[_HTTP_ITEMS],
        consumer_path=_HTTP_BOUND_TEST,
    )
    assert clear == []


def test_double_star_matches_any_run_of_segments_in_route_matching() -> None:
    """Review gate 1, item 6: `**` is zero-or-more segments; `*` is exactly one."""
    from rung.factory.delta import _route_parts_match

    route = ("GET", "api", "items", "*")
    assert _route_parts_match(route, ("GET", "**", "items", "*"))
    assert _route_parts_match(route, ("GET", "api", "**", "*"))
    assert _route_parts_match(route, ("GET", "**"))
    assert _route_parts_match(("GET", "files", "a", "b", "c"), ("GET", "files", "**"))
    assert _route_parts_match(("GET", "files", "**"), ("GET", "files"))
    assert _route_parts_match(route, ("GET", "api", "items", "*"))
    # Negative controls: a different verb, a different literal segment, and `*` is one segment only.
    assert not _route_parts_match(route, ("POST", "**"))
    assert not _route_parts_match(route, ("GET", "api", "users", "**"))
    assert not _route_parts_match(("GET", "api", "items"), ("GET", "api", "items", "*"))
    assert not _route_parts_match(("GET", "a", "b", "c"), ("GET", "a", "*"))


def test_path_converter_route_and_unresolved_prefix_read_use_double_star(tmp_path: Path) -> None:
    """Review gate 1, item 6: `{p:path}` in a route and an unresolved prefix in a client read both become `**`."""
    from rung.factory.adapters.python import _route_key_parts

    assert _route_key_parts("get", "/files/{p:path}") == ("GET", "files", "**")
    assert _route_key_parts("get", "/api/{x}") == ("GET", "api", "*")


_ENUM_STATUS = (
    "from enum import Enum\n\n\nclass Status(Enum):\n    ACTIVE = 'active'\n    INACTIVE = 'inactive'\n"
)
_ENUM_READER_ACTIVE = "from app.status import Status\n\n\ndef show() -> str:\n    return Status.ACTIVE.value\n"
_ENUM_READER_INACTIVE = "from app.status import Status\n\n\ndef show() -> str:\n    return Status.INACTIVE.value\n"


def test_enum_member_rename_collides_with_member_reader_and_other_member_stays_clear(tmp_path: Path) -> None:
    """Review gate 1, item 3: enum members and class constants are symbols; Pyright reaches them."""
    base = {"backend/app/__init__.py": "", "backend/app/status.py": _ENUM_STATUS}
    renamed = {"backend/app/status.py": _ENUM_STATUS.replace("ACTIVE = 'active'", "LIVE = 'active'")}
    hits = _pair_hits(
        tmp_path / "hit",
        {**base, "backend/app/reader.py": _ENUM_READER_ACTIVE},
        changed=renamed,
        consumer={"backend/app/reader.py": _ENUM_READER_ACTIVE.replace(".value", ".value or ''")},
        changed_paths=["backend/app/status.py"],
        consumer_path="backend/app/reader.py",
    )
    assert "py:backend/app/status.py#Status.ACTIVE" in [h.target for h in hits]
    clear = _pair_hits(
        tmp_path / "clear",
        {**base, "backend/app/reader.py": _ENUM_READER_INACTIVE},
        changed=renamed,
        consumer={"backend/app/reader.py": _ENUM_READER_INACTIVE.replace(".value", ".value or ''")},
        changed_paths=["backend/app/status.py"],
        consumer_path="backend/app/reader.py",
    )
    assert [h for h in clear if h.target == "py:backend/app/status.py#Status.ACTIVE"] == []


def test_tuple_unpacked_constant_and_type_alias_are_symbols(tmp_path: Path) -> None:
    base = {
        "backend/app/__init__.py": "",
        "backend/app/consts.py": "A, B = 1, 2\ntype Alias = list[int]\n",
        "backend/app/reader.py": (
            "from app.consts import B\nfrom app.consts import Alias\n\n\ndef f() -> int:\n    return B\n"
        ),
    }
    root, sha = _init_py_repo(tmp_path, base)
    with PythonAdapter(root) as adapter:
        graph = adapter.extract(root, sha)
    names = {s.id for s in graph.files["backend/app/consts.py"].symbols}
    assert {"py:backend/app/consts.py#A", "py:backend/app/consts.py#B", "py:backend/app/consts.py#Alias"} <= names
    reads = {r.target_id for r in graph.files["backend/app/reader.py"].references if r.kind == "read"}
    assert "py:backend/app/consts.py#B" in reads


def test_loop_variable_export_is_scoped_uncertainty_meeting_its_file(tmp_path: Path) -> None:
    """Review gate 1, item 3: a Pyright target no symbol covers is never silent; it is scoped to its file."""
    loops = "for IDX in range(3):\n    pass\n"
    reader = "from app.loops import IDX\n\n\ndef f() -> int:\n    return IDX\n"
    base = {"backend/app/__init__.py": "", "backend/app/loops.py": loops}
    root, sha = _init_py_repo(tmp_path, {**base, "backend/app/reader.py": reader})
    with PythonAdapter(root) as adapter:
        graph = adapter.extract(root, sha)
    uncs = [(u.kind, u.scope_symbol) for u in graph.files["backend/app/reader.py"].uncertainties]
    assert ("unmapped_pyright_target", "py:backend/app/loops.py#*") in uncs
    # The reader arrives on the consumer branch (so the uncertainty is new there); the producer edits loops.py.
    hits = _pair_hits(
        tmp_path / "meet",
        base,
        changed={"backend/app/loops.py": loops + "# touched\n"},
        consumer={"backend/app/reader.py": reader},
        changed_paths=["backend/app/loops.py"],
        consumer_path="backend/app/reader.py",
    )
    assert "uncertain" in [h.kind for h in hits]
    clear = _pair_hits(
        tmp_path / "clear",
        base,
        changed={"backend/app/other.py": "X = 1\n"},
        consumer={"backend/app/reader.py": reader},
        changed_paths=["backend/app/other.py"],
        consumer_path="backend/app/reader.py",
    )
    assert clear == []


def test_unparseable_non_null_definition_answer_raises_instead_of_reading_as_no_definition(tmp_path: Path) -> None:
    from rung.factory.adapters import AdapterUnavailable
    from rung.factory.adapters.pyright_lsp import PyrightSession, ScratchTree

    session = PyrightSession(tmp_path / "unused-langserver", ScratchTree(tmp_path / "repo", cache_root=tmp_path / "c"))
    assert session._targets_from_result(None) == []
    assert session._targets_from_result([]) == []
    with pytest.raises(AdapterUnavailable, match="no parseable location"):
        session._targets_from_result([{"unexpected": True}, "junk"])


# --- A required model field added vs keyword constructions (precision follow-up, Python replay seq 24) ---------

_ITEM_MODELS = (
    "from sqlmodel import Field, SQLModel\n\n\n"
    "class ItemBase(SQLModel):\n    title: str = Field(min_length=1)\n    description: str | None = None\n\n\n"
    "class ItemCreate(ItemBase):\n    pass\n\n\n"
    "class Item(ItemBase, table=True):\n    id: int | None = Field(default=None, primary_key=True)\n"
)
_ITEM_DESC = "    description: str | None = None\n"
_ITEM_REQUIRED = _ITEM_MODELS.replace(_ITEM_DESC, _ITEM_DESC + "    category: str = Field(min_length=1)\n")
_SQLM_IMPORT = "from sqlmodel import Field, SQLModel\n"
_PYD_IMPORT = (_SQLM_IMPORT, "from pydantic import model_validator\n" + _SQLM_IMPORT)


def _item_hits(tmp_path: Path, changed_models: str, consumer_src: str) -> list[tuple[str, str]]:
    hits = _pair_hits(
        tmp_path,
        {"backend/app/__init__.py": "", "backend/app/models.py": _ITEM_MODELS},
        changed={"backend/app/models.py": changed_models},
        consumer={"backend/app/seed.py": "from app.models import Item, ItemCreate\n\n\n" + consumer_src},
        changed_paths=["backend/app/models.py"],
        consumer_path="backend/app/seed.py",
    )
    return sorted((h.kind, h.target) for h in hits)


def test_required_field_added_to_a_base_meets_new_keyword_constructions(tmp_path: Path) -> None:
    src = "def seed() -> ItemCreate:\n    return ItemCreate(title='a', description='b')\n"
    assert ("interface", "py:backend/app/models.py#ItemBase") in _item_hits(tmp_path, _ITEM_REQUIRED, src)


def test_required_field_negative_controls(tmp_path: Path) -> None:
    keyword = "def seed() -> ItemCreate:\n    return ItemCreate(title='a', description='b')\n"
    # An optional field added: constructions are unaffected.
    optional = _ITEM_MODELS.replace(_ITEM_DESC, _ITEM_DESC + "    category: str | None = None\n")
    assert _item_hits(tmp_path / "optional", optional, keyword) == []
    # A `**` spread may carry the field: not certain.
    spread = "def seed(data: dict) -> ItemCreate:\n    return ItemCreate(**data)\n"
    assert _item_hits(tmp_path / "spread", _ITEM_REQUIRED, spread) == []
    # A SQLModel table model does not validate on construction: not certain.
    table = "def seed() -> Item:\n    return Item(title='a')\n"
    assert _item_hits(tmp_path / "table", _ITEM_REQUIRED, table) == []
    # A before-validator may fill the field: not certain.
    validated = _ITEM_REQUIRED.replace(
        "class ItemCreate(ItemBase):\n    pass\n",
        "class ItemCreate(ItemBase):\n    @model_validator(mode='before')\n    @classmethod\n"
        "    def fill(cls, v: dict) -> dict:\n        return {'category': 'x', **v}\n",
    ).replace(*_PYD_IMPORT)
    base_validated = _ITEM_MODELS.replace(
        "class ItemCreate(ItemBase):\n    pass\n",
        "class ItemCreate(ItemBase):\n    @model_validator(mode='before')\n    @classmethod\n"
        "    def fill(cls, v: dict) -> dict:\n        return v\n",
    ).replace(*_PYD_IMPORT)
    hits = _pair_hits(
        tmp_path / "validated",
        {"backend/app/__init__.py": "", "backend/app/models.py": base_validated},
        changed={"backend/app/models.py": validated},
        consumer={"backend/app/seed.py": "from app.models import ItemCreate\n\n\n" + keyword},
        changed_paths=["backend/app/models.py"],
        consumer_path="backend/app/seed.py",
    )
    assert [h for h in hits if h.target == "py:backend/app/models.py#ItemBase"] == []


def test_required_field_review_false_hold_controls(tmp_path: Path) -> None:
    """Review gate 1: each of these runs fine after the merge, so none may hold on the required field."""
    target = "py:backend/app/models.py#ItemBase"

    def held(name: str, base_models: str, changed_models: str, consumer: str) -> bool:
        hits = _pair_hits(
            tmp_path / name,
            {"backend/app/__init__.py": "", "backend/app/models.py": base_models},
            changed={"backend/app/models.py": changed_models},
            consumer={"backend/app/seed.py": "from app.models import *  # noqa: F403\n\n\n" + consumer},
            changed_paths=["backend/app/models.py"],
            consumer_path="backend/app/seed.py",
        )
        return any(h.target == target and "required field" in h.detail for h in hits)

    # B already passes the field (pydantic ignores unknown keywords in B's own tree).
    assert not held("passes", _ITEM_MODELS, _ITEM_REQUIRED, "x = ItemCreate(title='a', category='c')\n")
    # A subclass gives the field a default.
    shadow = _ITEM_MODELS.replace("class ItemCreate(ItemBase):\n    pass\n",
                                  "class ItemCreate(ItemBase):\n    category: str = 'x'\n")
    assert not held("shadow", shadow, shadow.replace(_ITEM_DESC, _ITEM_DESC + "    category: str\n", 1),
                    "x = ItemCreate(title='a')\n")
    # A private attribute is not a field.
    assert not held("private", _ITEM_MODELS, _ITEM_MODELS.replace(_ITEM_DESC, _ITEM_DESC + "    _secret: str\n"),
                    "x = ItemCreate(title='a')\n")
    # A fills the new field itself (a before-validator added beside it).
    fills = _ITEM_REQUIRED.replace(
        "class ItemCreate(ItemBase):\n    pass\n",
        "class ItemCreate(ItemBase):\n    @model_validator(mode='before')\n    @classmethod\n"
        "    def fill(cls, v: dict) -> dict:\n        return {'category': 'x', **v}\n",
    ).replace(*_PYD_IMPORT)
    assert not held("fills", _ITEM_MODELS, fills, "x = ItemCreate(title='a')\n")
    # Settings read fields from the environment.
    settings = "from pydantic_settings import BaseSettings\n\n\nclass ItemBase(BaseSettings):\n    title: str = 't'\n"
    assert not held("settings", settings, settings + "    category: str\n", "x = ItemBase(title='a')\n")
    # A dataclass without a generated __init__.
    dc = "from dataclasses import dataclass\n\n\n@dataclass(init=False)\nclass ItemBase:\n    title: str = 't'\n"
    assert not held("dc-noinit", dc, dc + "    category: str = ''\n    other: int\n", "x = ItemBase()\n")
    # Positive control in the same harness: a dataclass with a generated __init__.
    dc_init = dc.replace("@dataclass(init=False)", "@dataclass")
    assert held("dc-init", dc_init, dc_init + "    category: str\n", "x = ItemBase(title='a')\n")


def test_warm_incremental_python_extraction_matches_cold_extraction_exactly(tmp_path: Path) -> None:
    base = {
        "pyproject.toml": '[project]\nname = "demo"\n',
        "app/__init__.py": "",
        "app/models.py": "class Item:\n    def __init__(self, title: str) -> None:\n        self.title = title\n",
        "app/service.py": (
            "from app.models import Item\n\n"
            "def make_item(title: str = 'x') -> Item:\n"
            "    return Item(title)\n"
        ),
        "app/unrelated.py": "def helper(n: int) -> int:\n    return n + 1\n",
    }
    root, base_sha = _init_py_repo(tmp_path, base)
    _git(root, "checkout", "-b", "work/consumer", base_sha)
    sha_consumer = _commit_files(
        root,
        {"app/consumer.py": "from app.service import make_item\n\ndef run() -> str:\n    return make_item().title\n"},
        "add consumer",
        1_700_000_100,
    )
    _git(root, "checkout", "-b", "work/edit-models", base_sha)
    sha_models = _commit_files(
        root,
        {
            "app/models.py": (
                "class Item:\n    def __init__(self, title: str, tag: str = '') -> None:\n"
                "        self.title = title\n        self.tag = tag\n"
            )
        },
        "edit models",
        1_700_000_200,
    )
    _git(root, "checkout", "main")

    with PythonAdapter(root) as warm:
        warm_graphs = {sha_val: warm.extract(root, sha_val) for sha_val in (base_sha, sha_consumer, sha_models)}

    for sha_val, warm_g in warm_graphs.items():
        with PythonAdapter(root) as cold:
            cold_g = cold.extract(root, sha_val)
        assert warm_g == cold_g, f"warm incremental Python graph drifted from cold graph for {sha_val[:12]}"


def test_a_mount_prefix_made_unreadable_is_scoped_in_the_mounting_file_not_a_route_removal(tmp_path: Path) -> None:
    """Re-review N-a (2026-12-18): when a branch makes `include_router(..., prefix=...)` unreadable in main.py, the
    mounted routes' copies vanish from main.py's facts, but the uncertainty landed only in the route's own file (not
    changed), so a client reading the route got a certain `contract` hold. The include edge's own file now carries an
    `unresolved_include_router` uncertainty, which hides its route defines (delta's `_DEFINE_OPACITY`): uncertain,
    not held. A router really unmounted (main.py still readable) still holds."""
    main_path = "backend/app/main.py"
    base_main = _BASE_FASTAPI_FILES[main_path]
    root, fork_sha = _init_py_repo(tmp_path, _BASE_FASTAPI_FILES)
    _git(root, "checkout", "-b", "work/dark", fork_sha)
    head_dark = _commit_files(
        root,
        {main_path: base_main.replace(
            "app.include_router(api_router, prefix=settings.API_V1_STR)\n",
            "def api_prefix() -> str:\n    import os\n"
            "    return os.environ.get('API_PREFIX', settings.API_V1_STR)\n\n\n"
            "app.include_router(api_router, prefix=api_prefix())\n")},
        "mount prefix from the environment",
        1_700_000_100,
    )
    _git(root, "checkout", "-b", "work/unmount", fork_sha)
    head_unmount = _commit_files(
        root,
        {main_path: base_main.replace("app.include_router(api_router, prefix=settings.API_V1_STR)\n", "")},
        "unmount the API router",
        1_700_000_150,
    )
    client_path = "backend/app/clients/items_client.py"
    _git(root, "checkout", "-b", "work/client", fork_sha)
    head_client = _commit_files(
        root,
        {client_path: "import httpx\n\n\ndef list_items() -> object:\n"
                      "    return httpx.get('http://localhost/api/v1/items/').json()\n"},
        "a client of GET /api/v1/items/",
        1_700_000_200,
    )
    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork = adapter.extract(root, fork_sha)
        dark = adapter.extract(root, head_dark)
        unmount = adapter.extract(root, head_unmount)
        client = adapter.extract(root, head_client)
    assert any(c.kind == "route" and c.mode == "read" for c in client.files[client_path].contracts)
    assert any(u.kind == "unresolved_include_router" and u.scope_file == main_path
               for u in dark.files[main_path].uncertainties)
    d_client = compute_delta("work/client", fork, client, [client_path])
    d_dark = compute_delta("work/dark", fork, dark, [main_path])
    d_unmount = compute_delta("work/unmount", fork, unmount, [main_path])
    dark_kinds = {h.kind for h in compare_deltas("work/client", d_client, "work/dark", d_dark)}
    assert "contract" not in dark_kinds and "uncertain" in dark_kinds
    assert "contract" in {h.kind for h in compare_deltas("work/client", d_client, "work/unmount", d_unmount)}


def test_a_prefix_made_unreadable_in_its_config_file_and_an_already_dark_prefix_baseline(tmp_path: Path) -> None:
    """Review of #88 (c1): route copies also live in the prefix expression's own files (config.py for
    `settings.API_V1_STR`). A branch that only edits config.py so the prefix stops evaluating makes the copies vanish
    there: the uncertainty must be in config.py too, or the client gets a certain hold. Baseline control: a prefix that
    was already dark at the fork adds no new uncertainty when a branch edits main.py for something else."""
    config_path, main_path = "backend/app/core/config.py", "backend/app/main.py"
    base_config, base_main = _BASE_FASTAPI_FILES[config_path], _BASE_FASTAPI_FILES[main_path]
    dark_config = base_config.replace(
        "from pydantic_settings import BaseSettings\n",
        "import os\n\nfrom pydantic_settings import BaseSettings\n",
    ).replace('    API_V1_STR: str = "/api/v1"\n', '    API_V1_STR: str = os.environ.get("API_V1", "/api/v1")\n')
    root, fork_sha = _init_py_repo(tmp_path, _BASE_FASTAPI_FILES)
    _git(root, "checkout", "-b", "work/dark-config", fork_sha)
    head_dark = _commit_files(root, {config_path: dark_config}, "prefix from the environment", 1_700_000_100)
    client_path = "backend/app/clients/items_client.py"
    _git(root, "checkout", "-b", "work/client", fork_sha)
    head_client = _commit_files(
        root,
        {client_path: "import httpx\n\n\ndef list_items() -> object:\n"
                      "    return httpx.get('http://localhost/api/v1/items/').json()\n"},
        "a client of GET /api/v1/items/",
        1_700_000_200,
    )
    # Baseline: the fork already has the dark prefix; a branch then edits main.py's title only.
    _git(root, "checkout", "-b", "work/dark-base", fork_sha)
    dark_base = _commit_files(root, {config_path: dark_config}, "dark prefix on the base", 1_700_000_300)
    _git(root, "checkout", "-b", "work/title", dark_base)
    head_title = _commit_files(root, {main_path: base_main.replace("title=settings.PROJECT_NAME",
                                                                   'title="Shop"')}, "title", 1_700_000_400)
    _git(root, "checkout", "main")
    with PythonAdapter(root) as adapter:
        fork, dark, client = adapter.extract(root, fork_sha), adapter.extract(root, head_dark), adapter.extract(
            root, head_client)
        base2, title = adapter.extract(root, dark_base), adapter.extract(root, head_title)
    assert any(u.kind == "unresolved_include_router" and u.scope_file == config_path
               for u in dark.files[config_path].uncertainties)
    d_client = compute_delta("work/client", fork, client, [client_path])
    d_dark = compute_delta("work/dark-config", fork, dark, [config_path])
    kinds = {h.kind for h in compare_deltas("work/client", d_client, "work/dark-config", d_dark)}
    assert "contract" not in kinds and "uncertain" in kinds
    d_title = compute_delta("work/title", base2, title, [main_path])
    assert not any(u.kind == "unresolved_include_router" for u in d_title.new_uncertainties)


def test_route_defines_name_the_handler_that_answers_them(tmp_path: Path) -> None:
    # HANDOFF 2026-12-23 (route behaviour): the decorated function answers the route, in every file that carries
    # the define (the routes file and each file on its mount chain).
    root, fork_sha = _init_py_repo(tmp_path, _BASE_FASTAPI_FILES)
    with PythonAdapter(root) as adapter:
        graph = adapter.extract(root, fork_sha)
    handlers = {
        (path, c.key_parts): c.handlers
        for path, ff in graph.files.items()
        for c in ff.contracts
        if c.kind == "route" and c.mode == "define"
    }
    items = {k: v for k, v in handlers.items() if k[1] == ("GET", "api", "v1", "items")}
    assert items
    assert set(items.values()) == {("py:backend/app/api/routes/items.py#read_items",)}
