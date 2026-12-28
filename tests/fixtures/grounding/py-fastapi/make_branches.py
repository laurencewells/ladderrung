"""Create deterministic grounding branches on top of the py-fastapi base commit (`f530110b`)."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

EXPECTED_BASE_SHA = "f530110bebe9ca825e40a3911cefbf1b532425d2"

_REPO_LOCATING_GIT_VARS = frozenset(
    {
        "GIT_DIR",
        "GIT_COMMON_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_QUARANTINE_PATH",
        "GIT_NAMESPACE",
        "GIT_PREFIX",
        "GIT_IMPLICIT_WORK_TREE",
        "GIT_SHALLOW_FILE",
        "GIT_GRAFT_FILE",
        "GIT_REPLACE_REF_BASE",
    }
)

_WITNESS_PRELUDE = '''from __future__ import annotations

import os
import uuid
from collections.abc import Generator
from typing import Any

from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine


def _bootstrap_sqlite_app() -> tuple[Any, Any, type[Session]]:
    os.environ.setdefault("FASTAPI_ENV", "development")
    os.environ.setdefault("SECRET_KEY", "grounding-witness-secret-key-32bytes")
    os.environ.setdefault("PROJECT_NAME", "Grounding Witness App")
    os.environ.setdefault("DATABASE_URL", "postgresql://localhost:5432/app")  # placeholder, unused: SQLite override
    os.environ.setdefault("FIRST_SUPERUSER", "admin@example.com")
    os.environ.setdefault("FIRST_SUPERUSER_PASSWORD", "witnesspassword123")

    from app.api.deps import get_db
    from app.core.db import init_db
    from app.main import app
    from app.models import User

    class _SQLiteSession(Session):
        def get(self, entity: Any, ident: Any, **kwargs: Any) -> Any:
            if entity is User and isinstance(ident, str):
                ident = uuid.UUID(ident)
            return super().get(entity, ident, **kwargs)

    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(engine)
    with _SQLiteSession(engine) as session:
        init_db(session)

    def _override_get_db() -> Generator[Session]:
        with _SQLiteSession(engine) as session:
            yield session

    app.dependency_overrides[get_db] = _override_get_db
    return app, engine, _SQLiteSession


def _superuser_headers(client: TestClient) -> dict[str, str]:
    resp = client.post(
        "/api/v1/login/access-token",
        data={
            "username": os.environ["FIRST_SUPERUSER"],
            "password": os.environ["FIRST_SUPERUSER_PASSWORD"],
        },
    )
    assert resp.status_code == 200, resp.text
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}
'''


def _git_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _REPO_LOCATING_GIT_VARS}
    env.update(
        {
            "GIT_AUTHOR_NAME": "rung",
            "GIT_AUTHOR_EMAIL": "rung@example.invalid",
            "GIT_COMMITTER_NAME": "rung",
            "GIT_COMMITTER_EMAIL": "rung@example.invalid",
        }
    )
    if extra:
        env.update(extra)
    return env


def _git(root: Path, *args: str, extra_env: dict[str, str] | None = None) -> str:
    proc = subprocess.run(
        ["git", "-C", str(root), "-c", "core.autocrlf=false", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=_git_env(extra_env),
        check=True,
    )
    return proc.stdout.strip()


def _edit(root: Path, rel: str, old: str, new: str, count: int = 1) -> None:
    path = root / rel
    content = path.read_text(encoding="utf-8")
    found = content.count(old)
    if found != count:
        raise AssertionError(f"{rel}: expected {count} occurrence(s) of snippet, found {found}: {old!r}")
    path.write_text(content.replace(old, new), encoding="utf-8", newline="\n")


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


BranchBuilder = Callable[[Path], None]
_BRANCH_BUILDERS: list[tuple[str, str, BranchBuilder]] = []


def branch(name: str, summary: str) -> Callable[[BranchBuilder], BranchBuilder]:
    def _deco(fn: BranchBuilder) -> BranchBuilder:
        _BRANCH_BUILDERS.append((name, summary, fn))
        return fn

    return _deco


# Order matters: every definer (`*-def`) is committed strictly before its consumers (`*-use`)
# so deterministic commit timestamps always prefer landing the definer first.


@branch("work/default-def", "Default: read_items limit default 100 -> 10")
def _default_def(root: Path) -> None:
    _edit(
        root,
        "backend/app/api/routes/items.py",
        "    session: SessionDep, current_user: CurrentUser, skip: int = 0, limit: int = 100\n",
        "    session: SessionDep, current_user: CurrentUser, skip: int = 0, limit: int = 10\n",
    )


@branch("work/default-use", "Default consumer: /items/summary/count omits limit; expects 15 of 15")
def _default_use(root: Path) -> None:
    _edit(
        root,
        "backend/app/api/routes/items.py",
        '    return Message(message="Item deleted successfully")\n',
        '    return Message(message="Item deleted successfully")\n\n\n'
        '@router.get("/summary/count", response_model=int)\n'
        "def read_item_count(session: SessionDep, current_user: CurrentUser) -> int:\n"
        "    return len(read_items(session=session, current_user=current_user).data)\n",
    )
    _write(
        root,
        "backend/tests_witness/test_default_use.py",
        _WITNESS_PRELUDE
        + """

def test_item_summary_count_uses_default_page_size() -> None:
    app, _engine, _session_cls = _bootstrap_sqlite_app()
    try:
        with TestClient(app) as client:
            headers = _superuser_headers(client)
            for idx in range(15):
                created = client.post(
                    "/api/v1/items/",
                    headers=headers,
                    json={"title": f"Item {idx}", "description": f"desc {idx}"},
                )
                assert created.status_code == 200, created.text
            summary = client.get("/api/v1/items/summary/count", headers=headers)
            assert summary.status_code == 200, summary.text
            assert summary.json() == 15
    finally:
        app.dependency_overrides.clear()
""",
    )


@branch("work/explicit-arg", "Control explicit arg: count_items_explicit passes limit=100 explicitly")
def _explicit_arg(root: Path) -> None:
    _write(
        root,
        "backend/app/item_queries.py",
        """from __future__ import annotations

from sqlmodel import Session

from app.api.routes.items import read_items
from app.models import User


def count_items_explicit(session: Session, current_user: User) -> int:
    return len(read_items(session=session, current_user=current_user, limit=100).data)
""",
    )
    _write(
        root,
        "backend/tests_witness/test_explicit_arg.py",
        _WITNESS_PRELUDE
        + """

def test_explicit_limit_returns_all_fifteen_items() -> None:
    app, engine, session_cls = _bootstrap_sqlite_app()
    from sqlmodel import select

    from app.item_queries import count_items_explicit
    from app.models import User

    try:
        with TestClient(app) as client:
            headers = _superuser_headers(client)
            for idx in range(15):
                created = client.post(
                    "/api/v1/items/",
                    headers=headers,
                    json={"title": f"Explicit {idx}", "description": "explicit"},
                )
                assert created.status_code == 200, created.text
            me_resp = client.get("/api/v1/users/me", headers=headers)
            assert me_resp.status_code == 200, me_resp.text
            with session_cls(engine) as session:
                user = session.exec(select(User).where(User.email == me_resp.json()["email"])).one()
                assert count_items_explicit(session=session, current_user=user) == 15
    finally:
        app.dependency_overrides.clear()
""",
    )


@branch("work/iface-def", "Interface: crud.create_item renames keyword param owner_id -> creator_id")
def _iface_def(root: Path) -> None:
    _edit(
        root,
        "backend/app/crud.py",
        "def create_item(*, session: Session, item_in: ItemCreate, owner_id: uuid.UUID) -> Item:\n"
        '    db_item = Item.model_validate(item_in, update={"owner_id": owner_id})\n',
        "def create_item(*, session: Session, item_in: ItemCreate, creator_id: uuid.UUID) -> Item:\n"
        '    db_item = Item.model_validate(item_in, update={"owner_id": creator_id})\n',
    )


@branch("work/iface-use", "Interface consumer: seed_item calls crud.create_item(..., owner_id=...)")
def _iface_use(root: Path) -> None:
    _write(
        root,
        "backend/app/item_seeder.py",
        """from __future__ import annotations

import uuid

from sqlmodel import Session

from app import crud
from app.models import Item, ItemCreate


def seed_item(session: Session, owner_id: uuid.UUID, title: str) -> Item:
    return crud.create_item(
        session=session,
        item_in=ItemCreate(title=title, description="Seeded item"),
        owner_id=owner_id,
    )
""",
    )
    _write(
        root,
        "backend/tests_witness/test_iface_use.py",
        _WITNESS_PRELUDE
        + """

def test_seed_item_persists_item_for_current_user() -> None:
    app, engine, session_cls = _bootstrap_sqlite_app()
    from app.item_seeder import seed_item

    try:
        with TestClient(app) as client:
            headers = _superuser_headers(client)
            me_resp = client.get("/api/v1/users/me", headers=headers)
            assert me_resp.status_code == 200, me_resp.text
            owner_id = uuid.UUID(me_resp.json()["id"])
            with session_cls(engine) as session:
                created = seed_item(session=session, owner_id=owner_id, title="Seeded Title")
                assert created.title == "Seeded Title"
            listing = client.get("/api/v1/items/", headers=headers)
            assert listing.status_code == 200, listing.text
            assert [it["title"] for it in listing.json()["data"]] == ["Seeded Title"]
    finally:
        app.dependency_overrides.clear()
""",
    )


@branch("work/reqfield-def", "Required model field: ItemBase adds required category field")
def _reqfield_def(root: Path) -> None:
    _edit(
        root,
        "backend/app/models.py",
        "class ItemBase(SQLModel):\n"
        "    title: str = Field(min_length=1, max_length=255)\n"
        "    description: str | None = Field(default=None, max_length=255)\n",
        "class ItemBase(SQLModel):\n"
        "    title: str = Field(min_length=1, max_length=255)\n"
        "    description: str | None = Field(default=None, max_length=255)\n"
        "    category: str = Field(min_length=1, max_length=64)\n",
    )


@branch(
    "work/reqfield-use",
    "Required field consumer: constructs ItemCreate(title=..., description=...) without category",
)
def _reqfield_use(root: Path) -> None:
    _write(
        root,
        "backend/app/item_templates.py",
        """from __future__ import annotations

from app.models import ItemCreate


def build_starter_item() -> ItemCreate:
    return ItemCreate(title="Starter Item", description="Initial item")
""",
    )
    _write(
        root,
        "backend/tests_witness/test_reqfield_use.py",
        _WITNESS_PRELUDE
        + """

def test_starter_item_posts_cleanly() -> None:
    app, _engine, _session_cls = _bootstrap_sqlite_app()
    from app.item_templates import build_starter_item

    try:
        with TestClient(app) as client:
            headers = _superuser_headers(client)
            payload = build_starter_item().model_dump()
            created = client.post("/api/v1/items/", headers=headers, json=payload)
            assert created.status_code == 200, created.text
            assert created.json()["title"] == "Starter Item"
    finally:
        app.dependency_overrides.clear()
""",
    )


@branch("work/wire-def", "Wire contract: ItemPublic.description serialization_alias='summary'")
def _wire_def(root: Path) -> None:
    _edit(
        root,
        "backend/app/models.py",
        "from pydantic import EmailStr\n",
        "from pydantic import EmailStr\nfrom pydantic import Field as PydanticField\n",
    )
    _edit(
        root,
        "backend/app/models.py",
        "class ItemPublic(ItemBase):\n",
        'class ItemPublic(ItemBase):\n'
        '    description: str | None = PydanticField(default=None, serialization_alias="summary")\n',
    )


@branch("work/wire-use", "Wire consumer: reads model_dump(by_alias=True)['data'][i]['description']")
def _wire_use(root: Path) -> None:
    _write(
        root,
        "backend/app/item_wire.py",
        """from __future__ import annotations

from sqlmodel import Session

from app.api.routes.items import read_items
from app.models import User


def collect_item_descriptions(session: Session, current_user: User) -> list[str]:
    result = read_items(session=session, current_user=current_user, limit=100)
    return [
        str(entry["description"] or "")
        for entry in result.model_dump(by_alias=True)["data"]
    ]
""",
    )
    _write(
        root,
        "backend/tests_witness/test_wire_use.py",
        _WITNESS_PRELUDE
        + """

def test_collect_item_descriptions_reads_description_wire_key() -> None:
    app, engine, session_cls = _bootstrap_sqlite_app()
    from sqlmodel import select

    from app.item_wire import collect_item_descriptions
    from app.models import User

    try:
        with TestClient(app) as client:
            headers = _superuser_headers(client)
            created = client.post(
                "/api/v1/items/",
                headers=headers,
                json={"title": "Wire Item", "description": "Wire payload"},
            )
            assert created.status_code == 200, created.text
            me_resp = client.get("/api/v1/users/me", headers=headers)
            assert me_resp.status_code == 200, me_resp.text
            with session_cls(engine) as session:
                user = session.exec(select(User).where(User.email == me_resp.json()["email"])).one()
                assert collect_item_descriptions(session=session, current_user=user) == ["Wire payload"]
    finally:
        app.dependency_overrides.clear()
""",
    )


@branch("work/route-def", "Route contract: move POST /api/v1/login/test-token -> /api/v1/login/verify-token")
def _route_def(root: Path) -> None:
    _edit(
        root,
        "backend/app/api/routes/login.py",
        '@router.post("/login/test-token", response_model=UserPublic)\n',
        '@router.post("/login/verify-token", response_model=UserPublic)\n',
    )


@branch("work/route-use", "Route consumer: calls POST /api/v1/login/test-token")
def _route_use(root: Path) -> None:
    _write(
        root,
        "backend/tests_witness/test_route_use.py",
        _WITNESS_PRELUDE
        + """

def test_login_test_token_endpoint_returns_current_user() -> None:
    app, _engine, _session_cls = _bootstrap_sqlite_app()
    try:
        with TestClient(app) as client:
            headers = _superuser_headers(client)
            resp = client.post("/api/v1/login/test-token", headers=headers)
            assert resp.status_code == 200, resp.text
            assert resp.json()["email"] == os.environ["FIRST_SUPERUSER"]
    finally:
        app.dependency_overrides.clear()
""",
    )


@branch("work/behav-def", "Behaviour: generate_password_reset_token lowercases sub claim")
def _behav_def(root: Path) -> None:
    _edit(
        root,
        "backend/app/utils.py",
        '        {"exp": exp, "nbf": now, "sub": email},\n',
        '        {"exp": exp, "nbf": now, "sub": email.lower()},\n',
    )


@branch("work/behav-use", "Behaviour direct consumer: resets password for mixed-case email via direct token call")
def _behav_use(root: Path) -> None:
    _write(
        root,
        "backend/tests_witness/test_behav_use.py",
        _WITNESS_PRELUDE
        + """

def test_password_reset_token_preserves_mixed_case_subject() -> None:
    app, _engine, _session_cls = _bootstrap_sqlite_app()
    from app.utils import generate_password_reset_token

    try:
        with TestClient(app) as client:
            email = "Alice.Mixed@example.com"
            signup = client.post(
                "/api/v1/users/signup",
                json={"email": email, "password": "oldpassword123", "full_name": "Alice"},
            )
            assert signup.status_code == 200, signup.text
            token = generate_password_reset_token(email=email)
            reset = client.post(
                "/api/v1/reset-password/",
                json={"token": token, "new_password": "newpassword123"},
            )
            assert reset.status_code == 200, reset.text
    finally:
        app.dependency_overrides.clear()
""",
    )


@branch(
    "work/indirect-use",
    "Behaviour indirect consumer: calls recover_password_html_content which calls generate_password_reset_token",
)
def _indirect_use(root: Path) -> None:
    _write(
        root,
        "backend/tests_witness/test_indirect_use.py",
        _WITNESS_PRELUDE
        + """

def test_password_recovery_html_flow_resets_mixed_case_user() -> None:
    import re

    app, engine, session_cls = _bootstrap_sqlite_app()
    from app.api.routes.login import recover_password_html_content

    try:
        with TestClient(app) as client:
            email = "Bob.Mixed@example.com"
            signup = client.post(
                "/api/v1/users/signup",
                json={"email": email, "password": "oldpassword123", "full_name": "Bob"},
            )
            assert signup.status_code == 200, signup.text
            with session_cls(engine) as session:
                html_resp = recover_password_html_content(email=email, session=session)
            body = bytes(html_resp.body).decode("utf-8")
            match = re.search(r"reset-password\\?token=([^\\"<\\s]+)", body)
            assert match is not None, body
            token = match.group(1)
            reset = client.post(
                "/api/v1/reset-password/",
                json={"token": token, "new_password": "newpassword123"},
            )
            assert reset.status_code == 200, reset.text
    finally:
        app.dependency_overrides.clear()
""",
    )


@branch("work/uncertain-use", "Scoped uncertainty: dynamic getattr(app.utils, fn_name) calling reset token helper")
def _uncertain_use(root: Path) -> None:
    _write(
        root,
        "backend/tests_witness/test_uncertain_use.py",
        _WITNESS_PRELUDE
        + """

def test_dynamic_password_reset_token_lookup() -> None:
    app, _engine, _session_cls = _bootstrap_sqlite_app()
    import app.utils as utils_mod

    try:
        with TestClient(app) as client:
            email = "Carol.Mixed@example.com"
            signup = client.post(
                "/api/v1/users/signup",
                json={"email": email, "password": "oldpassword123", "full_name": "Carol"},
            )
            assert signup.status_code == 200, signup.text
            fn_name = "_".join(("generate", "password", "reset", "token"))
            token = getattr(utils_mod, fn_name)(email=email)
            reset = client.post(
                "/api/v1/reset-password/",
                json={"token": token, "new_password": "newpassword123"},
            )
            assert reset.status_code == 200, reset.text
    finally:
        app.dependency_overrides.clear()
""",
    )


@branch("work/additive-def", "Additive optional: adds optional nickname field to UserBase")
def _additive_def(root: Path) -> None:
    _edit(
        root,
        "backend/app/models.py",
        "    is_superuser: bool = False\n"
        "    full_name: str | None = Field(default=None, max_length=255)\n",
        "    is_superuser: bool = False\n"
        "    full_name: str | None = Field(default=None, max_length=255)\n"
        "    nickname: str | None = Field(default=None, max_length=64)\n",
    )


@branch("work/additive-use", "Control additive optional: constructs UserCreate and reads existing UserPublic fields")
def _additive_use(root: Path) -> None:
    _write(
        root,
        "backend/tests_witness/test_additive_use.py",
        _WITNESS_PRELUDE
        + """

def test_user_create_and_public_profile_ignore_new_optional_field() -> None:
    app, engine, session_cls = _bootstrap_sqlite_app()
    from app import crud
    from app.models import UserCreate

    try:
        with session_cls(engine) as session:
            user_in = UserCreate(
                email="additive@example.com",
                password="password1234",
                full_name="Additive User",
            )
            crud.create_user(session=session, user_create=user_in)
        with TestClient(app) as client:
            tok_resp = client.post(
                "/api/v1/login/access-token",
                data={"username": "additive@example.com", "password": "password1234"},
            )
            assert tok_resp.status_code == 200, tok_resp.text
            headers = {"Authorization": f"Bearer {tok_resp.json()['access_token']}"}
            me_resp = client.get("/api/v1/users/me", headers=headers)
            assert me_resp.status_code == 200, me_resp.text
            body = me_resp.json()
            assert body["email"] == "additive@example.com"
            assert body["full_name"] == "Additive User"
    finally:
        app.dependency_overrides.clear()
""",
    )


@branch("work/sibling-route-def", "Control sibling route: adds GET /api/v1/items/stats/health on items router")
def _sibling_route_def(root: Path) -> None:
    _edit(
        root,
        "backend/app/api/routes/items.py",
        '    return Message(message="Item deleted successfully")\n',
        '    return Message(message="Item deleted successfully")\n\n\n'
        '@router.get("/stats/health")\n'
        "def read_items_health() -> dict[str, str]:\n"
        '    return {"status": "ok"}\n',
    )


@branch("work/sibling-route-use", "Control sibling route consumer: calls existing POST/GET /api/v1/items/")
def _sibling_route_use(root: Path) -> None:
    _write(
        root,
        "backend/tests_witness/test_sibling_route_use.py",
        _WITNESS_PRELUDE
        + """

def test_existing_items_crud_routes_remain_healthy() -> None:
    app, _engine, _session_cls = _bootstrap_sqlite_app()
    try:
        with TestClient(app) as client:
            headers = _superuser_headers(client)
            created = client.post(
                "/api/v1/items/",
                headers=headers,
                json={"title": "Sibling Safe", "description": "existing route"},
            )
            assert created.status_code == 200, created.text
            listed = client.get("/api/v1/items/", headers=headers)
            assert listed.status_code == 200, listed.text
            assert listed.json()["count"] == 1
    finally:
        app.dependency_overrides.clear()
""",
    )


@branch("work/unrelated", "Control unrelated: adds formatting helper module and health-check witness")
def _unrelated(root: Path) -> None:
    _write(
        root,
        "backend/app/formatting.py",
        """from __future__ import annotations


def format_display_handle(email: str) -> str:
    local, _, _domain = email.partition("@")
    return local.strip().lower()
""",
    )
    _write(
        root,
        "backend/tests_witness/test_unrelated.py",
        _WITNESS_PRELUDE
        + """

def test_unrelated_formatting_and_health_check() -> None:
    app, _engine, _session_cls = _bootstrap_sqlite_app()
    from app.formatting import format_display_handle

    try:
        assert format_display_handle("Alice@Example.com") == "alice"
        with TestClient(app) as client:
            resp = client.get("/api/v1/utils/health-check/")
            assert resp.status_code == 200, resp.text
            assert resp.json() is True
    finally:
        app.dependency_overrides.clear()
""",
    )


# Learned cases: each repeats a clash, a miss or a false alarm recorded in a factory run
# (`learned_from` in oracle.json).
# They come after every older branch, so the older branches keep their timestamps and commit SHAs.


@branch("work/rename-def", "Renamed function: crud.get_user_by_email -> crud.find_user_by_email, callers updated")
def _rename_def(root: Path) -> None:
    changed = 0
    for path in sorted((root / "backend").rglob("*.py")):
        content = path.read_text(encoding="utf-8")
        if "get_user_by_email" in content:
            path.write_text(
                content.replace("get_user_by_email", "find_user_by_email"), encoding="utf-8", newline="\n"
            )
            changed += 1
    if changed == 0:
        raise AssertionError("no use of get_user_by_email found")


@branch("work/http-order-def", "Behaviour over HTTP: GET /items/ lists items by title instead of newest first")
def _http_order_def(root: Path) -> None:
    _edit(
        root,
        "backend/app/api/routes/items.py",
        "order_by(col(Item.created_at).desc())",
        "order_by(col(Item.title))",
        count=2,
    )


@branch("work/setting-def", "Changed setting: password reset links live 1 hour instead of 48")
def _setting_def(root: Path) -> None:
    _edit(
        root,
        "backend/app/core/config.py",
        "    EMAIL_RESET_TOKEN_EXPIRE_HOURS: int = 48\n",
        "    EMAIL_RESET_TOKEN_EXPIRE_HOURS: int = 1\n",
    )


@branch("work/convention-def", "Convention: reading somebody else's item answers 404 instead of 403")
def _convention_def(root: Path) -> None:
    _edit(
        root,
        "backend/app/api/routes/items.py",
        '        raise HTTPException(status_code=403, detail="Not enough permissions")\n'
        "    return item\n\n\n"
        '@router.post("/", response_model=ItemPublic)\n',
        '        raise HTTPException(status_code=404, detail="Item not found")\n'
        "    return item\n\n\n"
        '@router.post("/", response_model=ItemPublic)\n',
    )


@branch("work/same-value-def", "Control same value: read_items' default limit moves into DEFAULT_PAGE_SIZE, still 100")
def _same_value_def(root: Path) -> None:
    _edit(
        root,
        "backend/app/api/routes/items.py",
        'router = APIRouter(prefix="/items", tags=["items"])\n',
        'router = APIRouter(prefix="/items", tags=["items"])\n\nDEFAULT_PAGE_SIZE = 100\n',
    )
    _edit(
        root,
        "backend/app/api/routes/items.py",
        "    session: SessionDep, current_user: CurrentUser, skip: int = 0, limit: int = 100\n",
        "    session: SessionDep,\n    current_user: CurrentUser,\n    skip: int = 0,\n"
        "    limit: int = DEFAULT_PAGE_SIZE,\n",
    )


@branch("work/rename-use", "Renamed function consumer: new code calls crud.get_user_by_email")
def _rename_use(root: Path) -> None:
    _write(
        root,
        "backend/app/signup_checks.py",
        """from sqlmodel import Session

from app import crud


def email_is_taken(session: Session, email: str) -> bool:
    return crud.get_user_by_email(session=session, email=email) is not None
""",
    )
    _write(
        root,
        "backend/tests_witness/test_rename_use.py",
        _WITNESS_PRELUDE
        + """

def test_the_first_superuser_email_is_taken() -> None:
    app, engine, session_cls = _bootstrap_sqlite_app()
    try:
        from app.signup_checks import email_is_taken

        with session_cls(engine) as session:
            assert email_is_taken(session, os.environ["FIRST_SUPERUSER"])
            assert not email_is_taken(session, "nobody@example.com")
    finally:
        app.dependency_overrides.clear()
""",
    )


@branch("work/http-order-use", "HTTP behaviour consumer: expects GET /items/ to list the newest item first")
def _http_order_use(root: Path) -> None:
    _write(
        root,
        "backend/tests_witness/test_http_order_use.py",
        _WITNESS_PRELUDE
        + """

def test_the_newest_item_is_listed_first() -> None:
    app, _engine, _session_cls = _bootstrap_sqlite_app()
    try:
        with TestClient(app) as client:
            headers = _superuser_headers(client)
            for title in ("Apple", "Zebra"):
                created = client.post("/api/v1/items/", headers=headers, json={"title": title})
                assert created.status_code == 200, created.text
            listed = client.get("/api/v1/items/", headers=headers)
            assert listed.status_code == 200, listed.text
            assert listed.json()["data"][0]["title"] == "Zebra"
    finally:
        app.dependency_overrides.clear()
""",
    )


@branch("work/setting-use", "Changed setting consumer: support hands out reset links valid for two days")
def _setting_use(root: Path) -> None:
    _write(
        root,
        "backend/app/reset_links.py",
        """from app.utils import generate_password_reset_token


def build_reset_link(email: str) -> str:
    return f"/reset-password?token={generate_password_reset_token(email)}"
""",
    )
    _write(
        root,
        "backend/tests_witness/test_setting_use.py",
        _WITNESS_PRELUDE
        + """

def test_a_reset_link_lasts_two_days() -> None:
    app, _engine, _session_cls = _bootstrap_sqlite_app()
    try:
        import jwt

        from app.reset_links import build_reset_link

        token = build_reset_link("a@example.com").split("token=", 1)[1]
        claims = jwt.decode(token, options={"verify_signature": False})
        assert abs(claims["exp"] - claims["nbf"] - 48 * 3600) <= 2
    finally:
        app.dependency_overrides.clear()
""",
    )


@branch("work/convention-use", "Convention consumer: a new item endpoint refuses strangers with 403, like the others")
def _convention_use(root: Path) -> None:
    _edit(
        root,
        "backend/app/api/routes/items.py",
        '    return Message(message="Item deleted successfully")\n',
        '    return Message(message="Item deleted successfully")\n\n\n'
        '@router.get("/{id}/title", response_model=str)\n'
        "def read_item_title(\n"
        "    session: SessionDep, current_user: CurrentUser, id: uuid.UUID\n"
        ") -> str:\n"
        "    item = session.get(Item, id)\n"
        "    if not item:\n"
        '        raise HTTPException(status_code=404, detail="Item not found")\n'
        "    if not current_user.is_superuser and (item.owner_id != current_user.id):\n"
        '        raise HTTPException(status_code=403, detail="Not enough permissions")\n'
        "    return item.title\n",
    )
    _write(
        root,
        "backend/tests_witness/test_convention_use.py",
        _WITNESS_PRELUDE
        + """

def test_every_item_endpoint_refuses_strangers_the_same_way() -> None:
    app, engine, session_cls = _bootstrap_sqlite_app()
    try:
        from app import crud
        from app.models import UserCreate

        with session_cls(engine) as session:
            crud.create_user(
                session=session,
                user_create=UserCreate(email="stranger@example.com", password="strangerpass1"),
            )
        with TestClient(app) as client:
            created = client.post("/api/v1/items/", headers=_superuser_headers(client), json={"title": "Mine"})
            assert created.status_code == 200, created.text
            item_id = created.json()["id"]
            login = client.post(
                "/api/v1/login/access-token",
                data={"username": "stranger@example.com", "password": "strangerpass1"},
            )
            stranger = {"Authorization": f"Bearer {login.json()['access_token']}"}
            whole = client.get(f"/api/v1/items/{item_id}", headers=stranger)
            title = client.get(f"/api/v1/items/{item_id}/title", headers=stranger)
            assert title.status_code == 403, title.text
            assert whole.status_code == title.status_code
    finally:
        app.dependency_overrides.clear()
""",
    )


@branch("work/bound-url-use", "Route consumer: calls the token check through a URL held in a variable")
def _bound_url_use(root: Path) -> None:
    _write(
        root,
        "backend/tests_witness/test_bound_url_use.py",
        _WITNESS_PRELUDE
        + """

def test_token_check_through_a_url_variable() -> None:
    app, _engine, _session_cls = _bootstrap_sqlite_app()
    try:
        with TestClient(app) as client:
            headers = _superuser_headers(client)
            url = "/api/v1/login/test-token"
            resp = client.post(url, headers=headers)
            assert resp.status_code == 200, resp.text
    finally:
        app.dependency_overrides.clear()
""",
    )


@branch("work/bound-url-other", "Control other route: reads an item through a URL held in a variable")
def _bound_url_other(root: Path) -> None:
    _write(
        root,
        "backend/tests_witness/test_bound_url_other.py",
        _WITNESS_PRELUDE
        + """

def test_read_an_item_through_a_url_variable() -> None:
    app, _engine, _session_cls = _bootstrap_sqlite_app()
    try:
        with TestClient(app) as client:
            headers = _superuser_headers(client)
            created = client.post("/api/v1/items/", headers=headers, json={"title": "Pen"})
            item_id = created.json()["id"]
            url = f"/api/v1/items/{item_id}"
            resp = client.get(url, headers=headers)
            assert resp.status_code == 200, resp.text
            assert resp.json()["title"] == "Pen"
    finally:
        app.dependency_overrides.clear()
""",
    )


def build_branches(repo_root: Path) -> dict[str, str]:
    base = _git(repo_root, "rev-parse", "main")
    if base != EXPECTED_BASE_SHA:
        raise RuntimeError(f"expected base main SHA {EXPECTED_BASE_SHA}, got {base}")

    # Normalize the scratch repo to raw LF blobs even if `main` was checked out under core.autocrlf=true.
    _git(repo_root, "config", "core.autocrlf", "false")
    _git(repo_root, "config", "core.eol", "lf")
    _git(repo_root, "rm", "-rqf", "--ignore-unmatch", ".")
    _git(repo_root, "reset", "-q", "--hard", base)
    _git(repo_root, "clean", "-qfd")

    created: dict[str, str] = {}
    for idx, (name, summary, builder) in enumerate(_BRANCH_BUILDERS):
        _git(repo_root, "checkout", "-q", "-f", "-B", name, base)
        _git(repo_root, "clean", "-qfd")
        builder(repo_root)
        _git(repo_root, "add", "-A", ".")
        ts = 1765000000 + 3600 * (idx + 1)
        _git(
            repo_root,
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            f"{name}: {summary}",
            extra_env={
                "GIT_AUTHOR_DATE": f"{ts} +0000",
                "GIT_COMMITTER_DATE": f"{ts} +0000",
            },
        )
        created[name] = _git(repo_root, "rev-parse", "HEAD")

    _git(repo_root, "checkout", "-q", "main")
    return created


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("usage: python make_branches.py <repo_root>", file=sys.stderr)
        return 2
    repo_root = Path(args[0]).resolve()
    created = build_branches(repo_root)
    for name, sha in created.items():
        print(f"{name} {sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
