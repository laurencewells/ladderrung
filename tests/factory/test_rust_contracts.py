"""Axum route and Serde JSON wire contracts extracted by `RustAdapter` (`rust_contracts.py`).

Every catch is paired with a negative control in the same plan; each test asserts the analyzed repo stays clean.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from rung.factory.adapters import AdapterUnavailable
from rung.factory.adapters.rust_analyzer_lsp import resolve_cargo, resolve_rust_analyzer, resolve_rustc_version


def _rust_toolchain_mark() -> pytest.MarkDecorator:
    """Skip without `cargo`/`rustc` (fail instead when RUNG_REQUIRE_RUST=1); fail loud when `rustc` is present
    without rust-analyzer. The same policy as `_ensure_stack_toolchain` in test_grounding.py."""
    if resolve_cargo() is None or resolve_rustc_version() == "none":
        if os.environ.get("RUNG_REQUIRE_RUST") == "1":
            pytest.fail("cargo/rustc not found, and RUNG_REQUIRE_RUST=1 says the Rust contract tests must run")
        return pytest.mark.skip(reason="Rust toolchain (`cargo`/`rustc`) not on PATH, $RUNG_CARGO or ~/.cargo/bin")
    try:
        resolve_rust_analyzer()
    except AdapterUnavailable as exc:
        pytest.fail(f"rust-analyzer is required for the Rust contract tests while `rustc` is present: {exc}",
                    pytrace=False)
    return pytest.mark.skipif(False, reason="Rust toolchain present")


# Every test here starts rust-analyzer on a small Axum crate.
pytestmark = [_rust_toolchain_mark(), pytest.mark.slow]

_HARD_KINDS = frozenset({"text_conflict", "interface", "default", "behaviour", "contract"})


def _git_cmd(root: Path, *args: str, env: dict[str, str] | None = None) -> str:
    merged = os.environ.copy()
    merged.update(
        {
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        }
    )
    if env:
        merged.update(env)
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
            target.unlink(missing_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
    _git_cmd(root, "add", "--", *sorted(files))
    stamp = {"GIT_AUTHOR_DATE": f"{ts} +0000", "GIT_COMMITTER_DATE": f"{ts} +0000"}
    _git_cmd(root, "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false", "commit", "-m", message, env=stamp)
    return _git_cmd(root, "rev-parse", "HEAD")


def _init_repo(tmp_path: Path, files: dict[str, str]) -> tuple[Path, str]:
    root = tmp_path / "axum-repo"
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init", "-b", "main", str(root)], check=True, capture_output=True)
    all_files = {"Cargo.toml": '[package]\nname = "demo"\nversion = "0.1.0"\nedition = "2021"\n', **files}
    return root, _commit(root, all_files, "base", 1_700_000_000)


def _branch(root: Path, base: str, name: str, files: dict[str, str | None], ts: int) -> str:
    _git_cmd(root, "checkout", "-q", "-B", name, base)
    sha_val = _commit(root, files, name, ts)
    _git_cmd(root, "checkout", "-q", "main")
    return sha_val


def _plan(root: Path, refs: list[str]) -> Any:
    from rung.factory.adapters.rust import RustAdapter
    from rung.factory.planner import build_plan

    with RustAdapter(root) as adapter:
        plan = build_plan(root, base="main", refs=refs, adapter=adapter)
    assert _git_cmd(root, "status", "--porcelain", "--ignored") == ""
    return plan


def _pair(plan: Any, left: str, right: str) -> list[Any]:
    return [ix for ix in plan.interactions if {ix.left, ix.right} == {left, right}]


def _hard(ixs: list[Any]) -> list[Any]:
    return [ix for ix in ixs if ix.kind in _HARD_KINDS]


def _waves(plan: Any) -> tuple[set[str], set[str]]:
    parallel = {r for w in plan.waves if w.mode == "parallel_batch" for r in w.refs}
    serialized = {r for w in plan.waves if w.mode == "serialized_verify" for r in w.refs}
    return parallel, serialized


# --- A small Axum crate (no external dependencies needed: rust-analyzer resolves the crate's own items) ---

_LIB_RS = (
    "pub mod app;\n"
    "pub mod config;\n"
    "pub mod models;\n"
    "pub mod routes;\n"
    "pub mod client_b;\n"
    "pub mod client_c;\n"
    "pub mod client_d;\n"
    "pub mod unrelated;\n"
)

_STATUS_RS = (
    "use axum::{routing::get, Json, Router};\n"
    "use serde_json::{json, Value};\n"
    "\n"
    "pub async fn get_status() -> Json<Value> {\n"
    '    Json(json!({ "status": "ok", "version": "1" }))\n'
    "}\n"
    "\n"
    "pub fn create_route() -> Router {\n"
    '    Router::new().route("/status", get(get_status))\n'
    "}\n"
)

_CAT_ROUTES_RS = (
    "use axum::{extract::Path, routing::get, Json, Router};\n"
    "\n"
    "use crate::models::cat::Cat;\n"
    "\n"
    "pub async fn get_cat(Path(id): Path<String>) -> Json<Cat> {\n"
    "    Json(Cat { name: id })\n"
    "}\n"
    "\n"
    "pub async fn list_cats() -> Json<Vec<Cat>> {\n"
    "    Json(Vec::new())\n"
    "}\n"
    "\n"
    "pub async fn create_cat(Json(cat): Json<Cat>) -> Json<Cat> {\n"
    "    Json(cat)\n"
    "}\n"
    "\n"
    "pub fn create_route() -> Router {\n"
    "    Router::new()\n"
    '        .route("/cats", get(list_cats).post(create_cat))\n'
    '        .route("/cats/{id}", get(get_cat))\n'
    "}\n"
)

_DOG_ROUTES_RS = (
    "use axum::{extract::Path, routing::get, Json, Router};\n"
    "\n"
    "use crate::models::dog::Dog;\n"
    "\n"
    "pub async fn get_dog(Path(id): Path<String>) -> Result<Json<Dog>, String> {\n"
    "    Ok(Json(Dog { name: id }))\n"
    "}\n"
    "\n"
    "pub fn create_route() -> Router {\n"
    '    Router::new().route("/dogs/:id", get(get_dog))\n'
    "}\n"
)

_APP_RS = (
    "use axum::Router;\n"
    "\n"
    "use crate::routes;\n"
    "\n"
    "pub fn create_app() -> Router {\n"
    "    let api = Router::new()\n"
    "        .merge(routes::cat::create_route())\n"
    "        .merge(routes::dog::create_route());\n"
    "    Router::new()\n"
    "        .merge(routes::status::create_route())\n"
    '        .nest("/v1", api)\n'
    "}\n"
)

_CAT_MODEL_RS = (
    "use serde::{Deserialize, Serialize};\n"
    "\n"
    "#[derive(Debug, Clone, Serialize, Deserialize)]\n"
    "pub struct Cat {\n"
    "    pub name: String,\n"
    "}\n"
)

_DOG_MODEL_RS = (
    "use serde::{Deserialize, Serialize};\n"
    "\n"
    "#[derive(Debug, Clone, Serialize, Deserialize)]\n"
    "pub struct Dog {\n"
    "    pub name: String,\n"
    "}\n"
)

_CONFIG_RS = (
    "use serde::{Deserialize, Serialize};\n"
    "\n"
    "#[derive(Debug, Clone, Serialize, Deserialize)]\n"
    "pub struct Settings {\n"
    "    pub mode: String,\n"
    "    pub level: u8,\n"
    "}\n"
)

_BASE_FILES = {
    "src/lib.rs": _LIB_RS,
    "src/app.rs": _APP_RS,
    "src/config.rs": _CONFIG_RS,
    "src/models/mod.rs": "pub mod cat;\npub mod dog;\n",
    "src/models/cat.rs": _CAT_MODEL_RS,
    "src/models/dog.rs": _DOG_MODEL_RS,
    "src/routes/mod.rs": "pub mod cat;\npub mod dog;\npub mod status;\n",
    "src/routes/status.rs": _STATUS_RS,
    "src/routes/cat.rs": _CAT_ROUTES_RS,
    "src/routes/dog.rs": _DOG_ROUTES_RS,
    "src/client_b.rs": "",
    "src/client_c.rs": "",
    "src/client_d.rs": "",
    "src/unrelated.rs": "pub fn ping() -> i32 {\n    1\n}\n",
}

_TEST_USES = (
    "    use axum::body::Body;\n"
    "    use axum::http::Request;\n"
    "    use serde_json::Value;\n"
    "    use tower::ServiceExt;\n"
    "\n"
    "    use crate::app::create_app;\n"
)


def _oneshot_test(name: str, request: str, reads: str = "") -> str:
    """A `#[cfg(test)]` module that sends `request` through `create_app()` and reads its JSON body."""
    return (
        "#[cfg(test)]\n"
        "mod tests {\n"
        f"{_TEST_USES}"
        "\n"
        "    #[tokio::test]\n"
        f"    async fn {name}() {{\n"
        "        let app = create_app();\n"
        f"        let response = app.oneshot({request}).await.unwrap();\n"
        "        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();\n"
        "        let body: Value = serde_json::from_slice(&bytes).unwrap();\n"
        f"{reads}"
        "    }\n"
        "}\n"
    )


def _get(path: str) -> str:
    return f'Request::get("{path}").body(Body::empty()).unwrap()'


def test_axum_route_move_holds_oneshot_and_reqwest_readers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    root, base = _init_repo(tmp_path, _BASE_FILES)
    _branch(
        root,
        base,
        "work/a",
        {"src/routes/status.rs": _STATUS_RS.replace('.route("/status",', '.route("/status/health",')},
        1_700_000_100,
    )
    _branch(
        root,
        base,
        "work/b_oneshot",
        {"src/client_b.rs": _oneshot_test("status_is_ok", _get("/status"))},
        1_700_000_200,
    )
    _branch(
        root,
        base,
        "work/b_reqwest",
        {
            "src/client_c.rs": (
                "pub async fn fetch_status(base: &str) -> u16 {\n"
                '    let resp = reqwest::get(format!("{base}/status")).await.unwrap();\n'
                "    resp.status().as_u16()\n"
                "}\n"
            )
        },
        1_700_000_300,
    )
    _branch(
        root,
        base,
        "work/c_control",
        {"src/client_d.rs": _oneshot_test("cats_list", _get("/v1/cats"))},
        1_700_000_400,
    )

    plan = _plan(root, ["work/a", "work/b_oneshot", "work/b_reqwest", "work/c_control"])
    for reader in ("work/b_oneshot", "work/b_reqwest"):
        ixs = _pair(plan, "work/a", reader)
        assert any(ix.kind == "contract" and ix.target == "route:http:app:GET/status" for ix in ixs), ixs
        assert reader in plan.held
    assert not _hard(_pair(plan, "work/a", "work/c_control"))
    assert "work/c_control" not in plan.held
    assert "work/a" not in plan.held


def test_axum_nest_prefix_change_holds_mounted_route_reader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    root, base = _init_repo(tmp_path, _BASE_FILES)
    _branch(
        root,
        base,
        "work/a",
        {"src/app.rs": _APP_RS.replace('.nest("/v1", api)', '.nest("/v2", api)')},
        1_700_000_100,
    )
    _branch(root, base, "work/b", {"src/client_b.rs": _oneshot_test("cats_list", _get("/v1/cats"))}, 1_700_000_200)
    _branch(
        root,
        base,
        "work/c_control",
        {"src/client_c.rs": _oneshot_test("status_is_ok", _get("/status"))},
        1_700_000_300,
    )

    plan = _plan(root, ["work/a", "work/b", "work/c_control"])
    ab = _pair(plan, "work/a", "work/b")
    assert any(ix.kind == "contract" and ix.target == "route:http:app:GET/v1/cats" for ix in ab), ab
    assert plan.held == ("work/b",)
    # The mount moved inside `create_app`, which C calls too: a static `.nest` is not a behaviour change.
    assert not _hard(_pair(plan, "work/a", "work/c_control"))


def test_axum_sibling_route_addition_does_not_false_hold_router_caller(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    root, base = _init_repo(tmp_path, _BASE_FILES)
    _branch(
        root,
        base,
        "work/a",
        {
            "src/routes/status.rs": _STATUS_RS.replace(
                '    Router::new().route("/status", get(get_status))\n',
                '    Router::new()\n        .route("/status", get(get_status))\n'
                '        .route("/status/ping", get(ping))\n',
            )
            + '\npub async fn ping() -> &\'static str {\n    "pong"\n}\n'
        },
        1_700_000_100,
    )
    # Positive control: middleware is behaviour, so a `.layer(...)` added to the router builder still meets B's call.
    _branch(
        root,
        base,
        "work/l_layer",
        {
            "src/routes/status.rs": _STATUS_RS.replace(
                '    Router::new().route("/status", get(get_status))\n',
                '    Router::new()\n        .route("/status", get(get_status))\n'
                "        .layer(tower_http::trace::TraceLayer::new_for_http())\n",
            )
        },
        1_700_000_150,
    )
    _branch(
        root,
        base,
        "work/b",
        {
            "src/client_b.rs": (
                "#[cfg(test)]\n"
                "mod tests {\n"
                "    use axum::body::Body;\n"
                "    use axum::http::Request;\n"
                "    use tower::ServiceExt;\n"
                "\n"
                "    use crate::routes::status::create_route;\n"
                "\n"
                "    #[tokio::test]\n"
                "    async fn status_router_serves_status() {\n"
                "        let app = create_route();\n"
                f"        let response = app.oneshot({_get('/status')}).await.unwrap();\n"
                "        assert_eq!(response.status(), 200);\n"
                "    }\n"
                "}\n"
            )
        },
        1_700_000_200,
    )

    plan = _plan(root, ["work/a", "work/l_layer", "work/b"])
    assert _pair(plan, "work/a", "work/b") == []
    lb = _pair(plan, "work/l_layer", "work/b")
    assert any(ix.kind == "behaviour" and ix.target == "rs:src/routes/status.rs#create_route" for ix in lb), lb


def test_axum_dynamic_route_read_serializes_moved_route_without_poisoning_unrelated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    root, base = _init_repo(tmp_path, _BASE_FILES)
    _branch(
        root,
        base,
        "work/a",
        {"src/routes/status.rs": _STATUS_RS.replace('.route("/status",', '.route("/status/health",')},
        1_700_000_100,
    )
    _branch(
        root,
        base,
        "work/b",
        {
            "src/client_b.rs": (
                "#[cfg(test)]\n"
                "mod tests {\n"
                "    use axum::body::Body;\n"
                "    use axum::http::Request;\n"
                "    use tower::ServiceExt;\n"
                "\n"
                "    use crate::app::create_app;\n"
                "\n"
                "    #[tokio::test]\n"
                "    async fn probe_configured_path() {\n"
                '        let path = std::env::var("PROBE_PATH").unwrap_or_default();\n'
                "        let request = Request::builder().uri(path).body(Body::empty()).unwrap();\n"
                "        let response = create_app().oneshot(request).await.unwrap();\n"
                "        assert!(response.status().is_success());\n"
                "    }\n"
                "}\n"
            )
        },
        1_700_000_200,
    )
    _branch(root, base, "work/c", {"src/unrelated.rs": "pub fn ping() -> i32 {\n    2\n}\n"}, 1_700_000_300)

    plan = _plan(root, ["work/a", "work/b", "work/c"])
    assert plan.held == ()
    parallel, serialized = _waves(plan)
    assert {"work/a", "work/c"} <= parallel
    assert "work/b" in serialized
    ab = _pair(plan, "work/a", "work/b")
    assert ab
    assert all(ix.kind == "uncertain" for ix in ab)
    assert any("dynamic_route_read" in ix.detail for ix in ab), ab
    assert not any("work/c" in (ix.left, ix.right) for ix in plan.interactions)


def test_serde_wire_contract_cross_file_model_and_parameterized_route(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    root, base = _init_repo(tmp_path, _BASE_FILES)
    _branch(
        root,
        base,
        "work/a",
        {"src/models/cat.rs": _CAT_MODEL_RS.replace("    pub name", '    #[serde(rename = "cat_name")]\n    pub name')},
        1_700_000_100,
    )
    _branch(
        root,
        base,
        "work/b",
        {
            "src/client_b.rs": _oneshot_test(
                "cat_has_name", _get("/v1/cats/42"), '        assert_eq!(body["name"], "42");\n'
            )
        },
        1_700_000_200,
    )
    _branch(
        root,
        base,
        "work/c_fallback",
        {
            "src/client_c.rs": _oneshot_test(
                "cat_name_or_default",
                _get("/v1/cats/42"),
                "        let default = Value::Null;\n"
                '        let name = body.get("name").unwrap_or(&default);\n'
                "        assert!(name.is_string() || name.is_null());\n",
            )
        },
        1_700_000_300,
    )
    _branch(
        root,
        base,
        "work/d_sibling",
        {
            "src/client_d.rs": _oneshot_test(
                "dog_has_name", _get("/v1/dogs/42"), '        assert_eq!(body["name"], "42");\n'
            )
        },
        1_700_000_400,
    )

    plan = _plan(root, ["work/a", "work/b", "work/c_fallback", "work/d_sibling"])
    ab = _pair(plan, "work/a", "work/b")
    assert any(ix.kind == "contract" and ix.target == "wire_field:http:app:GET/v1/cats/*:name" for ix in ab), ab
    assert "work/b" in plan.held
    for control in ("work/c_fallback", "work/d_sibling"):
        assert not _hard(_pair(plan, "work/a", control)), _pair(plan, "work/a", control)
        assert control not in plan.held
    assert "work/a" not in plan.held


def test_serde_json_macro_wire_contract_and_standalone_struct_scope(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rung.factory.adapters.rust import RustAdapter

    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    root, base = _init_repo(tmp_path, _BASE_FILES)
    _branch(
        root,
        base,
        "work/a_json",
        {"src/routes/status.rs": _STATUS_RS.replace('"status": "ok"', '"state": "ok"')},
        1_700_000_100,
    )
    _branch(
        root,
        base,
        "work/b_json",
        {
            "src/client_b.rs": _oneshot_test(
                "status_field", _get("/status"), '        assert_eq!(body["status"], "ok");\n'
            )
        },
        1_700_000_200,
    )
    _branch(
        root,
        base,
        "work/c_json_control",
        {
            "src/client_c.rs": _oneshot_test(
                "version_field", _get("/status"), '        assert_eq!(body["version"], "1");\n'
            )
        },
        1_700_000_300,
    )
    _branch(
        root,
        base,
        "work/a_serde",
        {"src/config.rs": _CONFIG_RS.replace("    pub mode", '    #[serde(rename = "run_mode")]\n    pub mode')},
        1_700_000_400,
    )
    _branch(
        root,
        base,
        "work/b_serde",
        {
            "src/client_d.rs": (
                "#[cfg(test)]\n"
                "mod tests {\n"
                "    use crate::config::Settings;\n"
                "\n"
                "    #[test]\n"
                "    fn settings_parse() {\n"
                '        let s: Settings = serde_json::from_str(r#"{"mode": "fast", "level": 1}"#).unwrap();\n'
                "        assert_eq!(s.level, 1);\n"
                "    }\n"
                "}\n"
            )
        },
        1_700_000_500,
    )
    _branch(
        root,
        base,
        "work/c_serde_control",
        {
            "src/unrelated.rs": (
                "pub fn ping() -> i32 {\n    1\n}\n\n"
                "#[cfg(test)]\n"
                "mod tests {\n"
                "    use crate::config::Settings;\n"
                "\n"
                "    #[test]\n"
                "    fn settings_level_round_trips() {\n"
                '        let v = serde_json::to_value(Settings { mode: "a".into(), level: 3 }).unwrap();\n'
                '        assert_eq!(v["level"], 3);\n'
                "    }\n"
                "}\n"
            )
        },
        1_700_000_600,
    )

    plan = _plan(
        root,
        ["work/a_json", "work/b_json", "work/c_json_control", "work/a_serde", "work/b_serde", "work/c_serde_control"],
    )
    aj = _pair(plan, "work/a_json", "work/b_json")
    assert any(ix.kind == "contract" and ix.target == "wire_field:http:app:GET/status:status" for ix in aj), aj
    assert not any(ix.kind == "contract" for ix in _pair(plan, "work/a_json", "work/c_json_control"))
    asd = _pair(plan, "work/a_serde", "work/b_serde")
    assert any(
        ix.kind == "contract" and ix.target == "wire_field:serde:src/config.rs#Settings:mode" for ix in asd
    ), asd
    assert not _hard(_pair(plan, "work/a_serde", "work/c_serde_control"))
    assert not any(ix.kind == "contract" for ix in _pair(plan, "work/a_json", "work/b_serde"))
    assert not any(ix.kind == "contract" for ix in _pair(plan, "work/a_serde", "work/b_json"))

    with RustAdapter(root) as adapter:
        graph = adapter.extract(root, base)
    config = graph.files["src/config.rs"].contracts
    assert {(c.owner_id, c.key_parts, c.mode) for c in config if c.kind == "wire_field"} >= {
        ("serde:src/config.rs#Settings", ("mode",), "define"),
        ("serde:src/config.rs#Settings", ("level",), "define"),
    }
    status = graph.files["src/routes/status.rs"].contracts
    status_wire = {(c.owner_id, c.key_parts) for c in status if c.kind == "wire_field" and c.mode == "define"}
    assert status_wire == {("http:app:GET/status", ("status",)), ("http:app:GET/status", ("version",))}
    # The model file carries the route-scoped defines of every route that returns it (mounted under `/v1`).
    cat_model = graph.files["src/models/cat.rs"].contracts
    assert ("http:app:GET/v1/cats/*", ("name",)) in {(c.owner_id, c.key_parts) for c in cat_model}
    assert not any(c.owner_id == "rs:json" for ff in graph.files.values() for c in ff.contracts)
    assert _git_cmd(root, "status", "--porcelain", "--ignored") == ""


# --- Fix round 1: duplicate defines and unreadable shapes must not read as removals ---


def _contract_ixs(plan: Any, left: str, right: str) -> list[Any]:
    return [ix for ix in _pair(plan, left, right) if ix.kind == "contract"]


def test_duplicate_defines_in_one_file_do_not_false_hold_when_one_copy_goes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    status_two_returns = _STATUS_RS.replace(
        '    Json(json!({ "status": "ok", "version": "1" }))\n',
        "    if crate::unrelated::ping() > 1 {\n"
        '        return Json(json!({ "status": "degraded" }));\n'
        "    }\n"
        '    Json(json!({ "status": "ok", "version": "1" }))\n',
    )
    dog_with_test_router = _DOG_ROUTES_RS + (
        "\n#[cfg(test)]\n"
        "pub mod test_router {\n"
        "    pub fn app() -> axum::Router {\n"
        '        axum::Router::new().route("/v1/dogs/:id", axum::routing::get(super::get_dog))\n'
        "    }\n"
        "}\n"
    )
    root, base = _init_repo(
        tmp_path, {**_BASE_FILES, "src/routes/status.rs": status_two_returns, "src/routes/dog.rs": dog_with_test_router}
    )
    _branch(
        root,
        base,
        "work/a_drop_early_return",
        {
            "src/routes/status.rs": status_two_returns.replace(
                "    if crate::unrelated::ping() > 1 {\n"
                '        return Json(json!({ "status": "degraded" }));\n'
                "    }\n",
                "",
            )
        },
        1_700_000_100,
    )
    # Positive catch: renaming the key on every return path removes it.
    _branch(
        root,
        base,
        "work/a_rename_everywhere",
        {"src/routes/status.rs": status_two_returns.replace('"status":', '"state":')},
        1_700_000_150,
    )
    _branch(root, base, "work/a_drop_test_router", {"src/routes/dog.rs": _DOG_ROUTES_RS}, 1_700_000_200)
    # Positive catch: the route gone from both registrations in the file.
    _branch(
        root,
        base,
        "work/a_drop_both_dog_routes",
        {
            "src/routes/dog.rs": dog_with_test_router.replace('"/dogs/:id"', '"/hounds/:id"').replace(
                '"/v1/dogs/:id"', '"/v1/hounds/:id"'
            )
        },
        1_700_000_250,
    )
    _branch(
        root,
        base,
        "work/b_status",
        {
            "src/client_b.rs": _oneshot_test(
                "status_field", _get("/status"), '        assert_eq!(body["status"], "ok");\n'
            )
        },
        1_700_000_300,
    )
    _branch(root, base, "work/b_dog", {"src/client_c.rs": _oneshot_test("dog_get", _get("/v1/dogs/1"))}, 1_700_000_400)

    plan = _plan(
        root,
        [
            "work/a_drop_early_return",
            "work/a_rename_everywhere",
            "work/a_drop_test_router",
            "work/a_drop_both_dog_routes",
            "work/b_status",
            "work/b_dog",
        ],
    )
    assert _contract_ixs(plan, "work/a_drop_early_return", "work/b_status") == []
    assert any(
        ix.target == "wire_field:http:app:GET/status:status"
        for ix in _contract_ixs(plan, "work/a_rename_everywhere", "work/b_status")
    )
    assert _contract_ixs(plan, "work/a_drop_test_router", "work/b_dog") == []
    assert any(
        ix.target == "route:http:app:GET/v1/dogs/*"
        for ix in _contract_ixs(plan, "work/a_drop_both_dog_routes", "work/b_dog")
    )


_CAT_TYPED_RS = _CAT_ROUTES_RS.replace(
    "pub async fn get_cat(Path(id): Path<String>) -> Json<Cat> {\n    Json(Cat { name: id })\n}\n",
    "pub fn load(id: String) -> Cat {\n    Cat { name: id }\n}\n\n"
    "pub async fn get_cat(Path(id): Path<String>) -> impl axum::response::IntoResponse {\n"
    "    let cat: Cat = load(id);\n"
    "    Json(cat)\n"
    "}\n",
)
_DOG_CALLEE_RS = _DOG_ROUTES_RS.replace(
    "pub async fn get_dog(Path(id): Path<String>) -> Result<Json<Dog>, String> {\n    Ok(Json(Dog { name: id }))\n}\n",
    "pub fn load_dog(id: String) -> Result<Dog, String> {\n    Ok(Dog { name: id })\n}\n\n"
    "pub async fn get_dog(Path(id): Path<String>) -> impl axum::response::IntoResponse {\n"
    "    Json(load_dog(id).unwrap())\n"
    "}\n",
)


def test_handler_refactor_to_typed_or_callee_payload_keeps_wire_and_still_catches_renames(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    readers = {
        "src/client_b.rs": _oneshot_test("cat_name", _get("/v1/cats/42"), '        assert_eq!(body["name"], "42");\n'),
        "src/client_c.rs": _oneshot_test("dog_name", _get("/v1/dogs/42"), '        assert_eq!(body["name"], "42");\n'),
    }

    # 1. Same wire shape, now written through a typed binding (`impl IntoResponse`) or a callee: nothing removed.
    root, base = _init_repo(tmp_path / "refactor", _BASE_FILES)
    _branch(
        root,
        base,
        "work/a_refactor",
        {"src/routes/cat.rs": _CAT_TYPED_RS, "src/routes/dog.rs": _DOG_CALLEE_RS},
        1_700_000_100,
    )
    _branch(root, base, "work/b_cat", {"src/client_b.rs": readers["src/client_b.rs"]}, 1_700_000_200)
    _branch(root, base, "work/b_dog", {"src/client_c.rs": readers["src/client_c.rs"]}, 1_700_000_300)
    plan = _plan(root, ["work/a_refactor", "work/b_cat", "work/b_dog"])
    assert _contract_ixs(plan, "work/a_refactor", "work/b_cat") == []
    assert _contract_ixs(plan, "work/a_refactor", "work/b_dog") == []

    # 2. The typed and callee forms are read: a serde rename on the model still holds their readers.
    root2, base2 = _init_repo(
        tmp_path / "typed", {**_BASE_FILES, "src/routes/cat.rs": _CAT_TYPED_RS, "src/routes/dog.rs": _DOG_CALLEE_RS}
    )
    _branch(
        root2,
        base2,
        "work/a_cat_rename",
        {"src/models/cat.rs": _CAT_MODEL_RS.replace("    pub name", '    #[serde(rename = "cat_name")]\n    pub name')},
        1_700_000_100,
    )
    _branch(
        root2,
        base2,
        "work/a_dog_rename",
        {"src/models/dog.rs": _DOG_MODEL_RS.replace("    pub name", '    #[serde(rename = "dog_name")]\n    pub name')},
        1_700_000_150,
    )
    _branch(root2, base2, "work/b_cat", {"src/client_b.rs": readers["src/client_b.rs"]}, 1_700_000_200)
    _branch(root2, base2, "work/b_dog", {"src/client_c.rs": readers["src/client_c.rs"]}, 1_700_000_300)
    plan2 = _plan(root2, ["work/a_cat_rename", "work/a_dog_rename", "work/b_cat", "work/b_dog"])
    assert any(
        ix.target == "wire_field:http:app:GET/v1/cats/*:name"
        for ix in _contract_ixs(plan2, "work/a_cat_rename", "work/b_cat")
    )
    assert any(
        ix.target == "wire_field:http:app:GET/v1/dogs/*:name"
        for ix in _contract_ixs(plan2, "work/a_dog_rename", "work/b_dog")
    )
    assert _contract_ixs(plan2, "work/a_cat_rename", "work/b_dog") == []
    assert _contract_ixs(plan2, "work/a_dog_rename", "work/b_cat") == []


def test_route_path_and_method_router_refactors_stay_readable_or_become_uncertain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rung.factory.adapters.rust import RustAdapter

    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    root, base = _init_repo(tmp_path, _BASE_FILES)
    reg = '.route("/status", get(get_status))'
    _branch(
        root,
        base,
        "work/a_path_fn",
        {
            "src/routes/status.rs": _STATUS_RS.replace(reg, ".route(status_path(), get(get_status))")
            + '\nfn status_path() -> &\'static str {\n    "/status"\n}\n'
        },
        1_700_000_100,
    )
    _branch(
        root,
        base,
        "work/a_method_fn",
        {
            "src/routes/status.rs": _STATUS_RS.replace(reg, '.route("/status", status_methods())')
            + "\nfn status_methods() -> axum::routing::MethodRouter {\n    get(get_status)\n}\n"
        },
        1_700_000_150,
    )
    _branch(
        root,
        base,
        "work/a_method_merge",
        {
            "src/routes/status.rs": _STATUS_RS.replace(
                reg, '.route("/status", get(get_status).merge(axum::routing::post(get_status)))'
            )
        },
        1_700_000_200,
    )
    # Positive catch: a real move still holds.
    _branch(
        root,
        base,
        "work/a_move",
        {"src/routes/status.rs": _STATUS_RS.replace(reg, '.route("/health", get(get_status))')},
        1_700_000_250,
    )
    dyn_status = _STATUS_RS.replace(reg, '.route(&std::env::var("STATUS_PATH").unwrap(), get(get_status))')
    dyn_sha = _branch(root, base, "work/a_dyn_path", {"src/routes/status.rs": dyn_status}, 1_700_000_300)
    _branch(root, base, "work/b", {"src/client_b.rs": _oneshot_test("status_ok", _get("/status"))}, 1_700_000_400)

    plan = _plan(root, ["work/a_path_fn", "work/a_method_fn", "work/a_method_merge", "work/a_move", "work/b"])
    for readable in ("work/a_path_fn", "work/a_method_fn", "work/a_method_merge"):
        assert _contract_ixs(plan, readable, "work/b") == [], readable
    assert any(ix.target == "route:http:app:GET/status" for ix in _contract_ixs(plan, "work/a_move", "work/b"))

    # A path that cannot be read at all is a scoped uncertainty on the registration, never a silent drop.
    with RustAdapter(root) as adapter:
        graph = adapter.extract(root, dyn_sha)
    uncs = graph.files["src/routes/status.rs"].uncertainties
    assert any(u.kind == "unresolved_route_path" and u.scope_symbol is None for u in uncs), uncs
    assert _git_cmd(root, "status", "--porcelain", "--ignored") == ""


# --- Fix round 2: a method router read through a binding, `.on(..)`, or not at all keeps its handler's keys ---

_STATUS_REG = '    Router::new().route("/status", get(get_status))\n'
_STATUS_LET_MR = _STATUS_RS.replace(
    _STATUS_REG, '    let mr = get(get_status);\n    Router::new().route("/status", mr)\n'
)


def test_method_router_binding_on_form_and_unread_router_keep_handler_wire_defines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rung.factory.adapters.rust import RustAdapter

    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    reader = _oneshot_test("status_field", _get("/status"), '        assert_eq!(body["status"], "ok");\n')

    root, base = _init_repo(tmp_path / "refactor", _BASE_FILES)
    _branch(root, base, "work/a_let_mr", {"src/routes/status.rs": _STATUS_LET_MR}, 1_700_000_100)
    _branch(
        root,
        base,
        "work/a_on",
        {
            "src/routes/status.rs": _STATUS_RS.replace(
                _STATUS_REG,
                '    Router::new().route(\n        "/status",\n'
                "        axum::routing::MethodRouter::new().on(axum::routing::MethodFilter::GET, get_status),\n"
                "    )\n",
            )
        },
        1_700_000_150,
    )
    unread_sha = _branch(
        root,
        base,
        "work/a_unread",
        {
            "src/routes/status.rs": _STATUS_RS.replace(
                _STATUS_REG, '    Router::new().route("/status", tower_ext::wrap(get_status))\n'
            )
        },
        1_700_000_200,
    )
    _branch(root, base, "work/b", {"src/client_b.rs": reader}, 1_700_000_300)
    plan = _plan(root, ["work/a_let_mr", "work/a_on", "work/a_unread", "work/b"])
    for branch in ("work/a_let_mr", "work/a_on", "work/a_unread"):
        assert _contract_ixs(plan, branch, "work/b") == [], branch
    with RustAdapter(root) as adapter:
        graph = adapter.extract(root, unread_sha)
    uncs = graph.files["src/routes/status.rs"].uncertainties
    assert any(u.kind == "unresolved_method_router" and u.scope_symbol is None for u in uncs), uncs

    # Positive catch: with the router held in a binding at base, a real `json!` key rename still holds the reader.
    root2, base2 = _init_repo(tmp_path / "let_mr", {**_BASE_FILES, "src/routes/status.rs": _STATUS_LET_MR})
    _branch(
        root2,
        base2,
        "work/a_rename",
        {"src/routes/status.rs": _STATUS_LET_MR.replace('"status": "ok"', '"state": "ok"')},
        1_700_000_100,
    )
    _branch(root2, base2, "work/b", {"src/client_b.rs": reader}, 1_700_000_200)
    plan2 = _plan(root2, ["work/a_rename", "work/b"])
    assert any(
        ix.target == "wire_field:http:app:GET/status:status" for ix in _contract_ixs(plan2, "work/a_rename", "work/b")
    )


def test_axum_nest_with_unreadable_inner_router_is_a_scoped_uncertainty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`.nest(prefix, router)` whose router cannot be read is an `unresolved_method_router` on app.rs, not a drop."""
    from rung.factory.adapters.rust import RustAdapter

    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    root, base = _init_repo(tmp_path, _BASE_FILES)
    unread_sha = _branch(
        root,
        base,
        "work/a_unread_nest",
        {"src/app.rs": _APP_RS.replace('.nest("/v1", api)', '.nest("/v1", tower_ext::wrap(api))')},
        1_700_000_100,
    )
    with RustAdapter(root) as adapter:
        before = adapter.extract(root, base).files["src/app.rs"].uncertainties
        after = adapter.extract(root, unread_sha).files["src/app.rs"].uncertainties
    assert not [u for u in before if u.kind == "unresolved_method_router"], before
    nested = [u for u in after if u.kind == "unresolved_method_router"]
    assert len(nested) == 1 and nested[0].scope_symbol is None, after
    assert nested[0].detail.startswith("nested router is not read: tower_ext::wrap(api)"), nested
    assert _git_cmd(root, "status", "--porcelain", "--ignored") == ""


# --- The error envelope: `impl IntoResponse for E` writes `json!` keys onto every route that can return `E` ---

# A crate-local stand-in for axum's `IntoResponse`: the test crate has no fetched dependencies, and rust-analyzer can
# only resolve `.into_response()` method calls when it knows the trait (on rustapi it resolves axum's own).
_ENV_WEB_RS = (
    "pub struct Response;\n"
    "\n"
    "pub trait IntoResponse {\n"
    "    fn into_response(self) -> Response;\n"
    "}\n"
)

_ENV_ERRORS_RS = (
    "use axum::http::StatusCode;\n"
    "use crate::web::{IntoResponse, Response};\n"
    "use axum::Json;\n"
    "use serde_json::json;\n"
    "\n"
    "#[derive(Debug)]\n"
    "pub enum AppError {\n"
    "    NotFound,\n"
    "    InvalidToken,\n"
    "}\n"
    "\n"
    "impl IntoResponse for AppError {\n"
    "    fn into_response(self) -> Response {\n"
    "        let (status, code) = match self {\n"
    "            AppError::NotFound => (StatusCode::NOT_FOUND, 40401),\n"
    "            AppError::InvalidToken => (StatusCode::UNAUTHORIZED, 40101),\n"
    "        };\n"
    '        let message = format!("{self:?}");\n'
    "        let body = match self {\n"
    '            AppError::NotFound => json!({ "code": code, "message": message, "missing": true }),\n'
    '            _ => json!({ "code": code, "message": message }),\n'
    "        };\n"
    "        (status, Json(body)).into_response()\n"
    "    }\n"
    "}\n"
)

_ENV_AUTH_RS = (
    "use axum::extract::Request;\n"
    "use axum::middleware::Next;\n"
    "use axum::response::Response;\n"
    "\n"
    "use crate::errors::AppError;\n"
    "\n"
    "pub async fn require_token(request: Request, next: Next) -> Result<Response, AppError> {\n"
    '    if request.headers().get("authorization").is_none() {\n'
    "        return Err(AppError::InvalidToken);\n"
    "    }\n"
    "    Ok(next.run(request).await)\n"
    "}\n"
)

_ENV_GET_OWNER = (
    "pub async fn get_owner(Path(id): Path<String>) -> Result<Json<Owner>, AppError> {\n"
    "    if id.is_empty() {\n"
    "        return Err(AppError::NotFound);\n"
    "    }\n"
    "    Ok(Json(Owner { name: id }))\n"
    "}\n"
)

_ENV_OWNER_RS = (
    "use crate::web::{IntoResponse, Response};\n"
    "use axum::{extract::Path, middleware, routing::get, Json, Router};\n"
    "use serde::Serialize;\n"
    "\n"
    "use crate::auth::require_token;\n"
    "use crate::errors::AppError;\n"
    "\n"
    "#[derive(Serialize)]\n"
    "pub struct Owner {\n"
    "    pub name: String,\n"
    "}\n"
    "\n"
    "#[derive(Serialize)]\n"
    "pub struct Notice {\n"
    "    pub message: String,\n"
    "}\n"
    "\n"
    "#[derive(Serialize)]\n"
    "pub struct Locked {\n"
    "    pub locked: bool,\n"
    "}\n"
    "\n"
    f"{_ENV_GET_OWNER}"
    "\n"
    "pub async fn get_notice() -> Result<Json<Notice>, AppError> {\n"
    '    Ok(Json(Notice { message: "hello".to_owned() }))\n'
    "}\n"
    "\n"
    "pub async fn get_locked() -> Json<Locked> {\n"
    "    Json(Locked { locked: true })\n"
    "}\n"
    "\n"
    "pub fn create_route() -> Router {\n"
    "    Router::new()\n"
    '        .route("/owners/{id}", get(get_owner))\n'
    '        .route("/notice", get(get_notice))\n'
    "}\n"
    "\n"
    "pub fn create_locked_route() -> Router {\n"
    "    Router::new()\n"
    '        .route("/locked", get(get_locked))\n'
    "        .route_layer(middleware::from_fn(require_token))\n"
    "}\n"
)

_ENV_FILES = {
    **_BASE_FILES,
    "src/lib.rs": _LIB_RS + "pub mod errors;\npub mod auth;\npub mod web;\npub mod client_e;\npub mod client_f;\n",
    "src/web.rs": _ENV_WEB_RS,
    "src/errors.rs": _ENV_ERRORS_RS,
    "src/auth.rs": _ENV_AUTH_RS,
    "src/routes/mod.rs": "pub mod cat;\npub mod dog;\npub mod owner;\npub mod status;\n",
    "src/routes/owner.rs": _ENV_OWNER_RS,
    "src/app.rs": _APP_RS.replace(
        "        .merge(routes::dog::create_route());\n",
        "        .merge(routes::dog::create_route())\n"
        "        .merge(routes::owner::create_route())\n"
        "        .merge(routes::owner::create_locked_route());\n",
    ),
    "src/client_e.rs": "",
    "src/client_f.rs": "",
}


def test_error_envelope_json_keys_hold_readers_on_routes_that_can_return_the_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from rung.factory.adapters.rust import RustAdapter

    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    assert _ENV_FILES["src/app.rs"] != _APP_RS
    root, base = _init_repo(tmp_path, _ENV_FILES)

    def reads(key: str) -> str:
        return f'        assert!(body["{key}"].is_string());\n'

    # Left side: rename the envelope key in both arms; add a new key; refactor a handler to convert the error itself.
    _branch(
        root,
        base,
        "work/a_rename",
        {"src/errors.rs": _ENV_ERRORS_RS.replace('"message": message', '"detail": message')},
        1_700_000_100,
    )
    _branch(
        root,
        base,
        "work/a_add",
        {"src/errors.rs": _ENV_ERRORS_RS.replace('"message": message })', '"message": message, "hint": "retry" })')},
        1_700_000_150,
    )
    refactor_sha = _branch(
        root,
        base,
        "work/a_refactor",
        {
            "src/routes/owner.rs": _ENV_OWNER_RS.replace(
                _ENV_GET_OWNER,
                "pub async fn get_owner(Path(id): Path<String>) -> Response {\n"
                "    if id.is_empty() {\n"
                "        return AppError::NotFound.into_response();\n"
                "    }\n"
                "    Json(Owner { name: id }).into_response()\n"
                "}\n",
            )
        },
        1_700_000_175,
    )
    # A second key-sharing error type in the same file, answering on the owners routes through a route_layer.
    second_sha = _branch(
        root,
        base,
        "work/a_second_type",
        {
            "src/errors.rs": _ENV_ERRORS_RS
            + "\n"
            "#[derive(Debug)]\n"
            "pub enum AuthError {\n"
            "    NotOwner,\n"
            "}\n"
            "\n"
            "impl IntoResponse for AuthError {\n"
            "    fn into_response(self) -> Response {\n"
            '        let body = json!({ "code": 40301, "message": "not the owner" });\n'
            "        (StatusCode::FORBIDDEN, Json(body)).into_response()\n"
            "    }\n"
            "}\n",
            "src/auth.rs": _ENV_AUTH_RS
            + "\n"
            "pub async fn require_owner(request: Request, next: Next) -> Result<Response, crate::errors::AuthError> {\n"
            '    if request.headers().get("x-owner").is_none() {\n'
            "        return Err(crate::errors::AuthError::NotOwner);\n"
            "    }\n"
            "    Ok(next.run(request).await)\n"
            "}\n",
            "src/routes/owner.rs": _ENV_OWNER_RS.replace(
                '        .route("/notice", get(get_notice))\n}\n',
                '        .route("/notice", get(get_notice))\n'
                "        .route_layer(middleware::from_fn(crate::auth::require_owner))\n}\n",
            ),
        },
        1_700_000_180,
    )
    # A delegating wrapper: `ApiError::Core(e) => e.into_response()` answers with AppError's envelope.
    wrapper_sha = _branch(
        root,
        base,
        "work/a_wrapper",
        {
            "src/errors.rs": _ENV_ERRORS_RS
            + "\n"
            "#[derive(Debug)]\n"
            "pub enum ApiError {\n"
            "    Core(AppError),\n"
            "}\n"
            "\n"
            "impl IntoResponse for ApiError {\n"
            "    fn into_response(self) -> Response {\n"
            "        match self {\n"
            "            ApiError::Core(e) => e.into_response(),\n"
            "        }\n"
            "    }\n"
            "}\n",
            "src/routes/owner.rs": _ENV_OWNER_RS.replace(
                _ENV_GET_OWNER,
                "pub async fn get_owner(Path(id): Path<String>) -> Result<Json<Owner>, crate::errors::ApiError> {\n"
                "    if id.is_empty() {\n"
                "        return Err(crate::errors::ApiError::Core(AppError::NotFound));\n"
                "    }\n"
                "    Ok(Json(Owner { name: id }))\n"
                "}\n",
            ),
        },
        1_700_000_190,
    )
    # Right side: readers of the envelope through the handler's `Result<_, AppError>` and through the route_layer.
    _branch(
        root,
        base,
        "work/b_handler",
        {"src/client_b.rs": _oneshot_test("owner_error", _get("/v1/owners/42"), reads("message"))},
        1_700_000_200,
    )
    _branch(
        root,
        base,
        "work/b_layer",
        {"src/client_c.rs": _oneshot_test("locked_error", _get("/v1/locked"), reads("message"))},
        1_700_000_300,
    )
    # Controls: another key, a route that cannot return AppError, a route whose own payload has `message`, unrelated.
    _branch(
        root,
        base,
        "work/c_code",
        {"src/client_d.rs": _oneshot_test("owner_code", _get("/v1/owners/42"), reads("code"))},
        1_700_000_400,
    )
    _branch(
        root,
        base,
        "work/c_status",
        {"src/client_e.rs": _oneshot_test("status_msg", _get("/status"), reads("message"))},
        1_700_000_500,
    )
    _branch(
        root,
        base,
        "work/c_notice",
        {"src/client_f.rs": _oneshot_test("notice_msg", _get("/v1/notice"), reads("message"))},
        1_700_000_600,
    )
    _branch(root, base, "work/c_unrelated", {"src/unrelated.rs": "pub fn ping() -> i32 {\n    2\n}\n"}, 1_700_000_700)

    refs = [
        "work/a_rename",
        "work/a_add",
        "work/a_refactor",
        "work/a_second_type",
        "work/a_wrapper",
        "work/b_handler",
        "work/b_layer",
        "work/c_code",
        "work/c_status",
        "work/c_notice",
        "work/c_unrelated",
    ]
    plan = _plan(root, refs)

    handler = _contract_ixs(plan, "work/a_rename", "work/b_handler")
    assert any(ix.target == "wire_field:http:app:GET/v1/owners/*:message" for ix in handler), handler
    layer = _contract_ixs(plan, "work/a_rename", "work/b_layer")
    assert any(ix.target == "wire_field:http:app:GET/v1/locked:message" for ix in layer), layer
    assert {"work/b_handler", "work/b_layer"} <= set(plan.held)
    for control in ("work/c_code", "work/c_status", "work/c_notice"):
        assert not _hard(_pair(plan, "work/a_rename", control)), (control, _pair(plan, "work/a_rename", control))
        assert control not in plan.held, control
    for left in ("work/a_add", "work/a_refactor", "work/a_second_type", "work/a_wrapper"):
        for right in ("work/b_handler", "work/b_layer", "work/c_code"):
            assert not _hard(_pair(plan, left, right)), (left, right, _pair(plan, left, right))
    # Left-vs-left pairs (text conflicts on the same lines, behaviour/interface rules on `into_response` and
    # `get_owner`) are not envelope facts; against every reader, only the rename holds, and only on `message`.
    readers = ("work/b_handler", "work/b_layer", "work/c_code", "work/c_status", "work/c_notice")
    for ix in _hard(plan.interactions):
        if {ix.left, ix.right} & set(readers):
            assert "work/a_rename" in (ix.left, ix.right) and ix.target.endswith(":message"), ix
    assert "work/c_unrelated" in plan.waves[0].refs and plan.waves[0].mode == "parallel_batch"
    assert "work/c_unrelated" not in plan.held
    assert not any("work/c_unrelated" in (ix.left, ix.right) for ix in plan.interactions)

    # The facts: each envelope key is defined once per route, in the file that writes it, only where AppError can be
    # returned (`/status` cannot), and not where the route's own payload already has the key (`/v1/notice`).
    with RustAdapter(root) as adapter:
        graph = adapter.extract(root, base)
    env = [c for c in graph.files["src/errors.rs"].contracts if c.kind == "wire_field" and c.mode == "define"]
    owned = {(c.owner_id, c.key_parts) for c in env}
    for route in ("http:app:GET/v1/owners/*", "http:app:GET/v1/locked"):
        assert {(route, ("code",)), (route, ("message",)), (route, ("missing",))} <= owned, owned
        assert sum(1 for c in env if c.owner_id == route and c.key_parts == ("message",)) == 1
    assert not any(o == "http:app:GET/status" for o, _ in owned), owned
    assert ("http:app:GET/v1/notice", ("code",)) in owned
    assert ("http:app:GET/v1/notice", ("message",)) not in owned
    assert not any(o.startswith(("http:app:GET/v1/cats", "http:app:GET/v1/dogs")) for o, _ in owned), owned
    assert all(c.span.file == "src/errors.rs" for c in env)

    # The owners routes keep their envelope defines through each left-side change that leaves the envelope alone:
    # a handler converting the error itself, a second key-sharing type in the same file, a delegating wrapper.
    with RustAdapter(root) as adapter:
        for sha_val in (refactor_sha, second_sha, wrapper_sha):
            after = adapter.extract(root, sha_val).files["src/errors.rs"].contracts
            msg = [c for c in after if c.owner_id == "http:app:GET/v1/owners/*" and c.key_parts == ("message",)]
            assert len(msg) == 1 and msg[0].mode == "define", (sha_val, msg)
    assert _git_cmd(root, "status", "--porcelain", "--ignored") == ""


_API_ERROR_RS = (
    "use axum::Json;\n"
    "use serde_json::json;\n"
    "\n"
    "use crate::web::{IntoResponse, Response};\n"
    "\n"
    "#[derive(Debug)]\n"
    "pub enum ApiError {\n"
    "    Bad,\n"
    "}\n"
    "\n"
    "impl IntoResponse for ApiError {\n"
    "    fn into_response(self) -> Response {\n"
    "        match self {\n"
    '            ApiError::Bad => Json(json!({ "code": 40001, "message": "bad request" })).into_response(),\n'
    "        }\n"
    "    }\n"
    "}\n"
)


def test_keyed_error_envelope_keeps_its_defines_when_it_gains_a_delegating_arm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A keyed envelope that starts handing one arm to AppError still answers with its own keys on its routes."""
    from rung.factory.adapters.rust import RustAdapter

    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    files = {
        **_ENV_FILES,
        "src/lib.rs": _ENV_FILES["src/lib.rs"] + "pub mod api_error;\n",
        "src/api_error.rs": _API_ERROR_RS,
        "src/routes/owner.rs": _ENV_OWNER_RS.replace(
            _ENV_GET_OWNER,
            "pub async fn get_owner(Path(id): Path<String>) -> Result<Json<Owner>, crate::api_error::ApiError> {\n"
            "    if id.is_empty() {\n"
            "        return Err(crate::api_error::ApiError::Bad);\n"
            "    }\n"
            "    Ok(Json(Owner { name: id }))\n"
            "}\n",
        ),
    }
    root, base = _init_repo(tmp_path, files)
    deleg_sha = _branch(
        root,
        base,
        "work/a_deleg",
        {
            "src/api_error.rs": _API_ERROR_RS.replace(
                "    Bad,\n", "    Bad,\n    Core(crate::errors::AppError),\n"
            ).replace(
                "        }\n    }\n}\n", "            ApiError::Core(e) => e.into_response(),\n        }\n    }\n}\n"
            )
        },
        1_700_000_100,
    )
    _branch(
        root,
        base,
        "work/a_rename_api",
        {"src/api_error.rs": _API_ERROR_RS.replace('"message": "bad request"', '"detail": "bad request"')},
        1_700_000_200,
    )
    _branch(
        root,
        base,
        "work/b_handler",
        {
            "src/client_b.rs": _oneshot_test(
                "owner_error", _get("/v1/owners/42"), '        assert!(body["message"].is_string());\n'
            )
        },
        1_700_000_300,
    )

    plan = _plan(root, ["work/a_deleg", "work/a_rename_api", "work/b_handler"])
    caught = _contract_ixs(plan, "work/a_rename_api", "work/b_handler")
    assert any(ix.target == "wire_field:http:app:GET/v1/owners/*:message" for ix in caught), caught
    assert not _hard(_pair(plan, "work/a_deleg", "work/b_handler")), _pair(plan, "work/a_deleg", "work/b_handler")

    with RustAdapter(root) as adapter:
        for sha_val in (base, deleg_sha):
            api = adapter.extract(root, sha_val).files["src/api_error.rs"].contracts
            owned = {(c.owner_id, c.key_parts) for c in api if c.kind == "wire_field" and c.mode == "define"}
            assert {("http:app:GET/v1/owners/*", ("code",)), ("http:app:GET/v1/owners/*", ("message",))} <= owned, (
                sha_val,
                owned,
            )
    assert _git_cmd(root, "status", "--porcelain", "--ignored") == ""
_WRAPPER_ARM = "            ApiError::Core(e) => e.into_response(),\n"


def _owner_returning(err: str, ctor: str) -> str:
    return _ENV_OWNER_RS.replace(
        _ENV_GET_OWNER,
        f"pub async fn get_owner(Path(id): Path<String>) -> Result<Json<Owner>, {err}> {{\n"
        "    if id.is_empty() {\n"
        f"        return Err({ctor});\n"
        "    }\n"
        "    Ok(Json(Owner { name: id }))\n"
        "}\n",
    )


def test_delegating_envelope_defines_every_key_a_reachable_arm_still_answers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file defines a key on a route while some arm reachable from its `IntoResponse` impl still answers it."""
    from rung.factory.adapters.rust import RustAdapter

    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    reader = _oneshot_test("owner_error", _get("/v1/owners/42"), '        assert!(body["message"].is_string());\n')
    owners_msg = "wire_field:http:app:GET/v1/owners/*:message"

    # 1. A pure wrapper beside AppError in errors.rs gains a keyed arm of its own: AppError's keys stay answered.
    wrapper = (
        "\n"
        "#[derive(Debug)]\n"
        "pub enum ApiError {\n"
        "    Core(AppError),\n"
        "}\n"
        "\n"
        "impl IntoResponse for ApiError {\n"
        "    fn into_response(self) -> Response {\n"
        "        match self {\n"
        f"{_WRAPPER_ARM}"
        "        }\n"
        "    }\n"
        "}\n"
    )
    files = {
        **_ENV_FILES,
        "src/errors.rs": _ENV_ERRORS_RS + wrapper,
        "src/routes/owner.rs": _owner_returning(
            "crate::errors::ApiError", "crate::errors::ApiError::Core(AppError::NotFound)"
        ),
    }
    root, base = _init_repo(tmp_path / "wrapper", files)
    variant = wrapper.replace("    Core(AppError),\n", "    Core(AppError),\n    RateLimited,\n").replace(
        _WRAPPER_ARM,
        _WRAPPER_ARM + "            ApiError::RateLimited => (\n"
        "                StatusCode::TOO_MANY_REQUESTS,\n"
        '                Json(json!({ "error": "slow down" })),\n'
        "            )\n"
        "                .into_response(),\n",
    )
    variant_sha = _branch(root, base, "work/a_variant", {"src/errors.rs": _ENV_ERRORS_RS + variant}, 1_700_000_100)
    _branch(
        root,
        base,
        "work/a_rename_core",
        {"src/errors.rs": _ENV_ERRORS_RS.replace('"message": message', '"detail": message') + wrapper},
        1_700_000_200,
    )
    _branch(root, base, "work/b_handler", {"src/client_b.rs": reader}, 1_700_000_300)
    plan = _plan(root, ["work/a_variant", "work/a_rename_core", "work/b_handler"])
    caught = _contract_ixs(plan, "work/a_rename_core", "work/b_handler")
    assert any(ix.target == owners_msg for ix in caught), caught
    assert not _hard(_pair(plan, "work/a_variant", "work/b_handler")), _pair(plan, "work/a_variant", "work/b_handler")
    with RustAdapter(root) as adapter:
        for sha_val, extra in ((base, set()), (variant_sha, {("error",)})):
            ctrs = adapter.extract(root, sha_val).files["src/errors.rs"].contracts
            owned = {c.key_parts for c in ctrs if c.owner_id == "http:app:GET/v1/owners/*" and c.mode == "define"}
            assert owned == {("code",), ("message",), ("missing",)} | extra, (sha_val, owned)

    # 2. A keyed envelope that also delegates turns its keyed arm into a delegation: every arm still answers.
    api_error = (
        "use axum::Json;\n"
        "use serde_json::json;\n"
        "\n"
        "use crate::errors::AppError;\n"
        "use crate::web::{IntoResponse, Response};\n"
        "\n"
        "#[derive(Debug)]\n"
        "pub enum ApiError {\n"
        "    Bad,\n"
        "    Core(AppError),\n"
        "}\n"
        "\n"
        "impl IntoResponse for ApiError {\n"
        "    fn into_response(self) -> Response {\n"
        "        match self {\n"
        '            ApiError::Bad => Json(json!({ "code": 40001, "message": "bad request" })).into_response(),\n'
        f"{_WRAPPER_ARM}"
        "        }\n"
        "    }\n"
        "}\n"
    )
    files2 = {
        **_ENV_FILES,
        "src/lib.rs": _ENV_FILES["src/lib.rs"] + "pub mod api_error;\n",
        "src/api_error.rs": api_error,
        "src/routes/owner.rs": _owner_returning("crate::api_error::ApiError", "crate::api_error::ApiError::Bad"),
    }
    root2, base2 = _init_repo(tmp_path / "unify", files2)
    unify_sha = _branch(
        root2,
        base2,
        "work/a_unify",
        {
            "src/api_error.rs": api_error.replace(
                'Json(json!({ "code": 40001, "message": "bad request" })).into_response()',
                "AppError::NotFound.into_response()",
            )
        },
        1_700_000_100,
    )
    _branch(root2, base2, "work/b_handler", {"src/client_b.rs": reader}, 1_700_000_200)
    plan2 = _plan(root2, ["work/a_unify", "work/b_handler"])
    assert not _hard(_pair(plan2, "work/a_unify", "work/b_handler")), _pair(plan2, "work/a_unify", "work/b_handler")
    with RustAdapter(root2) as adapter:
        for sha_val in (base2, unify_sha):
            ctrs = adapter.extract(root2, sha_val).files["src/api_error.rs"].contracts
            owned = {c.key_parts for c in ctrs if c.owner_id == "http:app:GET/v1/owners/*" and c.mode == "define"}
            assert owned == {("code",), ("message",), ("missing",)}, (sha_val, owned)
    assert _git_cmd(root, "status", "--porcelain", "--ignored") == ""
    assert _git_cmd(root2, "status", "--porcelain", "--ignored") == ""


# --- The envelope reader follows the readable conversion forms (Ruling R13) ---

_PURE_API_ERROR_HEAD = (
    "use crate::errors::AppError;\n"
    "use crate::web::{IntoResponse, Response};\n"
    "\n"
    "#[derive(Debug)]\n"
    "pub enum ApiError {\n"
    "    Core(AppError),\n"
    "}\n"
    "\n"
)


def _pure_api_error(arm: str, extra: str = "") -> str:
    """`src/api_error.rs`: a pure wrapper whose one arm hands `e: AppError` over with `arm`."""
    return (
        _PURE_API_ERROR_HEAD + "impl IntoResponse for ApiError {\n"
        "    fn into_response(self) -> Response {\n"
        "        match self {\n"
        f"            ApiError::Core(e) => {arm},\n"
        "        }\n"
        "    }\n"
        "}\n" + extra
    )


_RESPOND_HELPER = "\nfn respond<T: IntoResponse>(t: T) -> Response {\n    t.into_response()\n}\n"
_FROM_APP_ERROR = (
    "\nimpl From<AppError> for Response {\n    fn from(e: AppError) -> Self {\n        e.into_response()\n    }\n}\n"
)
_READS_MESSAGE = '        assert!(body["message"].is_string());\n'
_OWNERS_MSG_READER = {"src/client_b.rs": _oneshot_test("owner_error", _get("/v1/owners/42"), _READS_MESSAGE)}
_LOCKED_MSG_READER = {"src/client_c.rs": _oneshot_test("locked_error", _get("/v1/locked"), _READS_MESSAGE)}

# AppError's inline `json!` match moved into a same-file helper returning the body.
_ENV_ERRORS_BODY_RS = _ENV_ERRORS_RS.replace(
    "        let body = match self {\n"
    '            AppError::NotFound => json!({ "code": code, "message": message, "missing": true }),\n'
    '            _ => json!({ "code": code, "message": message }),\n'
    "        };\n",
    "        let body = error_body(&self, code, message);\n",
) + (
    "\n"
    "fn error_body(err: &AppError, code: u32, message: String) -> serde_json::Value {\n"
    "    match err {\n"
    '        AppError::NotFound => json!({ "code": code, "message": message, "missing": true }),\n'
    '        _ => json!({ "code": code, "message": message }),\n'
    "    }\n"
    "}\n"
)


def _api_error_files(api_error: str, errors: str = _ENV_ERRORS_RS) -> dict[str, str]:
    return {
        **_ENV_FILES,
        "src/lib.rs": _ENV_FILES["src/lib.rs"] + "pub mod api_error;\n",
        "src/api_error.rs": api_error,
        "src/errors.rs": errors,
        "src/routes/owner.rs": _owner_returning(
            "crate::api_error::ApiError", "crate::api_error::ApiError::Core(AppError::NotFound)"
        ),
    }


def _route_defines(adapter: Any, root: Path, sha_val: str, rel: str, route: str) -> set[tuple[str, ...]]:
    ctrs = adapter.extract(root, sha_val).files[rel].contracts
    return {c.key_parts for c in ctrs if c.kind == "wire_field" and c.owner_id == route and c.mode == "define"}


def test_envelope_reader_follows_ufcs_conversion_helpers_and_json_helper_bodies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rewriting a readable delegation or envelope body into another readable form removes no define."""
    from rung.factory.adapters.rust import RustAdapter

    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    owners, locked = "http:app:GET/v1/owners/*", "http:app:GET/v1/locked"
    all_keys = {("code",), ("message",), ("missing",)}
    root, base = _init_repo(tmp_path, _api_error_files(_pure_api_error("e.into_response()")))
    forms = {
        "work/a_ufcs": _pure_api_error("IntoResponse::into_response(e)"),
        "work/a_qualified": _pure_api_error("<AppError as IntoResponse>::into_response(e)"),
        "work/a_helper": _pure_api_error("respond(e)", _RESPOND_HELPER),
        "work/a_into": _pure_api_error("e.into()", _FROM_APP_ERROR),
        "work/a_from": _pure_api_error("Response::from(e)", _FROM_APP_ERROR),
    }
    form_shas = {
        name: _branch(root, base, name, {"src/api_error.rs": text}, 1_700_000_100 + i)
        for i, (name, text) in enumerate(forms.items())
    }
    body_sha = _branch(root, base, "work/a_body", {"src/errors.rs": _ENV_ERRORS_BODY_RS}, 1_700_000_200)
    _branch(root, base, "work/b_handler", _OWNERS_MSG_READER, 1_700_000_300)
    _branch(root, base, "work/b_layer", _LOCKED_MSG_READER, 1_700_000_400)

    lefts = [*forms, "work/a_body"]
    plan = _plan(root, [*lefts, "work/b_handler", "work/b_layer"])
    for left in lefts:
        for right in ("work/b_handler", "work/b_layer"):
            assert not _hard(_pair(plan, left, right)), (left, right, _pair(plan, left, right))

    with RustAdapter(root) as adapter:
        for sha_val in (base, *form_shas.values()):
            assert _route_defines(adapter, root, sha_val, "src/api_error.rs", owners) == all_keys, sha_val
        for sha_val in (base, body_sha):
            for route in (owners, locked):
                assert _route_defines(adapter, root, sha_val, "src/errors.rs", route) == all_keys, (sha_val, route)
    assert _git_cmd(root, "status", "--porcelain", "--ignored") == ""


def test_envelope_key_renames_hold_through_ufcs_pass_through_helpers_and_json_helper_bodies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real rename still holds when the route reaches the envelope through each newly readable form."""
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    owners_msg = "wire_field:http:app:GET/v1/owners/*:message"
    locked_msg = "wire_field:http:app:GET/v1/locked:message"

    # 1. The owners route reaches AppError only through the ApiError arm's hand-over (UFCS, qualified path, `.into()`
    #    or `Response::from` through an in-crate `From`): renaming AppError's `message` holds its reader.
    hand_overs = {
        "ufcs": _pure_api_error("IntoResponse::into_response(e)"),
        "qualified": _pure_api_error("<AppError as IntoResponse>::into_response(e)"),
        "into": _pure_api_error("e.into()", _FROM_APP_ERROR),
        "from": _pure_api_error("Response::from(e)", _FROM_APP_ERROR),
    }
    roots = []
    for form, api_error in hand_overs.items():
        root, base = _init_repo(tmp_path / form, _api_error_files(api_error))
        roots.append(root)
        _branch(
            root,
            base,
            "work/a_rename_core",
            {"src/errors.rs": _ENV_ERRORS_RS.replace('"message": message', '"detail": message')},
            1_700_000_100,
        )
        _branch(root, base, "work/b_handler", _OWNERS_MSG_READER, 1_700_000_200)
        plan = _plan(root, ["work/a_rename_core", "work/b_handler"])
        caught = _contract_ixs(plan, "work/a_rename_core", "work/b_handler")
        assert any(ix.target == owners_msg for ix in caught), (form, caught)

    # 2. AppError builds its body in `error_body`, and the owners route reaches it through a generic `respond(e)`:
    #    renaming `message` inside `error_body` holds the owners reader (helper + body) and the locked one (body).
    files = _api_error_files(_pure_api_error("respond(e)", _RESPOND_HELPER), _ENV_ERRORS_BODY_RS)
    root2, base2 = _init_repo(tmp_path / "helper", files)
    _branch(
        root2,
        base2,
        "work/a_rename_body",
        {"src/errors.rs": _ENV_ERRORS_BODY_RS.replace('"message": message', '"detail": message')},
        1_700_000_100,
    )
    _branch(root2, base2, "work/b_handler", _OWNERS_MSG_READER, 1_700_000_200)
    _branch(root2, base2, "work/b_layer", _LOCKED_MSG_READER, 1_700_000_300)
    plan2 = _plan(root2, ["work/a_rename_body", "work/b_handler", "work/b_layer"])
    caught2 = _contract_ixs(plan2, "work/a_rename_body", "work/b_handler")
    assert any(ix.target == owners_msg for ix in caught2), caught2
    caught3 = _contract_ixs(plan2, "work/a_rename_body", "work/b_layer")
    assert any(ix.target == locked_msg for ix in caught3), caught3
    for root in roots:
        assert _git_cmd(root, "status", "--porcelain", "--ignored") == ""
    assert _git_cmd(root2, "status", "--porcelain", "--ignored") == ""


# --- Route evidence inside the envelope's own file (Ruling R14) ---

_AUTH_ERROR_RS = (
    "use axum::Json;\n"
    "use serde_json::json;\n"
    "\n"
    "use crate::web::{IntoResponse, Response};\n"
    "\n"
    "#[derive(Debug)]\n"
    "pub enum AuthError {\n"
    "    Missing,\n"
    "}\n"
    "\n"
    "impl IntoResponse for AuthError {\n"
    "    fn into_response(self) -> Response {\n"
    '        Json(json!({ "message": "sign in", "realm": "api" })).into_response()\n'
    "    }\n"
    "}\n"
)
_DENIED_FN = "pub fn denied() -> Response {\n    AppError::InvalidToken.into_response()\n}\n"
_GUARD_ARM = (
    '    if request.headers().get("x-key").is_none() {\n        return AppError::InvalidToken.into_response();\n'
)
_AUTH_MISSING = "crate::auth_error::AuthError::Missing.into_response()"
# errors.rs also holds route evidence: a helper handlers call, and a middleware fn.
_ERRORS_EVIDENCE_RS = _ENV_ERRORS_RS + (
    "\n"
    f"{_DENIED_FN}"
    "\n"
    "pub fn refuse() -> Response {\n"
    f"    {_AUTH_MISSING}\n"
    "}\n"
    "\n"
    "pub async fn guard(request: axum::extract::Request, next: axum::middleware::Next) -> Response {\n"
    f"{_GUARD_ARM}"
    "    }\n"
    "    next.run(request).await\n"
    "}\n"
)
_OWNER_EVIDENCE_RS = (
    _ENV_OWNER_RS.replace(
        _ENV_GET_OWNER,
        "pub async fn get_owner(Path(id): Path<String>) -> Response {\n"
        '    if id == "0" {\n'
        "        return crate::errors::denied();\n"
        "    }\n"
        "    if id.is_empty() {\n"
        "        return AppError::NotFound.into_response();\n"
        "    }\n"
        "    Json(Owner { name: id }).into_response()\n"
        "}\n"
        "\n"
        "pub async fn get_secret() -> Response {\n"
        "    crate::errors::refuse()\n"
        "}\n",
    )
    .replace(
        '        .route("/notice", get(get_notice))\n',
        '        .route("/notice", get(get_notice))\n        .route("/secret", get(get_secret))\n',
    )
    .replace(
        "        .route_layer(middleware::from_fn(require_token))\n",
        "        .route_layer(middleware::from_fn(require_token))\n"
        "        .route_layer(middleware::from_fn(crate::errors::guard))\n",
    )
)


def test_route_evidence_in_the_envelope_file_defines_the_keys_of_the_types_it_reaches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A helper or middleware fn in errors.rs switching to AuthError keeps errors.rs's defines; a real rename holds."""
    from rung.factory.adapters.rust import RustAdapter

    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    files = {
        **_ENV_FILES,
        "src/lib.rs": _ENV_FILES["src/lib.rs"] + "pub mod auth_error;\n",
        "src/auth_error.rs": _AUTH_ERROR_RS,
        "src/errors.rs": _ERRORS_EVIDENCE_RS,
        "src/routes/owner.rs": _OWNER_EVIDENCE_RS,
    }
    assert _OWNER_EVIDENCE_RS.count("crate::errors::") == 4  # the `use`, two helper calls, the guard layer
    root, base = _init_repo(tmp_path, files)
    denied = _DENIED_FN.replace("AppError::InvalidToken.into_response()", _AUTH_MISSING)
    denied_sha = _branch(
        root, base, "work/a_denied", {"src/errors.rs": _ERRORS_EVIDENCE_RS.replace(_DENIED_FN, denied)}, 1_700_000_100
    )
    guard = _GUARD_ARM.replace("AppError::InvalidToken.into_response()", _AUTH_MISSING)
    guard_sha = _branch(
        root, base, "work/a_guard", {"src/errors.rs": _ERRORS_EVIDENCE_RS.replace(_GUARD_ARM, guard)}, 1_700_000_200
    )
    _branch(
        root,
        base,
        "work/a_rename_auth",
        {"src/auth_error.rs": _AUTH_ERROR_RS.replace('"message": "sign in"', '"detail": "sign in"')},
        1_700_000_300,
    )
    _branch(root, base, "work/b_handler", _OWNERS_MSG_READER, 1_700_000_400)
    _branch(root, base, "work/b_layer", _LOCKED_MSG_READER, 1_700_000_500)
    secret = {"src/client_d.rs": _oneshot_test("secret_error", _get("/v1/secret"), _READS_MESSAGE)}
    _branch(root, base, "work/b_secret", secret, 1_700_000_600)

    refs = ["work/a_denied", "work/a_guard", "work/a_rename_auth", "work/b_handler", "work/b_layer", "work/b_secret"]
    plan = _plan(root, refs)
    assert not _hard(_pair(plan, "work/a_denied", "work/b_handler")), _pair(plan, "work/a_denied", "work/b_handler")
    assert not _hard(_pair(plan, "work/a_guard", "work/b_layer")), _pair(plan, "work/a_guard", "work/b_layer")
    caught = _contract_ixs(plan, "work/a_rename_auth", "work/b_secret")
    assert any(ix.target == "wire_field:http:app:GET/v1/secret:message" for ix in caught), caught

    with RustAdapter(root) as adapter:
        for route, sha_val in (("http:app:GET/v1/owners/*", denied_sha), ("http:app:GET/v1/locked", guard_sha)):
            before = _route_defines(adapter, root, base, "src/errors.rs", route)
            assert {("code",), ("message",), ("missing",)} <= before, (route, before)
            assert before <= _route_defines(adapter, root, sha_val, "src/errors.rs", route), route
    assert _git_cmd(root, "status", "--porcelain", "--ignored") == ""


# --- Route evidence defines envelope keys only in envelope files (Ruling R15) ---

_NOTE_RS = "use serde::Serialize;\n\n#[derive(Serialize)]\npub struct Note {\n    pub message: String,\n}\n"
_HELPER_GUARD_ARM = "        return AppError::InvalidToken.into_response();\n"
# helpers.rs holds route evidence (a helper a handler calls, a middleware fn) but no `IntoResponse` impl.
_HELPERS_RS = (
    "use crate::errors::AppError;\n"
    "use crate::web::{IntoResponse, Response};\n"
    "\n"
    f"{_DENIED_FN}"
    "\n"
    "pub async fn guard(request: axum::extract::Request, next: axum::middleware::Next) -> Response {\n"
    '    if request.headers().get("x-key").is_none() {\n'
    f"{_HELPER_GUARD_ARM}"
    "    }\n"
    "    next.run(request).await\n"
    "}\n"
)
_GET_SECRET = (
    "pub async fn get_secret(Path(id): Path<String>) -> Response {\n"
    "    if id.is_empty() {\n"
    "        return crate::helpers::denied();\n"
    "    }\n"
    "    AppError::NotFound.into_response()\n"
    "}\n"
)
_R15_OWNER_RS = (
    _ENV_OWNER_RS.replace(_ENV_GET_OWNER, _ENV_GET_OWNER + "\n" + _GET_SECRET)
    .replace(
        '        .route("/notice", get(get_notice))\n',
        '        .route("/notice", get(get_notice))\n        .route("/secret/{id}", get(get_secret))\n',
    )
    .replace(
        "        .route_layer(middleware::from_fn(require_token))\n",
        "        .route_layer(middleware::from_fn(require_token))\n"
        "        .route_layer(middleware::from_fn(crate::helpers::guard))\n",
    )
)
# app.rs runs AppError-returning middleware over every /v1 route.
_R15_APP_RS = _ENV_FILES["src/app.rs"].replace(
    "        .merge(routes::owner::create_locked_route());\n",
    "        .merge(routes::owner::create_locked_route())\n"
    "        .route_layer(axum::middleware::from_fn(crate::auth::require_token));\n",
)


def test_route_evidence_outside_envelope_files_defines_no_envelope_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Handler, helper and middleware files without an `IntoResponse` impl define no envelope keys (R15): editing
    them never removes one (F1-F4), while a rename in the envelope file still holds."""
    from rung.factory.adapters.rust import RustAdapter

    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    files = {
        **_ENV_FILES,
        "src/lib.rs": _ENV_FILES["src/lib.rs"] + "pub mod auth_error;\npub mod helpers;\npub mod note;\n",
        "src/app.rs": _R15_APP_RS,
        "src/auth_error.rs": _AUTH_ERROR_RS,
        "src/helpers.rs": _HELPERS_RS,
        "src/note.rs": _NOTE_RS,
        "src/routes/owner.rs": _R15_OWNER_RS,
    }
    assert _R15_APP_RS != _ENV_FILES["src/app.rs"] and _R15_OWNER_RS.count("crate::helpers::") == 2
    root, base = _init_repo(tmp_path, files)
    # F1: owner.rs only, get_owner's payload becomes a struct from another file that also has `message`.
    swap = _ENV_GET_OWNER.replace("Json<Owner>", "Json<crate::note::Note>").replace(
        "Ok(Json(Owner { name: id }))", "Ok(Json(crate::note::Note { message: id }))"
    )
    swap_owner = _R15_OWNER_RS.replace(_ENV_GET_OWNER, swap)
    _branch(root, base, "work/a_swap", {"src/routes/owner.rs": swap_owner}, 1_700_000_100)
    # F2: owner.rs only, get_owner becomes infallible; app.rs's layer still answers with AppError.
    infallible = "pub async fn get_owner(Path(id): Path<String>) -> Json<Owner> {\n    Json(Owner { name: id })\n}\n"
    _branch(
        root,
        base,
        "work/a_infallible",
        {"src/routes/owner.rs": _R15_OWNER_RS.replace(_ENV_GET_OWNER, infallible)},
        1_700_000_200,
    )
    # F3: helpers.rs only, the helper /v1/secret calls switches from AppError to AuthError.
    denied = _DENIED_FN.replace("AppError::InvalidToken.into_response()", _AUTH_MISSING)
    _branch(
        root, base, "work/a_helper", {"src/helpers.rs": _HELPERS_RS.replace(_DENIED_FN, denied)}, 1_700_000_300
    )
    # F4: helpers.rs only, the middleware on /v1/locked switches from AppError to AuthError.
    guard = _HELPER_GUARD_ARM.replace("AppError::InvalidToken.into_response()", _AUTH_MISSING)
    guard_sha = _branch(
        root, base, "work/a_guard", {"src/helpers.rs": _HELPERS_RS.replace(_HELPER_GUARD_ARM, guard)}, 1_700_000_400
    )
    # Positive: AppError's `message` renamed in the envelope file.
    _branch(
        root,
        base,
        "work/a_rename",
        {"src/errors.rs": _ENV_ERRORS_RS.replace('"message": message', '"detail": message')},
        1_700_000_500,
    )
    _branch(root, base, "work/b_handler", _OWNERS_MSG_READER, 1_700_000_600)
    _branch(root, base, "work/b_layer", _LOCKED_MSG_READER, 1_700_000_700)
    secret = {"src/client_d.rs": _oneshot_test("secret_error", _get("/v1/secret/1"), _READS_MESSAGE)}
    _branch(root, base, "work/b_secret", secret, 1_700_000_800)

    lefts = ["work/a_swap", "work/a_infallible", "work/a_helper", "work/a_guard", "work/a_rename"]
    plan = _plan(root, [*lefts, "work/b_handler", "work/b_layer", "work/b_secret"])
    controls = (
        ("work/a_swap", "work/b_handler"),
        ("work/a_infallible", "work/b_handler"),
        ("work/a_helper", "work/b_secret"),
        ("work/a_guard", "work/b_layer"),
    )
    held = [(ix.left, ix.right, ix.target) for left, right in controls for ix in _hard(_pair(plan, left, right))]
    assert held == [], held
    for right, route in (
        ("work/b_handler", "owners/*"),
        ("work/b_layer", "locked"),
        ("work/b_secret", "secret/*"),
    ):
        caught = _contract_ixs(plan, "work/a_rename", right)
        assert any(ix.target == f"wire_field:http:app:GET/v1/{route}:message" for ix in caught), (right, caught)

    # The facts: envelope keys are defined in errors.rs (and auth_error.rs), never in the evidence-only files.
    with RustAdapter(root) as adapter:
        for sha_val in (base, guard_sha):
            graph = adapter.extract(root, sha_val)
            for rel in ("src/helpers.rs", "src/routes/owner.rs", "src/app.rs", "src/auth.rs"):
                envelope = [
                    c
                    for c in graph.files[rel].contracts
                    if c.kind == "wire_field" and c.mode == "define" and c.key_parts in {("code",), ("missing",)}
                ]
                assert envelope == [], (sha_val, rel, envelope)
        assert _route_defines(adapter, root, base, "src/errors.rs", "http:app:GET/v1/secret/*") == {
            ("code",),
            ("message",),
            ("missing",),
        }
    assert _git_cmd(root, "status", "--porcelain", "--ignored") == ""


# --- Route reads through a chain of test helpers (2026-12-21 Rust factory trial) ----------------------------------
# Workers' test files wrap the request builder in two or more helpers (`get(app, uri)` -> `send(app, GET, uri)`). One
# hop was read; the second made every such file a `dynamic_route_read`, which met every route change: 13 of 45 gate
# calls were `incomplete` for that alone. The path is a literal at the test's own call: read it there.


def _helper_chain_client(path: str, hops: int) -> str:
    """A test module whose request reaches `Request::builder()` through `hops` helpers; the path is a literal."""
    lines = [
        "#[cfg(test)]",
        "mod tests {",
        "    use axum::body::Body;",
        "    use axum::http::{Method, Request, StatusCode};",
        "    use axum::Router;",
        "    use tower::ServiceExt;",
        "",
        "    use crate::app::create_app;",
        "",
        "    async fn h1(app: Router, method: Method, uri: &str) -> StatusCode {",
        "        let request = Request::builder().method(method).uri(uri).body(Body::empty()).unwrap();",
        "        app.oneshot(request).await.unwrap().status()",
        "    }",
    ]
    for k in range(2, hops + 1):
        call = f"h{k - 1}(app, Method::GET, uri)" if k == 2 else f"h{k - 1}(app, uri)"
        lines += ["", f"    async fn h{k}(app: Router, uri: &str) -> StatusCode {{", f"        {call}.await", "    }"]
    top = f'h{hops}(create_app(), Method::GET, "{path}")' if hops == 1 else f'h{hops}(create_app(), "{path}")'
    lines += ["", "    #[tokio::test]", "    async fn serves() {", f"        assert_eq!({top}.await, StatusCode::OK);",
              "    }", "}", ""]
    return "\n".join(lines)


def test_a_route_read_through_a_chain_of_test_helpers_is_read_at_the_test_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    root, base = _init_repo(tmp_path, _BASE_FILES)
    _branch(root, base, "work/a", {"src/routes/status.rs": _STATUS_RS.replace('.route("/status",',
                                                                            '.route("/status/health",')}, 1_700_000_100)
    _branch(root, base, "work/b2", {"src/client_b.rs": _helper_chain_client("/status", 2)}, 1_700_000_200)
    _branch(root, base, "work/b4", {"src/client_c.rs": _helper_chain_client("/status", 4)}, 1_700_000_300)
    _branch(root, base, "work/ctl", {"src/client_d.rs": _helper_chain_client("/v1/cats", 3)}, 1_700_000_400)
    _branch(root, base, "work/deep", {"src/unrelated.rs": _helper_chain_client("/status", 5)}, 1_700_000_500)

    plan = _plan(root, ["work/a", "work/b2", "work/b4", "work/ctl", "work/deep"])
    for reader in ("work/b2", "work/b4"):
        ixs = _pair(plan, "work/a", reader)
        # the read is precise: GET /status, which a removed (a certain contract meeting, as for a direct request)
        assert any(ix.kind == "contract" and "GET/status" in ix.target for ix in ixs), (reader, ixs)
        assert not any("dynamic_route_read" in ix.detail for ix in ixs), (reader, ixs)
    # control: the same chain reading a route nobody changed meets nothing (it was `dynamic_route_read` noise)
    assert _pair(plan, "work/a", "work/ctl") == []
    # past the hop limit the path is not followed: still a scoped uncertainty, never silent
    deep = _pair(plan, "work/a", "work/deep")
    assert deep and all(ix.kind == "uncertain" for ix in deep), deep
    assert any("dynamic_route_read" in ix.detail for ix in deep), deep


_CHAIN_HEAD = (
    "#[cfg(test)]\n"
    "mod tests {\n"
    "    use axum::body::Body;\n"
    "    use axum::http::{Method, Request, StatusCode};\n"
    "    use axum::Router;\n"
    "    use tower::ServiceExt;\n"
    "\n"
    "    use crate::app::create_app;\n"
    "\n"
    "    async fn send(app: Router, method: Method, uri: &str) -> StatusCode {\n"
    "        let request = Request::builder().method(method).uri(uri).body(Body::empty()).unwrap();\n"
    "        app.oneshot(request).await.unwrap().status()\n"
    "    }\n"
    "\n"
    "    async fn get_h(app: Router, uri: &str) -> StatusCode {\n"
    "        send(app, Method::GET, uri).await\n"
    "    }\n"
)


def _chain_reader(body: str) -> str:
    return _CHAIN_HEAD + body + "}\n"


def test_a_helper_chain_never_reads_a_wrong_route_and_never_drops_an_unread_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review of the helper-chain reader (2026-12-21): what it can't follow exactly stays a scoped uncertainty."""
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    extra = ("client_e", "client_f", "client_g", "client_h")
    files = {**_BASE_FILES, "src/lib.rs": _LIB_RS + "".join(f"pub mod {m};\n" for m in extra),
             **{f"src/{m}.rs": "" for m in extra}}
    root, base = _init_repo(tmp_path, files)
    _branch(root, base, "work/a", {"src/routes/status.rs": _STATUS_RS.replace('.route("/status",',
                                                                            '.route("/status/health",')}, 1_700_000_100)
    readers = {
        # a loop variable shadows the path parameter: the request is GET /nothing-here, never the caller's /status
        "work/shadow": ("src/client_b.rs",
                        "    async fn all(app: Router, uri: &str) {\n"
                        "        for uri in [\"/nothing-here\"] {\n"
                        "            get_h(app.clone(), uri).await;\n"
                        "        }\n"
                        "    }\n"
                        "    #[tokio::test]\n"
                        "    async fn t() {\n"
                        "        all(create_app(), \"/status\").await;\n"
                        "    }\n"),
        # a wrapper with two differently shaped calls: the second one is not dropped
        "work/two": ("src/client_c.rs",
                     "    async fn check(app: Router, a: &str, b: &str) {\n"
                     "        get_h(app.clone(), a).await;\n"
                     "        get_h(app, b).await;\n"
                     "    }\n"
                     "    #[tokio::test]\n"
                     "    async fn t() {\n"
                     "        check(create_app(), \"/v1/cats\", \"/status\").await;\n"
                     "    }\n"),
        # a helper used only as a value: no call is resolved, so it stays an uncertainty
        "work/value": ("src/client_d.rs",
                       "    #[tokio::test]\n"
                       "    async fn t() {\n"
                       "        let f = get_h;\n"
                       "        f(create_app(), \"/status\").await;\n"
                       "    }\n"),
        # the method passed through two hops: POST /status meets nothing (only GET /status is served and moved)
        "work/post": ("src/unrelated.rs",
                      "    async fn m1(app: Router, method: Method, uri: &str) -> StatusCode {\n"
                      "        send(app, method, uri).await\n"
                      "    }\n"
                      "    async fn m2(app: Router, method: Method, uri: &str) -> StatusCode {\n"
                      "        m1(app, method, uri).await\n"
                      "    }\n"
                      "    #[tokio::test]\n"
                      "    async fn t() {\n"
                      "        m2(create_app(), Method::POST, \"/status\").await;\n"
                      "    }\n"),
        # a `let` in an inner block is gone after it: the request is GET /v1/cats, never the block's /status
        "work/block": ("src/client_f.rs",
                       "    async fn chk(app: Router, uri: &str) -> StatusCode {\n"
                       "        {\n"
                       "            let uri = \"/status\";\n"
                       "            assert!(!uri.is_empty());\n"
                       "        }\n"
                       "        get_h(app, uri).await\n"
                       "    }\n"
                       "    #[tokio::test]\n"
                       "    async fn t() {\n"
                       "        chk(create_app(), \"/v1/cats\").await;\n"
                       "    }\n"),
        # a helper both called and used as a value: the value use is not dropped
        "work/both": ("src/client_g.rs",
                      "    #[tokio::test]\n"
                      "    async fn t() {\n"
                      "        get_h(create_app(), \"/v1/cats\").await;\n"
                      "        let f = get_h;\n"
                      "        f(create_app(), \"/status\").await;\n"
                      "    }\n"),
        # a struct pattern's shorthand field rebinds the parameter: the request is GET /nothing-here
        "work/destructure": ("src/client_h.rs",
                             "    struct P<'a> {\n"
                             "        uri: &'a str,\n"
                             "    }\n"
                             "    async fn chk(app: Router, uri: &str) -> StatusCode {\n"
                             "        assert!(!uri.is_empty());\n"
                             "        let P { uri } = P { uri: \"/nothing-here\" };\n"
                             "        get_h(app, uri).await\n"
                             "    }\n"
                             "    #[tokio::test]\n"
                             "    async fn t() {\n"
                             "        chk(create_app(), \"/status\").await;\n"
                             "    }\n"),
        "work/get": ("src/client_e.rs",
                     "    async fn m1(app: Router, method: Method, uri: &str) -> StatusCode {\n"
                     "        send(app, method, uri).await\n"
                     "    }\n"
                     "    async fn m2(app: Router, method: Method, uri: &str) -> StatusCode {\n"
                     "        m1(app, method, uri).await\n"
                     "    }\n"
                     "    #[tokio::test]\n"
                     "    async fn t() {\n"
                     "        m2(create_app(), Method::GET, \"/status\").await;\n"
                     "    }\n"),
    }
    for i, (name, (rel, body)) in enumerate(readers.items()):
        _branch(root, base, name, {rel: _chain_reader(body)}, 1_700_000_200 + i)
    plan = _plan(root, ["work/a", *readers])

    def kinds(reader: str) -> set[str]:
        return {ix.kind for ix in _pair(plan, "work/a", reader)}

    for reader in ("work/shadow", "work/two", "work/value", "work/both"):
        ixs = _pair(plan, "work/a", reader)
        assert ixs and kinds(reader) == {"uncertain"}, (reader, ixs)  # loud, and never a hold
        assert any("dynamic_route_read" in ix.detail for ix in ixs), (reader, ixs)
    assert _pair(plan, "work/a", "work/post") == []
    for reader in ("work/block", "work/destructure"):
        assert not _hard(_pair(plan, "work/a", reader)), (reader, _pair(plan, "work/a", reader))
    assert any(ix.kind == "contract" and "GET/status" in ix.target for ix in _pair(plan, "work/a", "work/get"))


def test_a_helper_used_as_a_value_is_never_dropped_whatever_else_shares_its_name(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Third review (2026-12-21): a local that shares the helper's name hides only the uses in its own scope."""
    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    root, base = _init_repo(tmp_path, _BASE_FILES)
    _branch(root, base, "work/a", {"src/routes/status.rs": _STATUS_RS.replace('.route("/status",',
                                                                            '.route("/status/health",')}, 1_700_000_100)
    readers = {
        # a binding of the same name in an inner block, then the fn value after it
        "work/inner": ("src/client_b.rs",
                       "    #[tokio::test]\n"
                       "    async fn t() {\n"
                       "        if std::env::var(\"FLAG\").is_ok() {\n"
                       "            let get_h = 1;\n"
                       "            assert_eq!(get_h, 1);\n"
                       "        }\n"
                       "        let f = get_h;\n"
                       "        f(create_app(), \"/status\").await;\n"
                       "    }\n"),
        # `let get_h = get_h;`: the right-hand side is the fn
        "work/rebind": ("src/client_c.rs",
                        "    #[tokio::test]\n"
                        "    async fn t() {\n"
                        "        let get_h = get_h;\n"
                        "        get_h(create_app(), \"/status\").await;\n"
                        "    }\n"),
        # a nested fn binds the name; the outer fn uses the helper as a value
        "work/nested": ("src/client_d.rs",
                        "    #[tokio::test]\n"
                        "    async fn t() {\n"
                        "        fn inner() -> i32 {\n"
                        "            let get_h = 1;\n"
                        "            get_h\n"
                        "        }\n"
                        "        assert_eq!(inner(), 1);\n"
                        "        let f = get_h;\n"
                        "        f(create_app(), \"/status\").await;\n"
                        "    }\n"),
        # a module sharing the helper's name in a match pattern binds nothing: the arm's use is the fn
        "work/modpath": ("src/client_b.rs",
                         "    mod get_h {\n"
                         "        pub enum Kind {\n"
                         "            A,\n"
                         "        }\n"
                         "    }\n"
                         "    #[tokio::test]\n"
                         "    async fn t() {\n"
                         "        match get_h::Kind::A {\n"
                         "            get_h::Kind::A => {\n"
                         "                let f = get_h;\n"
                         "                f(create_app(), \"/status\").await;\n"
                         "            }\n"
                         "        }\n"
                         "    }\n"),
        # a match guard is an expression, not a binding: neither a call in it nor a use after it is hidden
        "work/guard": ("src/client_c.rs",
                       "    #[tokio::test]\n"
                       "    async fn t() {\n"
                       "        match Some(1u8) {\n"
                       "            Some(_x) if get_h(create_app(), \"/v1/cats\").await == StatusCode::OK => {\n"
                       "                let f = get_h;\n"
                       "                f(create_app(), \"/status\").await;\n"
                       "            }\n"
                       "            _ => {}\n"
                       "        }\n"
                       "    }\n"),
        # a value use through an import alias
        "work/alias": ("src/unrelated.rs",
                       "    use self::get_h as fetch;\n"
                       "    #[tokio::test]\n"
                       "    async fn t() {\n"
                       "        let f = fetch;\n"
                       "        f(create_app(), \"/status\").await;\n"
                       "    }\n"),
    }
    for i, (name, (rel, body)) in enumerate(readers.items()):
        _branch(root, base, name, {rel: _chain_reader(body)}, 1_700_000_200 + i)
    plan = _plan(root, ["work/a", *readers])
    for reader in readers:
        ixs = _pair(plan, "work/a", reader)
        assert ixs and {ix.kind for ix in ixs} <= {"uncertain", "contract"}, (reader, ixs)
        assert any("dynamic_route_read" in ix.detail for ix in ixs), (reader, ixs)
