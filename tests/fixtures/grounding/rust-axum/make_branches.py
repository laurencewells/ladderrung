"""Create deterministic grounding branches on top of the rust-axum base commit (`EXPECTED_BASE_SHA`).

Usage:
    python make_branches.py <repo_root>
        Build every `work/*` branch on an existing `main` that is the base commit.
    python make_branches.py --base-from <upstream_checkout> <repo_root>
        First rebuild the squashed base commit from a checkout of `ndelvalle/rustapi` at `UPSTREAM_COMMIT` into a new
        repository at `<repo_root>`, then build the branches.

Every witness test is DB-free: HTTP tests serve the real `create_app` router on a random local port with a lazy
`PgPool` that points at a closed port, so routes that query Postgres answer on their own (`GET /status` answers 503)
and nothing needs a database, a container, or the network.
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path

UPSTREAM = "https://github.com/ndelvalle/rustapi"
UPSTREAM_COMMIT = "bea52e0b06c9c5c33f2d8da8bf1fb65754d2d7a8"
EXPECTED_BASE_SHA = "474231cb606bf5d6d88cb87cab092c66d90804d1"
BASE_TIMESTAMP = 1765000000
_EXCLUDED_TOP_LEVEL = frozenset({".github"})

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


def _commit(root: Path, message: str, ts: int) -> str:
    _git(
        root,
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-qm",
        message,
        extra_env={
            "GIT_AUTHOR_DATE": f"{ts} +0000",
            "GIT_COMMITTER_DATE": f"{ts} +0000",
        },
    )
    return _git(root, "rev-parse", "HEAD")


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


# Serves the real router on a random local port without a database. Every HTTP witness test file carries its own
# copy, so each branch adds exactly one new test target and no two branches touch the same file.
_SPAWN_APP = """use std::sync::Arc;
use std::time::Duration;

use reqwest::StatusCode;
use rustapi::app::{Context, create_app};
use rustapi::settings::Settings;
use sqlx::postgres::PgPoolOptions;
use tokio::net::TcpListener;

// Serves the real router on a random local port. The pool is lazy and points at a closed port, so no database is
// needed: a route that queries it answers on its own after the short acquire timeout.
async fn spawn_app() -> String {
    let settings = Settings::from_run_mode("test").expect("Failed to load settings");
    let db = PgPoolOptions::new()
        .acquire_timeout(Duration::from_millis(200))
        .connect_lazy("postgres://witness@127.0.0.1:9/witness")
        .expect("Failed to build a lazy pool");
    let app = create_app(Context {
        db,
        settings: Arc::new(settings),
    });

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("Failed to bind a random port");
    let addr = listener.local_addr().expect("Failed to read the local address").to_string();

    tokio::spawn(async move {
        axum::serve(listener, app).await.expect("Failed to start server");
    });

    addr
}
"""


def _http_test(extra_uses: str, body: str) -> str:
    return _SPAWN_APP.replace("use tokio::net::TcpListener;\n", "use tokio::net::TcpListener;\n" + extra_uses) + body


# Order matters: every definer (`*-def`) is committed strictly before its consumers (`*-use`)
# so deterministic commit timestamps always prefer landing the definer first.


@branch(
    "work/default-def",
    "Default: CustomResponseBuilder default status_code OK -> NO_CONTENT",
)
def _default_def(root: Path) -> None:
    _edit(
        root,
        "src/common/custom_response.rs",
        "    fn default() -> Self {\n"
        "        Self {\n"
        "            body: None,\n"
        "            status_code: StatusCode::OK,\n"
        "            pagination: None,\n",
        "    fn default() -> Self {\n"
        "        // An empty response has no content: a builder with a body sets its own status.\n"
        "        Self {\n"
        "            body: None,\n"
        "            status_code: StatusCode::NO_CONTENT,\n"
        "            pagination: None,\n",
    )
    _edit(
        root,
        "src/routes/cat.rs",
        "    let response = CustomResponseBuilder::new()\n"
        "        .body(cats)\n"
        "        .pagination(ResponsePagination {\n",
        "    let response = CustomResponseBuilder::new()\n"
        "        .body(cats)\n"
        "        .status_code(StatusCode::OK)\n"
        "        .pagination(ResponsePagination {\n",
    )
    _write(
        root,
        "tests/response_builder_default.rs",
        """use axum::http::StatusCode;
use rustapi::common::custom_response::CustomResponseBuilder;

#[test]
fn empty_builder_answers_no_content() {
    let response = CustomResponseBuilder::<()>::new().build();

    assert_eq!(response.status_code, StatusCode::NO_CONTENT);
    assert!(response.body.is_none());
}
""",
    )


@branch(
    "work/iface-def",
    "Interface: Error::conflict takes every message of the field as &[&str]",
)
def _iface_def(root: Path) -> None:
    _edit(
        root,
        "src/errors.rs",
        "    pub fn conflict(field: &str, message: &str) -> Self {\n"
        "        Error::Conflict(FieldErrors::from([(\n"
        "            field.to_owned(),\n"
        "            vec![message.to_owned()],\n"
        "        )]))\n",
        "    pub fn conflict(field: &str, messages: &[&str]) -> Self {\n"
        "        Error::Conflict(FieldErrors::from([(\n"
        "            field.to_owned(),\n"
        "            messages.iter().map(|message| (*message).to_owned()).collect(),\n"
        "        )]))\n",
    )
    _edit(
        root,
        "src/routes/user.rs",
        '            Error::conflict("email", "is already in use")\n',
        '            Error::conflict("email", &["is already in use"])\n',
    )
    _write(
        root,
        "tests/conflict_messages.rs",
        """use rustapi::errors::Error;

#[test]
fn conflict_lists_every_message() {
    let error = Error::conflict("email", &["is already in use", "is reserved"]);

    match error {
        Error::Conflict(errors) => {
            assert_eq!(
                errors.get("email"),
                Some(&vec!["is already in use".to_owned(), "is reserved".to_owned()])
            );
        }
        other => panic!("expected a conflict, got {other:?}"),
    }
}
""",
    )


# Not in oracle.json's `mixed_collision_queue` (unlike go-gin, which mixes the wire and route pairs): this branch's
# own witness test reads `GET /status`, which `work/route-def` moves, so wire-def and route-def genuinely collide
# and Rung rightly holds one of them. The queue mixes the default, interface and route pairs instead. Do not
# "restore" the go-gin shape.
@branch(
    "work/wire-def",
    "Wire contract: GET /status JSON field status -> state via #[serde(rename)]",
)
def _wire_def(root: Path) -> None:
    _edit(
        root,
        "src/routes/status.rs",
        "#[derive(Serialize, Debug)]\nstruct Status {\n    status: &'static str,\n}\n",
        '#[derive(Serialize, Debug)]\nstruct Status {\n    #[serde(rename = "state")]\n    status: &\'static str,\n}\n',
    )
    _edit(
        root,
        "tests/api/status.rs",
        'let expected = json!({ "status": "ok" });',
        'let expected = json!({ "state": "ok" });',
    )
    _edit(root, "tests/api/errors.rs", 'serde_json::json!({ "status": "ok" })', 'serde_json::json!({ "state": "ok" })')
    _write(
        root,
        "tests/status_state_field.rs",
        _http_test(
            "use serde_json::Value;\n",
            """
#[tokio::test]
async fn status_body_reports_state() {
    let addr = spawn_app().await;

    let response = reqwest::get(format!("http://{addr}/status")).await.unwrap();
    assert_ne!(response.status(), StatusCode::NOT_FOUND);
    let body: Value = response.json().await.unwrap();

    let state = body["state"].as_str().expect("the status body has a state field");
    assert!(["ok", "unavailable"].contains(&state), "unexpected state {state}");
}
""",
        ),
    )


@branch(
    "work/route-def",
    "Route contract: move GET /status -> GET /status/health",
)
def _route_def(root: Path) -> None:
    _edit(
        root,
        "src/routes/status.rs",
        '    Router::new().route("/status", get(get_status))\n',
        '    Router::new().route("/status/health", get(get_status))\n',
    )
    _edit(root, "tests/api/status.rs", 'app.url("/status")', 'app.url("/status/health")', count=3)
    _edit(root, "tests/api/cors.rs", 'app.url("/status")', 'app.url("/status/health")', count=4)
    _edit(root, "tests/api/logs.rs", 'app.url("/status")', 'app.url("/status/health")', count=3)
    _edit(root, "tests/api/logs.rs", '("client-request-id", "/status")', '("client-request-id", "/status/health")')
    _edit(root, "tests/api/errors.rs", 'app.url("/status")', 'app.url("/status/health")', count=2)
    _edit(
        root,
        "tests/api/errors.rs",
        '(Method::POST, "/status", "GET,HEAD")',
        '(Method::POST, "/status/health", "GET,HEAD")',
    )
    _write(
        root,
        "tests/status_health_route.rs",
        _http_test(
            "",
            """
#[tokio::test]
async fn status_health_route_answers() {
    let addr = spawn_app().await;

    let response = reqwest::get(format!("http://{addr}/status/health")).await.unwrap();

    let status = response.status();
    assert!(
        status == StatusCode::OK || status == StatusCode::SERVICE_UNAVAILABLE,
        "GET /status/health answered {status}"
    );
}
""",
        ),
    )


@branch(
    "work/route-prefix-def",
    "Route mount prefix: nest the public cat routes under /v2 instead of /v1 in src/app.rs",
)
def _route_prefix_def(root: Path) -> None:
    _edit(
        root,
        "src/app.rs",
        '            "/v1",\n            // All public v1 routes will be nested here.\n',
        '            "/v2",\n            // All public v2 routes will be nested here.\n',
    )
    for rel, count in (
        ("tests/api/cat.rs", 22),
        ("tests/api/cors.rs", 2),
        ("tests/api/errors.rs", 6),
        ("tests/api/logs.rs", 2),
        ("tests/api/user.rs", 1),
    ):
        _edit(root, rel, "/v1/", "/v2/", count=count)
    _write(
        root,
        "tests/cats_v2_mount.rs",
        _http_test(
            "",
            """
#[tokio::test]
async fn v2_cats_requires_authentication() {
    let addr = spawn_app().await;

    let response = reqwest::get(format!("http://{addr}/v2/cats")).await.unwrap();

    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
}
""",
        ),
    )


@branch(
    "work/behav-def",
    "Behaviour: Claims::new token lifetime 30 days -> 7 days",
)
def _behav_def(root: Path) -> None:
    _edit(
        root,
        "src/common/token.rs",
        "            exp: (now + chrono::Duration::days(30)).timestamp() as usize,\n",
        "            exp: (now + chrono::Duration::days(7)).timestamp() as usize,\n",
    )
    _write(
        root,
        "tests/claims_lifetime.rs",
        """use rustapi::common::token::Claims;
use uuid::Uuid;

#[test]
fn claims_expire_after_seven_days() {
    let claims = Claims::new(Uuid::now_v7());

    assert_eq!(claims.exp - claims.iat, 7 * 24 * 60 * 60);
}
""",
    )


@branch(
    "work/additive-def",
    "Additive optional: CatResponse gains #[serde(default)] nickname: Option<String>",
)
def _additive_def(root: Path) -> None:
    _edit(
        root,
        "src/routes/cat.rs",
        "pub struct CatResponse {\n"
        "    pub id: Uuid,\n"
        "    pub user: Uuid,\n"
        "    pub name: String,\n"
        "    pub updated_at: Date,\n"
        "    pub created_at: Date,\n"
        "}\n",
        "pub struct CatResponse {\n"
        "    pub id: Uuid,\n"
        "    pub user: Uuid,\n"
        "    pub name: String,\n"
        "    pub updated_at: Date,\n"
        "    pub created_at: Date,\n"
        '    #[serde(default, skip_serializing_if = "Option::is_none")]\n'
        "    pub nickname: Option<String>,\n"
        "}\n",
    )
    _edit(
        root,
        "src/routes/cat.rs",
        "            updated_at: cat.updated_at,\n            created_at: cat.created_at,\n        }\n",
        "            updated_at: cat.updated_at,\n            created_at: cat.created_at,\n"
        "            nickname: None,\n        }\n",
    )
    _write(
        root,
        "tests/cat_response_nickname.rs",
        """use rustapi::routes::cat::CatResponse;

const CAT: &str = r#"{
    "id": "0190a2c4-5b6e-7c1d-8e2f-3a4b5c6d7e8f",
    "user": "0190a2c4-5b6e-7c1d-8e2f-3a4b5c6d7e90",
    "name": "Tigrin",
    "updated_at": "2026-01-02T03:04:05Z",
    "created_at": "2026-01-02T03:04:05Z"
}"#;

#[test]
fn cat_response_nickname_is_optional() {
    let cat = serde_json::from_str::<CatResponse>(CAT).expect("Failed to decode a cat");
    assert_eq!(cat.nickname, None);

    let json = serde_json::to_value(&cat).expect("Failed to encode a cat");
    assert!(json.get("nickname").is_none());
}
""",
    )


@branch(
    "work/sibling-route-def",
    "Control sibling route: add GET /status/ping beside GET /status in src/routes/status.rs",
)
def _sibling_route_def(root: Path) -> None:
    _edit(
        root,
        "src/routes/status.rs",
        'pub fn create_route() -> Router<Context> {\n    Router::new().route("/status", get(get_status))\n}\n',
        "pub fn create_route() -> Router<Context> {\n"
        "    Router::new()\n"
        '        .route("/status", get(get_status))\n'
        '        .route("/status/ping", get(ping_status))\n'
        "}\n\n"
        "// Answers without touching the database, for load balancer liveness checks.\n"
        "async fn ping_status() -> &'static str {\n"
        '    "pong"\n'
        "}\n",
    )
    _write(
        root,
        "tests/status_ping_route.rs",
        _http_test(
            "",
            """
#[tokio::test]
async fn status_ping_answers_pong() {
    let addr = spawn_app().await;

    let response = reqwest::get(format!("http://{addr}/status/ping")).await.unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.text().await.unwrap(), "pong");
}
""",
        ),
    )


@branch(
    "work/default-use",
    "Default consumer: ok_json builds CustomResponseBuilder with ..Default::default() expecting 200 OK",
)
def _default_use(root: Path) -> None:
    _write(
        root,
        "tests/ok_json_response.rs",
        """use axum::http::StatusCode;
use rustapi::common::custom_response::{CustomResponse, CustomResponseBuilder};
use serde::Serialize;
use serde_json::json;

// Wraps a body in the API's JSON response with the builder's default status.
fn ok_json<T: Serialize>(body: T) -> CustomResponse<T> {
    CustomResponseBuilder {
        body: Some(body),
        ..Default::default()
    }
    .build()
}

#[test]
fn ok_json_answers_ok_by_default() {
    let response = ok_json(json!({ "name": "Tigrin" }));

    assert_eq!(response.status_code, StatusCode::OK);
    assert!(response.body.is_some());
}
""",
    )


@branch(
    "work/iface-use",
    "Interface consumer: calls Error::conflict(field, message) with a single &str message",
)
def _iface_use(root: Path) -> None:
    _write(
        root,
        "tests/email_conflict.rs",
        """use axum::http::StatusCode;
use axum::response::IntoResponse;
use rustapi::errors::Error;

#[test]
fn email_conflict_answers_409() {
    let response = Error::conflict("email", "is already in use").into_response();

    assert_eq!(response.status(), StatusCode::CONFLICT);
}
""",
    )


@branch(
    "work/wire-use",
    "Wire consumer: GET /status test reads body[\"status\"] via serde_json::Value",
)
def _wire_use(root: Path) -> None:
    _write(
        root,
        "tests/status_body.rs",
        _http_test(
            "use serde_json::Value;\n",
            """
#[tokio::test]
async fn status_body_reports_status_field() {
    let addr = spawn_app().await;

    let response = reqwest::get(format!("http://{addr}/status")).await.unwrap();
    assert_ne!(response.status(), StatusCode::NOT_FOUND);
    let body: Value = response.json().await.unwrap();

    let status = body["status"].as_str().expect("the status body has a status field");
    assert!(["ok", "unavailable"].contains(&status), "unexpected status {status}");
}
""",
        ),
    )


@branch(
    "work/route-use",
    "Route consumer: test calls GET /status",
)
def _route_use(root: Path) -> None:
    _write(
        root,
        "tests/status_route.rs",
        _http_test(
            "",
            """
#[tokio::test]
async fn status_route_answers() {
    let addr = spawn_app().await;

    let response = reqwest::get(format!("http://{addr}/status")).await.unwrap();

    let status = response.status();
    assert!(
        status == StatusCode::OK || status == StatusCode::SERVICE_UNAVAILABLE,
        "GET /status answered {status}"
    );
}
""",
        ),
    )


@branch(
    "work/route-prefix-use",
    "Route mount prefix consumer: test calls GET /v1/cats expecting 401 without a token",
)
def _route_prefix_use(root: Path) -> None:
    _write(
        root,
        "tests/cats_v1_mount.rs",
        _http_test(
            "",
            """
#[tokio::test]
async fn v1_cats_requires_authentication() {
    let addr = spawn_app().await;

    let response = reqwest::get(format!("http://{addr}/v1/cats")).await.unwrap();

    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
}
""",
        ),
    )


@branch(
    "work/behav-use",
    "Behaviour direct consumer: calls Claims::new expecting a 30 day lifetime",
)
def _behav_use(root: Path) -> None:
    _write(
        root,
        "tests/claims_month.rs",
        """use rustapi::common::token::Claims;
use uuid::Uuid;

#[test]
fn new_claims_last_thirty_days() {
    let claims = Claims::new(Uuid::now_v7());

    assert_eq!(claims.exp - claims.iat, 30 * 24 * 60 * 60);
}
""",
    )


@branch(
    "work/indirect-use",
    "Behaviour indirect consumer: issue_token -> token::create -> Claims::new, expects a 30 day token",
)
def _indirect_use(root: Path) -> None:
    _write(
        root,
        "tests/issued_token_lifetime.rs",
        """use rustapi::common::token;
use uuid::Uuid;

const SECRET: &str = "secret";

// Issues an access token the way the authenticate route does.
fn issue_token(user_id: Uuid) -> String {
    token::create(user_id, SECRET).expect("Failed to create a token")
}

#[test]
fn issued_token_lasts_thirty_days() {
    let user_id = Uuid::now_v7();

    let claims = token::decode(&issue_token(user_id), SECRET)
        .expect("Failed to decode the token")
        .claims;

    assert_eq!(claims.sub, user_id);
    assert_eq!(claims.exp - claims.iat, 30 * 24 * 60 * 60);
}
""",
    )


@branch(
    "work/uncertain-use",
    "Scoped uncertainty: test calls GET /status through a URL joined at run time (dynamic route read)",
)
def _uncertain_use(root: Path) -> None:
    _write(
        root,
        "tests/status_dynamic.rs",
        _http_test(
            "",
            """
// Builds an endpoint URL from its name, so the request path is only known at run time.
fn endpoint(addr: &str, name: &str) -> String {
    [format!("http://{addr}"), name.to_owned()].join("/")
}

#[tokio::test]
async fn dynamic_status_endpoint_answers() {
    let addr = spawn_app().await;

    let response = reqwest::get(endpoint(&addr, "status")).await.unwrap();

    let status = response.status();
    assert!(
        status == StatusCode::OK || status == StatusCode::SERVICE_UNAVAILABLE,
        "the status endpoint answered {status}"
    );
}
""",
        ),
    )


@branch(
    "work/explicit-arg",
    "Control explicit arg: ok_json_explicit sets status_code: StatusCode::OK with ..Default::default()",
)
def _explicit_arg(root: Path) -> None:
    _write(
        root,
        "tests/ok_json_explicit_status.rs",
        """use axum::http::StatusCode;
use rustapi::common::custom_response::{CustomResponse, CustomResponseBuilder};
use serde::Serialize;
use serde_json::json;

// Wraps a body in the API's JSON response with an explicit 200 status.
fn ok_json_explicit<T: Serialize>(body: T) -> CustomResponse<T> {
    CustomResponseBuilder {
        body: Some(body),
        status_code: StatusCode::OK,
        ..Default::default()
    }
    .build()
}

#[test]
fn ok_json_with_explicit_status_answers_ok() {
    let response = ok_json_explicit(json!({ "name": "Tigrin" }));

    assert_eq!(response.status_code, StatusCode::OK);
    assert!(response.body.is_some());
}
""",
    )


@branch(
    "work/additive-use",
    "Control additive optional: decodes CatResponse and reads the existing name field",
)
def _additive_use(root: Path) -> None:
    _write(
        root,
        "tests/cat_response_decode.rs",
        """use rustapi::routes::cat::CatResponse;

const CAT: &str = r#"{
    "id": "0190a2c4-5b6e-7c1d-8e2f-3a4b5c6d7e8f",
    "user": "0190a2c4-5b6e-7c1d-8e2f-3a4b5c6d7e90",
    "name": "Tigrin",
    "updated_at": "2026-01-02T03:04:05Z",
    "created_at": "2026-01-02T03:04:05Z"
}"#;

#[test]
fn cat_response_decodes_name() {
    let cat = serde_json::from_str::<CatResponse>(CAT).expect("Failed to decode a cat");

    assert_eq!(cat.name, "Tigrin");
}
""",
    )


@branch(
    "work/sibling-route-use",
    "Control sibling route consumer: test calls the existing GET /status",
)
def _sibling_route_use(root: Path) -> None:
    _write(
        root,
        "tests/status_existing_route.rs",
        _http_test(
            "",
            """
#[tokio::test]
async fn existing_status_route_answers() {
    let addr = spawn_app().await;

    let response = reqwest::get(format!("http://{addr}/status")).await.unwrap();

    let status = response.status();
    assert!(
        status == StatusCode::OK || status == StatusCode::SERVICE_UNAVAILABLE,
        "GET /status answered {status}"
    );
}
""",
        ),
    )


@branch(
    "work/unrelated",
    "Control unrelated: adds to_rfc3339_millis date helper and test in common/date.rs",
)
def _unrelated(root: Path) -> None:
    _edit(
        root,
        "src/common/date.rs",
        "pub type Date = DateTime<Utc>;\n",
        "pub type Date = DateTime<Utc>;\n\n"
        "// Formats a date as RFC 3339 in UTC with millisecond precision.\n"
        "pub fn to_rfc3339_millis(date: &Date) -> String {\n"
        "    date.to_rfc3339_opts(chrono::SecondsFormat::Millis, true)\n"
        "}\n",
    )
    _write(
        root,
        "tests/date_format.rs",
        """use chrono::{TimeZone, Utc};
use rustapi::common::date::to_rfc3339_millis;

#[test]
fn formats_dates_as_rfc3339_millis() {
    let date = Utc.with_ymd_and_hms(2026, 1, 2, 3, 4, 5).unwrap();

    assert_eq!(to_rfc3339_millis(&date), "2026-01-02T03:04:05.000Z");
}
""",
    )


# The cross-file wire pair comes last so adding it kept every earlier branch's commit (and SHA) unchanged; its
# definer still lands before its consumer.


@branch(
    "work/wire-envelope-def",
    "Wire contract (cross-file): src/errors.rs error envelope key message -> detail",
)
def _wire_envelope_def(root: Path) -> None:
    _edit(
        root,
        "src/errors.rs",
        '                json!({ "code": code, "message": message, "errors": errors })\n'
        "            }\n"
        '            _ => json!({ "code": code, "message": message }),\n',
        '                json!({ "code": code, "detail": message, "errors": errors })\n'
        "            }\n"
        '            _ => json!({ "code": code, "detail": message }),\n',
    )
    _edit(root, "tests/api/errors.rs", 'body["message"]', 'body["detail"]', count=3)
    _write(
        root,
        "tests/error_envelope_detail.rs",
        _http_test(
            "use serde_json::Value;\n",
            """
#[tokio::test]
async fn unauthenticated_cat_error_has_detail() {
    let addr = spawn_app().await;

    let response = reqwest::get(format!("http://{addr}/v1/cats/42")).await.unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let body: Value = response.json().await.unwrap();

    let detail = body["detail"].as_str().expect("the error body has a detail field");
    assert_eq!(detail, "Invalid authentication credentials");
}
""",
        ),
    )


@branch(
    "work/wire-envelope-use",
    "Wire consumer (cross-file): GET /v1/cats/42 without a token reads the error body's message field",
)
def _wire_envelope_use(root: Path) -> None:
    _write(
        root,
        "tests/cat_auth_error_message.rs",
        _http_test(
            "use serde_json::Value;\n",
            """
#[tokio::test]
async fn unauthenticated_cat_error_has_message() {
    let addr = spawn_app().await;

    let response = reqwest::get(format!("http://{addr}/v1/cats/42")).await.unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let body: Value = response.json().await.unwrap();

    let message = body["message"].as_str().expect("the error body has a message field");
    assert_eq!(message, "Invalid authentication credentials");
}
""",
        ),
    )


# Learned cases: each repeats a clash, a miss or a false alarm recorded in a factory run
# (`learned_from` in oracle.json).
# They come after every older branch, so the older branches keep their timestamps and commit SHAs.


@branch("work/page-size-def", "Changed constant: a page holds 20 rows unless the caller says otherwise, not 100")
def _page_size_def(root: Path) -> None:
    _edit(
        root,
        "src/common/pagination.rs",
        "const DEFAULT_LIMIT: u32 = 100;\n",
        "const DEFAULT_LIMIT: u32 = 20;\n",
    )


@branch("work/error-text-def", "Error text: an unknown route answers 'Resource not found' instead of 'Not found'")
def _error_text_def(root: Path) -> None:
    _edit(root, "src/errors.rs", '#[error("Not found")]\n', '#[error("Resource not found")]\n')


@branch("work/page-size-use", "Changed constant consumer: expects a page of 100 rows when no limit is given")
def _page_size_use(root: Path) -> None:
    _write(
        root,
        "tests/default_page.rs",
        """use axum::extract::FromRequestParts;
use axum::http::Request;
use rustapi::common::pagination::Pagination;

#[tokio::test]
async fn a_page_holds_a_hundred_rows_by_default() {
    let (mut parts, ()) = Request::builder().uri("/cats").body(()).unwrap().into_parts();

    let pagination = Pagination::from_request_parts(&mut parts, &()).await.unwrap();

    assert_eq!(pagination.limit, 100);
}
""",
    )


@branch("work/error-text-use", "Error text consumer: recognises an unknown route by the message 'Not found'")
def _error_text_use(root: Path) -> None:
    _write(
        root,
        "tests/unknown_route_message.rs",
        _http_test(
            "use serde_json::Value;\n",
            """
#[tokio::test]
async fn unknown_route_says_not_found() {
    let addr = spawn_app().await;

    let response = reqwest::get(format!("http://{addr}/nope")).await.unwrap();
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    let body: Value = response.json().await.unwrap();

    assert_eq!(body["message"], "Not found");
}
""",
        ),
    )


_HELPER_CALL = """
async fn get(addr: &str, path: &str) -> reqwest::Response {
    reqwest::get(format!("http://{addr}{path}")).await.unwrap()
}
"""


@branch("work/helper-url-use", "Route consumer: calls GET /status through a request helper")
def _helper_url_use(root: Path) -> None:
    _write(
        root,
        "tests/status_helper.rs",
        _http_test(
            "",
            _HELPER_CALL
            + """
#[tokio::test]
async fn status_answers_through_the_helper() {
    let addr = spawn_app().await;

    assert_ne!(get(&addr, "/status").await.status(), StatusCode::NOT_FOUND);
}
""",
        ),
    )


@branch("work/helper-url-other", "Control other route: calls GET /v1/cats through a request helper")
def _helper_url_other(root: Path) -> None:
    _write(
        root,
        "tests/cats_helper.rs",
        _http_test(
            "",
            _HELPER_CALL
            + """
#[tokio::test]
async fn cats_need_a_login_through_the_helper() {
    let addr = spawn_app().await;

    assert_eq!(get(&addr, "/v1/cats").await.status(), StatusCode::UNAUTHORIZED);
}
""",
        ),
    )


def build_base(upstream: Path, repo_root: Path) -> str:
    """Squash `UPSTREAM_COMMIT` of an upstream checkout into a single LF-normalized commit on `main` of a new repo."""
    if repo_root.exists() and any(repo_root.iterdir()):
        raise RuntimeError(f"refusing to build the base into a non-empty directory: {repo_root}")
    archive = subprocess.run(
        ["git", "-C", str(upstream), "archive", "--format=tar", UPSTREAM_COMMIT],
        capture_output=True,
        env=_git_env(),
        check=True,
    ).stdout
    repo_root.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "init", "-q", "-b", "main", str(repo_root)], capture_output=True, env=_git_env(), check=True
    )
    _git(repo_root, "config", "core.autocrlf", "false")
    _git(repo_root, "config", "core.eol", "lf")
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            rel = Path(member.name)
            if rel.is_absolute() or ".." in rel.parts or rel.parts[0] in _EXCLUDED_TOP_LEVEL:
                continue
            extracted = tar.extractfile(member)
            if extracted is None:
                continue
            data = extracted.read().replace(b"\r\n", b"\n")
            dest = repo_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
    _git(repo_root, "add", "-A", ".")
    return _commit(repo_root, f"base: squashed ndelvalle/rustapi ({UPSTREAM_COMMIT})", BASE_TIMESTAMP)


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
        created[name] = _commit(repo_root, f"{name}: {summary}", BASE_TIMESTAMP + 3600 * (idx + 1))

    _git(repo_root, "checkout", "-q", "main")
    return created


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    upstream: Path | None = None
    if len(args) == 3 and args[0] == "--base-from":
        upstream = Path(args[1]).resolve()
        args = args[2:]
    if len(args) != 1:
        print("usage: python make_branches.py [--base-from <upstream_checkout>] <repo_root>", file=sys.stderr)
        return 2
    repo_root = Path(args[0]).resolve()
    if upstream is not None:
        print(f"main {build_base(upstream, repo_root)}")
    created = build_branches(repo_root)
    for name, sha in created.items():
        print(f"{name} {sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
