"""Tests for the Go semantic adapter (go/packages + go/types) and its gin/chi/echo/net/http contract plugin.

Every fixture is a plain `git init` repo. Framework modules are tiny local stubs wired in with `replace`
directives, so the tests run offline and never touch the module proxy.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from rung.factory.adapters import AdapterUnavailable, SemanticAdapter
from rung.factory.adapters.go import GoAdapter
from rung.factory.adapters.registry import CompositeAdapter
from rung.factory.delta import compare_deltas, compute_delta
from rung.factory.git_ops import changed_lines
from rung.factory.ir import SCHEMA_VERSION, CommitGraph, Interaction

pytestmark = pytest.mark.skipif(shutil.which("go") is None, reason="the Go toolchain is required for Go tests")

_GO_MOD = """module example.com/app

go 1.22

require (
\tgithub.com/gin-gonic/gin v1.10.0
\tgithub.com/go-chi/chi/v5 v5.0.12
\tgithub.com/labstack/echo/v4 v4.12.0
)

replace github.com/gin-gonic/gin => ./stubs/gin

replace github.com/go-chi/chi/v5 => ./stubs/chi

replace github.com/labstack/echo/v4 => ./stubs/echo
"""

_GIN_STUB = """package gin

import "net/http"

type H map[string]any

type Context struct{ Request *http.Request }

func (c *Context) JSON(code int, obj any)      {}
func (c *Context) Param(key string) string     { return "" }
func (c *Context) Query(key string) string     { return "" }

type HandlerFunc func(*Context)

type IRoutes interface {
\tGET(string, ...HandlerFunc) IRoutes
}

type RouterGroup struct{ base string }

func (g *RouterGroup) Group(p string, h ...HandlerFunc) *RouterGroup { return &RouterGroup{base: g.base + p} }
func (g *RouterGroup) GET(p string, h ...HandlerFunc) IRoutes       { return g }
func (g *RouterGroup) POST(p string, h ...HandlerFunc) IRoutes      { return g }
func (g *RouterGroup) PUT(p string, h ...HandlerFunc) IRoutes       { return g }
func (g *RouterGroup) DELETE(p string, h ...HandlerFunc) IRoutes    { return g }
func (g *RouterGroup) Any(p string, h ...HandlerFunc) IRoutes       { return g }
func (g *RouterGroup) Handle(m, p string, h ...HandlerFunc) IRoutes { return g }

type Engine struct{ RouterGroup }

func Default() *Engine { return &Engine{} }
func New() *Engine     { return &Engine{} }

func (e *Engine) ServeHTTP(w http.ResponseWriter, r *http.Request) {}
"""

_CHI_STUB = """package chi

import "net/http"

type Router interface {
\thttp.Handler
\tGet(pattern string, h http.HandlerFunc)
\tPost(pattern string, h http.HandlerFunc)
\tRoute(pattern string, fn func(r Router)) Router
\tGroup(fn func(r Router)) Router
\tMount(pattern string, h http.Handler)
\tHandle(pattern string, h http.Handler)
}

type Mux struct{}

func NewRouter() *Mux { return &Mux{} }

func (m *Mux) ServeHTTP(w http.ResponseWriter, r *http.Request) {}
func (m *Mux) Get(pattern string, h http.HandlerFunc)            {}
func (m *Mux) Post(pattern string, h http.HandlerFunc)           {}
func (m *Mux) Route(pattern string, fn func(r Router)) Router    { fn(m); return m }
func (m *Mux) Group(fn func(r Router)) Router                    { fn(m); return m }
func (m *Mux) Mount(pattern string, h http.Handler)              {}
func (m *Mux) Handle(pattern string, h http.Handler)             {}
"""

_ECHO_STUB = """package echo

type Context interface{ JSON(code int, i any) error }

type HandlerFunc func(Context) error

type Echo struct{}

type Group struct{}

func New() *Echo { return &Echo{} }

func (e *Echo) GET(path string, h HandlerFunc)  {}
func (e *Echo) POST(path string, h HandlerFunc) {}
func (e *Echo) Group(prefix string) *Group      { return &Group{} }
func (g *Group) GET(path string, h HandlerFunc) {}
"""

_STUBS: dict[str, str] = {
    "go.mod": _GO_MOD,
    "stubs/gin/go.mod": "module github.com/gin-gonic/gin\n\ngo 1.22\n",
    "stubs/gin/gin.go": _GIN_STUB,
    "stubs/chi/go.mod": "module github.com/go-chi/chi/v5\n\ngo 1.22\n",
    "stubs/chi/chi.go": _CHI_STUB,
    "stubs/echo/go.mod": "module github.com/labstack/echo/v4\n\ngo 1.22\n",
    "stubs/echo/echo.go": _ECHO_STUB,
}


def _git(root: Path, *args: str, env: dict[str, str] | None = None) -> str:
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
        ["git", "-C", str(root), *args], capture_output=True, text=True, env=merged, check=True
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
    _git(root, "add", "--", *sorted(files))
    stamp = {"GIT_AUTHOR_DATE": f"{ts} +0000", "GIT_COMMITTER_DATE": f"{ts} +0000"}
    _git(root, "-c", "core.hooksPath=/dev/null", "-c", "commit.gpgsign=false", "commit", "-m", message, env=stamp)
    return _git(root, "rev-parse", "HEAD")


def _init_repo(tmp_path: Path, files: dict[str, str]) -> tuple[Path, str]:
    root = tmp_path / "go-repo"
    root.mkdir(parents=True)
    subprocess.run(["git", "init", "-b", "main", str(root)], check=True, capture_output=True)
    return root, _commit(root, {**_STUBS, **files}, "base", 1_700_000_000)


def _branch(root: Path, base: str, name: str, files: dict[str, str | None], ts: int) -> str:
    _git(root, "checkout", "-q", "-B", name, base)
    sha = _commit(root, files, name, ts)
    _git(root, "checkout", "-q", "main")
    return sha


def _pair(
    tmp_path: Path,
    base_files: dict[str, str],
    a_files: dict[str, str | None],
    b_files: dict[str, str | None],
) -> list[Interaction]:
    root, base = _init_repo(tmp_path, base_files)
    a_sha = _branch(root, base, "work/a", a_files, 1_700_000_100)
    b_sha = _branch(root, base, "work/b", b_files, 1_700_000_200)
    with GoAdapter(root) as adapter:
        g_base = adapter.extract(root, base)
        g_a = adapter.extract(root, a_sha)
        g_b = adapter.extract(root, b_sha)
    # as the planner does: each side's changed lines make an identical call on an edited line that side's own
    d_a = compute_delta("work/a", g_base, g_a, sorted(a_files), changed_lines=changed_lines(root, base, a_sha))
    d_b = compute_delta("work/b", g_base, g_b, sorted(b_files), changed_lines=changed_lines(root, base, b_sha))
    return compare_deltas("work/a", d_a, "work/b", d_b)


def _app(pkg: str, body: str) -> str:
    """A one-file `app` package importing `example.com/app/<pkg>`."""
    return f'package app\n\nimport "example.com/app/{pkg}"\n\n{body}\n'


def _kinds(hits: list[Interaction]) -> set[tuple[str, str]]:
    return {(h.kind, h.target) for h in hits}


def _extract(tmp_path: Path, files: dict[str, str]) -> CommitGraph:
    root, base = _init_repo(tmp_path, files)
    with GoAdapter(root) as adapter:
        return adapter.extract(root, base)


# --- Symbols ---------------------------------------------------------------------------------------

_MODELS = """package models

import "strings"

type User struct {
\tName  string `json:"name"`
\tEmail string `json:"email"`
}

func (u *User) Greet(prefix string) string { return prefix + " " + u.Name }

type Store interface {
\tGet(id int) (User, error)
}

func Normalize(s string) string { return strings.ToLower(s) }
"""


def test_symbols_have_member_ids_kinds_and_layout_pseudo_members(tmp_path: Path) -> None:
    graph = _extract(tmp_path, {"models/user.go": _MODELS})
    assert graph.schema_version == SCHEMA_VERSION
    assert graph.adapter == "go"
    facts = graph.files["models/user.go"]
    by_id = {s.id: s for s in facts.symbols}
    assert by_id["go:models/user.go#User"].kind == "type"
    assert by_id["go:models/user.go#User"].signature == "struct"
    assert by_id["go:models/user.go#User.Email"].kind == "field"
    assert by_id["go:models/user.go#User.Email"].signature == "string"
    assert by_id["go:models/user.go#User.Greet"].kind == "method"
    assert by_id["go:models/user.go#User.Greet"].positional == ("prefix",)
    assert by_id["go:models/user.go#Store.Get"].kind == "method"
    assert by_id["go:models/user.go#Normalize"].kind == "fn"
    assert by_id["go:models/user.go#Normalize"].exports == ("Normalize",)
    assert "go:models/user.go#User.<fields>" in by_id
    assert "go:models/user.go#Store.<methods>" in by_id
    # JSON tags define wire fields.
    wire = {c.key_parts for c in facts.contracts if c.kind == "wire_field" and c.mode == "define"}
    assert wire == {("name",), ("email",)}


def test_comment_and_layout_only_edits_keep_body_hashes(tmp_path: Path) -> None:
    root, base = _init_repo(tmp_path, {"models/user.go": _MODELS})
    edited = _MODELS.replace(
        "func Normalize(s string) string { return strings.ToLower(s) }",
        "// Normalize lower-cases.\nfunc Normalize(s string) string {\n\treturn strings.ToLower(s)\n}",
    )
    head = _commit(root, {"models/user.go": edited}, "comment", 1_700_000_300)
    with GoAdapter(root) as adapter:
        delta = compute_delta("m", adapter.extract(root, base), adapter.extract(root, head), ["models/user.go"])
    assert delta.body_changed == ()
    assert delta.interface_changed == ()


# --- Calls -----------------------------------------------------------------------------------------

_SVC = """package svc

func Score(x int) int { return x * 2 }

func Label(x int) string { return "n" }
"""


def test_signature_change_collides_with_new_caller_and_clears_unrelated(tmp_path: Path) -> None:
    two_args = "func Score(x, y int) int { return x * y }"
    a = {"svc/svc.go": _SVC.replace("func Score(x int) int { return x * 2 }", two_args)}
    b_hit = {"app/use.go": _app("svc", "func Use() int { return svc.Score(3) }")}
    hits = _pair(tmp_path / "hit", {"svc/svc.go": _SVC}, a, b_hit)
    assert ("interface", "go:svc/svc.go#Score") in _kinds(hits)

    b_clear = {"app/use.go": _app("svc", "func Use() string { return svc.Label(3) }")}
    assert _pair(tmp_path / "clear", {"svc/svc.go": _SVC}, a, b_clear) == []


def test_parameter_rename_is_not_an_interface_change(tmp_path: Path) -> None:
    a = {"svc/svc.go": _SVC.replace("func Score(x int) int { return x * 2 }", "func Score(n int) int { return n * 2 }")}
    b = {"app/use.go": _app("svc", "func Use() int { return svc.Score(3) }")}
    assert {h.kind for h in _pair(tmp_path, {"svc/svc.go": _SVC}, a, b)} == {"behaviour"}


def test_body_change_is_behaviour_for_callers_only(tmp_path: Path) -> None:
    a = {"svc/svc.go": _SVC.replace("return x * 2", "return x * 3")}
    b_call = {"app/use.go": _app("svc", "func Use() int { return svc.Score(3) }")}
    assert _kinds(_pair(tmp_path / "call", {"svc/svc.go": _SVC}, a, b_call)) == {("behaviour", "go:svc/svc.go#Score")}
    b_value = {"app/use.go": _app("svc", "var F = svc.Score")}
    assert _pair(tmp_path / "value", {"svc/svc.go": _SVC}, a, b_value) == []


# --- Struct members --------------------------------------------------------------------------------


def test_field_type_change_meets_field_readers_not_other_fields(tmp_path: Path) -> None:
    a = {"models/user.go": _MODELS.replace("Email string `json:\"email\"`", "Email []string `json:\"email\"`")}
    reader = _app("models", "func Mail(u models.User) string { return u.Email }")
    hits = _pair(tmp_path / "hit", {"models/user.go": _MODELS}, a, {"app/mail.go": reader})
    assert ("interface", "go:models/user.go#User.Email") in _kinds(hits)

    other = _app("models", "func Name(u models.User) string { return u.Name }")
    assert _pair(tmp_path / "clear", {"models/user.go": _MODELS}, a, {"app/name.go": other}) == []


def test_added_field_meets_unkeyed_literal_not_keyed_literal(tmp_path: Path) -> None:
    email = "\tEmail string `json:\"email\"`\n"
    a = {"models/user.go": _MODELS.replace(email, email + "\tAge   int\n")}
    unkeyed = _app("models", "var U = models.User{\"n\", \"e\"}")
    hits = _pair(tmp_path / "hit", {"models/user.go": _MODELS}, a, {"app/u.go": unkeyed})
    assert ("interface", "go:models/user.go#User.<fields>") in _kinds(hits)

    keyed = _app("models", "var U = models.User{Name: \"n\"}")
    assert _pair(tmp_path / "clear", {"models/user.go": _MODELS}, a, {"app/u.go": keyed}) == []


# --- Zero-value defaults ---------------------------------------------------------------------------

_LIST = """package store

import "strconv"

type Opts struct {
\tLimit  int
\tOffset int
}

func List(limit string) int {
\tn, err := strconv.Atoi(limit)
\tif err != nil {
\t\tn = 20
\t}
\treturn n
}

func Page(o Opts) int {
\tif o.Limit == 0 {
\t\to.Limit = 20
\t}
\treturn o.Limit + o.Offset
}
"""


def test_parse_fallback_default_change_meets_zero_literal_caller_only(tmp_path: Path) -> None:
    a = {"store/store.go": _LIST.replace("\t\tn = 20\n", "\t\tn = 50\n")}
    relies = _app("store", "func All() int { return store.List(\"\") }")
    hits = _pair(tmp_path / "hit", {"store/store.go": _LIST}, a, {"app/a.go": relies})
    assert ("default", "go:store/store.go#List") in _kinds(hits)

    explicit = _app("store", "func All() int { return store.List(\"10\") }")
    # The default literal is masked out of the body hash, so an explicit caller is fully clear.
    assert _pair(tmp_path / "clear", {"store/store.go": _LIST}, a, {"app/a.go": explicit}) == []


def test_options_struct_zero_default_meets_omitting_literal_only(tmp_path: Path) -> None:
    a = {"store/store.go": _LIST.replace("\t\to.Limit = 20\n", "\t\to.Limit = 50\n")}
    omits = _app("store", "func P() int { return store.Page(store.Opts{Offset: 5}) }")
    hits = _pair(tmp_path / "hit", {"store/store.go": _LIST}, a, {"app/p.go": omits})
    assert any(h.kind == "default" and "o.Limit" in h.detail for h in hits)

    sets = _app("store", "func P() int { return store.Page(store.Opts{Limit: 5}) }")
    assert _pair(tmp_path / "clear", {"store/store.go": _LIST}, a, {"app/p.go": sets}) == []


# --- Interfaces ------------------------------------------------------------------------------------

_SHAPES = """package shapes

type Shape interface{ Area() int }

type Square struct{ S int }

func (q Square) Area() int { return q.S * q.S }

func (q Square) Side() int { return q.S }

func Total(xs []Shape) int {
\tt := 0
\tfor _, x := range xs {
\t\tt += x.Area()
\t}
\treturn t
}
"""


def test_implementation_body_change_meets_interface_dispatch_caller(tmp_path: Path) -> None:
    a = {"shapes/shapes.go": _SHAPES.replace("return q.S * q.S", "return q.S * q.S * 2")}
    b = {"app/a.go": _app("shapes", "func A(s shapes.Shape) int { return s.Area() }")}
    hits = _pair(tmp_path, {"shapes/shapes.go": _SHAPES}, a, b)
    assert ("behaviour", "go:shapes/shapes.go#Square.Area") in _kinds(hits)


def test_removed_method_meets_new_interface_conversion_not_plain_use(tmp_path: Path) -> None:
    a = {"shapes/shapes.go": _SHAPES.replace("func (q Square) Area() int { return q.S * q.S }\n", "")
         .replace("t += x.Area()", "_ = x")}
    conv = _app("shapes", "var S shapes.Shape = shapes.Square{S: 2}")
    hits = _pair(tmp_path / "hit", {"shapes/shapes.go": _SHAPES}, a, {"app/a.go": conv})
    assert ("interface", "go:shapes/shapes.go#Square.Area") in _kinds(hits)

    plain = _app("shapes", "func Side() int { return shapes.Square{S: 2}.Side() }")
    assert _pair(tmp_path / "clear", {"shapes/shapes.go": _SHAPES}, a, {"app/a.go": plain}) == []


# --- JSON wire fields ------------------------------------------------------------------------------


def test_json_tag_rename_meets_decoder_reading_old_key_not_other_keys(tmp_path: Path) -> None:
    a = {"models/user.go": _MODELS.replace("`json:\"email\"`", "`json:\"mail\"`")}
    decoder = """package app

import "encoding/json"

func Mail(b []byte) string {
\tvar v struct {
\t\tEmail string `json:"email"`
\t}
\t_ = json.Unmarshal(b, &v)
\treturn v.Email
}
"""
    hits = _pair(tmp_path / "hit", {"models/user.go": _MODELS}, a, {"app/mail.go": decoder})
    assert ("contract", "wire_field:go:json:email") in _kinds(hits)

    other = decoder.replace("Email string `json:\"email\"`", "Name string `json:\"name\"`").replace("v.Email", "v.Name")
    assert _pair(tmp_path / "clear", {"models/user.go": _MODELS}, a, {"app/mail.go": other}) == []

    shared = """package app

import (
\t"encoding/json"

\t"example.com/app/models"
)

func Mail(b []byte) string {
\tvar u models.User
\t_ = json.Unmarshal(b, &u)
\treturn u.Name
}
"""
    # Decoding into the shared server type follows any tag rename: no wire read, no hold.
    assert _pair(tmp_path / "shared", {"models/user.go": _MODELS}, a, {"app/mail.go": shared}) == []


def test_map_index_after_unmarshal_reads_wire_key(tmp_path: Path) -> None:
    files = {
        "app/read.go": """package app

import "encoding/json"

func Title(b []byte) string {
\tvar m map[string]any
\t_ = json.Unmarshal(b, &m)
\tart := m["article"].(map[string]any)
\treturn art["title"].(string)
}
"""
    }
    facts = _extract(tmp_path, files).files["app/read.go"]
    reads = {c.key_parts for c in facts.contracts if c.kind == "wire_field" and c.mode == "read"}
    assert reads == {("article",), ("title",)}


# --- Routes ----------------------------------------------------------------------------------------

_MAIN = """package main

import (
\t"github.com/gin-gonic/gin"

\t"example.com/app/users"
)

func main() {
\tr := gin.Default()
\tv1 := r.Group("/api")
\tusers.Register(v1.Group("/users"))
\t_ = r
}
"""

_USERS = """package users

import "github.com/gin-gonic/gin"

func Register(router *gin.RouterGroup) {
\trouter.GET("/:name", Show)
\trouter.POST("/login", Login)
}

func Show(c *gin.Context)  { c.JSON(200, gin.H{"profile": c.Param("name")}) }
func Login(c *gin.Context) { c.JSON(200, gin.H{"user": 1}) }
"""


def test_gin_routes_take_prefixes_from_cross_package_call_sites(tmp_path: Path) -> None:
    graph = _extract(tmp_path, {"main.go": _MAIN, "users/routers.go": _USERS})
    users = {
        c.key_parts for c in graph.files["users/routers.go"].contracts if c.kind == "route" and c.mode == "define"
    }
    assert users == {("GET", "api", "users", "*"), ("POST", "api", "users", "login")}
    # main.go is on the prefix chain, so it carries the same defines.
    main = {c.key_parts for c in graph.files["main.go"].contracts if c.kind == "route" and c.mode == "define"}
    assert users <= main
    wire = {c.key_parts for c in graph.files["users/routers.go"].contracts if c.kind == "wire_field"}
    assert wire == {("profile",), ("user",)}


def test_gin_route_move_meets_test_request_to_old_path_not_other_route(tmp_path: Path) -> None:
    base = {"main.go": _MAIN, "users/routers.go": _USERS}
    a = {"users/routers.go": _USERS.replace('"/login"', '"/signin"')}
    test_hit = """package main

import (
\t"net/http"
\t"net/http/httptest"
\t"testing"
)

func TestLogin(t *testing.T) {
\treq := httptest.NewRequest(http.MethodPost, "/api/users/login", nil)
\t_ = req
}
"""
    hits = _pair(tmp_path / "hit", base, a, {"main_test.go": test_hit})
    assert ("contract", "route:http:app:POST/api/users/login") in _kinds(hits)

    test_clear = test_hit.replace("http.MethodPost, \"/api/users/login\"", "http.MethodGet, \"/api/users/bob\"")
    assert _pair(tmp_path / "clear", base, a, {"main_test.go": test_clear}) == []


def test_prefix_edit_in_main_meets_reader_through_main_contracts(tmp_path: Path) -> None:
    base = {"main.go": _MAIN, "users/routers.go": _USERS}
    a = {"main.go": _MAIN.replace('r.Group("/api")', 'r.Group("/v2")')}
    reader = """package main

import "net/http"

func ping() { _, _ = http.Get("http://localhost:8080/api/users/bob?x=1") }
"""
    hits = _pair(tmp_path, base, a, {"ping.go": reader})
    assert ("contract", "route:http:app:GET/api/users/*") in _kinds(hits)


_SETUP = """package main

import (
\t"github.com/gin-gonic/gin"

\t"example.com/app/users"
)

func Setup() *gin.Engine {
\tr := gin.New()
\tusers.Register(r.Group("/api/users"))
\treturn r
}
"""


def test_route_prefix_only_edit_is_a_contract_change_not_behaviour(tmp_path: Path) -> None:
    base = {"main.go": _MAIN, "setup.go": _SETUP, "users/routers.go": _USERS}
    a = {"setup.go": _SETUP.replace('"/api/users"', '"/api/people"')}
    reads_old = """package main

import (
\t"net/http/httptest"
\t"testing"
)

func TestShow(t *testing.T) {
\tr := Setup()
\treq := httptest.NewRequest("GET", "/api/users/bob", nil)
\t_, _ = r, req
}
"""
    hits = _pair(tmp_path / "hit", base, a, {"show_test.go": reads_old})
    assert _kinds(hits) == {("contract", "route:http:app:GET/api/users/*")}

    no_read = reads_old.replace('req := httptest.NewRequest("GET", "/api/users/bob", nil)', "req := 1")
    assert _pair(tmp_path / "clear", base, a, {"show_test.go": no_read}) == []


def test_table_driven_requests_resolve_each_row(tmp_path: Path) -> None:
    files = {
        "main.go": _MAIN,
        "users/routers.go": _USERS,
        "main_test.go": """package main

import (
\t"net/http"
\t"testing"
)

var cases = []struct {
\tmethod string
\turl    string
}{
\t{"GET", "/api/users/bob"},
\t{method: "POST", url: "/api/users/login"},
}

func TestTable(t *testing.T) {
\tfor _, tc := range cases {
\t\treq, _ := http.NewRequest(tc.method, tc.url, nil)
\t\t_ = req
\t}
}
""",
    }
    facts = _extract(tmp_path, files).files["main_test.go"]
    reads = {c.key_parts for c in facts.contracts if c.kind == "route" and c.mode == "read"}
    assert reads == {("GET", "api", "users", "bob"), ("POST", "api", "users", "login")}
    assert facts.uncertainties == ()


# --- Route reads through values bound once and helper parameters (2026-12-22) ---------------------
# Test files wrap the request in a closure (`do := func(method, url string) ...`) or bind the URL to a local once.
# The read is taken at each call where every piece is known; anything that could carry another value (a helper
# used as a value, a reassigned local, a caller's runtime value) stays a scoped `dynamic_route_read`.

_HELPER_TEST = """package main

import (
\t"net/http"
\t"net/http/httptest"
\t"testing"
)

func TestProfiles(t *testing.T) {
\tdo := func(method, url string) *httptest.ResponseRecorder {
\t\treq, _ := http.NewRequest(method, url, nil)
\t\t_ = req
\t\treturn httptest.NewRecorder()
\t}
\tget := func(path string) *httptest.ResponseRecorder { return do("GET", path) }
\t_ = do("POST", "/api/users/login")
\t_ = get("/api/users/bob")
}
"""


def _route_facts(facts: object) -> tuple[set[tuple[str, ...]], list[str]]:
    reads = {c.key_parts for c in facts.contracts if c.kind == "route" and c.mode == "read"}  # type: ignore[attr-defined]
    unc = [u.kind for u in facts.uncertainties]  # type: ignore[attr-defined]
    return reads, unc


def test_request_through_closure_helpers_reads_each_call(tmp_path: Path) -> None:
    files = {"main.go": _MAIN, "users/routers.go": _USERS, "main_test.go": _HELPER_TEST}
    reads, unc = _route_facts(_extract(tmp_path, files).files["main_test.go"])
    assert reads == {("POST", "api", "users", "login"), ("GET", "api", "users", "bob")}
    assert unc == []


def test_request_through_a_named_helper_in_another_file_reads_at_its_callers(tmp_path: Path) -> None:
    helper = """package main

import (
\t"net/http"
\t"testing"
)

func send(t *testing.T, method, path string) {
\treq, _ := http.NewRequest(method, path, nil)
\t_ = req
}
"""
    caller = """package main

import "testing"

func TestShow(t *testing.T) { send(t, "GET", "/api/users/bob") }
"""
    graph = _extract(tmp_path, {"main.go": _MAIN, "users/routers.go": _USERS, "h_test.go": helper, "s_test.go": caller})
    assert _route_facts(graph.files["s_test.go"]) == ({("GET", "api", "users", "bob")}, [])
    assert _route_facts(graph.files["h_test.go"]) == (set(), [])


def test_url_bound_once_to_a_local_is_read(tmp_path: Path) -> None:
    test = """package main

import (
\t"net/http"
\t"testing"
)

func TestShow(t *testing.T) {
\tbase := "/api/users"
\turl := base + "/bob"
\treq, _ := http.NewRequest("GET", url, nil)
\t_ = req
}
"""
    graph = _extract(tmp_path, {"main.go": _MAIN, "users/routers.go": _USERS, "main_test.go": test})
    assert _route_facts(graph.files["main_test.go"]) == ({("GET", "api", "users", "bob")}, [])


@pytest.mark.parametrize(
    "why, body",
    [
        (
            "helper used as a value",
            "\tdo := func(url string) { _, _ = http.NewRequest(\"GET\", url, nil) }\n"
            "\trun := func(f func(string)) { f(\"/api/users/bob\") }\n"
            "\trun(do)\n",
        ),
        (
            "local reassigned",
            "\turl := \"/api/users/bob\"\n"
            "\turl = os.Getenv(\"U\")\n"
            "\t_, _ = http.NewRequest(\"GET\", url, nil)\n",
        ),
        (
            "local address taken",
            "\turl := \"/api/users/bob\"\n"
            "\tp := &url\n"
            "\t*p = os.Getenv(\"U\")\n"
            "\t_, _ = http.NewRequest(\"GET\", url, nil)\n",
        ),
        (
            "caller passes a runtime value",
            "\tdo := func(url string) { _, _ = http.NewRequest(\"GET\", url, nil) }\n"
            "\tdo(os.Getenv(\"U\"))\n",
        ),
        (
            "helper parameter reassigned",
            "\tdo := func(url string) {\n"
            "\t\turl = os.Getenv(\"U\")\n"
            "\t\t_, _ = http.NewRequest(\"GET\", url, nil)\n"
            "\t}\n"
            "\tdo(\"/api/users/bob\")\n",
        ),
        (
            "closure variable reassigned",
            "\tdo := func(url string) { _, _ = http.NewRequest(\"GET\", url, nil) }\n"
            "\tdo = func(url string) {}\n"
            "\tdo(\"/api/users/bob\")\n",
        ),
        (
            "variadic spread",
            "\tdo := func(urls ...string) { _, _ = http.NewRequest(\"GET\", urls[0], nil) }\n"
            "\tdo([]string{\"/api/users/bob\"}...)\n",
        ),
    ],
)
def test_a_url_that_may_carry_another_value_stays_a_scoped_uncertainty(tmp_path: Path, why: str, body: str) -> None:
    test = (
        'package main\n\nimport (\n\t"net/http"\n\t"os"\n\t"testing"\n)\n\n'
        f"func TestX(t *testing.T) {{\n\t_ = os.Args\n{body}}}\n"
    )
    graph = _extract(tmp_path, {"main.go": _MAIN, "users/routers.go": _USERS, "main_test.go": test})
    reads, unc = _route_facts(graph.files["main_test.go"])
    assert "dynamic_route_read" in unc, why


def test_an_exported_helper_stays_a_scoped_uncertainty(tmp_path: Path) -> None:
    """Another package may call an exported helper with any URL: its request is not read at the callers here."""
    helper = """package main

import "net/http"

func Send(path string) { _, _ = http.NewRequest("GET", path, nil) }
"""
    caller = 'package main\n\nimport "testing"\n\nfunc TestShow(t *testing.T) { Send("/api/users/bob") }\n'
    graph = _extract(tmp_path, {"main.go": _MAIN, "users/routers.go": _USERS, "h.go": helper, "s_test.go": caller})
    assert _route_facts(graph.files["h.go"])[1] == ["dynamic_route_read"]


def test_a_helper_with_callers_the_loader_skips_stays_a_scoped_uncertainty(tmp_path: Path) -> None:
    """A build-tagged file's calls are never seen: the helper's request is not dropped (2026-12-22 review)."""
    helper = """package main

import (
\t"net/http"
\t"testing"
)

func send(t *testing.T, url string) { _, _ = http.NewRequest("GET", url, nil) }
"""
    tagged = (
        '//go:build e2e\n\npackage main\n\nimport "testing"\n\n'
        'func TestE2E(t *testing.T) { send(t, "/api/users/bob") }\n'
    )
    loaded = 'package main\n\nimport "testing"\n\nfunc TestShow(t *testing.T) { send(t, "/api/users/amy") }\n'
    base = {"main.go": _MAIN, "users/routers.go": _USERS, "h_test.go": helper}
    only_tagged = _extract(tmp_path / "tagged", {**base, "e2e_test.go": tagged}).files["h_test.go"]
    assert _route_facts(only_tagged)[1] == ["dynamic_route_read"]
    both = _extract(tmp_path / "both", {**base, "e2e_test.go": tagged, "s_test.go": loaded}).files["h_test.go"]
    assert _route_facts(both)[1] == ["dynamic_route_read"]


def test_an_uncalled_helper_stays_a_scoped_uncertainty(tmp_path: Path) -> None:
    helper = """package main

import "net/http"

func send(url string) { _, _ = http.NewRequest("GET", url, nil) }
"""
    graph = _extract(tmp_path, {"main.go": _MAIN, "users/routers.go": _USERS, "h.go": helper})
    assert _route_facts(graph.files["h.go"])[1] == ["dynamic_route_read"]


def test_a_table_reached_through_a_helper_is_not_read_from_another_table(tmp_path: Path) -> None:
    """Review round 2: table rows come only from a request's own table; through a helper they stay scoped."""
    test = """package main

import (
\t"net/http"
\t"testing"
)

func send(t *testing.T, method, url string) { _, _ = http.NewRequest(method, url, nil) }

func TestA(t *testing.T) {
\ttests := []struct{ method, url string }{{"GET", "/api/users/bob"}}
\tfor _, tc := range tests {
\t\tsend(t, tc.method, tc.url)
\t}
}

func TestB(t *testing.T) {
\tother := []struct{ method, url string }{{"DELETE", "/api/users/zed"}}
\t_ = other
}
"""
    graph = _extract(tmp_path, {"main.go": _MAIN, "users/routers.go": _USERS, "main_test.go": test})
    reads, unc = _route_facts(graph.files["main_test.go"])
    assert ("DELETE", "api", "users", "zed") not in reads
    assert "dynamic_route_read" in unc


def test_route_move_meets_a_read_through_a_closure_helper_and_not_another_route(tmp_path: Path) -> None:
    base = {"main.go": _MAIN, "users/routers.go": _USERS}
    a = {"users/routers.go": _USERS.replace('"/login"', '"/signin"')}
    hits = _pair(tmp_path / "hit", base, a, {"main_test.go": _HELPER_TEST})
    assert _kinds(hits) == {("contract", "route:http:app:POST/api/users/login")}

    other = _HELPER_TEST.replace('do("POST", "/api/users/login")', 'do("GET", "/api/users/amy")')
    assert _pair(tmp_path / "clear", base, a, {"main_test.go": other}) == []


def test_chi_echo_and_servemux_route_keys(tmp_path: Path) -> None:
    files = {
        "srv/chi.go": """package srv

import (
\t"net/http"

\t"github.com/go-chi/chi/v5"
)

func Chi() http.Handler {
\tr := chi.NewRouter()
\tr.Get("/health", nil)
\tr.Route("/items", func(r chi.Router) {
\t\tr.Get("/{id}", nil)
\t\tr.Post("/", nil)
\t})
\tr.Mount("/admin", nil)
\treturn r
}
""",
        "srv/echo.go": """package srv

import "github.com/labstack/echo/v4"

func Echo() {
\te := echo.New()
\tg := e.Group("/v1")
\tg.GET("/orders/:id", nil)
\te.POST("/login", nil)
}
""",
        "srv/mux.go": """package srv

import "net/http"

func Mux() {
\tmux := http.NewServeMux()
\tmux.HandleFunc("GET /books/{id}", nil)
\tmux.Handle("/static/", nil)
\thttp.HandleFunc("POST /hooks/{path...}", nil)
}
""",
    }
    graph = _extract(tmp_path, files)

    def defines(path: str) -> set[tuple[str, ...]]:
        return {c.key_parts for c in graph.files[path].contracts if c.kind == "route" and c.mode == "define"}

    assert defines("srv/chi.go") == {
        ("GET", "health"),
        ("GET", "items", "*"),
        ("POST", "items"),
        ("*", "admin", "**"),
    }
    assert defines("srv/echo.go") == {("GET", "v1", "orders", "*"), ("POST", "login")}
    assert defines("srv/mux.go") == {("GET", "books", "*"), ("*", "static", "**"), ("POST", "hooks", "**")}


# --- Scoped uncertainty ----------------------------------------------------------------------------

_DYN_BASE = """package client

import "net/http"

func Fetch(base string) { _, _ = http.Get(base) }
"""


def test_dynamic_url_is_scoped_uncertainty_met_only_by_route_changes(tmp_path: Path) -> None:
    base = {"main.go": _MAIN, "users/routers.go": _USERS, "client/c.go": "package client\n"}
    b = {"client/c.go": _DYN_BASE}
    route_change = {"users/routers.go": _USERS.replace('"/login"', '"/signin"')}
    hits = _pair(tmp_path / "route", base, route_change, b)
    assert {h.kind for h in hits} == {"uncertain"}

    body_change = {"users/routers.go": _USERS.replace('gin.H{"user": 1}', 'gin.H{"user": 2}')}
    assert _pair(tmp_path / "body", base, body_change, b) == []


def test_preexisting_uncertainty_is_baseline_subtracted(tmp_path: Path) -> None:
    base = {"main.go": _MAIN, "users/routers.go": _USERS, "client/c.go": _DYN_BASE}
    b = {"client/c.go": _DYN_BASE + "\nfunc Other() int { return 1 }\n"}
    route_change = {"users/routers.go": _USERS.replace('"/login"', '"/signin"')}
    assert _pair(tmp_path, base, route_change, b) == []


def test_file_excluded_by_build_constraint_is_scoped_uncertainty(tmp_path: Path) -> None:
    files = {
        "svc/svc.go": _SVC,
        "svc/never.go": "//go:build never\n\npackage svc\n\nfunc Hidden() int { return Score(1) }\n",
    }
    facts = _extract(tmp_path, files).files["svc/never.go"]
    assert [u.kind for u in facts.uncertainties] == ["go_unloaded_file"]
    assert facts.uncertainties[0].scope_symbol == "go:svc/never.go#*"


# --- Adapter contract ------------------------------------------------------------------------------


def test_adapter_protocol_env_hash_and_clean_repo(tmp_path: Path) -> None:
    root, base = _init_repo(tmp_path, {"svc/svc.go": _SVC})
    head = _commit(root, {"go.sum": "example.com/x v1.0.0 h1:abc=\n"}, "sum", 1_700_000_400)
    with GoAdapter(root) as adapter:
        assert isinstance(adapter, SemanticAdapter)
        assert adapter.env_hash(root, base) != adapter.env_hash(root, head)
        assert adapter.env_hash(root, base) == adapter.env_hash(root, base)
        g1 = adapter.extract(root, base)
        g2 = adapter.extract(root, base)
        assert g1 == g2
        only = adapter.extract(root, base, paths=["svc/svc.go"])
        assert set(only.files) == {"svc/svc.go"}
    assert _git(root, "status", "--porcelain", "--ignored") == ""


def test_missing_go_toolchain_fails_closed(tmp_path: Path) -> None:
    root, base = _init_repo(tmp_path, {"svc/svc.go": _SVC})
    with GoAdapter(root, go_bin=str(tmp_path / "no-such-go")) as adapter, pytest.raises(AdapterUnavailable):
        adapter.extract(root, base)


def test_composite_adapter_runs_go_only_for_pure_go_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUNG_TS_LIB", str(tmp_path / "missing-ts"))
    monkeypatch.setenv("RUNG_PYRIGHT", str(tmp_path / "missing-pyright"))
    root, base = _init_repo(tmp_path, {"svc/svc.go": _SVC})
    with CompositeAdapter(root) as adapter:
        graph = adapter.extract(root, base)
        assert adapter.env_hash(root, base) == graph.env_hash
    assert "svc/svc.go" in graph.files
    assert any(s.id == "go:svc/svc.go#Score" for s in graph.files["svc/svc.go"].symbols)


def test_cli_plan_with_missing_go_bin_exits_2_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from rung.factory import cli as factory_cli

    monkeypatch.setenv("RUNG_CACHE_DIR", str(tmp_path / "cache"))
    root, base = _init_repo(tmp_path, {"svc/svc.go": _SVC})
    _branch(root, base, "feat", {"svc/more.go": "package svc\n\nfunc More() int { return Score(2) }\n"}, 1_700_000_500)

    rc = factory_cli.main(["plan", str(root), "--go-bin", str(tmp_path / "no-such-go"), "--json"])
    assert rc == 2
    out, err = capsys.readouterr()
    assert err == ""
    parsed = json.loads(out)
    assert parsed["exit"] == 2
    assert "go" in parsed["error"].lower()
    assert _git(root, "status", "--porcelain", "--ignored") == ""


# --- Review gate 1 regressions -----------------------------------------------------------------------

_REPO_MODELS = """package models

type User struct{ ID int }

type Store interface{ Get(id int) (User, error) }

type Repo struct{}

func (r *Repo) Get(id int) (User, error) { return User{ID: id}, nil }
"""


@pytest.mark.parametrize(
    "use",
    [
        "var X = struct{ S models.Store }{S: &models.Repo{}}",
        "var X = []models.Store{&models.Repo{}}",
        "var X = map[string]models.Store{\"a\": &models.Repo{}}",
        "func Send(ch chan models.Store) { ch <- &models.Repo{} }",
    ],
)
def test_interface_conversion_in_literals_and_sends_meets_method_change(tmp_path: Path, use: str) -> None:
    a = {"models/models.go": _REPO_MODELS.replace("Get(id int) (User, error) { return User{ID: id}, nil }",
                                                  "Get(id int) (User, bool) { return User{ID: id}, true }")}
    hits = _pair(tmp_path, {"models/models.go": _REPO_MODELS}, a, {"app/b.go": _app("models", use)})
    assert ("interface", "go:models/models.go#Repo.Get") in _kinds(hits)


def test_iota_insert_changes_every_shifted_constant(tmp_path: Path) -> None:
    base = {"models/level.go": "package models\n\ntype Level int\n\nconst (\n\tLow Level = iota\n\tMid\n\tHigh\n)\n"}
    a = {"models/level.go": base["models/level.go"].replace("\tLow Level = iota\n", "\tNone Level = iota\n\tLow\n")}
    b = {"app/b.go": _app("models", "func IsMid(l models.Level) bool { return l == models.Mid }")}
    hits = _pair(tmp_path / "hit", base, a, b)
    assert ("interface", "go:models/level.go#Mid") in _kinds(hits)

    unrelated = {"app/b.go": _app("models", "func Name() string { return \"x\" }\n\nvar _ models.Level")}
    assert _pair(tmp_path / "clear", base, a, unrelated) == []


def test_generic_implementer_body_change_meets_dispatch_caller(tmp_path: Path) -> None:
    models = """package models

type Saver interface{ Save(x int) int }

type Box[T any] struct{ v T }

func (b *Box[T]) Save(x int) int { return x }
"""
    a = {"models/models.go": models.replace("Save(x int) int { return x }", "Save(x int) int { return x + 1 }")}
    b = {"app/b.go": _app("models", "func Run(s models.Saver) int { return s.Save(2) }")}
    hits = _pair(tmp_path, {"models/models.go": models}, a, b)
    assert ("behaviour", "go:models/models.go#Box.Save") in _kinds(hits)


def test_nested_module_call_into_root_module_is_resolved(tmp_path: Path) -> None:
    base = {
        "svc/svc.go": _SVC,
        "tools/go.mod": "module example.com/app/tools\n\ngo 1.22\n\nrequire example.com/app v0.0.0\n\n"
        "replace example.com/app => ../\n",
        "tools/main.go": "package main\n\nfunc main() {}\n",
    }
    a = {"svc/svc.go": _SVC.replace("func Score(x int) int { return x * 2 }", "func Score(x, y int) int { return x }")}
    b = {"tools/use.go": "package main\n\nimport \"example.com/app/svc\"\n\nvar _ = svc.Score(1)\n"}
    hits = _pair(tmp_path, base, a, b)
    assert ("interface", "go:svc/svc.go#Score") in _kinds(hits)


def test_bound_request_tag_rename_meets_client_sending_old_key(tmp_path: Path) -> None:
    server = """package api

import "github.com/gin-gonic/gin"

type CreateReq struct {
\tName string `json:"name"`
}

func Create(c *gin.Context) { c.JSON(201, gin.H{"ok": true}) }
"""
    a = {"api/api.go": server.replace('`json:"name"`', '`json:"title"`')}
    client = """package api

import (
\t"bytes"
\t"net/http/httptest"
\t"testing"
)

func TestCreate(t *testing.T) {
\treq := httptest.NewRequest("POST", "/items", bytes.NewBufferString(`{"name":"x"}`))
\t_ = req
}
"""
    hits = _pair(tmp_path / "hit", {"api/api.go": server}, a, {"api/api_test.go": client})
    assert ("contract", "wire_field:go:json:name") in _kinds(hits)

    other = client.replace('{"name":"x"}', '{"label":"x"}')
    assert _pair(tmp_path / "clear", {"api/api.go": server}, a, {"api/api_test.go": other}) == []


def test_multi_name_var_references_belong_to_their_own_name(tmp_path: Path) -> None:
    # `var X, Y = f(), g()` hashes each name, so a reference in Y's value belongs to Y: B editing Y's value meets
    # A's change to the callee; B editing other code in the file leaves the pre-existing calls to A's own CI.
    base = {"svc/svc.go": _SVC, "app/use.go": _app("svc", "var X, Y = svc.Score(1), svc.Score(2)\n\nvar Z = 1")}
    a = {"svc/svc.go": _SVC.replace("return x * 2", "return x * 3")}
    b_y = {"app/use.go": base["app/use.go"].replace("svc.Score(2)", "svc.Score(2) + 1")}
    assert ("behaviour", "go:svc/svc.go#Score") in _kinds(_pair(tmp_path / "y", base, a, b_y))
    b_z = {"app/use.go": base["app/use.go"].replace("var Z = 1", "var Z = 2")}
    assert _pair(tmp_path / "z", base, a, b_z) == []


def test_go_module_imports_without_fcntl() -> None:
    import sys

    script = (
        "import builtins\n"
        "real_import = builtins.__import__\n"
        "def _no_fcntl(name, *args, **kwargs):\n"
        "    if name == 'fcntl':\n"
        "        raise ImportError('no fcntl on Windows')\n"
        "    return real_import(name, *args, **kwargs)\n"
        "builtins.__import__ = _no_fcntl\n"
        "import rung.factory.adapters.go as go_mod\n"
        "from rung.factory.adapters.registry import CompositeAdapter\n"
        "assert go_mod._worker_binary_name().startswith('rung-go-worker')\n"
        "assert hasattr(go_mod, 'GoAdapter') and CompositeAdapter is not None\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_worker_binary_name_matches_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    import rung.factory.adapters.go as go_mod

    monkeypatch.setattr(go_mod.os, "name", "nt")
    assert go_mod._worker_binary_name() == "rung-go-worker.exe"
    monkeypatch.setattr(go_mod.os, "name", "posix")
    assert go_mod._worker_binary_name() == "rung-go-worker"


def test_locked_build_releases_lock_on_exception(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import rung.factory.adapters.go as go_mod

    lock_path = tmp_path / "nested" / ".build.lock"
    with pytest.raises(RuntimeError, match="boom"):
        with go_mod._locked_build(lock_path):
            raise RuntimeError("boom")

    with go_mod._locked_build(lock_path):
        assert lock_path.is_file()
        if os.name == "nt":
            monkeypatch.setattr(go_mod, "_BUILD_TIMEOUT_S", 0.05)
            with pytest.raises(TimeoutError, match="build lock"):
                with go_mod._locked_build(lock_path):
                    pass

    with go_mod._locked_build(lock_path):
        assert lock_path.is_file()


def test_adding_sibling_route_does_not_false_hold_register_callers(tmp_path: Path) -> None:
    base = {"main.go": _MAIN, "users/routers.go": _USERS}
    add_sibling = {
        "users/routers.go": _USERS.replace(
            '\trouter.GET("/:name", Show)\n',
            '\trouter.GET("/health", Health)\n\trouter.GET("/:name", Show)\n',
        )
        + '\nfunc Health(c *gin.Context) { c.JSON(200, gin.H{"status": "ok"}) }\n'
    }
    caller = """package main

import (
\t"net/http/httptest"
\t"testing"

\t"github.com/gin-gonic/gin"
\t"example.com/app/users"
)

func TestExistingUserRoute(t *testing.T) {
\tr := gin.New()
\tusers.Register(r.Group("/api/users"))
\treq := httptest.NewRequest("GET", "/api/users/bob", nil)
\t_, _ = r, req
}
"""
    assert _pair(tmp_path / "sibling", base, add_sibling, {"feed_test.go": caller}) == []

    # Non-route logic added inside Register still changes its behaviour for callers.
    add_logic = {
        "users/routers.go": _USERS.replace(
            '\trouter.GET("/:name", Show)\n',
            '\t_ = 1 + 2\n\trouter.GET("/:name", Show)\n',
        )
    }
    assert ("behaviour", "go:users/routers.go#Register") in _kinds(
        _pair(tmp_path / "logic", base, add_logic, {"feed_test.go": caller})
    )


def test_adding_field_to_anonymous_nested_struct_does_not_false_hold_other_fields(tmp_path: Path) -> None:
    validator = """package models

type UpdateValidator struct {
\tArticle struct {
\t\tTitle string `json:"title"`
\t\tBody  string `json:"body"`
\t} `json:"article"`
}
"""
    add_field = {
        "models/validator.go": validator.replace(
            '\t\tBody  string `json:"body"`\n',
            '\t\tBody    string `json:"body"`\n\t\tSummary string `json:"summary"`\n',
        )
    }
    reader = _app("models", "func GetTitle(v models.UpdateValidator) string { return v.Article.Title }")
    assert _pair(tmp_path / "clear", {"models/validator.go": validator}, add_field, {"app/use.go": reader}) == []

    # Changing the accessed inner field's type still collides on the inner field symbol.
    retype_inner = {
        "models/validator.go": validator.replace('\t\tTitle string `json:"title"`\n', '\t\tTitle int `json:"title"`\n')
    }
    assert ("interface", "go:models/validator.go#UpdateValidator.Article.Title") in _kinds(
        _pair(tmp_path / "inner", {"models/validator.go": validator}, retype_inner, {"app/use.go": reader})
    )

    # Replacing the anonymous struct field itself with a different type still collides on the outer field symbol.
    retype_outer = {
        "models/validator.go": (
            'package models\n\ntype UpdateValidator struct {\n\tArticle string `json:"article"`\n}\n'
        )
    }
    assert ("interface", "go:models/validator.go#UpdateValidator.Article") in _kinds(
        _pair(tmp_path / "outer", {"models/validator.go": validator}, retype_outer, {"app/use.go": reader})
    )


def test_warm_incremental_go_extraction_matches_cold_extraction_exactly(tmp_path: Path) -> None:
    base_files = {"main.go": _MAIN, "users/routers.go": _USERS, "models/user.go": _MODELS}
    root, base = _init_repo(tmp_path, base_files)
    b_edit = _branch(
        root,
        base,
        "work/edit",
        {"models/user.go": _MODELS.replace("strings.ToLower(s)", "strings.ToUpper(s)")},
        1_700_000_100,
    )
    b_add_test = _branch(
        root,
        base,
        "work/add-test",
        {
            "users/extra_test.go": (
                "package users\n\nimport (\n\t\"net/http/httptest\"\n\t\"testing\"\n)\n\n"
                "func TestExtra(t *testing.T) { _ = httptest.NewRequest(\"GET\", \"/api/users/bob\", nil) }\n"
            ),
        },
        1_700_000_200,
    )
    b_build_tag = _branch(
        root,
        base,
        "work/build-tag",
        {"models/never.go": "//go:build never\n\npackage models\n\nfunc Hidden() int { return 1 }\n"},
        1_700_000_300,
    )

    with GoAdapter(root) as warm:
        warm_graphs = {sha: warm.extract(root, sha) for sha in (base, b_edit, b_add_test, b_build_tag)}

    for sha, warm_g in warm_graphs.items():
        with GoAdapter(root) as cold:
            cold_g = cold.extract(root, sha)
        assert warm_g == cold_g, f"warm incremental graph drifted from cold graph for {sha[:12]}"


_HANDLED = """package users

import "github.com/gin-gonic/gin"

type Handler struct{}

func (h Handler) Edit(c *gin.Context) { c.JSON(200, gin.H{"ok": true}) }

func auth(c *gin.Context) {}

func Register(router *gin.RouterGroup) {
\tvar h Handler
\trouter.GET("/:name", Show)
\trouter.PUT("/:name", h.Edit)
\trouter.POST("/login", auth, Login)
\trouter.DELETE("/:name", func(c *gin.Context) { c.Status(204) })
}

func Show(c *gin.Context)  { c.JSON(200, gin.H{"profile": c.Param("name")}) }
func Login(c *gin.Context) { c.JSON(200, gin.H{"user": 1}) }
"""


def test_route_defines_name_the_handlers_that_answer_them(tmp_path: Path) -> None:
    # HANDOFF 2026-12-23 (route behaviour): a named function or method value answers its route; middleware before it
    # answers too; an inline function literal is code of the function registering it.
    graph = _extract(tmp_path, {"main.go": _MAIN, "users/routers.go": _HANDLED})
    for path in ("users/routers.go", "main.go"):
        handlers = {
            c.key_parts: c.handlers for c in graph.files[path].contracts if c.kind == "route" and c.mode == "define"
        }
        assert handlers == {
            ("GET", "api", "users", "*"): ("go:users/routers.go#Show",),
            ("PUT", "api", "users", "*"): ("go:users/routers.go#Handler.Edit",),
            ("POST", "api", "users", "login"): ("go:users/routers.go#auth", "go:users/routers.go#Login"),
            ("DELETE", "api", "users", "*"): ("go:users/routers.go#Register",),
        }, path


def test_route_defines_hash_their_own_registration(tmp_path: Path) -> None:
    # One function registers several routes: editing the inline DELETE handler changes only that define's code hash.
    def hashes(files: dict[str, str], sub: str) -> dict[tuple[str, ...], str]:
        graph = _extract(tmp_path / sub, files)
        return {c.key_parts: c.body_hash for c in graph.files["users/routers.go"].contracts
                if c.kind == "route" and c.mode == "define"}

    base = hashes({"main.go": _MAIN, "users/routers.go": _HANDLED}, "a")
    edited = hashes({"main.go": _MAIN, "users/routers.go": _HANDLED.replace("c.Status(204)", "c.Status(200)")}, "b")
    assert all(base.values())
    changed = {k for k in base if base[k] != edited[k]}
    assert changed == {("DELETE", "api", "users", "*")}
