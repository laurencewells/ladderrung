"""Axum HTTP route and Serde JSON wire contracts for the Rust adapter (Tree-sitter facts + rust-analyzer resolutions).

Route contracts (language-neutral, shared with the Go/Python/TypeScript adapters)
- `Contract(kind="route", owner_id="http:app", key_parts=(METHOD, *path_segments))`; METHOD is upper case, `"*"` for
  a route that serves every method (`any`, `route_service`, an unread method router).
- A path parameter (`:id` in Axum 0.7, `{id}` in 0.8) is `"*"`; a catch-all (`*rest`, `{*rest}`) is `"**"`.
- `mode="define"`: the crate's Axum router graph, traced from `Router::new()` through `.route`, `.route_service`,
  `.merge`, `.nest` and `.nest_service`, across local variables and intra-crate router-builder functions resolved by
  rust-analyzer. A define is emitted into every file whose registration shapes its full path (the `.route` file and
  each `.nest`/`.merge` file above it), so moving a mount prefix is a removed define in the file that moved it.
- `mode="read"`: an in-app request: `Request::builder().method(..).uri(..)`, `Request::get(..)` (and the other
  verbs), `reqwest::get(..)`, a `reqwest::Client`'s verb methods, and one hop through a helper function whose request
  path or method is one of its parameters. A path that cannot be read statically, or whose dynamic segments match
  more than one route of the crate, emits `Uncertainty(kind="dynamic_route_read", scope_symbol=None)` instead.

Wire contracts
- A handler's JSON payload (`Json<T>`, `(StatusCode, Json<T>)`, `Result<Json<T>, E>`, a non-`Serialize` generic
  wrapper holding `T`, or `Json(json!({..}))` in its body) defines `wire_field` keys owned by its route,
  `owner_id="http:app:<METHOD>/<segments>"`. The keys honour `rename`, `rename_all`, `skip`/`skip_serializing` and
  splice `flatten`ed in-crate structs (an unreadable `flatten` is a struct-scoped uncertainty). The defines go into
  the route's files, the handler's file, and every model file the keys come from.
- The error envelope: an in-crate `impl IntoResponse for E` whose `into_response` builds `Json(..)` (a `json!`
  literal or a struct, through `let`, `match` arms and `if` branches) defines those keys on every route that can
  answer with `E`: its handler returns `E` or `Result<_, E>` (also through a crate type alias), or calls
  `.into_response()` on an `E`, or a `.layer`/`.route_layer` above the route runs in-crate middleware
  (`middleware::from_fn*`, `map_request*`, `map_response*`) that does. The keys are defined in the file that writes
  them, and in each envelope file (one holding an `IntoResponse` impl) that holds the route's evidence for `E` (once
  per route and key); a handler, helper or middleware file without an impl defines none (Ruling R15). An impl that
  hands over to another type answers that type's keys too, to any depth, and its file defines them: a file defines a
  key on a route while some arm reachable from its impl, or from route evidence in it, still answers it. A hand-over
  is a call resolved to the type's `into_response` (method, `IntoResponse::into_response(x)` or
  `<T as IntoResponse>::into_response(x)`), or one hop through an in-crate helper fn: what it converts itself (a
  `From<E> for Response` reached by `x.into()`/`Response::from(x)`), or, for a generic pass-through
  (`fn f<T: IntoResponse>(t: T)`), the argument's type. A helper's `Json(..)` keys, or the `json!` body it returns,
  are the impl's own keys (one hop). A key that the route's own payload, or a second root type of the route (named
  by the route's own evidence, not reached by delegation or from evidence in the file), answers from another file
  is not defined in that file: a reader of it may be reading the other body.
- A response read (`body["k"]`, `body.get("k")`, nested, or a typed `from_slice::<Dto>` of a struct other than the
  payload) is owned by the route its request matches in the crate's route table, so `GET /v1/cats/42` reads
  `http:app:GET/v1/cats/*`. `.unwrap_or*`, `.or_else`, `.map_or*`, `is_some`/`is_none` or an `.get` not unwrapped
  mark the read `has_fallback` (it never holds).
- Outside a route: every `Serialize`/`Deserialize` struct defines `serde:<path>#<Struct>`; `serde_json::to_value(x)`
  reads it and `from_str::<T>(r#"{..}"#)` writes the literal's keys (a key the struct may omit has a fallback).

`static_route_stmt_spans` lists the pure static registration calls (and `x = x.route(..)` statements) so the
adapter keeps them out of the router-builder's `body_hash`: adding a sibling route is not a behaviour change, while
`.layer(..)` middleware and every other statement still is.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from rung.factory.adapters.rust import (
    _call_target_name_node,
    _col_1based,
    _collect_preceding_attrs,
    _load_rust_parser,
    _node_pos0,
    _ParsedRustFile,
    _pos0_to_byte,
    _split_top_level_csv,
    _strip_quotes,
    _truncate_detail,
    _type_ident_node,
    _unc_id,
)
from rung.factory.adapters.rust_analyzer_lsp import utf16_col
from rung.factory.canon import enc, sha
from rung.factory.ir import Contract, ContractKind, ContractMode, Span, Uncertainty

HTTP_OWNER = "http:app"

_ROUTER_NEW_RE = re.compile(r"\A(?:::)?(?:axum::)?Router(?:::<.*>)?::new\Z", re.DOTALL)
_REQUEST_BUILDER_RE = re.compile(r"\A(?:::)?(?:[A-Za-z_][A-Za-z0-9_]*::)*Request(?:::<.*>)?::builder\Z", re.DOTALL)
_REQUEST_VERB_RE = re.compile(
    r"\A(?:::)?(?:[A-Za-z_][A-Za-z0-9_]*::)*Request(?:::<.*>)?::(get|post|put|patch|delete|head|options|trace)\Z",
    re.DOTALL,
)
_REQWEST_FN_RE = re.compile(r"\A(?:::)?reqwest::(get)\Z")
_JSON_CTOR_RE = re.compile(r"\A(?:::)?(?:axum::(?:response::|extract::|)|)Json\Z")
_FORMAT_PLACEHOLDER_RE = re.compile(r"\{\{|\}\}|\{([^{}]*)\}")

_HTTP_METHODS = ("get", "post", "put", "patch", "delete", "head", "options", "trace")
_METHOD_ROUTER_FNS: dict[str, str] = {
    **{m: m.upper() for m in _HTTP_METHODS},
    **{f"{m}_service": m.upper() for m in _HTTP_METHODS},
    "any": "*",
    "any_service": "*",
}
_ROUTER_PASSTHROUGH = frozenset(
    {"layer", "route_layer", "with_state", "fallback", "fallback_service", "method_not_allowed_fallback"}
)
_ROUTER_REG = frozenset({"route", "route_service", "nest", "nest_service", "merge"})
_MIDDLEWARE_CTORS = frozenset(
    {
        "from_fn",
        "from_fn_with_state",
        "map_request",
        "map_request_with_state",
        "map_response",
        "map_response_with_state",
    }
)
_METHOD_ROUTER_PASSTHROUGH = frozenset({"layer", "route_layer", "with_state", "fallback", "fallback_service"})
_STR_PASSTHROUGH = frozenset({"as_str", "to_string", "to_owned", "into", "as_ref", "clone", "borrow"})
_FALLBACK_METHODS = frozenset(
    {
        "unwrap_or",
        "unwrap_or_default",
        "unwrap_or_else",
        "or",
        "or_else",
        "map_or",
        "map_or_else",
        "and_then",
        "is_null",
        "is_none",
        "is_some",
        "ok_or",
        "ok_or_else",
    }
)
_UNWRAP_METHODS = frozenset({"unwrap", "expect"})
_JSON_DECODE_MARKERS = ("from_slice", "from_str", "from_value", "from_reader", ".json(", ".json::<", "to_value")
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "0.0.0.0", "[::1]"})
_STATEMENT_TYPES = frozenset(
    {
        "let_declaration",
        "expression_statement",
        "function_item",
        "struct_item",
        "enum_item",
        "impl_item",
        "trait_item",
        "use_declaration",
        "const_item",
        "static_item",
        "mod_item",
        "type_item",
        "macro_definition",
        "attribute_item",
        "inner_attribute_item",
        "line_comment",
        "block_comment",
        "empty_statement",
    }
)
_NON_VALUE_IDENT_PARENTS = frozenset(
    {"scoped_identifier", "scoped_type_identifier", "macro_invocation", "generic_function", "use_declaration"}
)
_MAX_DEPTH = 8
_MAX_KEY_DEPTH = 3

_PARSER: Any | None = None


def _parser() -> Any:
    global _PARSER
    if _PARSER is None:
        _PARSER = _load_rust_parser()
    return _PARSER


# --- source views (a macro's arguments are re-parsed; offsets map back to the original file) -------------------


@dataclass(frozen=True)
class _Code:
    pf: _ParsedRustFile
    data: bytes
    shift: int  # original byte = node byte - shift

    @property
    def rel(self) -> str:
        return self.pf.rel_path

    @property
    def is_original(self) -> bool:
        return self.shift == 0 and self.data is self.pf.source_bytes

    def text(self, node: Any) -> str:
        return self.data[node.start_byte : node.end_byte].decode("utf-8", errors="replace")

    def start(self, node: Any) -> int:
        return int(node.start_byte) - self.shift

    def end(self, node: Any) -> int:
        return int(node.end_byte) - self.shift

    def _row_col(self, byte: int) -> tuple[int, int, bytes]:
        src = self.pf.source_bytes
        byte = max(0, min(len(src), byte))
        row = src.count(b"\n", 0, byte)
        line_start = src.rfind(b"\n", 0, byte) + 1
        raw = self.pf.line_bytes[row] if 0 <= row < len(self.pf.line_bytes) else b""
        return row, byte - line_start, raw

    def pos0(self, node: Any) -> tuple[int, int]:
        if self.is_original:
            return _node_pos0(self.pf.line_bytes, node)
        row, bcol, raw = self._row_col(self.start(node))
        return (row, utf16_col(raw, bcol))

    def span(self, node: Any, end_node: Any | None = None) -> Span:
        s_row, s_col, s_raw = self._row_col(self.start(node))
        e_row, e_col, e_raw = self._row_col(self.end(end_node if end_node is not None else node))
        line, col = s_row + 1, _col_1based(s_raw, s_col)
        end_line, end_col = e_row + 1, _col_1based(e_raw, e_col)
        if (end_line, end_col) < (line, col):
            end_line, end_col = line, col
        return Span(file=self.rel, line=line, col=col, end_line=end_line, end_col=end_col)


def _named(node: Any) -> list[Any]:
    return [ch for ch in node.children if ch.is_named and ch.type not in ("line_comment", "block_comment")]


def _unparen(node: Any | None) -> Any | None:
    cur = node
    while cur is not None and cur.type == "parenthesized_expression":
        inner = _named(cur)
        if not inner:
            return cur
        cur = inner[0]
    return cur


def _call_args(call: Any) -> list[Any]:
    args = call.child_by_field_name("arguments")
    return _named(args) if args is not None else []


def _method_call(node: Any) -> tuple[str, Any] | None:
    """`recv.name(..)` -> (name, recv)."""
    if node is None or node.type != "call_expression":
        return None
    fn = node.child_by_field_name("function")
    if fn is not None and fn.type == "generic_function":
        fn = fn.child_by_field_name("function")
    if fn is None or fn.type != "field_expression":
        return None
    fld = fn.child_by_field_name("field")
    recv = fn.child_by_field_name("value")
    if fld is None or recv is None:
        return None
    return fld.text.decode("utf-8", errors="replace") if fld.text is not None else "", recv


def _fn_path_text(call: Any, code: _Code) -> str:
    fn = call.child_by_field_name("function")
    if fn is None or fn.type == "field_expression":
        return ""
    return "".join(code.text(fn).split())


def _string_value(node: Any | None, code: _Code) -> str | None:
    """The value of a plain or raw string literal (common escapes only), else None."""
    node = _unparen(node)
    if node is None:
        return None
    if node.type == "raw_string_literal":
        content = next((ch for ch in node.children if ch.type == "string_content"), None)
        return code.text(content) if content is not None else ""
    if node.type != "string_literal":
        return None
    out: list[str] = []
    for ch in node.children:
        if ch.type == "string_content":
            out.append(code.text(ch))
        elif ch.type == "escape_sequence":
            esc = code.text(ch)
            out.append({"\\n": "\n", "\\t": "\t", "\\r": "\r", '\\"': '"', "\\\\": "\\", "\\0": "\0"}.get(esc, ""))
    return "".join(out)


class _Ctx:
    """Crate-wide indices shared by every pass."""

    def __init__(
        self,
        parsed_files: Mapping[str, _ParsedRustFile],
        resolved: Mapping[tuple[str, int, int], str],
        unanswered: Mapping[tuple[str, int, int], str],
    ):
        self.files = parsed_files
        self.resolved = resolved
        self.unanswered = unanswered
        self._macro_cache: dict[tuple[int, int, int, str], list[tuple[Any, _Code]]] = {}
        self._trees: list[Any] = []
        self.fns: dict[str, _Fn] = {}
        self.structs: dict[str, tuple[Any, _Code]] = {}
        self.consts: dict[str, tuple[Any, _Code]] = {}
        self.aliases: dict[str, tuple[Any, _Code]] = {}
        self.struct_names: dict[str, list[str]] = {}
        self.variants: dict[str, tuple[Any, _Code]] = {}
        self.variant_enum: dict[str, str] = {}
        for rel in sorted(parsed_files):
            pf = parsed_files[rel]
            self.variant_enum.update(pf.variant_enum)
            code = _Code(pf, pf.source_bytes, 0)
            for sym_id, fmeta in pf.fn_meta.items():
                body = fmeta.body_node
                if body is None or body.parent is None or body.parent.type != "function_item":
                    continue
                self.fns[sym_id] = _Fn(self, sym_id, body.parent, body, code)
            self._index_items(pf.tree.root_node, code)

    def _index_items(self, node: Any, code: _Code) -> None:
        for ch in node.children:
            if ch.type in ("struct_item", "const_item", "static_item", "type_item"):
                name = ch.child_by_field_name("name")
                sym = code.pf.ident_to_sym.get(code.pos0(name)) if name is not None else None
                if sym is not None:
                    if ch.type == "struct_item":
                        self.structs[sym.id] = (ch, code)
                        self.struct_names.setdefault(code.text(name).strip(), []).append(sym.id)
                    elif ch.type == "type_item":
                        self.aliases[sym.id] = (ch, code)
                    else:
                        self.consts[sym.id] = (ch, code)
            elif ch.type == "enum_item":
                body = ch.child_by_field_name("body")
                for v in body.children if body is not None else ():
                    vname = v.child_by_field_name("name") if v.type == "enum_variant" else None
                    vsym = code.pf.ident_to_sym.get(code.pos0(vname)) if vname is not None else None
                    if vsym is not None:
                        self.variants[vsym.id] = (v, code)
            elif ch.type == "mod_item":
                body = ch.child_by_field_name("body")
                if body is not None:
                    self._index_items(body, code)

    def resolve(self, node: Any | None, code: _Code) -> str | None:
        if node is None:
            return None
        rel = code.rel
        row, col = code.pos0(node)
        return self.resolved.get((rel, row, col))

    def resolve_type(self, type_node: Any | None, code: _Code) -> str | None:
        """The in-crate struct a type names: rust-analyzer's answer, else a crate-unique struct name."""
        ident = _type_ident_node(type_node)
        if ident is None:
            return None
        sid = self.resolve(ident, code)
        if sid is not None and sid in self.structs:
            return sid
        cands = self.struct_names.get(code.text(ident).strip(), [])
        return cands[0] if len(cands) == 1 else None

    def macro_args(self, mac: Any, code: _Code) -> list[tuple[Any, _Code]]:
        """A macro's comma-separated arguments re-parsed as call arguments (empty when they are not expressions)."""
        key = (id(code.data), code.shift, int(mac.start_byte), code.rel)
        cached = self._macro_cache.get(key)
        if cached is not None:
            return cached
        out: list[tuple[Any, _Code]] = []
        tt = next((ch for ch in mac.children if ch.type == "token_tree"), None)
        if tt is not None and tt.end_byte - tt.start_byte >= 2:
            inner = code.data[tt.start_byte + 1 : tt.end_byte - 1]
            prefix = b"fn __m() { _m("
            wrapped = prefix + inner + b"); }"
            tree = _parser().parse(wrapped)
            if not tree.root_node.has_error:
                self._trees.append(tree)
                sub = _Code(code.pf, wrapped, len(prefix) - (int(tt.start_byte) + 1 - code.shift))
                fn = next((c for c in tree.root_node.children if c.type == "function_item"), None)
                blk = fn.child_by_field_name("body") if fn is not None else None
                stmt = next((c for c in blk.children if c.type == "expression_statement"), None) if blk else None
                call = next((c for c in stmt.children if c.type == "call_expression"), None) if stmt else None
                if call is not None:
                    out = [(a, sub) for a in _call_args(call)]
        self._macro_cache[key] = out
        return out

    def walk(self, node: Any, code: _Code) -> Iterator[tuple[Any, _Code]]:
        """Pre-order walk that enters closures and macro arguments but not nested items."""
        stack: list[tuple[Any, _Code]] = [(node, code)]
        while stack:
            cur, c = stack.pop()
            yield cur, c
            if cur.type == "macro_invocation":
                for pair in reversed(self.macro_args(cur, c)):
                    stack.append(pair)
                continue
            for ch in reversed(cur.children):
                if ch.type in ("function_item", "mod_item", "impl_item", "struct_item", "enum_item", "trait_item"):
                    continue
                stack.append((ch, c))


# --- per-function scopes ---------------------------------------------------------------------------------------


@dataclass
class _Binding:
    name: str
    value: Any | None
    code: _Code
    end: int
    type_node: Any | None
    # The block a `let` binds in (start, end): it is visible only to uses inside it (2026-12-21 review: a `let` in an
    # inner block was read at a use after the block, a wrong route read). Unscoped for an assignment.
    scope: tuple[int, int] | None = None


@dataclass
class _Source:
    """A request (route owner) or a `to_value` of a struct (serde owner) whose result a JSON read may come from."""

    start: int
    end: int
    owner: str | None
    payload_ids: frozenset[str] = frozenset()


class _Fn:
    def __init__(self, ctx: _Ctx, sym_id: str, fn_node: Any, body: Any, code: _Code) -> None:
        self.ctx = ctx
        self.id = sym_id
        self.node = fn_node
        self.body = body
        self.code = code
        self.params: dict[str, tuple[int, Any | None]] = {}
        self.has_self = False
        params = fn_node.child_by_field_name("parameters")
        idx = 0
        if params is not None:
            for ch in params.children:
                if ch.type == "self_parameter":
                    self.has_self = True
                elif ch.type == "parameter":
                    pat = ch.child_by_field_name("pattern")
                    if pat is not None and pat.type == "identifier":
                        self.params[code.text(pat).strip()] = (idx, ch.child_by_field_name("type"))
                    idx += 1
        ret = fn_node.child_by_field_name("return_type")
        self.return_text = "".join(code.text(ret).split()) if ret is not None else ""
        self._bindings: list[_Binding] | None = None
        self._rebound: frozenset[str] | None = None
        self.sources: list[_Source] = []

    def param_index(self, name: str) -> int | None:
        """The parameter `name` is, unless the body binds that name again in a pattern the bindings don't track (a
        `for`, closure, `match` arm, `if let`/`while let` or destructuring `let`): then a use of it may be that other
        binding, so it is not read as the parameter (2026-12-21 review: a shadowing loop variable was read as the
        caller's literal path, a wrong route read)."""
        if name not in self.params:
            return None
        if self._rebound is None:
            names: set[str] = set()
            for node, c in self.ctx.walk(self.body, self.code):
                pat: Any = None
                if node.type in ("for_expression", "let_condition", "match_arm"):
                    pat = node.child_by_field_name("pattern")
                elif node.type == "closure_expression":
                    pat = node.child_by_field_name("parameters")
                elif node.type == "let_declaration":
                    p = node.child_by_field_name("pattern")
                    pat = p if p is not None and p.type != "identifier" else None
                if pat is not None:
                    stack = [pat]
                    while stack:
                        n = stack.pop()
                        if n.type in ("identifier", "shorthand_field_identifier"):  # `Foo { uri }` binds `uri`
                            names.add(c.text(n).strip())
                        stack.extend(n.children)
            self._rebound = frozenset(names)
        return None if name in self._rebound else self.params[name][0]

    @property
    def bindings(self) -> list[_Binding]:
        if self._bindings is None:
            out: list[_Binding] = []
            for node, c in self.ctx.walk(self.body, self.code):
                if node.type == "let_declaration":
                    pat = node.child_by_field_name("pattern")
                    if pat is not None and pat.type == "identifier":
                        block = node.parent
                        out.append(
                            _Binding(
                                c.text(pat).strip(),
                                node.child_by_field_name("value"),
                                c,
                                c.end(node),
                                node.child_by_field_name("type"),
                                (c.start(block), c.end(block)) if block is not None and block.type == "block" else None,
                            )
                        )
                elif node.type == "assignment_expression":
                    left = node.child_by_field_name("left")
                    if left is not None and left.type == "identifier":
                        right = node.child_by_field_name("right")
                        out.append(_Binding(c.text(left).strip(), right, c, c.end(node), None))
            out.sort(key=lambda b: b.end)
            self._bindings = out
        return self._bindings

    def lookup(self, name: str, before: int) -> _Binding | None:
        found: _Binding | None = None
        for b in self.bindings:
            if b.end > before:
                break
            if b.name == name and (b.scope is None or b.scope[0] <= before < b.scope[1]):
                found = b
        return found


# --- static strings (paths, methods) ---------------------------------------------------------------------------

_Piece = tuple[str, str]  # ("lit", text) | ("param", index) | ("dyn", "")
_DYN: list[_Piece] = [("dyn", "")]


def _eval_str(node: Any | None, code: _Code, fn: _Fn | None, ctx: _Ctx, depth: int = 0) -> list[_Piece]:
    node = _unparen(node)
    if node is None or depth > _MAX_DEPTH:
        return list(_DYN)
    lit = _string_value(node, code)
    if lit is not None:
        return [("lit", lit)]
    t = node.type
    if t == "integer_literal":
        return [("lit", code.text(node).strip())]
    if t == "reference_expression":
        return _eval_str(node.child_by_field_name("value"), code, fn, ctx, depth + 1)
    if t == "identifier":
        name = code.text(node).strip()
        if fn is not None:
            b = fn.lookup(name, code.start(node))
            if b is not None:
                return _eval_str(b.value, b.code, fn, ctx, depth + 1)
            idx = fn.param_index(name)
            if idx is not None:
                return [("param", str(idx))]
            if name in fn.params:
                return list(_DYN)
        return _eval_const(ctx.resolve(node, code), ctx, depth)
    if t == "scoped_identifier":
        return _eval_const(ctx.resolve(node.child_by_field_name("name"), code), ctx, depth)
    if t == "call_expression":
        mc = _method_call(node)
        if mc is not None and mc[0] in _STR_PASSTHROUGH and not _call_args(node):
            return _eval_str(mc[1], code, fn, ctx, depth + 1)
        if _fn_path_text(node, code) in ("String::from", "std::string::String::from") and len(_call_args(node)) == 1:
            return _eval_str(_call_args(node)[0], code, fn, ctx, depth + 1)
        callee = ctx.fns.get(ctx.resolve(_call_target_name_node(node.child_by_field_name("function")), code) or "")
        rets = _returned_exprs(callee) if callee is not None else []
        if callee is not None and len(rets) == 1:
            pieces = _eval_str(rets[0], callee.code, callee, ctx, depth + 1)
            return list(_DYN) if _has_param(pieces) else pieces
        return list(_DYN)
    if t == "macro_invocation":
        mac = node.child_by_field_name("macro")
        if mac is not None and code.text(mac).strip().rsplit("::", 1)[-1] in ("format", "format_args"):
            return _eval_format(node, code, fn, ctx, depth)
    return list(_DYN)


def _eval_const(sym_id: str | None, ctx: _Ctx, depth: int) -> list[_Piece]:
    item = ctx.consts.get(sym_id) if sym_id is not None else None
    if item is None:
        return list(_DYN)
    node, code = item
    return _eval_str(node.child_by_field_name("value"), code, None, ctx, depth + 1)


def _eval_format(mac: Any, code: _Code, fn: _Fn | None, ctx: _Ctx, depth: int) -> list[_Piece]:
    args = ctx.macro_args(mac, code)
    if not args:
        return list(_DYN)
    fmt = _string_value(args[0][0], args[0][1])
    if fmt is None:
        return list(_DYN)
    positional: list[tuple[Any, _Code]] = []
    named: dict[str, tuple[Any, _Code]] = {}
    for a, c in args[1:]:
        if a.type == "assignment_expression":
            left = a.child_by_field_name("left")
            right = a.child_by_field_name("right")
            if left is not None and right is not None:
                named[c.text(left).strip()] = (right, c)
        else:
            positional.append((a, c))
    out: list[_Piece] = []
    next_pos = 0
    pos = 0
    for m in _FORMAT_PLACEHOLDER_RE.finditer(fmt):
        if m.start() > pos:
            out.append(("lit", fmt[pos : m.start()]))
        pos = m.end()
        tok = m.group(0)
        if tok in ("{{", "}}"):
            out.append(("lit", tok[0]))
            continue
        spec = (m.group(1) or "").split(":", 1)[0].strip()
        target: tuple[Any, _Code] | None = None
        if spec == "":
            target = positional[next_pos] if next_pos < len(positional) else None
            next_pos += 1
        elif spec.isdigit():
            i = int(spec)
            target = positional[i] if i < len(positional) else None
        elif spec in named:
            target = named[spec]
        if target is not None:
            out.extend(_eval_str(target[0], target[1], fn, ctx, depth + 1))
        elif spec and spec.isidentifier() and fn is not None:
            # Inline capture `{name}`: the binding or parameter visible at the macro.
            b = fn.lookup(spec, code.start(mac))
            if b is not None:
                out.extend(_eval_str(b.value, b.code, fn, ctx, depth + 1))
            elif fn.param_index(spec) is not None:
                out.append(("param", str(fn.param_index(spec))))
            else:
                out.extend(_DYN)
        else:
            out.extend(_DYN)
    if pos < len(fmt):
        out.append(("lit", fmt[pos:]))
    return out


def _has_param(pieces: list[_Piece]) -> bool:
    return any(k == "param" for k, _ in pieces)


def _strip_base(pieces: list[_Piece]) -> list[_Piece]:
    """A leading unknown (or parameter) immediately followed by `/...` is a base URL: drop it."""
    if len(pieces) >= 2 and pieces[0][0] in ("dyn", "param") and pieces[1][0] == "lit" and pieces[1][1].startswith("/"):
        return pieces[1:]
    return pieces


@dataclass(frozen=True)
class _Url:
    kind: str  # "path" | "external" | "dynamic"
    segs: tuple[str, ...] = ()


def _parse_url(pieces: list[_Piece]) -> _Url:
    pieces = _strip_base(pieces)
    text = "".join(v if k == "lit" else "\x00" for k, v in pieces)
    lower = text.lower()
    if lower.startswith(("http://", "https://")):
        rest = text.split("://", 1)[1]
        host, sep, path = rest.partition("/")
        host_name = host.rsplit("@", 1)[-1]
        if not host_name.startswith("[") and ":" in host_name:
            host_name = host_name.split(":", 1)[0]
        if "\x00" not in host and host_name.lower() not in _LOCAL_HOSTS:
            return _Url("external")
        text = "/" + path if sep else "/"
    if not text.startswith("/"):
        return _Url("dynamic")
    for stop in ("?", "#"):
        text = text.split(stop, 1)[0]
    segs = tuple("*" if "\x00" in s else s for s in text.split("/") if s)
    return _Url("path", segs)


def _norm_route_seg(seg: str) -> str:
    if seg.startswith("*") or seg.startswith("{*"):
        return "**"
    if seg.startswith(":") or ("{" in seg and "}" in seg):
        return "*"
    return seg


def _route_path_segs(path: str) -> tuple[str, ...]:
    return tuple(_norm_route_seg(s) for s in path.split("/") if s)


def _eval_method(node: Any | None, code: _Code, fn: _Fn | None, ctx: _Ctx) -> _Piece:
    node = _unparen(node)
    if node is None:
        return ("dyn", "")
    if node.type == "reference_expression":
        return _eval_method(node.child_by_field_name("value"), code, fn, ctx)
    if node.type == "scoped_identifier":
        path = node.child_by_field_name("path")
        name = node.child_by_field_name("name")
        if path is not None and name is not None and code.text(path).strip().rsplit("::", 1)[-1] == "Method":
            verb = code.text(name).strip()
            if verb.lower() in _HTTP_METHODS:
                return ("lit", verb.upper())
        return ("dyn", "")
    pieces = _eval_str(node, code, fn, ctx)
    if len(pieces) == 1 and pieces[0][0] == "lit" and pieces[0][1].lower() in _HTTP_METHODS:
        return ("lit", pieces[0][1].upper())
    if len(pieces) == 1 and pieces[0][0] == "param":
        return pieces[0]
    return ("dyn", "")


# --- the Axum router graph -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _RouteDef:
    method: str
    segs: tuple[str, ...]
    contributors: frozenset[str]
    span: Span
    handler: tuple[Any, _Code] | None
    # In-crate middleware functions (`from_fn(f)`, `map_request(f)`, ..) of the `.layer`/`.route_layer` calls above it,
    # each with the span of its name in the layer call.
    middleware: frozenset[tuple[str, Span]] = frozenset()


_RouterVal = tuple[_RouteDef, ...] | None


class _Routers:
    def __init__(self, ctx: _Ctx) -> None:
        self.ctx = ctx
        self.static_spans: set[tuple[str, int, int]] = set()
        self.consumed_fns: set[str] = set()
        self.consumed_bindings: set[int] = set()
        # Registrations whose path or prefix cannot be read: a scoped `unresolved_route_path`, like the Go adapter.
        self.unresolved: dict[tuple[str, int], tuple[Any, _Code]] = {}
        self.unresolved_mr: dict[tuple[str, int], tuple[Any, _Code]] = {}
        self.unresolved_nest: dict[tuple[str, int], tuple[Any, _Code]] = {}
        self._fn_memo: dict[str, _RouterVal] = {}
        self._visiting: set[str] = set()

    def of_fn(self, fid: str) -> _RouterVal:
        if fid in self._fn_memo:
            return self._fn_memo[fid]
        fn = self.ctx.fns.get(fid)
        if fn is None or fid in self._visiting:
            return None
        self._visiting.add(fid)
        try:
            result: list[_RouteDef] = []
            is_router = False
            for expr in _returned_exprs(fn):
                val = self.eval(expr, fn.code, fn, 0)
                if val is not None:
                    is_router = True
                    result.extend(val)
            out: _RouterVal = tuple(result) if is_router else None
        finally:
            self._visiting.discard(fid)
        self._fn_memo[fid] = out
        return out

    def eval(self, node: Any | None, code: _Code, fn: _Fn | None, depth: int) -> _RouterVal:
        node = _unparen(node)
        if node is None or depth > 64:
            return None
        if node.type == "identifier" and fn is not None:
            name = code.text(node).strip()
            b = fn.lookup(name, code.start(node))
            if b is None:
                # A `Router` parameter (`fn add_routes(r: Router) -> Router`): routes added to it are still static.
                ptype = fn.params.get(name, (0, None))[1]
                ptext = "".join(fn.code.text(ptype).split()) if ptype is not None else ""
                return () if re.sub(r"<.*>\Z", "", ptext).rsplit("::", 1)[-1] == "Router" else None
            val = self.eval(b.value, b.code, fn, depth + 1)
            if val is not None:
                self.consumed_bindings.add(id(b))
            return val
        if node.type != "call_expression":
            return None
        path_text = _fn_path_text(node, code)
        if path_text and _ROUTER_NEW_RE.match(path_text):
            return ()
        mc = _method_call(node)
        if mc is None:
            name_tok = _call_target_name_node(node.child_by_field_name("function"))
            fid = self.ctx.resolve(name_tok, code)
            if fid is None:
                return None
            val = self.of_fn(fid)
            if val is not None:
                self.consumed_fns.add(fid)
            return val
        method, recv = mc
        if method in ("layer", "route_layer"):
            # A router layer wraps every route registered before it; its middleware may answer for them.
            layered = self.eval(recv, code, fn, depth + 1)
            mw = self._middleware(_call_args(node), code)
            if layered is None or not mw:
                return layered
            return tuple(replace(d, middleware=d.middleware | mw) for d in layered)
        if method in _ROUTER_PASSTHROUGH:
            return self.eval(recv, code, fn, depth + 1)
        if method not in _ROUTER_REG:
            return None
        base = self.eval(recv, code, fn, depth + 1)
        if base is None:
            return None
        args = _call_args(node)
        rel = code.rel
        fn_node = node.child_by_field_name("function")
        field_node = fn_node.child_by_field_name("field") if fn_node is not None else None
        span = code.span(field_node if field_node is not None else node, node)
        out = list(base)
        static = False
        if method in ("route", "route_service") and len(args) == 2:
            path = _single_lit(_eval_str(args[0], code, fn, self.ctx))
            if path is not None:
                static = True
                segs = _route_path_segs(path)
                arms: list[_Arm] = (
                    [("*", None)] if method == "route_service" else _method_router(args[1], code, self.ctx, 0, fn)
                )
                read_arms: list[_Arm] = []
                for m, handler in arms:
                    if m != "?":
                        read_arms.append((m, handler))
                        continue
                    # Unread: keep the handlers it names linked (their `json!` keys stay defined) on every method,
                    # and mark the registration uncertain.
                    if code.is_original:
                        self.unresolved_mr[(rel, int(args[1].start_byte))] = (args[1], code)
                    cands = _candidate_handlers(handler[0], handler[1], self.ctx) if handler is not None else []
                    read_arms.extend(("*", cand) for cand in cands)
                    if not cands:
                        read_arms.append(("*", None))
                for m, handler in _explicit_methods(read_arms):
                    out.append(_RouteDef(m, segs, frozenset({rel}), span, handler))
        elif method in ("nest", "nest_service") and len(args) == 2:
            prefix = _single_lit(_eval_str(args[0], code, fn, self.ctx))
            if prefix is not None:
                static = True
                psegs = _route_path_segs(prefix)
                if method == "nest_service":
                    for m, _h in _explicit_methods([("*", None)]):
                        out.append(_RouteDef(m, (*psegs, "**"), frozenset({rel}), span, None))
                else:
                    sub = self.eval(args[1], code, fn, depth + 1)
                    if sub is None and code.is_original:
                        # An inner router that cannot be read mounts unknown routes: uncertain, like an unread
                        # method router, never a silent drop.
                        self.unresolved_nest[(rel, int(args[1].start_byte))] = (args[1], code)
                    for d in sub or ():
                        out.append(
                            replace(d, segs=(*psegs, *d.segs), contributors=d.contributors | {rel})
                        )
        elif method == "merge" and len(args) == 1:
            sub = self.eval(args[0], code, fn, depth + 1)
            if sub is not None:
                static = True
                out.extend(replace(d, contributors=d.contributors | {rel}) for d in sub)
        if static and code.is_original:
            self.static_spans.add((rel, int(node.start_byte), int(node.end_byte)))
        elif method != "merge" and code.is_original:
            self.unresolved[(rel, int(node.start_byte))] = (node, code)
        return tuple(out)

    def _middleware(self, args: list[Any], code: _Code) -> frozenset[tuple[str, Span]]:
        """The in-crate functions a layer runs as middleware: `middleware::from_fn_with_state(s, f)` -> {(f, span)}."""
        out: set[tuple[str, Span]] = set()
        for arg in args:
            for n, c in self.ctx.walk(arg, code):
                if n.type != "call_expression":
                    continue
                if re.sub(r"::<.*>", "", _fn_path_text(n, c)).rsplit("::", 1)[-1] not in _MIDDLEWARE_CTORS:
                    continue
                for a in _call_args(n):
                    a = _unparen(a)
                    ident = a.child_by_field_name("name") if a is not None and a.type == "scoped_identifier" else a
                    if ident is None or ident.type != "identifier":
                        continue
                    fid = self.ctx.resolve(ident, c)
                    if fid is not None and fid in self.ctx.fns:
                        out.add((fid, c.span(ident)))
        return frozenset(out)

    def roots(self) -> list[_RouteDef]:
        router_fns: list[str] = []
        for fid in sorted(self.ctx.fns):
            if self.of_fn(fid) is not None:
                router_fns.append(fid)
        # Router chains built inside functions that do not return a router (`main`, tests): each maximal chain.
        chains: list[tuple[_Fn, Any, _RouterVal]] = []
        for fid in sorted(self.ctx.fns):
            fn = self.ctx.fns[fid]
            if fid in self._fn_memo and self._fn_memo[fid] is not None:
                continue
            tops: dict[tuple[int, int], Any] = {}
            for node, c in self.ctx.walk(fn.body, fn.code):
                mc = _method_call(node)
                if mc is None or mc[0] not in _ROUTER_REG or not c.is_original:
                    continue
                top = node
                while True:
                    parent = top.parent
                    gp = parent.parent if parent is not None and parent.type == "field_expression" else None
                    pm = _method_call(gp) if gp is not None else None
                    if pm is None or not (pm[0] in _ROUTER_REG or pm[0] in _ROUTER_PASSTHROUGH):
                        break
                    top = gp
                tops.setdefault((int(top.start_byte), int(top.end_byte)), top)
            for key in sorted(tops):
                chains.append((fn, tops[key], self.eval(tops[key], fn.code, fn, 0)))
        out: list[_RouteDef] = []
        for fid in router_fns:
            if fid not in self.consumed_fns:
                out.extend(self.of_fn(fid) or ())
        consumed_ranges = [
            (b.code.start(b.value), b.code.end(b.value), b.code.rel)
            for fn in self.ctx.fns.values()
            for b in fn.bindings
            if id(b) in self.consumed_bindings and b.value is not None
        ]
        for fn, node, val in chains:
            if val is None:
                continue
            s, e = fn.code.start(node), fn.code.end(node)
            if any(rel == fn.code.rel and cs <= s and e <= ce for cs, ce, rel in consumed_ranges):
                continue
            out.extend(val)
        return out

    def add_statement_spans(self) -> None:
        """`x = x.route(..)` statements whose every call is a static registration drop out of the block too."""
        for fn in self.ctx.fns.values():
            for node, c in self.ctx.walk(fn.body, fn.code):
                if node.type != "expression_statement" or not c.is_original:
                    continue
                inner = _named(node)
                if len(inner) != 1 or inner[0].type != "assignment_expression":
                    continue
                left = inner[0].child_by_field_name("left")
                cur = inner[0].child_by_field_name("right")
                if left is None or left.type != "identifier" or cur is None:
                    continue
                ok = False
                while cur is not None and cur.type == "call_expression":
                    if (c.rel, int(cur.start_byte), int(cur.end_byte)) not in self.static_spans:
                        break
                    mc = _method_call(cur)
                    if mc is None:
                        break
                    cur = _unparen(mc[1])
                    if cur is not None and cur.type == "identifier":
                        ok = c.text(cur).strip() == c.text(left).strip()
                        break
                if ok:
                    self.static_spans.add((c.rel, int(node.start_byte), int(node.end_byte)))


def _single_lit(pieces: list[_Piece]) -> str | None:
    if all(k == "lit" for k, _ in pieces):
        return "".join(v for _, v in pieces)
    return None


def _returned_exprs(fn: _Fn) -> list[Any]:
    """The function's tail expression and its `return` values (not those of closures inside it)."""
    out: list[Any] = []
    named = _named(fn.body)
    if named and named[-1].type not in _STATEMENT_TYPES:
        out.append(named[-1])
    stack = list(fn.body.children)
    while stack:
        node = stack.pop()
        if node.type in ("closure_expression", "function_item", "async_block", "macro_invocation"):
            continue
        if node.type == "return_expression":
            inner = _named(node)
            if inner:
                out.append(inner[0])
            continue
        stack.extend(node.children)
    return out


_Arm = tuple[str, tuple[Any, _Code] | None]


def _method_router(
    node: Any | None, code: _Code, ctx: _Ctx, depth: int = 0, fn: _Fn | None = None
) -> list[_Arm]:
    """`get(a).post(b)` -> [("GET", a), ("POST", b)].

    A part that cannot be read is `("?", (expr, code))`: it serves unknown methods through unknown handlers, which
    the caller widens to every method and to the in-crate functions the expression names.
    """
    node = _unparen(node)
    if node is None or depth > _MAX_DEPTH:
        return [("*", None)]
    if node.type == "identifier" and fn is not None:
        b = fn.lookup(code.text(node).strip(), code.start(node))
        if b is not None and b.value is not None:
            return _method_router(b.value, b.code, ctx, depth + 1, fn)
        return [("?", (node, code))]
    if node.type != "call_expression":
        return [("?", (node, code))]
    mc = _method_call(node)
    args = _call_args(node)
    if mc is not None:
        name, recv = mc
        if name in _METHOD_ROUTER_PASSTHROUGH:
            return _method_router(recv, code, ctx, depth + 1, fn)
        if name in _METHOD_ROUTER_FNS:
            inner = _method_router(recv, code, ctx, depth + 1, fn)
            return [*inner, (_METHOD_ROUTER_FNS[name], (args[0], code) if args else None)]
        if name == "merge" and len(args) == 1:
            return [
                *_method_router(recv, code, ctx, depth + 1, fn),
                *_method_router(args[0], code, ctx, depth + 1, fn),
            ]
        if name == "on" and len(args) == 2:
            arm = _on_arm(args, code)
            if arm is not None:
                return [*_method_router(recv, code, ctx, depth + 1, fn), arm]
        return [("?", (node, code))]
    path = _fn_path_text(node, code)
    stem = path.rsplit("::", 1)[-1]
    if re.sub(r"::<.*>", "", path).endswith("MethodRouter::new"):
        return []
    if stem in _METHOD_ROUTER_FNS:
        return [(_METHOD_ROUTER_FNS[stem], (args[0], code) if args else None)]
    if stem == "on" and len(args) == 2:
        arm = _on_arm(args, code)
        if arm is not None:
            return [arm]
    callee = ctx.fns.get(ctx.resolve(_call_target_name_node(node.child_by_field_name("function")), code) or "")
    if callee is not None:
        arms: list[_Arm] = []
        for expr in _returned_exprs(callee):
            arms.extend(_method_router(expr, callee.code, ctx, depth + 1, callee))
        if arms:
            return arms
    return [("?", (node, code))]


def _on_arm(args: list[Any], code: _Code) -> _Arm | None:
    """`on(MethodFilter::GET, h)` -> ("GET", h)."""
    verb = code.text(args[0]).strip().rsplit("::", 1)[-1].lower()
    return (verb.upper(), (args[1], code)) if verb in _HTTP_METHODS else None


def _candidate_handlers(expr: Any, code: _Code, ctx: _Ctx) -> list[tuple[Any, _Code]]:
    """The in-crate functions an unread method-router expression names (`wrap(get_status)` -> `get_status`)."""
    out: list[tuple[Any, _Code]] = []
    seen: set[str] = set()
    for n, c in ctx.walk(expr, code):
        if n.type == "identifier" and (n.parent is None or n.parent.type != "scoped_identifier"):
            ident = n
        elif n.type == "scoped_identifier":
            ident = n.child_by_field_name("name")
        else:
            continue
        fid = ctx.resolve(ident, c)
        if fid is not None and fid in ctx.fns and fid not in seen:
            seen.add(fid)
            out.append((ident, c))
    return out


def _explicit_methods(arms: list[_Arm]) -> list[_Arm]:
    """Every arm as an explicit method: `"*"` (any method, or unread) is listed as each HTTP method, so a later
    reading of it as `GET` alone is no removed `*` define. A handler-less `"*"` adds no entry where a method is
    already served, and several handlers for one method are all kept."""
    verbs = sorted(v.upper() for v in _HTTP_METHODS)
    out: list[_Arm] = []
    seen: set[tuple[str, int]] = set()
    explicit = {m for m, h in arms if m != "*" and h is not None}
    for m, handler in arms:
        for verb in verbs if m == "*" else [m]:
            if handler is None and (verb in explicit or (verb, 0) in seen):
                continue
            key = (verb, id(handler[0]) if handler is not None else 0)
            if key in seen:
                continue
            seen.add(key)
            out.append((verb, handler))
    return sorted(out, key=lambda a: a[0])


# --- Serde wire keys -------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _FieldWire:
    name: str
    ser_key: str | None
    de_key: str | None
    aliases: tuple[str, ...]  # extra keys `Deserialize` accepts (`#[serde(alias = "..")]`)
    required: bool
    flatten: bool
    type_node: Any
    span: Span


@dataclass(frozen=True)
class _StructWire:
    sid: str
    serialize: bool
    deserialize: bool
    fields: tuple[_FieldWire, ...]
    code: _Code


def _serde_items(attrs: list[Any], code: _Code) -> list[str]:
    items: list[str] = []
    for attr_item in attrs:
        attr = next((ch for ch in attr_item.children if ch.type == "attribute"), None)
        if attr is None:
            continue
        ident = next((ch for ch in attr.children if ch.type in ("identifier", "scoped_identifier")), None)
        if ident is None or code.text(ident).strip() != "serde":
            continue
        args = attr.child_by_field_name("arguments") or next(
            (ch for ch in attr.children if ch.type == "token_tree"), None
        )
        if args is None:
            continue
        inner = code.text(args).strip()
        if inner.startswith("(") and inner.endswith(")"):
            inner = inner[1:-1]
        items.extend(p.strip() for p in _split_top_level_csv(inner) if p.strip())
    return items


def _rename_pair(item: str) -> tuple[str | None, str | None] | None:
    """`rename = "x"` -> (x, x); `rename(serialize = "a", deserialize = "b")` -> (a, b)."""
    head = item.split("=", 1)[0].split("(", 1)[0].strip()
    if head not in ("rename", "rename_all"):
        return None
    rest = item[len(head) :].strip()
    if rest.startswith("="):
        val = _strip_quotes(rest[1:].strip())
        return val, val
    if rest.startswith("(") and rest.endswith(")"):
        ser: str | None = None
        de: str | None = None
        for part in _split_top_level_csv(rest[1:-1]):
            k, _, v = part.partition("=")
            if k.strip() == "serialize":
                ser = _strip_quotes(v.strip())
            elif k.strip() == "deserialize":
                de = _strip_quotes(v.strip())
        return ser, de
    return None


def _apply_rename_all(name: str, rule: str | None) -> str | None:
    if rule is None or rule == "snake_case":
        return name
    words = [w for w in name.split("_") if w]
    if rule == "lowercase":
        return name.lower()
    if rule == "UPPERCASE":
        return name.upper()
    if rule == "PascalCase":
        return "".join(w[:1].upper() + w[1:] for w in words)
    if rule == "camelCase":
        pascal = "".join(w[:1].upper() + w[1:] for w in words)
        return pascal[:1].lower() + pascal[1:]
    if rule == "SCREAMING_SNAKE_CASE":
        return name.upper()
    if rule == "kebab-case":
        return name.replace("_", "-")
    if rule == "SCREAMING-KEBAB-CASE":
        return name.upper().replace("_", "-")
    return None


def _is_option(type_node: Any | None, code: _Code) -> bool:
    if type_node is None or type_node.type != "generic_type":
        return False
    base = type_node.child_by_field_name("type")
    return base is not None and "".join(code.text(base).split()).rsplit("::", 1)[-1] == "Option"


class _Serde:
    def __init__(self, ctx: _Ctx) -> None:
        self.ctx = ctx
        self._memo: dict[str, _StructWire | None] = {}
        self.uncertainties: list[tuple[str, Uncertainty]] = []

    def struct(self, sid: str | None) -> _StructWire | None:
        if sid is None:
            return None
        if sid in self._memo:
            return self._memo[sid]
        self._memo[sid] = None
        item = self.ctx.structs.get(sid)
        smeta = None
        if item is not None:
            smeta = self.ctx.files[item[1].rel].struct_meta.get(sid)
        if item is None or smeta is None or smeta.is_tuple_struct:
            return None
        node, code = item
        struct_items = _serde_items(_collect_preceding_attrs(node), code)
        ser_rule: str | None = None
        de_rule: str | None = None
        struct_default = False
        ok = True
        for it in struct_items:
            pair = _rename_pair(it)
            if pair is not None and it.startswith("rename_all"):
                ser_rule, de_rule = pair
            elif it == "default" or it.startswith("default"):
                struct_default = True
        fields: list[_FieldWire] = []
        body = node.child_by_field_name("body")
        for fnode in body.children if body is not None else ():
            if fnode.type != "field_declaration":
                continue
            ident = fnode.child_by_field_name("name")
            ftype = fnode.child_by_field_name("type")
            if ident is None:
                continue
            name = code.text(ident).strip()
            if name.startswith("r#"):
                name = name[2:]
            ser_key = _apply_rename_all(name, ser_rule)
            de_key = _apply_rename_all(name, de_rule)
            if ser_key is None or de_key is None:
                ok = False
            has_default = struct_default
            flatten = False
            aliases: list[str] = []
            for it in _serde_items(_collect_preceding_attrs(fnode), code):
                pair = _rename_pair(it)
                if pair is not None and not it.startswith("rename_all"):
                    ser_key = pair[0] if pair[0] is not None else ser_key
                    de_key = pair[1] if pair[1] is not None else de_key
                elif it == "skip":
                    ser_key, de_key = None, None
                    has_default = True
                elif it == "skip_serializing":
                    ser_key = None
                elif it == "skip_deserializing":
                    de_key = None
                    has_default = True
                elif it == "flatten":
                    flatten = True
                elif it.startswith("alias") and "=" in it:
                    aliases.append(_strip_quotes(it.split("=", 1)[1].strip()))
                elif it == "default" or (it.startswith("default") and "=" in it):
                    has_default = True
            required = de_key is not None and not has_default and not _is_option(ftype, code) and not flatten
            span = code.span(fnode)
            fields.append(_FieldWire(name, ser_key, de_key, tuple(aliases), required, flatten, ftype, span))
        if not ok:
            return None
        sw = _StructWire(sid, smeta.has_derive_serialize, smeta.has_derive_deserialize, tuple(fields), code)
        self._memo[sid] = sw
        return sw

    def keys(
        self,
        sid: str,
        *,
        serialize: bool,
        prefix: tuple[str, ...] = (),
        depth: int = 0,
        seen: frozenset[str] = frozenset(),
    ) -> tuple[list[tuple[tuple[str, ...], Span]], set[str]]:
        """Wire keys of a struct (with nested in-crate structs) and the files they come from."""
        sw = self.struct(sid)
        if sw is None or sid in seen or not (sw.serialize if serialize else sw.deserialize):
            return [], set()
        keys: list[tuple[tuple[str, ...], Span]] = []
        files = {sw.code.rel}
        for f in sw.fields:
            inner_sid = self.ctx.resolve_type(_strip_wrappers(f.type_node, sw.code), sw.code)
            if f.flatten:
                if inner_sid is not None and self.struct(inner_sid) is not None:
                    sub, sub_files = self.keys(
                        inner_sid, serialize=serialize, prefix=prefix, depth=depth, seen=seen | {sid}
                    )
                    keys.extend(sub)
                    files |= sub_files
                else:
                    self._flatten_uncertainty(sw, f)
                continue
            key = f.ser_key if serialize else f.de_key
            if key is None:
                continue
            path = (*prefix, key)
            keys.append((path, f.span))
            if not serialize and f.de_key is not None:
                keys.extend(((*prefix, alias), f.span) for alias in f.aliases)
            if inner_sid is not None and depth + 1 < _MAX_KEY_DEPTH:
                sub, sub_files = self.keys(
                    inner_sid, serialize=serialize, prefix=path, depth=depth + 1, seen=seen | {sid}
                )
                keys.extend(sub)
                files |= sub_files
        return keys, files

    def _flatten_uncertainty(self, sw: _StructWire, f: _FieldWire) -> None:
        detail = f"#[serde(flatten)] {f.name}: wire keys of the flattened type are not read"
        unc = Uncertainty(
            id=_unc_id(sw.code.rel, sw.sid, "flatten", f.name),
            scope_file=sw.code.rel,
            scope_symbol=sw.sid,
            kind="unresolved_serde_flatten",
            detail=detail,
            span=f.span,
        )
        self.uncertainties.append((sw.code.rel, unc))


def _strip_wrappers(type_node: Any | None, code: _Code) -> Any | None:
    cur = type_node
    while cur is not None and cur.type in ("generic_type", "reference_type"):
        if cur.type == "reference_type":
            cur = cur.child_by_field_name("type")
            continue
        base = cur.child_by_field_name("type")
        stem = "".join(code.text(base).split()).rsplit("::", 1)[-1] if base is not None else ""
        if stem not in ("Option", "Box", "Arc", "Rc"):
            return cur
        targs = cur.child_by_field_name("type_arguments")
        inner = _named(targs) if targs is not None else []
        cur = inner[0] if inner else None
    return cur


def _ok_type(type_node: Any | None, code: _Code) -> Any | None:
    """`Result<T, E>` / `Option<T>` / `Box<T>` -> `T` (the value a call yields once unwrapped)."""
    cur = type_node
    while cur is not None and cur.type == "generic_type":
        base = cur.child_by_field_name("type")
        stem = "".join(code.text(base).split()).rsplit("::", 1)[-1] if base is not None else ""
        if stem not in ("Result", "Option", "Box", "Arc", "Rc"):
            return cur
        targs = cur.child_by_field_name("type_arguments")
        inner = _named(targs) if targs is not None else []
        cur = inner[0] if inner else None
    return cur


def _json_macro_keys(mac: Any, code: _Code) -> list[tuple[tuple[str, ...], Span]]:
    """Literal object keys of `json!({ "a": .., "b": { "c": .. } })`."""
    outer = next((ch for ch in mac.children if ch.type == "token_tree"), None)
    obj = next((ch for ch in outer.children if ch.type == "token_tree"), None) if outer is not None else None
    if obj is None or code.text(obj)[:1] != "{":
        return []
    out: list[tuple[tuple[str, ...], Span]] = []

    def walk(tt: Any, prefix: tuple[str, ...], depth: int) -> None:
        kids = [ch for ch in tt.children if ch.type not in ("line_comment", "block_comment")]
        for i, ch in enumerate(kids):
            if ch.type != "string_literal" or i + 1 >= len(kids) or kids[i + 1].type != ":":
                continue
            if i > 1 and kids[i - 1].type not in (",", "{"):
                continue
            key = _string_value(ch, code)
            if key is None:
                continue
            path = (*prefix, key)
            out.append((path, code.span(ch)))
            val = kids[i + 2] if i + 2 < len(kids) else None
            nested = val is not None and val.type == "token_tree" and code.text(val)[:1] == "{"
            if val is not None and nested and depth + 1 < _MAX_KEY_DEPTH:
                walk(val, path, depth + 1)

    walk(obj, (), 0)
    return out


@dataclass
class _Payload:
    keys: list[tuple[tuple[str, ...], Span]] = field(default_factory=list)
    files: set[str] = field(default_factory=set)
    struct_ids: set[str] = field(default_factory=set)


class _Payloads:
    def __init__(self, ctx: _Ctx, serde: _Serde) -> None:
        self.ctx = ctx
        self.serde = serde
        self._memo: dict[str, _Payload] = {}

    def of_handler(self, handler: tuple[Any, _Code] | None) -> _Payload:
        if handler is None:
            return _Payload()
        node, code = handler
        node = _unparen(node)
        if node is None:
            return _Payload()
        if node.type == "closure_expression":
            out = _Payload(files={code.rel})
            self._scan_body(node, code, None, out)
            return out
        ident = node.child_by_field_name("name") if node.type == "scoped_identifier" else node
        if ident is None or ident.type != "identifier":
            return _Payload()
        fid = self.ctx.resolve(ident, code)
        return self.of_fn(fid) if fid is not None else _Payload()

    def of_fn(self, fid: str) -> _Payload:
        if fid in self._memo:
            return self._memo[fid]
        out = _Payload()
        self._memo[fid] = out
        fn = self.ctx.fns.get(fid)
        if fn is None:
            return out
        out.files.add(fn.code.rel)
        ret = fn.node.child_by_field_name("return_type")
        if not self._from_type(ret, fn.code, out, 0):
            self._scan_body(fn.body, fn.code, fn, out)
        return out

    def _add_struct(self, sid: str, out: _Payload) -> None:
        keys, files = self.serde.keys(sid, serialize=True)
        if keys:
            out.keys.extend(keys)
            out.files |= files
            out.struct_ids.add(sid)

    def _from_type(self, type_node: Any | None, code: _Code, out: _Payload, depth: int) -> bool:
        """True when the declared type settles the payload (a struct found, or a type with no JSON object)."""
        if type_node is None or depth > 6:
            return False
        t = type_node.type
        if t == "tuple_type":
            return any(self._from_type(ch, code, out, depth + 1) for ch in _named(type_node))
        if t != "generic_type":
            return False
        base = type_node.child_by_field_name("type")
        targs = type_node.child_by_field_name("type_arguments")
        args = _named(targs) if targs is not None else []
        stem = "".join(code.text(base).split()).rsplit("::", 1)[-1] if base is not None else ""
        if stem == "Json" and args:
            inner = args[0]
            inner_stem = "".join(code.text(_type_ident_node(inner) or inner).split())
            if inner_stem in ("Value", "Vec", "HashMap", "BTreeMap"):
                return inner_stem != "Value"
            sid = self.ctx.resolve_type(inner, code)
            if sid is not None:
                self._add_struct(sid, out)
                return True
            return False
        if stem in ("Result", "Option") and args:
            return self._from_type(args[0], code, out, depth + 1)
        wrapper = self.ctx.resolve_type(type_node, code)
        sw = self.serde.struct(wrapper) if wrapper is not None else None
        if wrapper is not None and (sw is None or not sw.serialize):
            # A local generic response wrapper (`CustomResponse<T>`) serializes what it holds.
            for a in args:
                sid = self.ctx.resolve_type(a, code)
                if sid is not None and self.serde.struct(sid) is not None:
                    self._add_struct(sid, out)
                    return True
        return False

    def _scan_body(self, body: Any, code: _Code, fn: _Fn | None, out: _Payload) -> None:
        for node, c in self.ctx.walk(body, code):
            if node.type != "call_expression" or not _JSON_CTOR_RE.match(_fn_path_text(node, c)):
                continue
            args = _call_args(node)
            if len(args) != 1:
                continue
            self._value(args[0], c, fn, out, 0)

    def _value(self, node: Any | None, code: _Code, fn: _Fn | None, out: _Payload, depth: int) -> None:
        """The JSON shape of a payload expression: `json!`, a struct literal, a typed binding, or a callee's return."""
        node = _unparen(node)
        if node is None or depth > _MAX_DEPTH:
            return
        t = node.type
        if t == "macro_invocation":
            mac = node.child_by_field_name("macro")
            if mac is not None and code.text(mac).strip().rsplit("::", 1)[-1] == "json":
                out.keys.extend(_json_macro_keys(node, code))
        elif t == "struct_expression":
            sid = self.ctx.resolve_type(node.child_by_field_name("name"), code)
            if sid is not None:
                self._add_struct(sid, out)
        elif t in ("reference_expression", "try_expression", "await_expression"):
            inner = node.child_by_field_name("value") if t == "reference_expression" else None
            self._value(inner if inner is not None else (_named(node) or [None])[0], code, fn, out, depth + 1)
        elif t == "identifier" and fn is not None:
            b = fn.lookup(code.text(node).strip(), code.start(node))
            if b is None:
                return
            if b.type_node is not None:
                sid = self.ctx.resolve_type(_strip_wrappers(b.type_node, b.code), b.code)
                if sid is not None:
                    self._add_struct(sid, out)
            elif b.value is not None:
                self._value(b.value, b.code, fn, out, depth + 1)
        elif t == "call_expression":
            mc = _method_call(node)
            # Not `.into()`: it converts to another type (`row.into()` into a DTO), whose keys are not the source's.
            if mc is not None and mc[0] in (*_UNWRAP_METHODS, "clone"):
                self._value(mc[1], code, fn, out, depth + 1)
                return
            callee = self.ctx.fns.get(
                self.ctx.resolve(_call_target_name_node(node.child_by_field_name("function")), code) or ""
            )
            if callee is None:
                return
            ret = callee.node.child_by_field_name("return_type")
            sid = self.ctx.resolve_type(_ok_type(ret, callee.code), callee.code)
            if sid is not None:
                self._add_struct(sid, out)
            elif callee.return_text.rsplit("::", 1)[-1] == "Value":
                for expr in _returned_exprs(callee):
                    self._value(expr, callee.code, callee, out, depth + 1)


# --- the error envelope ---------------------------------------------------------------------------------------


def _block_tail(block: Any) -> Any | None:
    """A block's tail expression, also when it is a block-like one (`match`, `if`) parsed as a statement."""
    named = _named(block)
    last = named[-1] if named else None
    if last is not None and last.type == "expression_statement" and not any(ch.type == ";" for ch in last.children):
        inner = _named(last)
        return inner[0] if inner else None
    return last if last is not None and last.type not in _STATEMENT_TYPES else None


# Route or hand-over evidence: each `IntoResponse` type it reaches, with its first evidence span in each file.
_Evidence = dict[str, dict[str, Span]]


def _add_evidence(ev: _Evidence, tid: str, spans: Mapping[str, Span]) -> None:
    per_file = ev.setdefault(tid, {})
    for f, sp in sorted(spans.items()):
        per_file.setdefault(f, sp)


@dataclass
class _Envelope:
    """The JSON body `impl IntoResponse for E` writes: the keys of its `Json(..)` (through `let`, `match`, `if`, and
    one hop into an in-crate helper fn), each where it is written and, for a helper in another file, at the call too."""

    keys: list[tuple[tuple[str, ...], Span]] = field(default_factory=list)


class _Envelopes:
    """In-crate `IntoResponse` types, the JSON keys each one's arms answer, and the routes that can answer with them.

    An impl answers its own `Json(..)` keys plus, through its hand-overs, every key of the types it hands over to (to
    any depth). Its file defines all of them on the route, so an edit of that file removes a key only when no reachable
    arm still answers it. A hand-over is a call resolved to another type's `into_response` (`x.into_response()`,
    `IntoResponse::into_response(x)`, `<T as IntoResponse>::into_response(x)`), or one hop through an in-crate helper
    fn: the types it converts itself (a `From<E> for Response` reached by `x.into()` or `Response::from(x)`), and,
    for a generic pass-through (`fn f<T: IntoResponse>(t: T) -> Response { t.into_response() }`), the type of the
    argument at the call. A helper's own `Json(..)` keys, or the `json!` body it returns, count as the caller's keys.
    The one hop is the same in all three readers: `_keys` (a helper's `Json(..)` calls), the `_value` call branch (the
    body a helper returns) and `_conversions`/`_hop` (a helper's own conversions and pass-through parameters).

    Route evidence (a handler's return type and conversions, a crate type alias on the way, a one-hop helper's body,
    a middleware fn) is located in files too: an envelope file (one holding a resolved `IntoResponse` impl) holding
    evidence that reaches a type defines that type's keys on the route, at the evidence (Ruling R14), the way a
    delegating impl's file defines the keys it hands over to. Evidence, and hand-over helper sites, in any other file
    define nothing (Ruling R15): an edit there never removes an envelope key, at the cost of a silent miss when a
    handler genuinely stops returning a type.
    """

    def __init__(self, ctx: _Ctx, payloads: _Payloads) -> None:
        self.ctx = ctx
        self.payloads = payloads
        self.by_type: dict[str, _Envelope] = {}
        self.impls: dict[str, _Fn] = {}
        self._returns: dict[str, _Evidence] = {}
        self._hops: dict[str, tuple[_Evidence, dict[int, dict[str, Span]]]] = {}
        fns_at = {(fn.code.rel, int(fn.node.start_byte)): fn for fn in ctx.fns.values()}
        for rel in sorted(ctx.files):
            pf = ctx.files[rel]
            self._scan_items(pf.tree.root_node, _Code(pf, pf.source_bytes, 0), fns_at)
        self._type_of_into = {fn.id: tid for tid, fn in self.impls.items()}
        # Envelope files: the files holding a resolved `IntoResponse` impl. Route evidence and hand-over call sites
        # define keys only in them (Ruling R15).
        self.env_files = frozenset(fn.code.rel for fn in self.impls.values())
        for tid, fn in self.impls.items():
            keys = self._keys(fn)
            if keys:
                self.by_type[tid] = _Envelope(keys)
        self._delegates: dict[str, _Evidence] = {}
        for tid, fn in self.impls.items():
            calls = self._conversions(fn.body, fn.code, fn)
            calls.pop(tid, None)
            self._delegates[tid] = calls
        self._defines: dict[str, list[tuple[str, tuple[str, ...], Span]]] = {}
        self._answers: dict[str, list[tuple[str, ...]]] = {}

    def _scan_items(self, node: Any, code: _Code, fns_at: dict[tuple[str, int], _Fn]) -> None:
        for ch in node.children:
            if ch.type == "mod_item":
                body = ch.child_by_field_name("body")
                if body is not None:
                    self._scan_items(body, code, fns_at)
                continue
            if ch.type != "impl_item":
                continue
            trait = ch.child_by_field_name("trait")
            body = ch.child_by_field_name("body")
            if trait is None or body is None or "".join(code.text(trait).split()).rsplit("::", 1)[-1] != "IntoResponse":
                continue
            tid = self.ctx.resolve(_type_ident_node(ch.child_by_field_name("type")), code)
            if tid is None:
                continue
            for item in body.children:
                name = item.child_by_field_name("name") if item.type == "function_item" else None
                fn = fns_at.get((code.rel, int(item.start_byte))) if name is not None else None
                if fn is not None and code.text(name).strip() == "into_response" and tid not in self.impls:
                    self.impls[tid] = fn

    def _keys(self, fn: _Fn) -> list[tuple[tuple[str, ...], Span]]:
        """The keys `fn` writes in its `Json(..)` calls, and those of the in-crate helpers it calls (one hop)."""
        out = _Payload()
        self._json_args(fn.body, fn.code, fn, out, 0)
        for n, c in self.ctx.walk(fn.body, fn.code):
            helper = self._callee(n, c) if n.type == "call_expression" else None
            if helper is not None and helper is not fn:
                found = _Payload()
                self._json_args(helper.body, helper.code, helper, found, 1)
                self._relay(found, out, helper, c, n)
        return out.keys

    def _json_args(self, body: Any, code: _Code, fn: _Fn, out: _Payload, hop: int) -> None:
        for n, c in self.ctx.walk(body, code):
            if n.type == "call_expression" and _JSON_CTOR_RE.match(_fn_path_text(n, c)):
                args = _call_args(n)
                if len(args) == 1:
                    self._value(args[0], c, fn, out, 0, hop)

    @staticmethod
    def _relay(found: _Payload, out: _Payload, helper: _Fn, code: _Code, call: Any) -> None:
        """A helper's keys count where they are written and, when the helper is in another file, at the call too: the
        caller's file then keeps them while it moves its body between the helper and an inline `json!`."""
        out.keys.extend(found.keys)
        if helper.code.rel != code.rel:
            span = code.span(call)
            out.keys.extend((key, span) for key, _ in found.keys)

    def _callee(self, call: Any, code: _Code) -> _Fn | None:
        """The in-crate fn a call resolves to, unless it is an `into_response` impl (that is a hand-over)."""
        fid = self.ctx.resolve(_call_target_name_node(call.child_by_field_name("function")), code)
        if fid is None or fid in self._type_of_into:
            return None
        return self.ctx.fns.get(fid)

    def _reach(self, tid: str) -> set[str]:
        """`tid` and every type its `into_response` hands over to, to any depth (cycle-safe)."""
        seen: set[str] = set()
        stack = [tid]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(sorted(self._delegates.get(cur, {})))
        return seen

    def defines(self, root: str) -> list[tuple[str, tuple[str, ...], Span]]:
        """`(file, key, span)` defines a route answering with `root` gets: each reachable type's own keys where they
        are written, and in each delegating impl's file the keys of the types it hands over to (at the call)."""
        if root in self._defines:
            return self._defines[root]
        out: list[tuple[str, tuple[str, ...], Span]] = []
        for v in sorted(self._reach(root)):
            env = self.by_type.get(v)
            for key, key_span in env.keys if env is not None else []:
                out.append((key_span.file, key, key_span))
            for w, spans in sorted(self._delegates.get(v, {}).items()):
                for f, call_span in sorted(spans.items()):
                    if f in self.env_files:
                        out.extend((f, key, call_span) for key in self.answers(w))
        self._defines[root] = out
        return out

    def answers(self, tid: str) -> list[tuple[str, ...]]:
        """Every key some arm reachable from `tid` writes."""
        if tid not in self._answers:
            keys: dict[tuple[str, ...], None] = {}
            for x in sorted(self._reach(tid)):
                env = self.by_type.get(x)
                keys.update((key, None) for key, _ in (env.keys if env is not None else []))
            self._answers[tid] = list(keys)
        return self._answers[tid]

    def route_defines(self, root: str, evidence: Mapping[str, Span]) -> list[tuple[str, tuple[str, ...], Span]]:
        """`defines(root)`, plus every key `root` answers in each envelope file holding the route's evidence for it
        (R14, narrowed by R15: a handler, helper or middleware file without an `IntoResponse` impl defines nothing)."""
        out = list(self.defines(root))
        for f, span in sorted(evidence.items()):
            if f in self.env_files:
                out.extend((f, key, span) for key in self.answers(root))
        return out

    def _value(self, node: Any | None, code: _Code, fn: _Fn, out: _Payload, depth: int, hop: int = 0) -> None:
        node = _unparen(node)
        if node is None or depth > _MAX_DEPTH:
            return
        t = node.type
        if t == "identifier":
            b = fn.lookup(code.text(node).strip(), code.start(node))
            # Follow the bound value unless the binding is typed as a struct (`_Payloads` reads its fields).
            if (
                b is not None
                and b.value is not None
                and (b.type_node is None or self.ctx.resolve_type(_strip_wrappers(b.type_node, b.code), b.code) is None)
            ):
                self._value(b.value, b.code, fn, out, depth + 1, hop)
                return
        elif t == "match_expression":
            body = node.child_by_field_name("body")
            for arm in _named(body) if body is not None else []:
                if arm.type == "match_arm":
                    self._value(arm.child_by_field_name("value"), code, fn, out, depth + 1, hop)
            return
        elif t == "if_expression":
            self._value(node.child_by_field_name("consequence"), code, fn, out, depth + 1, hop)
            alt = node.child_by_field_name("alternative")
            for ch in _named(alt) if alt is not None else []:
                self._value(ch, code, fn, out, depth + 1, hop)
            return
        elif t == "block":
            self._value(_block_tail(node), code, fn, out, depth + 1, hop)
            return
        elif t == "call_expression" and hop == 0:
            # One hop into an in-crate helper building the body (`Json(error_body(&self))`), unless it returns a
            # struct (`_Payloads` reads its fields).
            mc = _method_call(node)
            callee = None if mc is not None and mc[0] in (*_UNWRAP_METHODS, "clone") else self._callee(node, code)
            ret = callee.node.child_by_field_name("return_type") if callee is not None else None
            if callee is not None and self.ctx.resolve_type(_ok_type(ret, callee.code), callee.code) is None:
                found = _Payload()
                tail = _block_tail(callee.body)
                returned = [e for e in _returned_exprs(callee) if tail is None or e.start_byte != tail.start_byte]
                for expr in [*returned, *([tail] if tail is not None else [])]:
                    self._value(expr, callee.code, callee, found, depth + 1, 1)
                self._relay(found, out, callee, code, node)
                return
        self.payloads._value(node, code, fn, out, depth)

    def _error_types(self, type_node: Any | None, code: _Code, depth: int) -> _Evidence:
        """`E`, `Result<_, E>`, or a crate alias of either (`type ApiResult<T> = Result<T, E>`) -> {E}, with the type
        written at each step (the return type, the alias) as evidence."""
        if type_node is None or depth > 4:
            return {}
        found: _Evidence = {}
        tid = self.ctx.resolve(_type_ident_node(type_node), code)
        if tid is not None and tid in self.impls:
            found = {tid: {}}
        elif tid is not None and tid in self.ctx.aliases:
            alias, ac = self.ctx.aliases[tid]
            found = self._error_types(alias.child_by_field_name("type"), ac, depth + 1)
        elif type_node.type == "generic_type":
            base = type_node.child_by_field_name("type")
            targs = type_node.child_by_field_name("type_arguments")
            args = [a for a in _named(targs) if a.type != "lifetime"] if targs is not None else []
            stem = "".join(code.text(base).split()).rsplit("::", 1)[-1] if base is not None else ""
            if stem == "Result" and len(args) == 2:
                found = self._error_types(args[1], code, depth + 1)
        span = code.span(type_node)
        for t in found:
            _add_evidence(found, t, {span.file: span})
        return found

    def _conversions(self, body: Any, code: _Code, fn: _Fn | None, hop: int = 0) -> _Evidence:
        """`IntoResponse` types the code turns into a response itself, each with its call sites (the first per file):
        a call resolved to the type's `into_response` impl (method or path form), or, one hop, an in-crate helper's
        own conversions and the argument types of the parameters it converts (a generic pass-through). A helper's
        types carry the call and the helper's own sites."""
        out: _Evidence = {}
        for n, c in self.ctx.walk(body, code):
            if n.type != "call_expression":
                continue
            span = c.span(n)
            rid = self.ctx.resolve(_call_target_name_node(n.child_by_field_name("function")), c)
            if rid is not None and rid in self._type_of_into:
                _add_evidence(out, self._type_of_into[rid], {span.file: span})
                continue
            helper = self._callee(n, c) if hop == 0 else None
            if helper is None or helper is fn:
                continue
            own, params = self._hop(helper)
            found: _Evidence = {t: dict(spans) for t, spans in own.items()}
            args = _call_args(n)
            if helper.has_self and _method_call(n) is None:
                args = args[1:]  # `Self::f(self, x)`: the receiver is the first argument
            for i, sites in sorted(params.items()):
                arg_type = self._expr_type(args[i], c, fn, 0) if i < len(args) else None
                if arg_type is not None:
                    _add_evidence(found, arg_type, sites)
            for tid, sites in sorted(found.items()):
                _add_evidence(out, tid, {span.file: span})
                _add_evidence(out, tid, sites)
        return out

    def _hop(self, helper: _Fn) -> tuple[_Evidence, dict[int, dict[str, Span]]]:
        """A helper's own conversions, and the indexes of the parameters it converts itself (`t.into_response()` or
        `IntoResponse::into_response(t)` that rust-analyzer resolves only to the trait: `t` is generic)."""
        memo = self._hops.get(helper.id)
        if memo is not None:
            return memo
        own = self._conversions(helper.body, helper.code, helper, 1)
        params: dict[int, dict[str, Span]] = {}
        for n, c in self.ctx.walk(helper.body, helper.code):
            name = _call_target_name_node(n.child_by_field_name("function")) if n.type == "call_expression" else None
            if name is None or c.text(name).strip() != "into_response":
                continue
            if self.ctx.resolve(name, c) in self._type_of_into:
                continue
            mc = _method_call(n)
            recv = _unparen(mc[1] if mc is not None else (_call_args(n) or [None])[0])
            pname = c.text(recv).strip() if recv is not None and recv.type == "identifier" else ""
            if pname in helper.params and helper.lookup(pname, c.start(recv)) is None:
                site = c.span(n)
                params.setdefault(helper.params[pname][0], {}).setdefault(site.file, site)
        memo = (own, params)
        self._hops[helper.id] = memo
        return memo

    def _expr_type(self, node: Any | None, code: _Code, fn: _Fn | None, depth: int) -> str | None:
        """The in-crate `IntoResponse` type of a value, when it reads statically: `self` in an impl, a binding of a
        tuple-variant pattern (`ApiError::Core(e) => ..`), a typed parameter or `let`, a variant or struct value, or an
        in-crate call's declared return type."""
        node = _unparen(node)
        if node is None or depth > 4:
            return None
        t = node.type
        tid: str | None = None
        if t == "reference_expression":
            return self._expr_type(node.child_by_field_name("value"), code, fn, depth + 1)
        if t == "self":
            tid = self._type_of_into.get(fn.id) if fn is not None else None
        elif t == "identifier":
            name = code.text(node).strip()
            pat = self._pattern_binding(node, name, code)
            b = fn.lookup(name, code.start(node)) if fn is not None else None
            if b is not None and (pat is None or b.end > pat[1]):  # a `let` after the pattern shadows it
                if b.type_node is None:
                    return self._expr_type(b.value, b.code, fn, depth + 1)
                tid = self.ctx.resolve(_type_ident_node(b.type_node), b.code)
            elif pat is not None:
                tid = pat[0]
            elif fn is not None and name in fn.params:
                tid = self.ctx.resolve(_type_ident_node(fn.params[name][1]), fn.code)
        elif t == "scoped_identifier":
            vid = self.ctx.resolve(node.child_by_field_name("name"), code)
            tid = self.ctx.variant_enum.get(vid, vid) if vid is not None else None
        elif t == "call_expression":
            rid = self.ctx.resolve(_call_target_name_node(node.child_by_field_name("function")), code)
            callee = self.ctx.fns.get(rid) if rid is not None else None
            if rid is not None and rid in self.ctx.variant_enum:
                tid = self.ctx.variant_enum[rid]
            elif callee is not None:
                tid = self.ctx.resolve(_type_ident_node(callee.node.child_by_field_name("return_type")), callee.code)
        elif t == "struct_expression":
            tid = self.ctx.resolve(_type_ident_node(node.child_by_field_name("name")), code)
        return tid if tid is not None and tid in self.impls else None

    def _pattern_binding(self, node: Any, name: str, code: _Code) -> tuple[str | None, int] | None:
        """The nearest `match` arm or `if let`/`while let` pattern above `node` binding `name`: the type of the bound
        tuple-variant field (None when the binding's type doesn't read) and the pattern's start."""
        cur = node.parent
        while cur is not None and cur.type not in ("function_item", "closure_expression"):
            pats: list[Any] = []
            if cur.type == "match_arm":
                pats = [cur.child_by_field_name("pattern")]
            elif cur.type in ("if_expression", "while_expression"):
                cond = cur.child_by_field_name("condition")
                conds = [cond, *_named(cond)] if cond is not None else []
                pats = [ch.child_by_field_name("pattern") for ch in conds if ch.type == "let_condition"]
            for pat in pats:
                hit = self._bound_in(pat, name, code) if pat is not None else None
                if hit is not None:
                    return hit[0], code.start(pat)
            cur = cur.parent
        return None

    def _bound_in(self, pat: Any, name: str, code: _Code) -> tuple[str | None] | None:
        """Whether `pat` binds `name`, and the type of the tuple-variant or tuple-struct field it binds, if any."""
        found: tuple[str | None] | None = None
        for n, c in self.ctx.walk(pat, code):
            if n.type == "identifier" and c.text(n).strip() == name and found is None:
                found = (None,)
            if n.type != "tuple_struct_pattern":
                continue
            typ = n.child_by_field_name("type")
            at = (typ.start_byte, typ.end_byte) if typ is not None else None
            elems = [ch for ch in _named(n) if (ch.start_byte, ch.end_byte) != at]
            for i, el in enumerate(elems):
                inner = _named(el)[-1] if el.type in ("ref_pattern", "mut_pattern") and _named(el) else el
                if inner.type == "identifier" and c.text(inner).strip() == name:
                    return (self._field_type(self.ctx.resolve(_call_target_name_node(typ), c), i),)
        return found

    def _field_type(self, item_id: str | None, idx: int) -> str | None:
        """The in-crate type of positional field `idx` of a tuple variant or tuple struct."""
        item = self.ctx.variants.get(item_id or "") or self.ctx.structs.get(item_id or "")
        body = item[0].child_by_field_name("body") if item is not None else None
        if item is None or body is None or body.type != "ordered_field_declaration_list":
            return None
        types = body.children_by_field_name("type")
        return self.ctx.resolve(_type_ident_node(types[idx]), item[1]) if idx < len(types) else None

    def of_fn(self, fid: str) -> _Evidence:
        """The `IntoResponse` types a handler or middleware fn can answer with, and where its evidence is."""
        if fid in self._returns:
            return self._returns[fid]
        fn = self.ctx.fns.get(fid)
        found: _Evidence = {}
        if fn is not None:
            for ev in (
                self._error_types(fn.node.child_by_field_name("return_type"), fn.code, 0),
                self._conversions(fn.body, fn.code, fn),
            ):
                for t, spans in sorted(ev.items()):
                    _add_evidence(found, t, spans)
        self._returns[fid] = found
        return found

    def of_route(self, d: _RouteDef) -> _Evidence:
        """The route's root `IntoResponse` types (its handler's return type or own conversions, its middleware), with
        the evidence spans per file. The router's reference to the handler or middleware fn is evidence too."""
        layers = sorted(d.middleware, key=lambda m: (m[0], m[1].file, m[1].line, m[1].col))
        evs: list[tuple[_Evidence, Span | None]] = [(self.of_fn(mid), at) for mid, at in layers]
        node = _unparen(d.handler[0]) if d.handler is not None else None
        if node is not None and d.handler is not None:
            code = d.handler[1]
            if node.type == "closure_expression":
                evs.append((self._conversions(node, code, None), None))
            else:
                ident = node.child_by_field_name("name") if node.type == "scoped_identifier" else node
                fid = self.ctx.resolve(ident, code) if ident is not None and ident.type == "identifier" else None
                if fid is not None:
                    evs.append((self.of_fn(fid), code.span(node)))
        found: _Evidence = {}
        for ev, at in evs:
            for t, spans in sorted(ev.items()):
                _add_evidence(found, t, spans)
                if at is not None:
                    _add_evidence(found, t, {at.file: at})
        return found


# --- contract assembly -----------------------------------------------------------------------------------------


class _Out:
    def __init__(self) -> None:
        self.contracts: dict[str, list[Contract]] = {}
        self.uncertainties: dict[str, list[Uncertainty]] = {}
        self._ctr_keys: set[tuple[str, str, str, tuple[str, ...], str, bool, int, int, str]] = set()
        self._unc_keys: set[tuple[str, str, str, str, int, int]] = set()

    def contract(
        self,
        file: str,
        kind: ContractKind,
        owner: str,
        key: tuple[str, ...],
        mode: ContractMode,
        span: Span,
        has_fallback: bool = False,
    ) -> None:
        # A define is a fact of the file, not of a site: two copies (two return paths, a second router) count once,
        # so deleting one copy is not a removal. Reads and writes keep one entry per site.
        dk: tuple[str, str, str, tuple[str, ...], str, bool, int, int, str]
        if mode == "define":
            dk = (file, kind, owner, key, mode, has_fallback, 0, 0, "")
        else:
            dk = (file, kind, owner, key, mode, has_fallback, span.line, span.col, span.file)
        if dk in self._ctr_keys:
            return
        self._ctr_keys.add(dk)
        digest = sha(
            enc("ctr/rs", file, span.file, str(span.line), str(span.col), kind, owner, mode, str(has_fallback), *key)
        ).split(":", 1)[1][:16]
        self.contracts.setdefault(file, []).append(
            Contract(
                id=f"ctr:{digest}",
                kind=kind,
                owner_id=owner,
                key_parts=key,
                mode=mode,
                span=span,
                has_fallback=has_fallback,
            )
        )

    def uncertainty(self, file: str, unc: Uncertainty) -> None:
        dk = (file, unc.kind, unc.scope_symbol or "", unc.detail, unc.span.line, unc.span.col)
        if dk in self._unc_keys:
            return
        self._unc_keys.add(dk)
        self.uncertainties.setdefault(file, []).append(unc)

    def dynamic_read(self, code: _Code, node: Any) -> None:
        detail = _truncate_detail(code.text(node))
        span = code.span(node)
        self.uncertainty(
            code.rel,
            Uncertainty(
                id=_unc_id(code.rel, str(span.line), str(span.col), "dynamic_route_read", detail),
                scope_file=code.rel,
                scope_symbol=None,
                kind="dynamic_route_read",
                detail=detail,
                span=span,
            ),
        )


def _wire_owner(method: str, segs: tuple[str, ...]) -> str:
    return f"{HTTP_OWNER}:{'/'.join((method, *segs))}"


def _parts_match(a: tuple[str, ...], b: tuple[str, ...]) -> bool:
    if not a and not b:
        return True
    if a and a[0] == "**":
        return _parts_match(a[1:], b) or (bool(b) and _parts_match(a, b[1:]))
    if b and b[0] == "**":
        return _parts_match(a, b[1:]) or (bool(a) and _parts_match(a[1:], b))
    if a and b and (a[0] == b[0] or a[0] == "*" or b[0] == "*"):
        return _parts_match(a[1:], b[1:])
    return False


class _RouteTable:
    def __init__(self, defs: list[_RouteDef]) -> None:
        self.patterns = sorted({(d.method, d.segs) for d in defs})

    def matches(self, method: str, segs: tuple[str, ...]) -> list[tuple[str, tuple[str, ...]]]:
        return [
            (m, s) for m, s in self.patterns if (m == method or m == "*") and _parts_match(s, segs)
        ]

    def canonical(self, method: str, segs: tuple[str, ...]) -> tuple[str, tuple[str, ...]] | None:
        """The route a concrete request reaches: the most specific match (static segments beat parameters)."""
        cands = self.matches(method, segs)
        if not cands:
            return (method, segs)

        def score(p: tuple[str, tuple[str, ...]]) -> tuple[int, ...]:
            return (*(2 if s not in ("*", "**") else (1 if s == "*" else 0) for s in p[1]), int(p[0] != "*"))

        best = max(score(p) for p in cands)
        top = [p for p in cands if score(p) == best]
        return top[0] if len(top) == 1 else None


@dataclass(frozen=True)
class _ReqSpec:
    method: _Piece
    uri: list[_Piece]
    anchor: Any
    top: Any


def _request_sites(fn: _Fn, ctx: _Ctx) -> list[tuple[_ReqSpec, _Code]]:
    out: list[tuple[_ReqSpec, _Code]] = []
    has_reqwest = b"reqwest" in fn.code.pf.source_bytes
    for node, c in ctx.walk(fn.body, fn.code):
        if node.type != "call_expression":
            continue
        path = _fn_path_text(node, c)
        args = _call_args(node)
        if path and _REQUEST_BUILDER_RE.match(path):
            method: _Piece = ("lit", "GET")
            uri: list[_Piece] | None = None
            top = node
            cur = node
            while True:
                parent = cur.parent
                gp = parent.parent if parent is not None else None
                if parent is None or parent.type != "field_expression" or gp is None or gp.type != "call_expression":
                    break
                mname = c.text(parent.child_by_field_name("field")).strip()
                gargs = _call_args(gp)
                if mname == "method" and gargs:
                    method = _eval_method(gargs[0], c, fn, ctx)
                elif mname == "uri" and gargs:
                    uri = _eval_str(gargs[0], c, fn, ctx)
                top = cur = gp
            if uri is not None:
                out.append((_ReqSpec(method, uri, node, top), c))
            continue
        m = _REQUEST_VERB_RE.match(path) if path else None
        if m is None and path:
            m = _REQWEST_FN_RE.match(path)
        if m is not None and args:
            out.append((_ReqSpec(("lit", m.group(1).upper()), _eval_str(args[0], c, fn, ctx), node, node), c))
            continue
        mc = _method_call(node)
        if mc is not None and has_reqwest and mc[0] in (*_HTTP_METHODS, "request") and args:
            if not _is_reqwest_client(mc[1], c, fn):
                continue
            if mc[0] == "request":
                if len(args) == 2:
                    spec = _ReqSpec(_eval_method(args[0], c, fn, ctx), _eval_str(args[1], c, fn, ctx), node, node)
                    out.append((spec, c))
            else:
                out.append((_ReqSpec(("lit", mc[0].upper()), _eval_str(args[0], c, fn, ctx), node, node), c))
    return out


def _is_reqwest_client(recv: Any, code: _Code, fn: _Fn) -> bool:
    recv = _unparen(recv)
    if recv is None:
        return False
    text = "".join(code.text(recv).split())
    if "Client::new()" in text or "Client::builder()" in text:
        return True
    if recv.type == "identifier":
        name = text
        b = fn.lookup(name, code.start(recv))
        if b is not None and b.value is not None:
            val = "".join(b.code.text(b.value).split())
            return "Client::new()" in val or "Client::builder()" in val
        if name in fn.params:
            ptype = fn.params[name][1]
            return ptype is not None and "".join(code.text(ptype).split()).lstrip("&").endswith("Client")
    return False


@dataclass(frozen=True)
class _Helper:
    method: _Piece
    uri: list[_Piece]
    returns_json: bool
    fid: str = ""


def _substitute(pieces: list[_Piece], args: list[list[_Piece]], keep_params: bool = False) -> list[_Piece]:
    """A helper's pieces at one call: its parameters become the call's arguments. A caller's own parameter in an
    argument stays a parameter with `keep_params` (the caller is then a helper too), else it is unknown."""
    out: list[_Piece] = []
    for k, v in pieces:
        if k == "param":
            i = int(v)
            sub = args[i] if i < len(args) else list(_DYN)
            out.extend(("dyn", "") if sk == "param" and not keep_params else (sk, sv) for sk, sv in sub)
        else:
            out.append((k, v))
    return out


# How many helpers deep a request path is followed (2026-12-21: test files wrap the request builder in 2-3 helpers,
# `get(app, uri)` -> `send(app, GET, uri)`). Past it, a helper's caller passing its own parameter is a scoped
# `dynamic_route_read`, as before.
_MAX_HELPER_HOPS = 4


def _descendants(node: Any, kind: str) -> Iterator[Any]:
    stack = [node]
    while stack:
        n = stack.pop()
        if n.type == kind:
            yield n
        stack.extend(n.children)


_PATTERN_NON_BINDING = frozenset({"scoped_identifier", "scoped_type_identifier", "type_identifier", "generic_type"})


def _pattern_binds(pat: Any | None, name: str, text: Any) -> bool:
    """Whether a pattern binds `name`: an identifier in a binding position, or a struct pattern's shorthand field
    (`Foo { name }`). Paths and types inside a pattern bind nothing (`get_h::Kind::A`, the `Some` of `Some(x)`, a
    parameter's type): counting them would hide a real use of a fn of that name (2026-12-21 review)."""
    if pat is None:
        return False
    stack = [pat]
    while stack:
        n = stack.pop()
        if n.type in ("identifier", "shorthand_field_identifier"):
            if text(n) == name:
                return True
            continue
        if n.type in _PATTERN_NON_BINDING:
            continue
        if n.type in ("tuple_struct_pattern", "struct_pattern"):
            ctor = n.child_by_field_name("type")
            stack.extend(ch for ch in n.children if ch != ctor)
        elif n.type == "match_pattern":  # a match guard (`if ..`) is an expression, never a binding
            guard = n.child_by_field_name("condition")
            stack.extend(ch for ch in n.children if ch != guard)
        elif n.type == "parameter":
            stack.extend(ch for ch in (n.child_by_field_name("pattern"),) if ch is not None)
        else:
            stack.extend(n.children)
    return False


def _in_binding_pattern(n: Any) -> bool:
    """Whether identifier `n` sits in a binding position: the pattern of a `let`, `for`, `match` arm, `if let` or
    `while let`, a parameter, or a closure's parameters (a name being bound there is never a use)."""
    child, cur = n, n.parent
    while cur is not None and cur.type not in ("block", "function_item", "source_file"):
        if cur.type == "match_pattern" and child == cur.child_by_field_name("condition"):
            return False  # a match guard is an expression: a name in it is a use
        if cur.type in ("let_declaration", "for_expression", "match_arm", "let_condition", "parameter"):
            return bool(cur.child_by_field_name("pattern") == child)
        if cur.type == "closure_expression":
            return bool(cur.child_by_field_name("parameters") == child)
        child, cur = cur, cur.parent
    return False


def _local_visible(n: Any, name: str, text: Any) -> bool:
    """Whether a local binding of `name` is visible at identifier `n` (lexical scope, up to the enclosing fn): an
    earlier `let` in an enclosing block (not the `let` the use sits in), the pattern of an enclosing `for`, closure,
    `match` arm or `if let`/`while let`, or a parameter of the enclosing fn. Bindings the parse doesn't show (inside a
    macro's token tree) are not seen, so such a use counts as a possible fn value (fail closed)."""
    child, cur = n, n.parent
    while cur is not None:
        t = cur.type
        if t == "block":
            for sib in cur.children:
                if sib.start_byte >= child.start_byte:
                    break
                if sib.type == "let_declaration" and _pattern_binds(sib.child_by_field_name("pattern"), name, text):
                    return True
        elif t == "for_expression" and child == cur.child_by_field_name("body"):
            if _pattern_binds(cur.child_by_field_name("pattern"), name, text):
                return True
        elif t == "closure_expression" and child == cur.child_by_field_name("body"):
            if _pattern_binds(cur.child_by_field_name("parameters"), name, text):
                return True
        elif t == "match_arm" and child != cur.child_by_field_name("pattern"):
            if _pattern_binds(cur.child_by_field_name("pattern"), name, text):
                return True
        elif t in ("if_expression", "while_expression") and child in (
            cur.child_by_field_name("consequence"),
            cur.child_by_field_name("body"),
        ):
            cond = cur.child_by_field_name("condition")
            lets = _descendants(cond, "let_condition") if cond is not None else iter(())
            if any(_pattern_binds(lc.child_by_field_name("pattern"), name, text) for lc in lets):
                return True
        elif t == "function_item":
            params = cur.child_by_field_name("parameters")
            return params is not None and any(
                _pattern_binds(p.child_by_field_name("pattern"), name, text)
                for p in params.children
                if p.type == "parameter"
            )
        child, cur = cur, cur.parent
    return False


def _block_defines(block: Any, name: str, text: Any) -> bool:
    """Whether a block has an item or an import of its own that `name` could mean."""
    for ch in block.children:
        if ch.type == "use_declaration":
            if any(n.type == "use_wildcard" or (n.type == "identifier" and text(n) == name) for n in _nodes(ch)):
                return True
        elif ch.type.endswith("_item"):
            own = ch.child_by_field_name("name")
            if own is not None and text(own) == name:
                return True
    return False


def _nodes(node: Any) -> Iterator[Any]:
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(n.children)


def same_module_fn(pf: _ParsedRustFile, pos0: tuple[int, int]) -> str | None:
    """The function a plain call `f(..)` at `pos0` must mean, or None when the parse alone doesn't settle it: its own
    module defines exactly one item `f`, and no local, nested item or import in the enclosing blocks has that name.
    Rust allows no import of the same name beside it, so an empty answer for such a call isn't an answer."""
    at = _pos0_to_byte(pf, *pos0)
    if at is None:
        return None
    node = pf.tree.root_node.descendant_for_byte_range(at, at + 1)
    if node is None or node.type != "identifier" or node.parent is None:
        return None

    def text(n: Any) -> str:
        return pf.source_bytes[n.start_byte : n.end_byte].decode("utf-8", "replace")

    parent = node.parent
    if parent.type == "token_tree":
        before, after = node.prev_sibling, node.next_sibling
        if after is None or after.type != "token_tree" or after.text[:1] != b"(":
            return None
        if before is not None and text(before) in (".", "::", "fn"):
            return None
    elif parent.type not in ("call_expression", "generic_function") or parent.child_by_field_name("function") != node:
        return None
    name = text(node)
    if _local_visible(node, name, text):
        return None
    cur = parent
    while cur.parent is not None and not (cur.type == "declaration_list" and cur.parent.type == "mod_item"):
        if cur.type == "block" and _block_defines(cur, name, text):
            return None
        cur = cur.parent
    named = [
        own for ch in cur.children
        if ch.type.endswith("_item") and (own := ch.child_by_field_name("name")) is not None and text(own) == name
    ]
    if len(named) != 1:
        return None
    sym = pf.ident_to_sym.get(_node_pos0(pf.line_bytes, named[0]))
    return sym.id if sym is not None and sym.id in pf.fn_meta else None


class _Reads:
    """Route reads, helper wrappers, and the JSON reads that follow them, per function."""

    def __init__(self, ctx: _Ctx, table: _RouteTable, payload_ids: dict[str, set[str]], serde: _Serde, out: _Out):
        self.ctx = ctx
        self.table = table
        self.payload_ids = payload_ids
        self.serde = serde
        self.out = out
        self.helpers: dict[str, _Helper] = {}

    def run(self) -> None:
        pending: list[tuple[_Fn, _ReqSpec, _Code]] = []
        # A helper's own site: its request, or the call that made it a helper. It is where the request stays a scoped
        # uncertainty when no resolved call reads it.
        sites: dict[str, tuple[_Code, Any]] = {}
        for fid in sorted(self.ctx.fns):
            fn = self.ctx.fns[fid]
            for spec, c in _request_sites(fn, self.ctx):
                uri = _strip_base(spec.uri)
                if _has_param(uri) or spec.method[0] == "param":
                    known = self.helpers.get(fid)
                    if known is None:
                        self.helpers[fid] = _Helper(spec.method, uri, "Value" in fn.return_text, fid)
                        sites[fid] = (c, spec.top)
                    elif (known.method, known.uri) != (spec.method, uri):
                        self.out.dynamic_read(c, spec.top)  # only the first shape is read at the callers: fail closed
                    continue
                pending.append((fn, spec, c))
        for fn, spec, c in pending:
            self._emit_request(fn, spec.method, spec.uri, spec.anchor, spec.top, c)
        if self.helpers:
            # A caller that passes its own parameter into a helper's path or method is a helper too, up to
            # _MAX_HELPER_HOPS deep; the request is read at the call where every piece is known.
            depth = {fid: 1 for fid in self.helpers}
            for _ in range(_MAX_HELPER_HOPS - 1):
                grown = False
                for fid, fn, node, c, helper, method, args in list(self._helper_calls()):
                    uri = _substitute(helper.uri, args, keep_params=True)
                    if fid in self.helpers or not (_has_param(uri) or method[0] == "param"):
                        continue
                    if depth[helper.fid] < _MAX_HELPER_HOPS:
                        self.helpers[fid] = _Helper(method, uri, "Value" in fn.return_text, fid)
                        sites[fid] = (c, node)
                        depth[fid] = depth[helper.fid] + 1
                        grown = True
                if not grown:
                    break
            called: set[str] = set()
            for fid, fn, node, c, helper, method, args in list(self._helper_calls()):
                called.add(helper.fid)
                uri = _substitute(helper.uri, args, keep_params=True)
                if fid in self.helpers and (_has_param(uri) or method[0] == "param"):
                    mine = self.helpers[fid]
                    if (mine.method, mine.uri) != (method, uri):
                        self.out.dynamic_read(c, node)  # a second, differently shaped call: not read at the callers
                    continue  # read at this helper's own callers
                if method[0] == "param":
                    method = ("dyn", "")
                self._emit_request(fn, method, _substitute(helper.uri, args), node, node, c, helper)
            self._unanswered_helper_calls()
            # A helper whose name is used other than as a call (as a value, or in a macro the walker can't see into),
            # whether or not it is also called, sends requests no call shows: its request stays a scoped
            # uncertainty at its own site. One used only in calls is read at them; one never used sends nothing.
            value_names = self._value_names()
            for hid in sorted(self.helpers):
                name_node = self.ctx.fns[hid].node.child_by_field_name("name")
                name = self.ctx.fns[hid].code.text(name_node).strip() if name_node is not None else None
                if hid in sites and (name is None or name in value_names):
                    self.out.dynamic_read(*sites[hid])

        for fid in sorted(self.ctx.fns):
            fn = self.ctx.fns[fid]
            self._to_value_sources(fn)
            self._json_reads(fn)

    def _unanswered_helper_calls(self) -> None:
        """A call to a helper that rust-analyzer didn't answer for sends a request we can't read: unsure, not absent."""
        for fid in sorted(self.ctx.fns):
            fn = self.ctx.fns[fid]
            for node, c in self.ctx.walk(fn.body, fn.code):
                name = _call_target_name_node(node.child_by_field_name("function")) if node.type == "call_expression" \
                    else None
                if name is not None and self.ctx.unanswered.get((c.rel, *c.pos0(name))) in self.helpers:
                    self.out.dynamic_read(c, node)

    def _value_names(self) -> set[str]:
        """Every name the crate may use as a fn value: an identifier other than a call's callee (`f(..)`, `a::f(..)`,
        or a name followed by `(..)` in a macro's token tree), a fn's, module's or parameter's own name, a path's
        leading segment, or a use of a local binding visible at that spot (a local shadows a fn of that name). An
        import alias used as a value counts as its original name. A syntactic scan: it only adds uncertainty."""
        names: set[str] = set()
        aliases: dict[str, str] = {}
        for rel in sorted(self.ctx.files):
            pf = self.ctx.files[rel]
            src = pf.source_bytes

            def text(n: Any, src: bytes = src) -> str:
                return src[n.start_byte : n.end_byte].decode("utf-8", "replace")

            stack = [pf.tree.root_node]
            while stack:
                n = stack.pop()
                if n.type == "use_declaration":
                    for clause in _descendants(n, "use_as_clause"):
                        path, alias = clause.child_by_field_name("path"), clause.child_by_field_name("alias")
                        if path is not None and alias is not None:
                            last = path.child_by_field_name("name") if path.type == "scoped_identifier" else path
                            aliases[text(alias)] = text(last) if last is not None else ""
                    continue
                stack.extend(n.children)
                if n.type != "identifier" or self._called_or_defined(n) or _in_binding_pattern(n):
                    continue
                if not _local_visible(n, text(n), text):
                    names.add(text(n))
        names.update(aliases[a] for a in list(names) if a in aliases)
        return names

    @staticmethod
    def _called_or_defined(n: Any) -> bool:
        """Whether identifier `n` can't be a fn used as a value: a fn's or module's own name, a path's leading segment,
        or the callee of a call: `f(..)`, `a::f(..)`, or, inside a macro's token tree (`assert_eq!(f(..), ..)`), a
        name followed by a parenthesised token tree."""
        parent, at = n.parent, n
        if parent is None:
            return False
        if parent.type in ("function_item", "mod_item"):
            return bool(parent.child_by_field_name("name") == n)
        if parent.type == "parameter" and parent.child_by_field_name("pattern") == n:
            return True  # a parameter's own name (also in a trait's bodiless `fn` signature) binds, never uses
        if parent.type in ("scoped_identifier", "scoped_type_identifier") and parent.child_by_field_name("path") == n:
            return True  # a module or type segment of a path (`tags::service::X`), never the fn itself
        if parent.type == "token_tree":
            nxt = n.next_sibling
            return nxt is not None and nxt.type == "token_tree" and nxt.text[:1] == b"("
        if parent.type == "scoped_identifier" and parent.child_by_field_name("name") == n:
            parent, at = parent.parent, parent
        return parent is not None and parent.type == "call_expression" and parent.child_by_field_name("function") == at

    def _helper_calls(self) -> Iterator[tuple[str, _Fn, Any, _Code, _Helper, _Piece, list[list[_Piece]]]]:
        """Every call to a known helper: the caller, the call, the helper, and the method and path arguments as the
        caller sees them (its own parameters stay parameters)."""
        for fid in sorted(self.ctx.fns):
            fn = self.ctx.fns[fid]
            for node, c in self.ctx.walk(fn.body, fn.code):
                if node.type != "call_expression":
                    continue
                target = self.ctx.resolve(_call_target_name_node(node.child_by_field_name("function")), c)
                helper = self.helpers.get(target) if target is not None and target != fid else None
                if helper is None or target is None:
                    continue
                args = _call_args(node)
                hfn = self.ctx.fns[target]
                if hfn.has_self and _method_call(node) is None:
                    args = args[1:]
                arg_pieces = [_eval_str(a, c, fn, self.ctx) for a in args]
                method = helper.method
                if method[0] == "param":
                    i = int(method[1])
                    method = _eval_method(args[i], c, fn, self.ctx) if i < len(args) else ("dyn", "")
                yield fid, fn, node, c, helper, method, arg_pieces

    def _emit_request(
        self,
        fn: _Fn,
        method: _Piece,
        uri: list[_Piece],
        anchor: Any,
        top: Any,
        code: _Code,
        helper: _Helper | None = None,
    ) -> None:
        url = _parse_url(uri)
        if url.kind == "external":
            return
        if url.kind == "dynamic" or method[0] != "lit":
            self.out.dynamic_read(code, top)
            return
        verb = method[1]
        if "*" in url.segs and len({p for p in self.table.matches(verb, url.segs)}) > 1:
            self.out.dynamic_read(code, top)
            return
        self.out.contract(code.rel, "route", HTTP_OWNER, (verb, *url.segs), "read", code.span(top))
        canon = self.table.canonical(verb, url.segs)
        owner = _wire_owner(*canon) if canon is not None else None
        ids = frozenset(self.payload_ids.get(owner, set())) if owner is not None else frozenset()
        fn.sources.append(_Source(code.start(anchor), code.end(anchor), owner, ids))
        if helper is not None and helper.returns_json:
            fn.sources[-1] = _Source(code.start(anchor), code.end(anchor), owner, ids | {"<json>"})

    def _to_value_sources(self, fn: _Fn) -> None:
        for node, c in self.ctx.walk(fn.body, fn.code):
            if node.type != "call_expression" or _fn_path_text(node, c).rsplit("::", 1)[-1] != "to_value":
                continue
            args = _call_args(node)
            if len(args) != 1:
                continue
            sid = self._struct_of_expr(args[0], c, fn)
            if sid is None:
                continue
            sw = self.serde.struct(sid)
            if sw is None or not sw.serialize:
                continue
            fn.sources.append(_Source(c.start(node), c.end(node), "serde:" + sid[3:], frozenset({"<json>"})))

    def _struct_of_expr(self, node: Any | None, code: _Code, fn: _Fn) -> str | None:
        node = _unparen(node)
        if node is None:
            return None
        if node.type == "reference_expression":
            return self._struct_of_expr(node.child_by_field_name("value"), code, fn)
        if node.type == "struct_expression":
            return self.ctx.resolve_type(node.child_by_field_name("name"), code)
        if node.type == "identifier":
            name = code.text(node).strip()
            b = fn.lookup(name, code.start(node))
            if b is not None:
                if b.type_node is not None:
                    return self.ctx.resolve_type(b.type_node, b.code)
                return self._struct_of_expr(b.value, b.code, fn)
            if name in fn.params:
                return self.ctx.resolve_type(_strip_wrappers(fn.params[name][1], fn.code), fn.code)
        return None

    # -- JSON reads --------------------------------------------------------------------------------------------

    def _owners(self, node: Any, code: _Code, fn: _Fn, depth: int, memo: dict[int, set[str | None]]) -> set[str | None]:
        s, e = code.start(node), code.end(node)
        out: set[str | None] = {src.owner for src in fn.sources if s <= src.start and src.end <= e}
        if depth >= _MAX_DEPTH:
            return out
        for n, c in self.ctx.walk(node, code):
            # A path segment (`axum::body::to_bytes`) or a macro name is not a variable.
            if n.type != "identifier" or (n.parent is not None and n.parent.type in _NON_VALUE_IDENT_PARENTS):
                continue
            b = fn.lookup(c.text(n).strip(), c.start(n))
            if b is None or b.value is None:
                continue
            key = id(b)
            if key not in memo:
                memo[key] = set()
                memo[key] = self._owners(b.value, b.code, fn, depth + 1, memo)
            out |= memo[key]
        return out

    def _is_json_binding(self, b: _Binding, fn: _Fn) -> bool:
        if b.type_node is not None:
            return "".join(b.code.text(b.type_node).split()).rsplit("::", 1)[-1] == "Value"
        if b.value is None:
            return False
        text = "".join(b.code.text(b.value).split())
        if any(mark in text for mark in _JSON_DECODE_MARKERS):
            return "::<" not in text or "::<Value>" in text or "::<serde_json::Value>" in text
        s, e = b.code.start(b.value), b.code.end(b.value)
        return any("<json>" in src.payload_ids and s <= src.start and src.end <= e for src in fn.sources)

    def _json_reads(self, fn: _Fn) -> None:
        if not fn.sources:
            return
        memo: dict[int, set[str | None]] = {}
        for bind in fn.bindings:
            self._typed_dto_read(bind, fn, memo)
        for node, c in self.ctx.walk(fn.body, fn.code):
            if node.type not in ("index_expression", "call_expression"):
                continue
            jp = _json_path(node, c)
            if jp is None:
                continue
            base, keys = jp
            b = fn.lookup(c.text(base).strip(), c.start(base))
            if b is None or b.value is None or not self._is_json_binding(b, fn):
                continue
            owners = self._owners(b.value, b.code, fn, 0, memo)
            if len(owners) != 1:
                continue
            owner = next(iter(owners))
            if owner is None:
                continue
            fallback = _chain_has_fallback(node, c)
            self.out.contract(c.rel, "wire_field", owner, keys, "read", c.span(node), fallback)

    def _typed_dto_read(self, b: _Binding, fn: _Fn, memo: dict[int, set[str | None]]) -> None:
        """`let r: Dto = serde_json::from_slice(..)` of a response: Dto's required keys, unless Dto is the payload."""
        if b.value is None:
            return
        text = "".join(b.code.text(b.value).split())
        if not any(mark in text for mark in ("from_slice", "from_str", "from_value", "from_reader", ".json")):
            return
        sid: str | None = None
        if b.type_node is not None:
            sid = self.ctx.resolve_type(b.type_node, b.code)
        else:
            for n, c in self.ctx.walk(b.value, b.code):
                if n.type == "generic_function":
                    targs = n.child_by_field_name("type_arguments")
                    inner = _named(targs) if targs is not None else []
                    if inner:
                        sid = self.ctx.resolve_type(inner[0], c)
                    break
        sw = self.serde.struct(sid) if sid is not None else None
        if sw is None or sid is None or not sw.deserialize:
            return
        owners = self._owners(b.value, b.code, fn, 0, memo)
        if len(owners) != 1:
            return
        owner = next(iter(owners))
        if owner is None or not owner.startswith(HTTP_OWNER + ":"):
            return
        if sid in self.payload_ids.get(owner, set()):
            return
        span = b.code.span(b.value)
        for f in sw.fields:
            if f.required and f.de_key is not None:
                self.out.contract(b.code.rel, "wire_field", owner, (f.de_key,), "read", span, False)


def _json_path(node: Any, code: _Code) -> tuple[Any, tuple[str, ...]] | None:
    """`body["a"].get("b").unwrap()["c"]` -> (body, ("a", "b", "c")); None for anything else."""
    keys: list[str] = []
    cur = node
    while True:
        cur = _unparen(cur)
        if cur is None:
            return None
        if cur.type == "identifier":
            if not keys:
                return None
            keys.reverse()
            return cur, tuple(keys)
        if cur.type == "index_expression":
            kids = _named(cur)
            if len(kids) != 2:
                return None
            key = _string_value(kids[1], code)
            if key is None:
                return None
            keys.append(key)
            cur = kids[0]
            continue
        mc = _method_call(cur)
        if mc is None:
            return None
        name, recv = mc
        args = _call_args(cur)
        if name == "get" and len(args) == 1:
            key = _string_value(args[0], code)
            if key is None:
                return None
            keys.append(key)
            cur = recv
            continue
        if name in _UNWRAP_METHODS and cur is not node:
            cur = recv
            continue
        return None


def _chain_has_fallback(node: Any, code: _Code) -> bool:
    """A missing key is tolerated: a fallback method on the chain, or an `.get(..)` whose `None` is not unwrapped."""
    cur = node
    while True:
        parent = cur.parent
        if parent is None:
            break
        if parent.type == "index_expression" and _named(parent) and _named(parent)[0] == cur:
            cur = parent
            continue
        if parent.type == "field_expression" and parent.child_by_field_name("value") == cur:
            gp = parent.parent
            if gp is None or gp.type != "call_expression":
                break
            fld = parent.child_by_field_name("field")
            name = code.text(fld).strip() if fld is not None else ""
            if name in _FALLBACK_METHODS:
                return True
            cur = gp
            continue
        if parent.type in ("try_expression", "parenthesized_expression", "reference_expression"):
            cur = parent
            continue
        break
    # Every `.get(..)` in the path must be unwrapped (or `?`-ed) right away.
    probe = node
    while probe is not None:
        probe = _unparen(probe)
        if probe is None:
            break
        if probe.type == "index_expression":
            kids = _named(probe)
            probe = kids[0] if kids else None
            continue
        mc = _method_call(probe)
        if mc is None:
            break
        name, recv = mc
        if name == "get":
            parent = probe.parent
            unwrapped = parent is not None and (
                parent.type == "try_expression"
                or (
                    parent.type == "field_expression"
                    and parent.parent is not None
                    and code.text(parent.child_by_field_name("field")).strip() in _UNWRAP_METHODS
                )
            )
            if not unwrapped:
                return True
        probe = recv
    return False


def _standalone_writes(ctx: _Ctx, serde: _Serde, out: _Out) -> None:
    """`serde_json::from_str::<T>(r#"{..}"#)` (or `let t: T = from_str(..)`) writes the literal's keys to `T`."""
    for fid in sorted(ctx.fns):
        fn = ctx.fns[fid]
        for node, c in ctx.walk(fn.body, fn.code):
            if node.type != "call_expression":
                continue
            fnode = node.child_by_field_name("function")
            if fnode is None:
                continue
            sid: str | None = None
            if fnode.type == "generic_function":
                targs = fnode.child_by_field_name("type_arguments")
                inner = _named(targs) if targs is not None else []
                if inner:
                    sid = ctx.resolve_type(inner[0], c)
                fnode = fnode.child_by_field_name("function")
            if fnode is None or "".join(c.text(fnode).split()).rsplit("::", 1)[-1] not in ("from_str", "from_slice"):
                continue
            args = _call_args(node)
            if len(args) != 1:
                continue
            raw = _string_value(args[0], c)
            if raw is None and args[0].type in ("reference_expression",):
                raw = _string_value(args[0].child_by_field_name("value"), c)
            if raw is None or args[0].type == "byte_string_literal":
                continue
            if sid is None:
                let = _enclosing_let(node)
                if let is not None and let.child_by_field_name("type") is not None:
                    sid = ctx.resolve_type(let.child_by_field_name("type"), c)
            sw = serde.struct(sid) if sid is not None else None
            if sw is None or sid is None or not sw.deserialize:
                continue
            try:
                doc = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(doc, dict):
                continue
            by_key = {
                k: f
                for f in sw.fields
                if f.de_key is not None and not f.flatten
                for k in (f.de_key, *f.aliases)
            }
            owner = "serde:" + sid[3:]
            span = c.span(args[0])
            for k in sorted(doc):
                f = by_key.get(k)
                if f is not None:
                    out.contract(c.rel, "wire_field", owner, (k,), "write", span, not f.required)


def _enclosing_let(node: Any) -> Any | None:
    cur = node.parent
    while cur is not None and cur.type in ("call_expression", "field_expression", "try_expression", "arguments"):
        cur = cur.parent
    return cur if cur is not None and cur.type == "let_declaration" else None


def extract_rust_contracts(
    parsed_files: Mapping[str, _ParsedRustFile],
    resolved_defs: Mapping[tuple[str, int, int], str],
    unanswered: Mapping[tuple[str, int, int], str],
) -> tuple[dict[str, list[Contract]], dict[str, list[Uncertainty]], set[tuple[str, int, int]]]:
    """Axum route and Serde wire contracts for a whole crate.

    `resolved_defs` maps a query site `(rel_path, line0, utf16_col)` to the in-crate symbol rust-analyzer resolved it
    to; `unanswered` maps a call site it gave no answer for to the function the call must mean (`same_module_fn`).
    Returns `(contracts_by_file, uncertainties_by_file, static_route_stmt_spans)`; the spans are
    `(rel_path, start_byte, end_byte)` of pure static registrations to leave out of router-builder body hashes.
    """
    ctx = _Ctx(parsed_files, resolved_defs, unanswered)
    out = _Out()
    serde = _Serde(ctx)

    routers = _Routers(ctx)
    defs = routers.roots()
    routers.add_statement_spans()

    payloads = _Payloads(ctx, serde)
    payload_ids: dict[str, set[str]] = {}
    for d in sorted(defs, key=lambda d: (d.method, d.segs, d.span.file, d.span.line, d.span.col)):
        for f in sorted(d.contributors):
            out.contract(f, "route", HTTP_OWNER, (d.method, *d.segs), "define", d.span)
        payload = payloads.of_handler(d.handler)
        if not payload.keys:
            continue
        owner = _wire_owner(d.method, d.segs)
        payload_ids.setdefault(owner, set()).update(payload.struct_ids)
        # Each key is defined only in the file that writes it (a model's field, a handler's `json!` literal). A route or
        # handler edit that makes the payload unreadable is then no removed key; a route move is the route contract.
        for key, key_span in payload.keys:
            out.contract(key_span.file, "wire_field", owner, key, "define", key_span)

    # The error envelope. A route's root types are the `IntoResponse` types its own evidence names. Each root answers
    # every key some arm reachable from it writes; a file defines a key on the route while an arm reachable from an
    # impl in it, or a type reached from route evidence in it (R14) when it is an envelope file (R15), still answers
    # the key. A define is left out when the route's own payload, or a different root, also answers the key from
    # another file: a reader of it may be reading the other body. Types reached only through delegation share their
    # root and are never second writers, and neither is a root reached from evidence in the file itself; same-file
    # writers share one define (`_Out` keeps one per file, owner and key).
    envelopes = _Envelopes(ctx, payloads)
    if envelopes.by_type:
        for d in sorted(defs, key=lambda d: (d.method, d.segs, d.span.file, d.span.line, d.span.col)):
            evidence = envelopes.of_route(d)
            roots = frozenset(evidence)
            if not roots:
                continue
            owner = _wire_owner(d.method, d.segs)
            # Files writing each top-level key of the route's own payload, and answering it for each root type.
            own: dict[str, set[str]] = {}
            for key, key_span in payloads.of_handler(d.handler).keys:
                own.setdefault(key[0], set()).add(key_span.file)
            answers: dict[str, dict[str, set[str]]] = {t: {} for t in roots}
            cands: dict[tuple[str, tuple[str, ...]], tuple[Span, set[str]]] = {}
            for t in sorted(roots):
                for f, key, key_span in envelopes.route_defines(t, evidence[t]):
                    answers[t].setdefault(key[0], set()).add(f)
                    cands.setdefault((f, key), (key_span, set()))[1].add(t)
            for (f, key), (key_span, by) in sorted(cands.items()):
                others = set(own.get(key[0], ()))
                for o in roots - by:
                    others |= answers[o].get(key[0], set())
                if others - {f}:
                    continue
                out.contract(f, "wire_field", owner, key, "define", key_span)

    # Outside a route: each Serialize/Deserialize struct owns its own keys.
    for sid in sorted(ctx.structs):
        sw = serde.struct(sid)
        if sw is None or not (sw.serialize or sw.deserialize):
            continue
        owner = "serde:" + sid[3:]
        for ser in (True, False):
            keys, files = serde.keys(sid, serialize=ser)
            for f in sorted(files):
                for key, span in keys:
                    out.contract(f, "wire_field", owner, key, "define", span)

    _Reads(ctx, _RouteTable(defs), payload_ids, serde, out).run()
    _standalone_writes(ctx, serde, out)

    for rel, unc in serde.uncertainties:
        out.uncertainty(rel, unc)
    unread = [
        ("unresolved_route_path", "route path is not a constant: ", key, val) for key, val in routers.unresolved.items()
    ] + [
        ("unresolved_method_router", "method router is not read: ", key, val)
        for key, val in routers.unresolved_mr.items()
    ] + [
        ("unresolved_method_router", "nested router is not read: ", key, val)
        for key, val in routers.unresolved_nest.items()
    ]
    for kind, prefix, (rel, _start), (node, code) in sorted(unread, key=lambda u: (u[2], u[0])):
        detail = prefix + _truncate_detail(code.text(node))
        span = code.span(node)
        out.uncertainty(
            rel,
            Uncertainty(
                id=_unc_id(rel, str(span.line), str(span.col), kind, detail),
                scope_file=rel,
                scope_symbol=None,
                kind=kind,
                detail=detail,
                span=span,
            ),
        )
    contracts = {
        rel: sorted(
            items,
            key=lambda c: (c.span.file, c.span.line, c.span.col, c.kind, c.owner_id, c.key_parts, c.mode),
        )
        for rel, items in out.contracts.items()
    }
    uncertainties = {
        rel: sorted(items, key=lambda u: (u.span.line, u.span.col, u.kind, u.scope_symbol or "", u.detail))
        for rel, items in out.uncertainties.items()
    }
    return contracts, uncertainties, routers.static_spans
