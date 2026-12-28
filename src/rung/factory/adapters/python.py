"""Python semantic adapter (Pyright-resolved sites + FastAPI/Pydantic/HTTP-client contracts).

Route contracts (language-neutral, shared with the TypeScript adapter)
- `Contract(kind="route", owner_id="http:app", key_parts=(METHOD, *path_segments))`.
- METHOD is uppercase. The path is split on "/" with empty segments dropped.
- A path parameter (`{id}`, `{id:path}`, a `:id` segment, or a dynamic f-string field) normalises to `"*"`.
- The prefix comes from the resolved `include_router` / `APIRouter(prefix=)` / `FastAPI(root_path=)` chain.
- `mode="define"` is a route served by FastAPI (`@router.get`, `api_route`).
- `mode="read"` is a client request (`httpx`, `requests`, `httpx.Client`/`AsyncClient`, `requests.Session`,
  `fastapi.testclient.TestClient`). An absolute `http(s)://` URL to a host other than localhost/127.0.0.1/testserver
  is not an in-app route and emits nothing. A base or URL that cannot be read statically emits a scoped
  `Uncertainty(kind="dynamic_route_read")`.
- Delta matches a read to a removed define segment by segment, where a `"*"` on either side matches any segment.
"""

from __future__ import annotations

import ast
import dataclasses
import importlib.util
import io
import re
import sys
import tokenize
from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

from rung.factory.adapters import AdapterUnavailable
from rung.factory.adapters.pyright_lsp import (
    DEFAULT_TIMEOUT_S,
    PyrightSession,
    PyrightTimeout,
    ScratchTree,
    _SessionDied,
    pyright_settings,
    resolve_pyright_langserver,
    utf16_col,
)
from rung.factory.canon import enc, env_fingerprint, normalize_posix_path, sha
from rung.factory.git_ops import list_tree_paths, read_blobs
from rung.factory.ir import (
    SCHEMA_VERSION,
    CommitGraph,
    Contract,
    ContractMode,
    FileFacts,
    Reference,
    RefKind,
    Span,
    Symbol,
    SymbolKind,
    Uncertainty,
)

_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        "__pycache__",
        "node_modules",
        "venv",
    }
)
_EXACT_CONFIG_FILES: frozenset[str] = frozenset(
    {
        "pyproject.toml",
        "uv.lock",
        "poetry.lock",
        "Pipfile.lock",
        "setup.py",
        "setup.cfg",
        ".python-version",
        "pyrightconfig.json",
    }
)
_PYDANTIC_BASES: frozenset[str] = frozenset({"BaseModel", "SQLModel", "BaseSettings"})
# Bumped when the facts this adapter emits change, so cached IR from an older adapter is not reused.
_PY_FACTS_REV = "include-prefix-uncertainty-1"
# Validators that run on the raw input and may fill a missing field, so a missing required field is not certain.
_BEFORE_VALIDATORS: frozenset[str] = frozenset({"model_validator", "root_validator"})
_CERTAIN_MODEL_BASES: frozenset[str] = frozenset({"BaseModel", "SQLModel", "Generic", "object", "ABC"})
_FILLS_MARKER = "<fills>"  # must match rung.factory.delta._FILLS_MARKER
_SETTINGS_BASES: frozenset[str] = frozenset({"BaseSettings"})
_HTTP_METHODS: frozenset[str] = frozenset(
    {"get", "post", "put", "delete", "patch", "options", "head", "trace"}
)
_DICT_MUTATION_METHODS: frozenset[str] = frozenset(
    {"update", "pop", "popitem", "setdefault", "clear"}
)
_CONTAINER_TYPE_NAMES: frozenset[str] = frozenset(
    {"list", "List", "Sequence", "Iterable", "set", "Set", "frozenset", "FrozenSet", "tuple", "Tuple"}
)
_DYNAMIC_EXEC_BUILTINS: frozenset[str] = frozenset({"eval", "exec"})
_REQUEST_PARAM_MARKERS: frozenset[str] = frozenset(
    {"Query", "Body", "Form", "Header", "Cookie", "Path", "File", "Depends", "Security"}
)

_UNSET = object()


def _is_ignored_path(posix_path: str) -> bool:
    return any(part in _IGNORED_DIRS for part in posix_path.split("/"))


def _is_config_path(posix_path: str) -> bool:
    if _is_ignored_path(posix_path):
        return False
    name = posix_path.rsplit("/", 1)[-1]
    if name in _EXACT_CONFIG_FILES:
        return True
    return name.startswith("requirements") and name.endswith(".txt")


def _is_py_source(posix_path: str) -> bool:
    return not _is_ignored_path(posix_path) and posix_path.lower().endswith(".py")


def _decode_source(raw: bytes) -> str | None:
    if b"\x00" in raw:
        return None
    return raw.decode("utf-8", errors="replace")


def _truncate_detail(text: str, max_len: int = 160) -> str:
    single = " ".join(text.split())
    if len(single) <= max_len:
        return single
    return single[: max_len - 3] + "..."


def _col_1based(line_bytes: bytes, byte_offset: int | None) -> int:
    if byte_offset is None or byte_offset < 0:
        return 1
    prefix = line_bytes[:byte_offset].decode("utf-8", errors="replace")
    return len(prefix) + 1


def _span_from_node(rel_path: str, line_bytes: list[bytes], node: ast.AST) -> Span:
    lineno = getattr(node, "lineno", 1) or 1
    col_offset = getattr(node, "col_offset", 0)
    end_lineno = getattr(node, "end_lineno", None) or lineno
    end_col_offset = getattr(node, "end_col_offset", None)

    start_lb = line_bytes[lineno - 1] if 0 < lineno <= len(line_bytes) else b""
    end_lb = line_bytes[end_lineno - 1] if 0 < end_lineno <= len(line_bytes) else b""

    col = _col_1based(start_lb, col_offset if isinstance(col_offset, int) else 0)
    if isinstance(end_col_offset, int):
        end_col = _col_1based(end_lb, end_col_offset)
    else:
        end_col = col
    if end_lineno < lineno:
        end_lineno = lineno
        end_col = col
    elif end_lineno == lineno and end_col < col:
        end_col = col
    return Span(file=rel_path, line=lineno, col=col, end_line=end_lineno, end_col=end_col)


def _span_from_syntax_error(rel_path: str, exc: SyntaxError) -> Span:
    line = exc.lineno if exc.lineno and exc.lineno >= 1 else 1
    col = exc.offset if exc.offset and exc.offset >= 1 else 1
    end_line = exc.end_lineno if exc.end_lineno and exc.end_lineno >= line else line
    end_col = exc.end_offset if exc.end_offset and exc.end_offset >= 1 else col
    if end_line == line and end_col < col:
        end_col = col
    return Span(file=rel_path, line=line, col=col, end_line=end_line, end_col=end_col)


def _load_py_tree_sitter_parser() -> Any | None:
    try:
        from tree_sitter_language_pack import get_parser
    except ImportError:
        return None
    try:
        return get_parser("python")
    except Exception:
        return None


def _parenthesize_pep758_excepts(source: str) -> str | None:
    """Wrap Python 3.14 unparenthesized `except A, B:` clauses in parentheses for Python 3.12 AST."""
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError):
        return None

    lines = source.splitlines(keepends=True)
    # Track byte/char inserts as (row, col, text) in reverse order? Easier: rewrite token stream.
    out_tokens: list[tokenize.TokenInfo] = []
    i = 0
    changed = False
    while i < len(tokens):
        tok = tokens[i]
        if tok.type == tokenize.NAME and tok.string == "except":
            # Scan forward until top-level ':' or 'as' (or NEWLINE)
            j = i + 1
            if j < len(tokens) and tokens[j].string == "*":
                j += 1
            start_idx = j
            depth = 0
            comma_at_top = False
            end_idx: int | None = None
            while j < len(tokens):
                t = tokens[j]
                if t.type == tokenize.OP and t.string in ("(", "[", "{"):
                    depth += 1
                elif t.type == tokenize.OP and t.string in (")", "]", "}"):
                    depth = max(0, depth - 1)
                elif depth == 0:
                    if t.type == tokenize.OP and t.string == ",":
                        comma_at_top = True
                    elif (t.type == tokenize.NAME and t.string == "as") or (
                        t.type == tokenize.OP and t.string == ":"
                    ):
                        end_idx = j
                        break
                    elif t.type in (tokenize.NEWLINE, tokenize.NL):
                        break
                j += 1

            if comma_at_top and end_idx is not None and start_idx < end_idx:
                changed = True
                # Insert '(' before start_idx and ')' before end_idx via line/col edits
                s_row, s_col = tokens[start_idx].start
                e_row, e_col = tokens[end_idx - 1].end
                # Apply edits on lines copy directly at the end
                out_tokens.append(
                    tokenize.TokenInfo(
                        tokenize.COMMENT,
                        f"{s_row}:{s_col}:{e_row}:{e_col}",
                        (0, 0),
                        (0, 0),
                        "",
                    )
                )
        i += 1

    if not changed:
        return None

    edits: list[tuple[int, int, str]] = []
    for marker in out_tokens:
        s_r, s_c, e_r, e_c = (int(x) for x in marker.string.split(":"))
        edits.append((e_r, e_c, ")"))
        edits.append((s_r, s_c, "("))

    # Apply right-to-left so earlier column offsets remain valid
    edits.sort(key=lambda item: (item[0], item[1]), reverse=True)
    for row, col, ins in edits:
        idx = row - 1
        if 0 <= idx < len(lines):
            line = lines[idx]
            lines[idx] = line[:col] + ins + line[col:]
    return "".join(lines)


def _parse_python_module(
    rel_path: str,
    raw_bytes: bytes,
    source_text: str,
    ts_parser_holder: list[Any],
) -> tuple[ast.Module | None, Uncertainty | None]:
    try:
        return ast.parse(source_text, filename=rel_path), None
    except SyntaxError as exc:
        if "multiple exception types must be parenthesized" in str(exc):
            if not ts_parser_holder:
                ts_parser_holder.append(_load_py_tree_sitter_parser())
            parser = ts_parser_holder[0]
            ts_clean = parser is None or not parser.parse(raw_bytes).root_node.has_error
            if ts_clean:
                rewritten = _parenthesize_pep758_excepts(source_text)
                if rewritten is not None:
                    try:
                        return ast.parse(rewritten, filename=rel_path), None
                    except SyntaxError:
                        pass

        span = _span_from_syntax_error(rel_path, exc)
        detail = _truncate_detail(str(exc))
        digest = sha(enc("unc/py-syntax", rel_path, str(span.line), str(span.col), detail)).split(":", 1)[1][:16]
        unc_id = f"unc:{digest}"
        return None, Uncertainty(
            id=unc_id,
            scope_file=rel_path,
            scope_symbol=None,
            kind="syntax_error",
            detail=detail,
            span=span,
        )


def _normalize_url_path(raw: str) -> str:
    if not raw:
        return "/"
    collapsed = re.sub(r"/+", "/", raw)
    if not collapsed.startswith("/"):
        collapsed = "/" + collapsed
    return collapsed


def _join_url_paths(prefix: str, path: str) -> str:
    p1 = prefix.rstrip("/")
    p2 = path
    if not p2:
        return _normalize_url_path(p1 or "/")
    if not p2.startswith("/"):
        p2 = "/" + p2
    return _normalize_url_path(p1 + p2)


_HTTP_VERBS: frozenset[str] = frozenset({"get", "post", "put", "patch", "delete", "head", "options"})
_HTTP_CLIENT_CTORS: frozenset[str] = frozenset({"httpx.Client", "httpx.AsyncClient", "requests.Session"})
_HTTP_LIB_ROOTS: frozenset[str] = frozenset({"httpx", "requests"})
_INTERNAL_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "testserver"})
_URL_ORIGIN_RE = re.compile(r"^https?://([^/]*)(.*)$")


_PATH_CONVERTER_RE = re.compile(r"\{[^{}]*:path\}")


def _strip_query_and_fragment(path: str) -> str:
    """`/items?limit=1#top` -> `/items`: a URL read names the route, never its query string or fragment."""
    return re.split(r"[?#]", path, maxsplit=1)[0]


def _route_key_parts(method: str, path: str) -> tuple[str, ...]:
    """Language-neutral route key: `(METHOD, *segments)`.

    A path parameter is `*` (exactly one segment); a `{name:path}` converter or an unresolved prefix
    is `**` (zero or more segments).
    """
    segments: list[str] = []
    for seg in path.split("/"):
        if not seg:
            continue
        if _PATH_CONVERTER_RE.search(seg):
            segments.append("**")
        elif "{" in seg or (seg.startswith(":") and len(seg) > 1):
            segments.append("*")
        else:
            segments.append(seg)
    return (method.upper(), *segments)


def _split_url_origin(text: str) -> tuple[Literal["relative", "internal", "external", "unknown"], str]:
    """Classify a URL template as relative, in-app (localhost/testserver), external, or unreadable host."""
    match = _URL_ORIGIN_RE.match(text)
    if match is None:
        return "relative", _strip_query_and_fragment(text)
    host = match.group(1).rsplit("@", 1)[-1]
    host_only = host.split(":", 1)[0]
    if "*" in host_only:
        return "unknown", ""
    if host_only in _INTERNAL_HOSTS:
        return "internal", _strip_query_and_fragment(match.group(2) or "/")
    return "external", ""


def _is_url_like_literal(expr: ast.expr) -> bool:
    """A string literal or f-string whose text starts with `/`: an in-app path, not a dict key or a word."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value.startswith("/")
    if isinstance(expr, ast.JoinedStr) and expr.values:
        head = expr.values[0]
        return isinstance(head, ast.Constant) and isinstance(head.value, str) and head.value.startswith("/")
    return False


def _annotated_first_arg(ann: ast.expr) -> ast.expr | None:
    """`Annotated[T, ...]` -> T; anything else -> None."""
    if isinstance(ann, ast.Subscript) and _expr_text(ann.value) in ("Annotated", "typing.Annotated"):
        if isinstance(ann.slice, ast.Tuple) and ann.slice.elts:
            return ann.slice.elts[0]
    return None


def _annotated_depends_calls(rhs: ast.expr) -> list[ast.Call]:
    """The `Depends(...)` / `Security(...)` metadata calls of an `Annotated[T, ...]` alias value."""
    if not (isinstance(rhs, ast.Subscript) and _expr_text(rhs.value) in ("Annotated", "typing.Annotated")):
        return []
    if not isinstance(rhs.slice, ast.Tuple):
        return []
    return [
        elt
        for elt in rhs.slice.elts[1:]
        if isinstance(elt, ast.Call) and _decorator_name(elt.func) in ("Depends", "Security")
    ]


def _framework_registered_exprs(call: ast.Call) -> list[ast.expr]:
    """Callables a framework call hands to the runtime, which invokes them (so their bodies run)."""
    func = call.func
    name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
    if name in ("Depends", "Security"):
        if call.args:
            return [call.args[0]]
        return [kw.value for kw in call.keywords if kw.arg == "dependency"]
    if name == "add_task" and call.args:
        return [call.args[0]]
    if name in ("add_api_route", "add_event_handler"):
        if len(call.args) >= 2:
            return [call.args[1]]
        endpoint_kw = "endpoint" if name == "add_api_route" else "handler"
        return [kw.value for kw in call.keywords if kw.arg == endpoint_kw]
    return []


def _expr_text(node: ast.AST) -> str:
    try:
        return ast.unparse(node)
    except Exception:
        return "<expr>"


_METHOD_KIND_DECORATORS: frozenset[str] = frozenset({"staticmethod", "classmethod", "property"})


def _strip_docstring(stmts: Sequence[ast.stmt]) -> Sequence[ast.stmt]:
    """Leading docstrings are documentation, not behaviour, so they stay out of body hashes."""
    if stmts and isinstance(stmts[0], ast.Expr):
        value = stmts[0].value
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            return stmts[1:]
    return stmts


def _ctor_relevant_stmt_dump(stmt: ast.stmt) -> str:
    """Dump a class-body statement for the class hash, ignoring wire-only `serialization_alias`.

    A serialization alias changes only the emitted key (carried by wire contracts), not how the
    model is constructed, so it must not register as a constructor behaviour change.
    """
    if not (isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)):
        return ast.dump(stmt)
    ann: ast.expr = stmt.annotation
    if isinstance(ann, ast.Subscript) and isinstance(ann.slice, ast.Tuple) and ann.slice.elts:
        if _expr_text(ann.value) in ("Annotated", "typing.Annotated"):
            ann = ann.slice.elts[0]
    value = stmt.value
    field_call: ast.Call | None = None
    if isinstance(value, ast.Call):
        field_call = value
    elif isinstance(stmt.annotation, ast.Subscript) and isinstance(stmt.annotation.slice, ast.Tuple):
        for elt in stmt.annotation.slice.elts[1:]:
            if isinstance(elt, ast.Call):
                field_call = elt
                break
    if field_call is not None:
        # Wire-only and default-only keywords are not part of the class body; defaults live in `defaults`.
        kept = [
            kw
            for kw in field_call.keywords
            if kw.arg not in ("serialization_alias", "alias", "default", "default_factory")
        ]
        value_dump = ast.dump(ast.Call(func=field_call.func, args=[], keywords=kept)) if kept else ""
    else:
        value_dump = ""
    return f"{stmt.target.id}|{ast.dump(ann)}|{value_dump}"


def _body_hash(stmts: Sequence[ast.stmt], decorators: Sequence[ast.expr] = ()) -> str:
    """Behaviour hash: decorators (e.g. `response_model=`) and the body, minus the docstring."""
    return sha(
        enc(
            "py-body/2",
            str(len(decorators)),
            *(ast.dump(d) for d in decorators),
            *(ast.dump(s) for s in _strip_docstring(stmts)),
        )
    )


def _format_fn_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[str, tuple[tuple[str, str], ...]]:
    args = node.args
    pos_all = [*args.posonlyargs, *args.args]
    num_pos = len(pos_all)
    num_def = len(args.defaults)
    first_def_idx = num_pos - num_def

    defaults_map: dict[str, str] = {}
    for idx, arg in enumerate(pos_all):
        if idx >= first_def_idx:
            defaults_map[arg.arg] = _expr_text(args.defaults[idx - first_def_idx])

    for arg, kw_def in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        if kw_def is not None:
            defaults_map[arg.arg] = _expr_text(kw_def)

    # Defaults are tracked by `defaults` (default rule), not by the signature, so adding a default
    # does not count as an interface change for callers that already pass the argument.
    def fmt_arg(a: ast.arg, prefix: str = "") -> str:
        if a.annotation is not None:
            return f"{prefix}{a.arg}: {_expr_text(a.annotation)}"
        return f"{prefix}{a.arg}"

    parts: list[str] = []
    for idx, a in enumerate(args.posonlyargs):
        parts.append(fmt_arg(a))
        if idx == len(args.posonlyargs) - 1:
            parts.append("/")
    for a in args.args:
        parts.append(fmt_arg(a))
    if args.vararg is not None:
        parts.append(fmt_arg(args.vararg, prefix="*"))
    elif args.kwonlyargs:
        parts.append("*")
    for a in args.kwonlyargs:
        parts.append(fmt_arg(a))
    if args.kwarg is not None:
        parts.append(fmt_arg(args.kwarg, prefix="**"))

    ret = _expr_text(node.returns) if node.returns is not None else "Any"
    prefix = "async " if isinstance(node, ast.AsyncFunctionDef) else ""
    sig = f"{prefix}({', '.join(parts)}) -> {ret}"
    sorted_defaults = tuple(sorted(defaults_map.items()))
    return sig, sorted_defaults


def _decorator_name(dec: ast.expr) -> str | None:
    if isinstance(dec, ast.Name):
        return dec.id
    if isinstance(dec, ast.Attribute):
        return dec.attr
    if isinstance(dec, ast.Call):
        return _decorator_name(dec.func)
    return None


def _const_value(node: ast.expr) -> tuple[bool, Any]:
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, int, float, bool, type(None))):
        return True, node.value
    return False, None


def _is_field_call_name(
    func: ast.expr,
    import_bindings: dict[str, ImportBinding],
) -> bool:
    if isinstance(func, ast.Name):
        if func.id in ("Field", "PydanticField"):
            return True
        binding = import_bindings.get(func.id)
        if binding is not None and binding.attr_name == "Field":
            return True
    elif isinstance(func, ast.Attribute) and func.attr == "Field":
        return True
    return False


def _annotated_field_call(
    annotation: ast.expr | None,
    import_bindings: dict[str, ImportBinding],
) -> ast.Call | None:
    """Return the `Field(...)` call inside `Annotated[T, Field(...)]`, if present."""
    if not isinstance(annotation, ast.Subscript) or not isinstance(annotation.slice, ast.Tuple):
        return None
    base = annotation.value
    base_name = base.id if isinstance(base, ast.Name) else base.attr if isinstance(base, ast.Attribute) else None
    if base_name != "Annotated":
        return None
    for elt in annotation.slice.elts[1:]:
        if isinstance(elt, ast.Call) and _is_field_call_name(elt.func, import_bindings):
            return elt
    return None


def _class_may_fill_fields(node: ast.ClassDef) -> bool:
    """The class body has a custom `__init__` or a validator that runs on the raw input (it may fill fields)."""
    for item in node.body:
        if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if item.name == "__init__" or any(_decorator_name(d) in _BEFORE_VALIDATORS for d in item.decorator_list):
            return True
    return False


def _dataclass_without_init(node: ast.ClassDef) -> bool:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Call) and _decorator_name(dec) == "dataclass":
            for kw in dec.keywords:
                if kw.arg == "init" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                    return True
    return False


def _field_default_text(fmeta: FieldMeta) -> str | None:
    """The declared default of a model field as text, or None when the field is required."""
    call: ast.Call | None = None
    if isinstance(fmeta.value_node, ast.Call) and _is_field_call_name(fmeta.value_node.func, {}):
        call = fmeta.value_node
    elif fmeta.value_node is None:
        call = _annotated_field_call(fmeta.annotation, {})
    if call is not None:
        for kw in call.keywords:
            if kw.arg in ("default", "default_factory"):
                return _expr_text(kw.value)
        return _expr_text(call.args[0]) if call.args else None
    if fmeta.value_node is None:
        return None
    return _expr_text(fmeta.value_node)


def _extract_field_aliases(
    value_node: ast.expr | None,
    annotation: ast.expr | None,
    import_bindings: dict[str, ImportBinding],
) -> tuple[str | None, bool]:
    """Return `(explicit wire alias or None, unresolved)` from `serialization_alias` / `alias`.

    Precedence is serialization_alias > alias. A non-literal alias is reported as unresolved so the
    caller can fail closed on an opaque wire key.
    """
    call: ast.Call | None = None
    if isinstance(value_node, ast.Call) and _is_field_call_name(value_node.func, import_bindings):
        call = value_node
    else:
        call = _annotated_field_call(annotation, import_bindings)
    if call is None:
        return None, False

    literal: dict[str, str] = {}
    unresolved = False
    for kw in call.keywords:
        if kw.arg not in ("serialization_alias", "alias"):
            continue
        if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
            literal[kw.arg] = kw.value.value
        else:
            unresolved = True
    if "serialization_alias" in literal:
        return literal["serialization_alias"], unresolved
    if "alias" in literal and not unresolved:
        return literal["alias"], False
    return None, unresolved


_KNOWN_ALIAS_GENERATORS: frozenset[str] = frozenset({"to_camel", "to_pascal", "to_snake"})


def _to_pascal(snake: str) -> str:
    """Mirror of `pydantic.alias_generators.to_pascal` (pydantic 2.x)."""
    camel = snake.title()
    return re.sub("([0-9A-Za-z])_(?=[0-9A-Z])", lambda m: m.group(1), camel)


def _to_camel(snake: str) -> str:
    """Mirror of `pydantic.alias_generators.to_camel` (pydantic 2.x)."""
    if re.match("^[a-z]+[A-Za-z0-9]*$", snake) and not re.search(r"\d[a-z]", snake):
        return snake
    camel = _to_pascal(snake)
    return re.sub("(^_*[A-Z])", lambda m: m.group(1).lower(), camel)


def _to_snake(camel: str) -> str:
    """Mirror of `pydantic.alias_generators.to_snake` (pydantic 2.x)."""
    snake = re.sub(r"([A-Z]+)([A-Z][a-z])", lambda m: f"{m.group(1)}_{m.group(2)}", camel)
    snake = re.sub(r"([a-z])([A-Z])", lambda m: f"{m.group(1)}_{m.group(2)}", snake)
    snake = re.sub(r"([0-9])([A-Z])", lambda m: f"{m.group(1)}_{m.group(2)}", snake)
    snake = re.sub(r"([a-z])([0-9])", lambda m: f"{m.group(1)}_{m.group(2)}", snake)
    snake = snake.replace("-", "_")
    return snake.lower()


_ALIAS_GENERATOR_FNS: dict[str, Any] = {"to_camel": _to_camel, "to_pascal": _to_pascal, "to_snake": _to_snake}


def _config_kwargs(cls: ClassMeta) -> dict[str, ast.expr]:
    expr = cls.model_config_expr
    if expr is None and cls.inner_config_node is not None:
        inner: dict[str, ast.expr] = {}
        for stmt in cls.inner_config_node.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                inner[stmt.targets[0].id] = stmt.value
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
                inner[stmt.target.id] = stmt.value
        return inner
    if isinstance(expr, ast.Call):
        return {kw.arg: kw.value for kw in expr.keywords if kw.arg is not None}
    if isinstance(expr, ast.Dict):
        out: dict[str, ast.expr] = {}
        for k_node, v_node in zip(expr.keys, expr.values, strict=True):
            if isinstance(k_node, ast.Constant) and isinstance(k_node.value, str) and v_node is not None:
                out[k_node.value] = v_node
        return out
    return {}


@dataclass(frozen=True)
class ImportBinding:
    """Syntactic import binding; the target is resolved by Pyright at (lineno, col_offset)."""

    local_name: str
    kind: Literal["from", "import"]
    external_module: str
    attr_name: str | None
    lineno: int
    col_offset: int


@dataclass(frozen=True)
class FunctionMeta:
    symbol_id: str
    rel_path: str
    qualname: str
    name: str
    node: ast.FunctionDef | ast.AsyncFunctionDef
    positional_params: tuple[str, ...]
    kwonly_params: tuple[str, ...]
    defaults_set: frozenset[str]
    is_method: bool
    is_staticmethod: bool
    is_classmethod: bool
    owner_class_id: str | None
    return_annotation: ast.expr | None
    response_model_expr: ast.expr | None
    decorator_routes: tuple[tuple[ast.expr, str, ast.expr, ast.expr], ...]  # (target_obj, verb, path_expr, dec_node)


@dataclass
class FieldMeta:
    name: str
    symbol_id: str
    rel_path: str
    annotation: ast.expr
    value_node: ast.expr | None
    span: Span
    is_classvar: bool
    explicit_alias: str | None = None
    explicit_alias_unresolved: bool = False


@dataclass
class ClassMeta:
    symbol_id: str
    rel_path: str
    qualname: str
    name: str
    node: ast.ClassDef
    base_exprs: tuple[ast.expr, ...]
    direct_fields: dict[str, FieldMeta]
    methods: dict[str, FunctionMeta]
    resolved_bases: list[str] = field(default_factory=list)  # class symbol_ids
    external_bases: list[str] = field(default_factory=list)
    is_pydantic: bool = False
    # dataclass / attrs / NamedTuple: a generated __init__ whose omitted arguments are the field defaults.
    is_field_record: bool = False
    is_settings: bool = False
    mro_ids: list[str] = field(default_factory=list)
    model_config_expr: ast.expr | None = None
    inner_config_node: ast.ClassDef | None = None


@dataclass
class ModuleInfo:
    rel_path: str
    raw_bytes: bytes
    source_text: str
    line_bytes: list[bytes]
    tree: ast.Module | None
    syntax_uncertainty: Uncertainty | None
    symbols: list[Symbol] = field(default_factory=list)
    symbol_by_name: dict[str, str] = field(default_factory=dict)  # top-level name -> symbol_id
    ambiguous_names: set[str] = field(default_factory=set)  # declared more than once: resolved at use sites
    symbol_by_id: dict[str, Symbol] = field(default_factory=dict)
    imports: dict[str, ImportBinding] = field(default_factory=dict)
    functions: dict[str, FunctionMeta] = field(default_factory=dict)  # symbol_id -> FunctionMeta
    classes: dict[str, ClassMeta] = field(default_factory=dict)  # symbol_id -> ClassMeta
    const_exprs: dict[str, ast.expr] = field(default_factory=dict)  # top-level assign/annassign value
    const_ann_exprs: dict[str, ast.expr] = field(default_factory=dict)
    exports: frozenset[str] = frozenset()


# --- Lightweight Type Representation ---


@dataclass(frozen=True)
class ModelType:
    class_id: str


@dataclass(frozen=True)
class ModelDictType:
    class_id: str
    by_alias: bool | None  # None: by_alias is not a literal, so both key modes are read


@dataclass(frozen=True)
class ListType:
    elem: PyType


@dataclass(frozen=True)
class ModuleRefType:
    rel_path: str


@dataclass(frozen=True)
class CallableType:
    symbol_id: str
    bound_class_id: str | None = None


@dataclass(frozen=True)
class ClassRefType:
    class_id: str


@dataclass(frozen=True)
class ClosedCallableMapType:
    name: str
    entries: tuple[tuple[Any, str], ...]
    target_files: frozenset[str]


@dataclass(frozen=True)
class MutatedCallableMapType:
    name: str
    target_files: frozenset[str]


@dataclass(frozen=True)
class CandidateCallableType:
    """A name declared more than once in its module (e.g. both branches of an `if/else`): every declaration."""

    symbol_ids: tuple[str, ...]


@dataclass(frozen=True)
class DynamicCallValueType:
    scope_file: str
    scope_symbol: str | None
    detail: str


@dataclass(frozen=True)
class RouterType:
    rel_path: str
    var_name: str


@dataclass(frozen=True)
class AppType:
    rel_path: str
    var_name: str


@dataclass(frozen=True)
class HttpClientType:
    """An HTTP client value: `base` is its resolved base URL (None when it has none). `base_shadowed`: the base
    names a value that may hold anything (a parameter, a rebound name), so its reads are scoped uncertainties, not
    `**` reads (2026-12-22)."""

    base: str | None
    base_unresolved: bool
    base_shadowed: bool = False


PyType = (
    ModelType
    | ModelDictType
    | ListType
    | ModuleRefType
    | CallableType
    | CandidateCallableType
    | ClassRefType
    | ClosedCallableMapType
    | MutatedCallableMapType
    | DynamicCallValueType
    | RouterType
    | AppType
    | HttpClientType
)


@dataclass
class RouterNode:
    rel_path: str
    var_name: str
    is_app: bool
    own_prefix_expr: ast.expr | None
    own_prefix: str | None = None
    own_prefix_resolved: bool = True
    mount_prefixes: list[str] = field(default_factory=list)
    unresolved_mount: bool = False
    dep_files: set[str] = field(default_factory=set)  # files whose code shapes this router's mount


@dataclass(frozen=True)
class ModelConfig:
    alias_gen: str | None  # known generator name (to_camel / to_pascal / to_snake)
    alias_gen_unresolved: bool
    serialize_by_alias: bool | None  # None when not a literal bool
    from_attributes: bool = False
    env_prefix: str | None = None
    env_prefix_unresolved: bool = False


@dataclass(frozen=True)
class IncludeEdge:
    parent: tuple[str, str]
    child: tuple[str, str]
    prefix_expr: ast.expr | None
    caller_rel_path: str
    span: Span


@dataclass(frozen=True)
class _ParsedSource:
    source_text: str
    line_bytes: list[bytes]
    tree: ast.Module | None
    syntax_uncertainty: Uncertainty | None


def _tree_sitter_available() -> bool:
    return importlib.util.find_spec("tree_sitter_language_pack") is not None


@dataclass(frozen=True)
class RouteRecord:
    """One FastAPI route decorator with its resolved full paths and every file that shapes them."""

    rel_path: str
    fn_symbol_id: str
    span: Span
    verb: str
    full_paths: tuple[str, ...]
    unresolved: bool
    contributors: frozenset[str]
    detail: str


_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _identifier_at(line_bytes: list[bytes], line0: int, char16: int) -> str | None:
    """Identifier starting at an LSP UTF-16 position on a 0-based line, or None."""
    if not 0 <= line0 < len(line_bytes):
        return None
    text = line_bytes[line0].decode("utf-8", errors="replace")
    units = 0
    idx = 0
    for ch in text:
        if units >= char16:
            break
        units += 2 if ord(ch) > 0xFFFF else 1
        idx += 1
    match = _IDENT_RE.match(text, idx)
    return match.group(0) if match else None


def _param_default_exprs_for(args: ast.arguments) -> dict[str, ast.expr]:
    positional = [*args.posonlyargs, *args.args]
    out: dict[str, ast.expr] = {}
    for arg, dflt in zip(positional[len(positional) - len(args.defaults) :], args.defaults, strict=True):
        out[arg.arg] = dflt
    for arg, kw_dflt in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        if kw_dflt is not None:
            out[arg.arg] = kw_dflt
    return out


def _param_default_exprs(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> dict[str, ast.expr]:
    return _param_default_exprs_for(fn.args)


def _assigned_name_nodes(target: ast.expr) -> list[ast.Name]:
    """Every plain name an assignment target binds: `A`, `A, B = ...`, `[A, *B] = ...`."""
    if isinstance(target, ast.Name):
        return [target]
    if isinstance(target, (ast.Tuple, ast.List)):
        return [name for elt in target.elts for name in _assigned_name_nodes(elt)]
    if isinstance(target, ast.Starred):
        return _assigned_name_nodes(target.value)
    return []


def _module_scope_stmts(stmts: Sequence[ast.stmt]) -> Iterable[ast.stmt]:
    """Module-level statements, descending into `if`/`try`/`with` blocks (same scope, conditional defs)."""
    for stmt in stmts:
        if isinstance(stmt, ast.If):
            yield from _module_scope_stmts(stmt.body)
            yield from _module_scope_stmts(stmt.orelse)
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            yield from _module_scope_stmts(stmt.body)
            for handler in stmt.handlers:
                yield from _module_scope_stmts(handler.body)
            yield from _module_scope_stmts(stmt.orelse)
            yield from _module_scope_stmts(stmt.finalbody)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            yield from _module_scope_stmts(stmt.body)
        else:
            yield stmt


def _import_roots(py_paths: Iterable[str]) -> list[str]:
    """Import roots handed to Pyright as `extraPaths`: the repo root, `src/`, and the parent of each regular package.

    Nested directories are deliberately not roots, so a local `app/email/` package is never
    importable as the top-level `email`.
    """
    paths = set(py_paths)
    roots: set[str] = {""}
    for path in paths:
        parts = path.split("/")
        if parts[0] == "src":
            roots.add("src")
        if parts[-1] == "__init__.py" and len(parts) >= 2:
            parent = "/".join(parts[:-2])
            # Only the parent of a top-level package is a root; a parent that is itself a package is not
            # (adding `backend/app` would make `app/email/` shadow the stdlib `email`).
            if parent and f"{parent}/__init__.py" not in paths:
                roots.add(parent)
    return sorted(roots)


def _local_top_names(py_paths: Iterable[str], roots: Sequence[str]) -> frozenset[str]:
    """Top-level importable names that exist under an import root (candidates for project-local imports)."""
    names: set[str] = set()
    for path in py_paths:
        for root in roots:
            prefix = f"{root}/" if root else ""
            if not path.startswith(prefix):
                continue
            head = path[len(prefix) :].split("/", 1)[0]
            names.add(head[:-3] if head.endswith(".py") else head)
    names.discard("__init__")
    return frozenset(names)


_NESTED_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, ast.ListComp, ast.SetComp,
                  ast.DictComp, ast.GeneratorExp)


def _module_rebound_names(tree: ast.Module | None) -> frozenset[str]:
    """Module-level names that may hold more than one value: bound more than once at module scope (assignments,
    imports, defs, classes), or bound by a loop, `with`, `except`, walrus (also inside a comprehension), augmented or
    unpacking target, or `del`, or written by a function through `global`. A star import may rebind any of them
    (2026-12-22 reviews: `from app.constants import BASE` then `for BASE in ...` is not the constant)."""
    if tree is None:
        return frozenset()
    counts: dict[str, int] = {}
    star = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Global):
            for name in node.names:
                counts[name] = counts.get(name, 0) + 2
    stack: list[ast.AST] = list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            counts[node.name] = counts.get(node.name, 0) + 1
            stack.extend(node.decorator_list)  # evaluated at module scope; the body is its own scope
            continue
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            for sub in ast.walk(node):  # a walrus in a comprehension binds the enclosing (module) scope
                if isinstance(sub, ast.NamedExpr) and isinstance(sub.target, ast.Name):
                    counts[sub.target.id] = counts.get(sub.target.id, 0) + 2
            continue
        if isinstance(node, _NESTED_SCOPES):
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name == "*":
                    star = True
                    continue
                name = alias.asname or alias.name.split(".", 1)[0]
                counts[name] = counts.get(name, 0) + 1
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            counts[node.targets[0].id] = counts.get(node.targets[0].id, 0) + 1
            stack.append(node.value)
            continue
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            counts[node.target.id] = counts.get(node.target.id, 0) + 1
            if node.value is not None:
                stack.append(node.value)
            continue
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            counts[node.id] = counts.get(node.id, 0) + 2  # any other binding: never a constant
        elif isinstance(node, ast.ExceptHandler) and node.name:
            counts[node.name] = counts.get(node.name, 0) + 2
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            counts[node.name] = counts.get(node.name, 0) + 2
        elif isinstance(node, ast.MatchMapping) and node.rest:
            counts[node.rest] = counts.get(node.rest, 0) + 2
        stack.extend(ast.iter_child_nodes(node))
    if star:
        return frozenset(counts)
    return frozenset(name for name, n in counts.items() if n > 1)


def _shadow_hit(expr: ast.expr, local: Mapping[str, ast.expr], shadow: Set[str], depth: int = 0) -> bool:
    """Whether an expression reads a name that may hold another value: one in `shadow` that is not a bound-once
    local, also through the values of the bound-once locals it reads."""
    for node in ast.walk(expr):
        if not isinstance(node, ast.Name):
            continue
        if node.id in local:
            rest = {k: v for k, v in local.items() if k != node.id}
            if depth < 8 and _shadow_hit(local[node.id], rest, shadow, depth + 1):
                return True
        elif node.id in shadow:
            return True
    return False


def _mentions(expr: ast.expr, names: Set[str]) -> bool:
    """Whether an expression reads any of `names`."""
    return bool(names) and any(isinstance(n, ast.Name) and n.id in names for n in ast.walk(expr))


def _single_bound_locals(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[dict[str, ast.expr], frozenset[str]]:
    """A function's locals bound exactly once, by a plain `name = value` (or `name: T = value`) in its own scope, and
    every name bound anywhere in it.

    Every binding of a name anywhere in the function counts, nested scopes included (a parameter, an assignment,
    a loop, comprehension, `with`/`except` or walrus target, `del`, an import, a nested def or class, a match
    capture), and a `global`/`nonlocal` name never qualifies. So a name that could carry any other value, or that a
    nested scope shadows, is left out: its reads stay unresolved, as before (2026-12-22)."""
    counts: dict[str, int] = {}

    def bind(name: str | None, n: int = 1) -> None:
        if name:
            counts[name] = counts.get(name, 0) + n

    for node in ast.walk(fn_node):
        if isinstance(node, ast.arg):
            bind(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bind(node.id)
        elif isinstance(node, ast.ExceptHandler):
            bind(node.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node is not fn_node:
            bind(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bind(alias.asname or alias.name.split(".", 1)[0])
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for name in node.names:
                bind(name, 2)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)):
            bind(node.name)
        elif isinstance(node, ast.MatchMapping):
            bind(node.rest)
    values: dict[str, ast.expr] = {}
    stack: list[ast.AST] = list(fn_node.body)
    while stack:
        node = stack.pop()
        if isinstance(node, _NESTED_SCOPES):
            continue
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if counts.get(node.targets[0].id) == 1:
                values[node.targets[0].id] = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            if counts.get(node.target.id) == 1:
                values[node.target.id] = node.value
        stack.extend(ast.iter_child_nodes(node))
    return values, frozenset(counts)


class _RepoIndex:
    """Declaration index, class hierarchy, Settings, and FastAPI routers for one commit.

    Every name, attribute, and import use site is resolved by Pyright through `session`.
    """

    def __init__(
        self,
        py_blobs: dict[str, bytes],
        session: PyrightSession,
        parse_cache: dict[tuple[str, str], _ParsedSource] | None = None,
        preseeded_raw: dict[str, dict[tuple[int, int], list[tuple[str, int, int]]]] | None = None,
    ) -> None:
        self.py_blobs = py_blobs
        self._session = session
        self._site_cache: dict[tuple[str, int, int], list[tuple[str, str]]] = {}
        self._module_rebound_cache: dict[str, frozenset[str]] = {}
        self.raw_targets_by_file: dict[str, dict[tuple[int, int], list[tuple[str, int, int]]]] = {}
        # Sites whose Pyright target is a project line that no symbol covers: file -> [(line, col, target file)].
        self._unmapped_by_file: dict[str, list[tuple[int, int, str]]] = {}
        self._local_ranges: dict[str, list[tuple[int, int]]] = {}
        self._parse_cache = parse_cache if parse_cache is not None else {}
        self.unresolved_includes: dict[str, list[tuple[Span, str]]] = {}
        self.py_paths: set[str] = set(py_blobs.keys())
        self.local_top_names: frozenset[str] = _local_top_names(self.py_paths, _import_roots(self.py_paths))
        self.modules: dict[str, ModuleInfo] = {}
        self.all_classes: dict[str, ClassMeta] = {}
        self.all_functions: dict[str, FunctionMeta] = {}
        self.settings_defaults: dict[str, dict[str, Any]] = {}  # class_id -> {attr: literal}
        self.routers: dict[tuple[str, str], RouterNode] = {}
        self.include_edges: list[IncludeEdge] = []
        self.globally_mutated_module_maps: set[tuple[str, str]] = set()
        self._model_config_cache: dict[str, ModelConfig] = {}
        self._wire_key_cache: dict[str, dict[str, tuple[str, bool]]] = {}
        self._ts_parser_holder: list[Any] = []

        self._parse_all_modules()
        self._enrich_model_defaults()
        self._collect_import_bindings()
        if preseeded_raw:
            self._seed_raw_targets(preseeded_raw)
        self._prefetch_sites()
        self._enrich_const_defaults()
        self._resolve_class_hierarchy()
        self._extract_settings_defaults()
        self._collect_global_map_mutations()
        self._collect_fastapi_routers()
        self.route_records = _build_route_records_for(self)
        self.declared_names: frozenset[str] = frozenset(
            sym.name for mod in self.modules.values() for sym in mod.symbols
        )
        self._symbols_by_name: dict[str, list[str]] = {}
        for mod in self.modules.values():
            for sym in mod.symbols:
                self._symbols_by_name.setdefault(sym.name, []).append(sym.id)

    def symbols_named(self, name: str) -> tuple[str, ...]:
        """Every project symbol id with this bare name, in every file (the scope of an untyped `.name` read)."""
        return tuple(sorted(self._symbols_by_name.get(name, ())))

    def _collect_import_bindings(self) -> None:
        """Record syntactic import bindings (local name -> module/attr) only.

        Targets are never resolved from import text: Pyright resolves each use site or alias.
        """
        for mod in self.modules.values():
            if mod.tree is None:
                continue
            for node in ast.walk(mod.tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    self._register_import_bindings(mod, node)

    def _register_import_bindings(self, mod: ModuleInfo, stmt: ast.Import | ast.ImportFrom) -> None:
        for alias in stmt.names:
            if alias.name == "*":
                continue
            if isinstance(stmt, ast.Import):
                parts = alias.name.split(".")
                local = alias.asname or parts[0]
                # `import a.b as c` binds `a.b`: point at its last component. Plain `import a.b` binds `a`.
                col = alias.col_offset + (len(alias.name) - len(parts[-1]) if alias.asname else 0)
                binding = ImportBinding(local, "import", alias.name, None, alias.lineno, col)
            else:
                local = alias.asname or alias.name
                module_name = "." * stmt.level + (stmt.module or "")
                binding = ImportBinding(local, "from", module_name, alias.name, alias.lineno, alias.col_offset)
            mod.imports[local] = binding

    def _enrich_const_defaults(self) -> None:
        """A parameter default that names a module constant carries that constant's value.

        A change to the constant then shows up as a default change on the function, so it reaches
        callers that omit the argument (the constant itself has no caller-visible binding).
        """
        for mod in self.modules.values():
            if mod.tree is None:
                continue
            for idx, sym in enumerate(mod.symbols):
                fn = mod.functions.get(sym.id)
                if fn is None or not sym.defaults:
                    continue
                exprs = _param_default_exprs(fn.node)
                new_defaults: list[tuple[str, str]] = []
                for pname, text in sym.defaults:
                    expr = exprs.get(pname)
                    const_text = self._const_value_text(mod, expr) if expr is not None else None
                    new_defaults.append((pname, f"{text}={const_text}" if const_text is not None else text))
                if tuple(new_defaults) != sym.defaults:
                    updated = dataclasses.replace(sym, defaults=tuple(new_defaults))
                    mod.symbols[idx] = updated
                    mod.symbol_by_id[sym.id] = updated

    def _enrich_model_defaults(self) -> None:
        """A model class symbol carries its own field defaults, so a default flip is a `defaults` change."""
        for mod in self.modules.values():
            for idx, sym in enumerate(mod.symbols):
                cls = mod.classes.get(sym.id)
                if cls is None:
                    continue
                # Every declared field is listed; a required field records "" so a removed field is distinguishable.
                pairs = sorted(
                    (fname, text if (text := _field_default_text(fmeta)) is not None else "")
                    for fname, fmeta in cls.direct_fields.items()
                    if not fmeta.is_classvar
                )
                if _class_may_fill_fields(cls.node):
                    # A before-validator or a custom __init__ may fill a missing field, so the shared delta never
                    # treats a required field added beside it as a certain break.
                    pairs.append((_FILLS_MARKER, "1"))
                if tuple(pairs) != sym.defaults:
                    updated = dataclasses.replace(sym, defaults=tuple(pairs))
                    mod.symbols[idx] = updated
                    mod.symbol_by_id[sym.id] = updated

    def _const_value_text(self, mod: ModuleInfo, expr: ast.expr) -> str | None:
        if not isinstance(expr, (ast.Name, ast.Attribute)):
            return None
        res = self.resolve_attr_chain(mod, expr)
        if res is None or res[0] != "symbol":
            return None
        target = self.modules.get(_file_of_target(res))
        sym = target.symbol_by_id.get(res[1]) if target is not None else None
        if sym is None or sym.kind != "const" or target is None:
            return None
        value = target.const_exprs.get(sym.name)
        return _expr_text(value) if value is not None else None

    def external_dotted(self, mod: ModuleInfo, expr: ast.expr) -> str | None:
        """Dotted name of an external (non-project) callee, e.g. `httpx.get` or `fastapi.testclient.TestClient`."""
        if isinstance(expr, ast.Name):
            binding = mod.imports.get(expr.id)
            if binding is None or self.resolve_binding(mod, binding) is not None:
                return None
            if binding.kind == "import":
                return binding.external_module
            if binding.attr_name is None or binding.external_module.startswith("."):
                return None
            return f"{binding.external_module}.{binding.attr_name}"
        if isinstance(expr, ast.Attribute):
            head = self.external_dotted(mod, expr.value)
            return f"{head}.{expr.attr}" if head is not None else None
        return None

    def url_template(
        self,
        mod: ModuleInfo,
        expr: ast.expr,
        local: Mapping[str, ast.expr] | None = None,
        shadow: Set[str] = frozenset(),
    ) -> str | None:
        """A URL/base template: literal text, with unreadable path fields as `*`; None when the head is unknown.

        `local`: the enclosing function's locals bound exactly once (`_single_bound_locals`); such a name stands for
        its value (2026-12-22: `url = f"{settings.API_V1_STR}/users/"` then `client.post(url)`). `shadow`: every name
        the function or an enclosing one binds; any other such name is unknown, never the module constant of that
        name (2026-12-22 review: a parameter `API` is not the module's `API`)."""
        local = local or {}
        if isinstance(expr, ast.Name) and expr.id in local:
            rest = {k: v for k, v in local.items() if k != expr.id}
            text = self.url_template(mod, local[expr.id], rest, shadow)
            # Through a bound local, an unreadable head stays unknown (a scoped uncertainty), never a `**` read
            # (2026-12-22 review: main gave an uncertainty for these).
            return None if text is not None and text.startswith("**") else text
        if isinstance(expr, (ast.Name, ast.Attribute)) and _mentions(expr, shadow):
            return None
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            return expr.value
        if isinstance(expr, ast.JoinedStr):
            parts: list[str] = []
            for idx, val in enumerate(expr.values):
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    parts.append(val.value)
                elif isinstance(val, ast.FormattedValue):
                    bound = (
                        self.url_template(mod, val.value, local, shadow)
                        if isinstance(val.value, ast.Name)
                        and val.value.id in local
                        and val.conversion == -1
                        and val.format_spec is None
                        else None
                    )
                    if bound is not None:
                        ok, text = True, bound
                    elif _mentions(val.value, shadow):
                        if idx == 0:
                            return None  # an unknown head is a scoped uncertainty, never a `**` read
                        ok, text = False, ""
                    else:
                        ok, text = self.eval_static_str(mod, val.value)
                    if ok:
                        parts.append(text)
                    elif idx == 0:
                        # An unresolved prefix may span any number of segments.
                        parts.append("**")
                    else:
                        parts.append("*")
                else:
                    return None
            return "".join(parts)
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
            left = self.url_template(mod, expr.left, local, shadow)
            right = self.url_template(mod, expr.right, local, shadow)
            if left is None or right is None:
                return None
            return left + right
        if isinstance(expr, (ast.Name, ast.Attribute)):
            ok, text = self.eval_static_str(mod, expr)
            return text if ok else None
        return None

    def module_rebound(self, mod: ModuleInfo) -> frozenset[str]:
        """`_module_rebound_names` for a module, cached."""
        cache = self._module_rebound_cache
        if mod.rel_path not in cache:
            cache[mod.rel_path] = _module_rebound_names(mod.tree)
        return cache[mod.rel_path]

    def http_client_ctor(
        self,
        mod: ModuleInfo,
        call: ast.Call,
        local: Mapping[str, ast.expr] | None = None,
        shadow: Set[str] = frozenset(),
    ) -> HttpClientType | None:
        """`httpx.Client(base_url=...)`, `requests.Session()`, or `TestClient(app)` as a typed client value.

        `local`/`shadow`: the enclosing function's bindings, as in `url_template`."""
        dotted = self.external_dotted(mod, call.func)
        if dotted is None:
            return None
        if dotted.endswith(".TestClient") or dotted == "TestClient":
            return HttpClientType(base="http://testserver", base_unresolved=False)
        if dotted not in _HTTP_CLIENT_CTORS:
            return None
        base_expr = next((kw.value for kw in call.keywords if kw.arg == "base_url"), None)
        if base_expr is None:
            return HttpClientType(base=None, base_unresolved=False)
        shadow = shadow | self.module_rebound(mod)
        base = self.url_template(mod, base_expr, local, shadow)
        if (base is None or "*" in base) and _shadow_hit(base_expr, local or {}, shadow):
            return HttpClientType(base=None, base_unresolved=True, base_shadowed=True)
        if base is None or "*" in base:
            return HttpClientType(base=None, base_unresolved=True)
        return HttpClientType(base=base, base_unresolved=False)

    def _seed_raw_targets(
        self, preseeded_raw: dict[str, dict[tuple[int, int], list[tuple[str, int, int]]]]
    ) -> None:
        """Reuse cached raw Pyright targets for files outside the dirty reverse-import closure."""
        for rel, sites in preseeded_raw.items():
            if rel not in self.modules:
                continue
            per_file = self.raw_targets_by_file.setdefault(rel, {})
            for (line, col_bytes), targets in sites.items():
                key = (rel, line, col_bytes)
                per_file[(line, col_bytes)] = targets
                resolved: list[tuple[str, str]] = []
                for target in targets:
                    classified = self._classify_target(target)
                    if classified is not None and classified not in resolved:
                        resolved.append(classified)
                self._site_cache[key] = resolved
                self._record_unmapped(key, targets)

    def _prefetch_sites(self, chunk: int = 2000) -> None:
        """Ask Pyright for every Name/Attribute/import site in one pipelined batch per chunk, then answer from cache."""
        keys: list[tuple[str, int, int]] = []
        seen: set[tuple[str, int, int]] = set()

        def add(key: tuple[str, int, int]) -> None:
            if key not in seen and key not in self._site_cache:
                seen.add(key)
                keys.append(key)

        for mod in self.modules.values():
            if mod.tree is None:
                continue
            for binding in mod.imports.values():
                add((mod.rel_path, binding.lineno, binding.col_offset))
            for node in ast.walk(mod.tree):
                # Only sites the walk resolves: loads of names (stores are declarations, not uses).
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    add((mod.rel_path, node.lineno, node.col_offset))
                elif (
                    isinstance(node, ast.Attribute)
                    and node.end_lineno is not None
                    and node.end_col_offset is not None
                ):
                    add((mod.rel_path, node.end_lineno, node.end_col_offset - len(node.attr.encode("utf-8"))))
        for start in range(0, len(keys), chunk):
            part = keys[start : start + chunk]
            queries: list[tuple[str, str, int, int]] = []
            for rel, line, col_bytes in part:
                mod = self.modules[rel]
                lb = mod.line_bytes[line - 1] if 0 < line <= len(mod.line_bytes) else b""
                queries.append((rel, mod.source_text, line - 1, utf16_col(lb, col_bytes)))
            answers = self._session.definitions(queries)
            for key, targets in zip(part, answers, strict=True):
                self.raw_targets_by_file.setdefault(key[0], {})[(key[1], key[2])] = targets
                resolved: list[tuple[str, str]] = []
                for target in targets:
                    classified = self._classify_target(target)
                    if classified is not None and classified not in resolved:
                        resolved.append(classified)
                self._site_cache[key] = resolved
                self._record_unmapped(key, targets)

    def same_name_declarations(self, sym_id: str) -> tuple[str, ...]:
        """All top-level declarations sharing `sym_id`'s name in its module (one unless the name is ambiguous)."""
        rel, _, qual = sym_id[3:].partition("#")
        mod = self.modules.get(rel)
        if mod is None or qual.split("@", 1)[0] not in mod.ambiguous_names:
            return (sym_id,)
        base = qual.split("@", 1)[0]
        return tuple(
            sym.id
            for sym in mod.symbols
            if sym.id.split("#", 1)[1].split("@", 1)[0] == base and "." not in sym.id.split("#", 1)[1]
        )

    def resolve_binding_all(self, mod: ModuleInfo, binding: ImportBinding) -> list[tuple[str, str]]:
        """Every project target Pyright gives for an import alias (one, or several for a candidate set)."""
        return self._pyright_targets(mod, binding.lineno, binding.col_offset)

    def resolve_binding(self, mod: ModuleInfo, binding: ImportBinding) -> tuple[str, str] | None:
        """Resolve an import alias through Pyright at the alias token; None unless exactly one target."""
        targets = self.resolve_binding_all(mod, binding)
        return targets[0] if len(targets) == 1 else None

    def resolve_attr_chain_all(self, mod: ModuleInfo, expr: ast.expr) -> list[tuple[str, str]]:
        """Every project target of a Name or Attribute use site (empty when external or unresolved)."""
        if getattr(expr, "lineno", None) is None:
            # Synthetic nodes have no source position, so there is nothing for Pyright to resolve.
            return []
        if isinstance(expr, ast.Name):
            return self._pyright_targets(mod, expr.lineno, expr.col_offset)
        if isinstance(expr, ast.Attribute) and expr.end_lineno is not None and expr.end_col_offset is not None:
            name_col = expr.end_col_offset - len(expr.attr.encode("utf-8"))
            return self._pyright_targets(mod, expr.end_lineno, name_col)
        return []

    def resolve_attr_chain(self, mod: ModuleInfo, expr: ast.expr) -> tuple[str, str] | None:
        """Resolve a Name or Attribute use site through Pyright -> ('symbol'|'module', target) | None.

        Pyright owns scoping, import roots, star imports, `__init__` re-exports, and attribute
        lookup. A site that Pyright sends outside the scratch tree (stdlib, site-packages) is
        external, which callers see as None. Several targets are a candidate set, not one target.
        """
        targets = self.resolve_attr_chain_all(mod, expr)
        return targets[0] if len(targets) == 1 else None

    def _pyright_targets(self, mod: ModuleInfo, line: int, col_bytes: int) -> list[tuple[str, str]]:
        key = (mod.rel_path, line, col_bytes)
        cached = self._site_cache.get(key)
        if cached is not None:
            return cached
        lb = mod.line_bytes[line - 1] if 0 < line <= len(mod.line_bytes) else b""
        targets = self._session.definition(mod.rel_path, mod.source_text, line - 1, utf16_col(lb, col_bytes))
        result: list[tuple[str, str]] = []
        for target in targets:
            classified = self._classify_target(target)
            if classified is not None and classified not in result:
                result.append(classified)
        self._site_cache[key] = result
        self._record_unmapped(key, targets)
        return result

    def _record_unmapped(self, key: tuple[str, int, int], targets: list[tuple[str, int, int]]) -> None:
        """A project target that no symbol covers (loop variables, walrus, star-import leftovers) is recorded
        against the use site, so the site's file carries a scoped uncertainty meeting that target file.
        Locals inside functions are not module surface and are ignored."""
        for rel, line0, char16 in targets:
            if rel not in self.modules or self._classify_target((rel, line0, char16)) is not None:
                continue
            if self._inside_function_scope(rel, line0):
                continue
            entries = self._unmapped_by_file.setdefault(key[0], [])
            if (key[1], key[2], rel) not in entries:
                entries.append((key[1], key[2], rel))

    def unmapped_sites_for(self, rel_path: str) -> list[tuple[int, int, str]]:
        return sorted(self._unmapped_by_file.get(rel_path, []))

    def _inside_function_scope(self, rel: str, line0: int) -> bool:
        ranges = self._local_ranges.get(rel)
        if ranges is None:
            ranges = []
            mod = self.modules.get(rel)
            if mod is not None and mod.tree is not None:
                scoped = (
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.Lambda,
                    ast.ListComp,
                    ast.SetComp,
                    ast.DictComp,
                    ast.GeneratorExp,
                )
                for node in ast.walk(mod.tree):
                    if isinstance(node, scoped) and node.end_lineno is not None:
                        ranges.append((node.lineno, node.end_lineno))
            self._local_ranges[rel] = ranges
        return any(start - 1 <= line0 <= end - 1 for start, end in ranges)

    def _classify_target(self, target: tuple[str, int, int]) -> tuple[str, str] | None:
        rel, line0, char16 = target
        tgt = self.modules.get(rel)
        if tgt is None:
            return None
        ident = _identifier_at(tgt.line_bytes, line0, char16)
        if ident is not None:
            for sym in tgt.symbols:
                if sym.name == ident and sym.span.line - 1 == line0:
                    return ("symbol", sym.id)
        if line0 == 0 and char16 == 0:
            return ("module", rel)
        return None

    def _dotted_attr_parts(self, expr: ast.expr) -> list[str] | None:
        if isinstance(expr, ast.Name):
            return [expr.id]
        if isinstance(expr, ast.Attribute):
            head = self._dotted_attr_parts(expr.value)
            if head is not None:
                return [*head, expr.attr]
        return None

    def _resolve_class_hierarchy(self) -> None:
        for cls in self.all_classes.values():
            mod = self.modules[cls.rel_path]
            for base_expr in cls.base_exprs:
                resolved = self.resolve_attr_chain(mod, base_expr)
                if resolved is not None and resolved[0] == "symbol" and resolved[1] in self.all_classes:
                    cls.resolved_bases.append(resolved[1])
                else:
                    ext = self._external_name_for_expr(mod, base_expr)
                    if ext:
                        cls.external_bases.append(ext)
                        if ext in _PYDANTIC_BASES:
                            cls.is_pydantic = True
                        if ext in _SETTINGS_BASES:
                            cls.is_settings = True

        for cls in self.all_classes.values():
            if any(_is_field_record_decorator(dec) for dec in cls.node.decorator_list) or any(
                ext.rsplit(".", 1)[-1] == "NamedTuple" for ext in cls.external_bases
            ):
                cls.is_field_record = True

        # Transitive propagation
        changed = True
        while changed:
            changed = False
            for cls in self.all_classes.values():
                for base_id in cls.resolved_bases:
                    base_cls = self.all_classes[base_id]
                    if base_cls.is_pydantic and not cls.is_pydantic:
                        cls.is_pydantic = True
                        changed = True
                    if base_cls.is_field_record and not cls.is_field_record:
                        cls.is_field_record = True
                        changed = True
                    if base_cls.is_settings and not cls.is_settings:
                        cls.is_settings = True
                        changed = True

        for cls in self.all_classes.values():
            cls.mro_ids = self._c3_mro(cls.symbol_id)
            mod = self.modules[cls.rel_path]
            for fmeta in cls.direct_fields.values():
                fmeta.explicit_alias, fmeta.explicit_alias_unresolved = _extract_field_aliases(
                    fmeta.value_node, fmeta.annotation, mod.imports
                )

    def _c3_mro(self, cls_id: str, stack: frozenset[str] = frozenset()) -> list[str]:
        """C3 linearisation over resolved in-repo bases; an inconsistent hierarchy falls back to DFS order."""
        cls = self.all_classes.get(cls_id)
        if cls_id in stack or cls is None:
            return [cls_id]
        bases = [b for b in dict.fromkeys(cls.resolved_bases) if b in self.all_classes]
        seqs: list[list[str]] = [self._c3_mro(b, stack | {cls_id}) for b in bases]
        seqs.append(list(bases))
        result = [cls_id]
        while True:
            seqs = [s for s in seqs if s]
            if not seqs:
                return result
            head: str | None = None
            for s in seqs:
                if not any(s[0] in t[1:] for t in seqs):
                    head = s[0]
                    break
            if head is None:
                fallback = list(result)
                for s in seqs:
                    for x in s:
                        if x not in fallback:
                            fallback.append(x)
                return fallback
            result.append(head)
            seqs = [[x for x in s if x != head] if s[0] == head else s for s in seqs]

    def _parse_all_modules(self) -> None:
        for rel_path in sorted(self.py_paths):
            raw_bytes = self.py_blobs[rel_path]
            cache_key = (rel_path, sha(raw_bytes))
            parsed = self._parse_cache.get(cache_key)
            if parsed is None:
                decoded = _decode_source(raw_bytes)
                if decoded is None:
                    continue
                line_bytes = decoded.encode("utf-8", errors="replace").splitlines()
                tree, syn_unc = _parse_python_module(rel_path, raw_bytes, decoded, self._ts_parser_holder)
                parsed = _ParsedSource(decoded, line_bytes, tree, syn_unc)
                self._parse_cache[cache_key] = parsed
            mod = ModuleInfo(
                rel_path=rel_path,
                raw_bytes=raw_bytes,
                source_text=parsed.source_text,
                line_bytes=parsed.line_bytes,
                tree=parsed.tree,
                syntax_uncertainty=parsed.syntax_uncertainty,
            )
            self.modules[rel_path] = mod
            if mod.tree is not None:
                self._collect_module_declarations(mod, mod.tree)

    def _collect_all_export_names(self, tree: ast.Module) -> frozenset[str] | None:
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign):
                for t in stmt.targets:
                    if isinstance(t, ast.Name) and t.id == "__all__" and isinstance(
                        stmt.value, (ast.List, ast.Tuple, ast.Set)
                    ):
                        names = [
                            el.value
                            for el in stmt.value.elts
                            if isinstance(el, ast.Constant) and isinstance(el.value, str)
                        ]
                        return frozenset(names)
        return None

    def _infer_const_signature(self, value: ast.expr | None) -> str:
        if value is None:
            return "Any"
        if isinstance(value, ast.Constant):
            if value.value is None:
                return "None"
            return type(value.value).__name__
        if isinstance(value, ast.Dict):
            return "dict"
        if isinstance(value, ast.List):
            return "list"
        if isinstance(value, ast.Tuple):
            return "tuple"
        if isinstance(value, ast.Set):
            return "set"
        if isinstance(value, ast.Call):
            if isinstance(value.func, ast.Name):
                return value.func.id
            if isinstance(value.func, ast.Attribute):
                return value.func.attr
        return "const"

    def _collect_module_declarations(self, mod: ModuleInfo, tree: ast.Module) -> None:
        explicit_all = self._collect_all_export_names(tree)
        seen_ids: set[str] = set()

        def exports_for(name: str, top_level: bool) -> tuple[str, ...]:
            if not top_level:
                return ()
            if explicit_all is not None:
                return (name,) if name in explicit_all else ()
            return (name,) if not name.startswith("_") else ()

        def unique_id(base: str, lineno: int) -> str:
            # A repeated declaration (e.g. both branches of an `if`/`else`) keeps its own symbol, keyed by line.
            return base if base not in seen_ids else f"{base}@{lineno}"

        def add_symbol(sym: Symbol, *, top_level_name: str | None = None) -> bool:
            if sym.id in seen_ids:
                return False
            seen_ids.add(sym.id)
            mod.symbols.append(sym)
            mod.symbol_by_id[sym.id] = sym
            if top_level_name is not None:
                if top_level_name in mod.symbol_by_name:
                    mod.ambiguous_names.add(top_level_name)
                mod.symbol_by_name.setdefault(top_level_name, sym.id)
            return True

        def collect_fn(
            fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
            *,
            parent_qual: str | None,
            in_class: bool,
            owner_class_id: str | None,
        ) -> None:
            qual = f"{parent_qual}.{fn_node.name}" if parent_qual else fn_node.name
            sym_id = unique_id(f"py:{mod.rel_path}#{qual}", fn_node.lineno)
            kind: SymbolKind = "method" if in_class else "fn"
            sig, defaults = _format_fn_signature(fn_node)
            dec_names = {_decorator_name(d) for d in fn_node.decorator_list}
            if in_class:
                # Method-kind decorators change how arguments bind, so they are part of the interface.
                for mk in sorted(n for n in dec_names if isinstance(n, str) and n in _METHOD_KIND_DECORATORS):
                    sig = f"@{mk} {sig}"
            top_name = fn_node.name if parent_qual is None else None
            exps = exports_for(fn_node.name, parent_qual is None)
            sym = Symbol(
                id=sym_id,
                kind=kind,
                name=fn_node.name,
                span=_span_from_node(mod.rel_path, mod.line_bytes, fn_node),
                signature=sig,
                defaults=defaults,
                body_hash=_body_hash(fn_node.body, fn_node.decorator_list),
                exports=exps,
            )
            add_symbol(sym, top_level_name=top_name)

            is_static = "staticmethod" in dec_names
            is_classm = "classmethod" in dec_names

            args = fn_node.args
            raw_pos = [a.arg for a in (*args.posonlyargs, *args.args)]
            if in_class and not is_static and raw_pos and raw_pos[0] in ("self", "cls"):
                pos_params = tuple(raw_pos[1:])
            elif in_class and not is_static and raw_pos:
                pos_params = tuple(raw_pos[1:])
            else:
                pos_params = tuple(raw_pos)
            kw_params = tuple(a.arg for a in args.kwonlyargs)

            resp_model_expr: ast.expr | None = None
            routes: list[tuple[ast.expr, str, ast.expr, ast.expr]] = []
            for dec in fn_node.decorator_list:
                if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute):
                    verb = dec.func.attr
                    if verb in _HTTP_METHODS or verb == "api_route":
                        path_expr: ast.expr | None = dec.args[0] if dec.args else None
                        for kw in dec.keywords:
                            if kw.arg == "response_model":
                                resp_model_expr = kw.value
                            elif kw.arg == "path" and path_expr is None:
                                path_expr = kw.value
                        if verb == "api_route" and path_expr is not None:
                            methods = ["GET"]
                            for kw in dec.keywords:
                                if kw.arg == "methods" and isinstance(kw.value, (ast.List, ast.Tuple, ast.Set)):
                                    parsed_methods = [
                                        el.value.upper()
                                        for el in kw.value.elts
                                        if isinstance(el, ast.Constant) and isinstance(el.value, str)
                                    ]
                                    if parsed_methods:
                                        methods = parsed_methods
                            for m in methods:
                                routes.append((dec.func.value, m, path_expr, dec))
                        elif path_expr is not None:
                            routes.append((dec.func.value, verb.upper(), path_expr, dec))

            fn_meta = FunctionMeta(
                symbol_id=sym_id,
                rel_path=mod.rel_path,
                qualname=qual,
                name=fn_node.name,
                node=fn_node,
                positional_params=pos_params,
                kwonly_params=kw_params,
                defaults_set=frozenset(name for name, _ in defaults),
                is_method=in_class,
                is_staticmethod=is_static,
                is_classmethod=is_classm,
                owner_class_id=owner_class_id,
                return_annotation=fn_node.returns,
                response_model_expr=resp_model_expr,
                decorator_routes=tuple(routes),
            )
            mod.functions[sym_id] = fn_meta
            self.all_functions[sym_id] = fn_meta
            if owner_class_id is not None and owner_class_id in mod.classes:
                mod.classes[owner_class_id].methods.setdefault(fn_node.name, fn_meta)

            # Nested functions inside function/method body
            for stmt in fn_node.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    collect_fn(stmt, parent_qual=qual, in_class=False, owner_class_id=None)

        def collect_class(cls_node: ast.ClassDef, parent_qual: str | None) -> None:
            qual = f"{parent_qual}.{cls_node.name}" if parent_qual else cls_node.name
            sym_id = unique_id(f"py:{mod.rel_path}#{qual}", cls_node.lineno)
            base_strs = [_expr_text(b) for b in cls_node.bases]
            kw_strs = [
                f"{k.arg}={_expr_text(k.value)}" if k.arg else f"**{_expr_text(k.value)}"
                for k in cls_node.keywords
            ]
            heritage = ", ".join([*base_strs, *kw_strs])
            cls_sig = f"class {cls_node.name}({heritage})" if heritage else f"class {cls_node.name}"
            # Methods and nested classes are their own symbols, so they are excluded here.
            cls_body_hash = sha(
                enc(
                    "py-cls/2",
                    *(ast.dump(b) for b in cls_node.bases),
                    *(ast.dump(k) for k in cls_node.keywords),
                    *(ast.dump(d) for d in cls_node.decorator_list),
                    *(
                        _ctor_relevant_stmt_dump(s)
                        for s in _strip_docstring(cls_node.body)
                        if not isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    ),
                )
            )
            cls_sym = Symbol(
                id=sym_id,
                kind="class",
                name=cls_node.name,
                span=_span_from_node(mod.rel_path, mod.line_bytes, cls_node),
                signature=cls_sig,
                defaults=(),
                body_hash=cls_body_hash,
                exports=exports_for(cls_node.name, parent_qual is None),
            )
            add_symbol(cls_sym, top_level_name=cls_node.name if parent_qual is None else None)

            cls_meta = ClassMeta(
                symbol_id=sym_id,
                rel_path=mod.rel_path,
                qualname=qual,
                name=cls_node.name,
                node=cls_node,
                base_exprs=tuple(cls_node.bases),
                direct_fields={},
                methods={},
                inner_config_node=next(
                    (st for st in cls_node.body if isinstance(st, ast.ClassDef) and st.name == "Config"), None
                ),
            )
            mod.classes[sym_id] = cls_meta
            self.all_classes[sym_id] = cls_meta

            for stmt in cls_node.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    collect_fn(stmt, parent_qual=qual, in_class=True, owner_class_id=sym_id)
                elif isinstance(stmt, ast.ClassDef):
                    collect_class(stmt, qual)
                elif isinstance(stmt, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "model_config" for t in stmt.targets
                ):
                    cls_meta.model_config_expr = stmt.value
                elif (
                    isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                    and stmt.target.id == "model_config"
                ):
                    cls_meta.model_config_expr = stmt.value
                elif isinstance(stmt, ast.Assign):
                    # Unannotated class-body assignments: enum members and class constants (`Status.ACTIVE`).
                    for tgt in stmt.targets:
                        for name_node in _assigned_name_nodes(tgt):
                            add_symbol(
                                Symbol(
                                    id=f"py:{mod.rel_path}#{qual}.{name_node.id}",
                                    kind="const",
                                    name=name_node.id,
                                    span=_span_from_node(mod.rel_path, mod.line_bytes, name_node),
                                    signature=self._infer_const_signature(stmt.value),
                                    defaults=(),
                                    body_hash=sha(enc("py-classattr/1", ast.dump(stmt.value))),
                                    exports=(),
                                )
                            )
                elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    field_name = stmt.target.id
                    field_id = f"py:{mod.rel_path}#{qual}.{field_name}"
                    # Annotated[T, Field(...)] keeps T as the interface; the metadata is wire config.
                    sig_ann = stmt.annotation
                    if isinstance(sig_ann, ast.Subscript) and isinstance(sig_ann.slice, ast.Tuple):
                        if sig_ann.slice.elts and _expr_text(sig_ann.value) in ("Annotated", "typing.Annotated"):
                            sig_ann = sig_ann.slice.elts[0]
                    field_sig = _expr_text(sig_ann)
                    field_span = _span_from_node(mod.rel_path, mod.line_bytes, stmt)
                    field_hash = sha(
                        enc(
                            "py-field/1",
                            ast.dump(stmt.annotation),
                            ast.dump(stmt.value) if stmt.value is not None else "",
                        )
                    )
                    field_sym = Symbol(
                        id=field_id,
                        kind="field",
                        name=field_name,
                        span=field_span,
                        signature=field_sig,
                        defaults=(),
                        body_hash=field_hash,
                        exports=(),
                    )
                    add_symbol(field_sym)
                    is_cv = (
                        isinstance(stmt.annotation, ast.Subscript)
                        and isinstance(stmt.annotation.value, ast.Name)
                        and stmt.annotation.value.id == "ClassVar"
                    )
                    cls_meta.direct_fields[field_name] = FieldMeta(
                        name=field_name,
                        symbol_id=field_id,
                        rel_path=mod.rel_path,
                        annotation=stmt.annotation,
                        value_node=stmt.value,
                        span=field_span,
                        is_classvar=is_cv,
                    )

        for stmt in _module_scope_stmts(tree.body):
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                collect_fn(stmt, parent_qual=None, in_class=False, owner_class_id=None)
            elif isinstance(stmt, ast.ClassDef):
                collect_class(stmt, None)
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    for name_node in _assigned_name_nodes(target):
                        cname = name_node.id
                        if cname == "__all__":
                            continue
                        sym_id = unique_id(f"py:{mod.rel_path}#{cname}", stmt.lineno)
                        const_sym = Symbol(
                            id=sym_id,
                            kind="const",
                            name=cname,
                            span=_span_from_node(mod.rel_path, mod.line_bytes, stmt),
                            signature=self._infer_const_signature(stmt.value),
                            defaults=(),
                            body_hash=sha(enc("py-const/1", ast.dump(stmt.value))),
                            exports=exports_for(cname, True),
                        )
                        add_symbol(const_sym, top_level_name=cname)
                        if target is name_node:
                            # Only a plain `NAME = value` has a single right-hand side to evaluate.
                            mod.const_exprs.setdefault(cname, stmt.value)
            elif isinstance(stmt, ast.TypeAlias):
                # `type X = ...` (PEP 695): a module-level name whose definition is the alias statement.
                alias_name = stmt.name.id
                add_symbol(
                    Symbol(
                        id=f"py:{mod.rel_path}#{alias_name}",
                        kind="const",
                        name=alias_name,
                        span=_span_from_node(mod.rel_path, mod.line_bytes, stmt),
                        signature=_expr_text(stmt.value),
                        defaults=(),
                        body_hash=sha(enc("py-typealias/1", ast.dump(stmt.value))),
                        exports=exports_for(alias_name, True),
                    ),
                    top_level_name=alias_name,
                )
            elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                cname = stmt.target.id
                sym_id = unique_id(f"py:{mod.rel_path}#{cname}", stmt.lineno)
                const_sym = Symbol(
                    id=sym_id,
                    kind="const",
                    name=cname,
                    span=_span_from_node(mod.rel_path, mod.line_bytes, stmt),
                    signature=_expr_text(stmt.annotation),
                    defaults=(),
                    body_hash=sha(
                        enc(
                            "py-const/1",
                            ast.dump(stmt.annotation),
                            ast.dump(stmt.value) if stmt.value is not None else "",
                        )
                    ),
                    exports=exports_for(cname, True),
                )
                add_symbol(const_sym, top_level_name=cname)
                mod.const_ann_exprs.setdefault(cname, stmt.annotation)
                if stmt.value is not None:
                    mod.const_exprs.setdefault(cname, stmt.value)

    def _external_name_for_expr(self, mod: ModuleInfo, expr: ast.expr) -> str | None:
        if isinstance(expr, ast.Name):
            binding = mod.imports.get(expr.id)
            if binding is not None and self.resolve_attr_chain(mod, expr) is None:
                return binding.attr_name or expr.id
            return expr.id
        if isinstance(expr, ast.Attribute):
            return expr.attr
        return None

    def _known_alias_generator(self, mod: ModuleInfo, expr: ast.expr) -> str | None:
        """Return the generator name only when it is an imported pydantic alias generator."""
        if isinstance(expr, ast.Name):
            binding = mod.imports.get(expr.id)
            if binding is None or self.resolve_attr_chain(mod, expr) is not None:
                return None
            name = binding.attr_name or expr.id
        elif isinstance(expr, ast.Attribute):
            parts = self._dotted_attr_parts(expr)
            if not parts:
                return None
            binding = mod.imports.get(parts[0])
            if binding is None or self.resolve_attr_chain(mod, expr) is not None:
                return None
            name = parts[-1]
        else:
            return None
        return name if name in _KNOWN_ALIAS_GENERATORS else None

    def model_config(self, cls_id: str) -> ModelConfig:
        """Effective `ConfigDict` for a model: the nearest MRO class that sets each key wins."""
        cached = self._model_config_cache.get(cls_id)
        if cached is not None:
            return cached
        cls = self.all_classes[cls_id]
        gen_expr: ast.expr | None = None
        gen_mod: ModuleInfo | None = None
        gen_found = False
        sbal_expr: ast.expr | None = None
        sbal_found = False
        fa_expr: ast.expr | None = None
        fa_found = False
        prefix_expr: ast.expr | None = None
        prefix_found = False
        for anc_id in cls.mro_ids:
            anc = self.all_classes.get(anc_id)
            if anc is None:
                continue
            kws = _config_kwargs(anc)
            if not gen_found and "alias_generator" in kws:
                gen_found = True
                gen_expr = kws["alias_generator"]
                gen_mod = self.modules[anc.rel_path]
            if not sbal_found and "serialize_by_alias" in kws:
                sbal_found = True
                sbal_expr = kws["serialize_by_alias"]
            if not fa_found and "from_attributes" in kws:
                fa_found = True
                fa_expr = kws["from_attributes"]
            if not prefix_found and "env_prefix" in kws:
                prefix_found = True
                prefix_expr = kws["env_prefix"]
        gen_name: str | None = None
        gen_unresolved = False
        if gen_expr is not None and not (isinstance(gen_expr, ast.Constant) and gen_expr.value is None):
            assert gen_mod is not None
            gen_name = self._known_alias_generator(gen_mod, gen_expr)
            gen_unresolved = gen_name is None
        sbal: bool | None = False
        if sbal_expr is not None:
            ok, val = _const_value(sbal_expr)
            sbal = val if ok and isinstance(val, bool) else None
        from_attributes = False
        if fa_expr is not None:
            ok_fa, val_fa = _const_value(fa_expr)
            from_attributes = ok_fa and val_fa is True
        env_prefix: str | None = None
        prefix_unresolved = False
        if prefix_expr is not None:
            ok_p, val_p = _const_value(prefix_expr)
            if ok_p and isinstance(val_p, str):
                env_prefix = val_p
            else:
                prefix_unresolved = True
        cfg = ModelConfig(
            alias_gen=gen_name,
            alias_gen_unresolved=gen_unresolved,
            serialize_by_alias=sbal,
            from_attributes=from_attributes,
            env_prefix=env_prefix,
            env_prefix_unresolved=prefix_unresolved,
        )
        self._model_config_cache[cls_id] = cfg
        return cfg

    def wire_keys_for(self, cls_id: str) -> dict[str, tuple[str, bool]]:
        """Map each effective field to `(alias wire key, unresolved)` in the context of `cls_id`."""
        cached = self._wire_key_cache.get(cls_id)
        if cached is not None:
            return cached
        cfg = self.model_config(cls_id)
        out: dict[str, tuple[str, bool]] = {}
        for fname, fmeta in self.effective_model_fields(cls_id).items():
            if fmeta.explicit_alias is not None:
                out[fname] = (fmeta.explicit_alias, False)
            elif fmeta.explicit_alias_unresolved or cfg.alias_gen_unresolved:
                out[fname] = ("*", True)
            elif cfg.alias_gen is not None:
                out[fname] = (_ALIAS_GENERATOR_FNS[cfg.alias_gen](fname), False)
            else:
                out[fname] = (fname, False)
        self._wire_key_cache[cls_id] = out
        return out

    def effective_model_fields(self, cls_id: str) -> dict[str, FieldMeta]:
        cls = self.all_classes.get(cls_id)
        if cls is None:
            return {}
        fields_map: dict[str, FieldMeta] = {}
        for ancestor_id in reversed(cls.mro_ids):
            anc = self.all_classes.get(ancestor_id)
            if anc is None:
                continue
            for fname, fmeta in anc.direct_fields.items():
                if not fmeta.is_classvar:
                    fields_map[fname] = fmeta
        return fields_map

    def lookup_class_member(self, cls_id: str, attr_name: str) -> tuple[str, str, FieldMeta | FunctionMeta] | None:
        cls = self.all_classes.get(cls_id)
        if cls is None:
            return None
        for cid in cls.mro_ids:
            c = self.all_classes.get(cid)
            if c is None:
                continue
            if attr_name in c.methods:
                fn = c.methods[attr_name]
                return ("method", fn.symbol_id, fn)
            if attr_name in c.direct_fields:
                fld = c.direct_fields[attr_name]
                return ("field", fld.symbol_id, fld)
        return None

    def _expr_dep_files(self, mod: ModuleInfo, expr: ast.expr | None) -> frozenset[str]:
        """Repo files that define the names an expression reads (routes derived contracts into them)."""
        out: set[str] = set()
        if expr is None:
            return frozenset()
        for node in ast.walk(expr):
            if isinstance(node, ast.Name):
                res = self.resolve_attr_chain(mod, node)
                if res is not None:
                    out.add(_file_of_target(res))
            elif isinstance(node, ast.Attribute):
                cls_id = self.infer_const_class(mod, node.value)
                if cls_id is not None:
                    out.add(self.all_classes[cls_id].rel_path)
                    member = self.lookup_class_member(cls_id, node.attr)
                    if member is not None:
                        out.add(_file_of_target(("symbol", member[1])))
                res_attr = self.resolve_attr_chain(mod, node)
                if res_attr is not None:
                    out.add(_file_of_target(res_attr))
        return frozenset(out)

    def _extract_settings_defaults(self) -> None:
        for cls in self.all_classes.values():
            if not cls.is_settings:
                continue
            defaults: dict[str, Any] = {}
            for anc_id in reversed(cls.mro_ids):
                anc = self.all_classes.get(anc_id)
                if anc is None:
                    continue
                for fname, fmeta in anc.direct_fields.items():
                    if fmeta.value_node is not None:
                        ok, val = _const_value(fmeta.value_node)
                        if ok:
                            defaults[fname] = val
                        elif (
                            isinstance(fmeta.value_node, ast.Call)
                            and _is_field_call_name(fmeta.value_node.func, self.modules[anc.rel_path].imports)
                        ):
                            for kw in fmeta.value_node.keywords:
                                if kw.arg == "default":
                                    ok2, val2 = _const_value(kw.value)
                                    if ok2:
                                        defaults[fname] = val2
            self.settings_defaults[cls.symbol_id] = defaults

    def eval_static_str(
        self,
        mod: ModuleInfo,
        expr: ast.expr,
        visited: set[tuple[str, str]] | None = None,
    ) -> tuple[bool, str]:
        """Evaluate literal strings, f-strings, `+` concatenation, and Settings defaults."""
        if visited is None:
            visited = set()

        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            return True, expr.value

        if isinstance(expr, ast.JoinedStr):
            parts: list[str] = []
            for val in expr.values:
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    parts.append(val.value)
                elif isinstance(val, ast.FormattedValue) and val.conversion == -1 and val.format_spec is None:
                    ok, s = self.eval_static_str(mod, val.value, visited)
                    if not ok:
                        return False, ""
                    parts.append(s)
                else:
                    return False, ""
            return True, "".join(parts)

        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
            ok_l, s_l = self.eval_static_str(mod, expr.left, visited)
            ok_r, s_r = self.eval_static_str(mod, expr.right, visited)
            if ok_l and ok_r:
                return True, s_l + s_r
            return False, ""

        if isinstance(expr, ast.Name):
            key = (mod.rel_path, expr.id)
            if key in visited:
                return False, ""
            visited.add(key)
            if expr.id in mod.const_exprs:
                return self.eval_static_str(mod, mod.const_exprs[expr.id], visited)
            res = self.resolve_attr_chain(mod, expr)
            if res is not None and res[0] == "symbol":
                sym_rel, sym_name = res[1][3:].split("#", 1)
                target_mod = self.modules.get(sym_rel)
                if target_mod is not None and sym_name in target_mod.const_exprs:
                    return self.eval_static_str(target_mod, target_mod.const_exprs[sym_name], visited)
            return False, ""

        if isinstance(expr, ast.Attribute):
            inst_cls = self.infer_const_class(mod, expr.value)
            if inst_cls is not None and inst_cls in self.settings_defaults:
                val = self.settings_defaults[inst_cls].get(expr.attr, _UNSET)
                if val is not _UNSET and isinstance(val, str):
                    return True, val
            # Check constructor kwargs on settings = Settings(API_V1_STR="/api/v1")
            val_expr = self._settings_instance_kwarg(mod, expr.value, expr.attr)
            if val_expr is not None:
                return self.eval_static_str(mod, val_expr, visited)
            # Also module.CONST
            res = self.resolve_attr_chain(mod, expr)
            if res is not None and res[0] == "symbol":
                sym_rel, sym_name = res[1][3:].split("#", 1)
                target_mod = self.modules.get(sym_rel)
                if target_mod is not None and sym_name in target_mod.const_exprs:
                    return self.eval_static_str(target_mod, target_mod.const_exprs[sym_name], visited)
        return False, ""

    def _settings_instance_kwarg(self, mod: ModuleInfo, obj_expr: ast.expr, attr_name: str) -> ast.expr | None:
        sym_ref = self.resolve_attr_chain(mod, obj_expr)
        if sym_ref is None or sym_ref[0] != "symbol":
            return None
        sym_rel, sym_name = sym_ref[1][3:].split("#", 1)
        target_mod = self.modules.get(sym_rel)
        if target_mod is None:
            return None
        rhs = target_mod.const_exprs.get(sym_name)
        if isinstance(rhs, ast.Call):
            for kw in rhs.keywords:
                if kw.arg == attr_name:
                    return kw.value
        return None

    def infer_const_class(
        self,
        mod: ModuleInfo,
        expr: ast.expr,
        visited: set[tuple[str, str]] | None = None,
    ) -> str | None:
        if visited is None:
            visited = set()
        if isinstance(expr, ast.Name):
            key = (mod.rel_path, expr.id)
            if key in visited:
                return None
            visited.add(key)
            if expr.id in mod.const_ann_exprs:
                t = self.parse_type_expr(mod, mod.const_ann_exprs[expr.id])
                if isinstance(t, ModelType):
                    return t.class_id
            if expr.id in mod.const_exprs:
                return self.infer_const_class(mod, mod.const_exprs[expr.id], visited)
            res = self.resolve_attr_chain(mod, expr)
            if res is not None and res[0] == "symbol":
                sym_rel, sym_name = res[1][3:].split("#", 1)
                target_mod = self.modules.get(sym_rel)
                if target_mod is not None and sym_name in target_mod.const_exprs:
                    return self.infer_const_class(target_mod, target_mod.const_exprs[sym_name], visited)
        elif isinstance(expr, ast.Attribute):
            res = self.resolve_attr_chain(mod, expr)
            if res is not None and res[0] == "symbol":
                sym_rel, sym_name = res[1][3:].split("#", 1)
                target_mod = self.modules.get(sym_rel)
                if target_mod is not None and sym_name in target_mod.const_exprs:
                    return self.infer_const_class(target_mod, target_mod.const_exprs[sym_name], visited)
        elif isinstance(expr, ast.Call):
            res = self.resolve_attr_chain(mod, expr.func)
            if res is not None and res[0] == "symbol" and res[1] in self.all_classes:
                return res[1]
        return None

    def parse_type_expr(
        self,
        mod: ModuleInfo,
        expr: ast.expr,
        visited: set[tuple[str, str]] | None = None,
    ) -> PyType | None:
        if visited is None:
            visited = set()
        if isinstance(expr, ast.Constant) and expr.value is None:
            return None
        if isinstance(expr, (ast.Name, ast.Attribute)):
            # `client: TestClient` / `httpx.Client` annotations type a fixture or parameter as an HTTP client.
            dotted = self.external_dotted(mod, expr)
            if dotted is not None and (
                dotted == "TestClient" or dotted.endswith(".TestClient") or dotted in _HTTP_CLIENT_CTORS
            ):
                return HttpClientType(base=None, base_unresolved=False)
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
            left = self.parse_type_expr(mod, expr.left, visited)
            right = self.parse_type_expr(mod, expr.right, visited)
            return left if left is not None else right
        if isinstance(expr, ast.Subscript):
            base_name = self._external_name_for_expr(mod, expr.value)
            inner = expr.slice
            if base_name == "Annotated":
                if isinstance(inner, ast.Tuple) and inner.elts:
                    return self.parse_type_expr(mod, inner.elts[0], visited)
                return self.parse_type_expr(mod, inner, visited)
            if base_name == "Optional":
                return self.parse_type_expr(mod, inner, visited)
            if base_name == "Union" and isinstance(inner, ast.Tuple):
                for elt in inner.elts:
                    parsed = self.parse_type_expr(mod, elt, visited)
                    if parsed is not None:
                        return parsed
                return None
            if base_name in _CONTAINER_TYPE_NAMES:
                elem_expr = inner.elts[0] if isinstance(inner, ast.Tuple) and inner.elts else inner
                elem_type = self.parse_type_expr(mod, elem_expr, visited)
                if elem_type is not None:
                    return ListType(elem_type)
                return None

        if isinstance(expr, (ast.Name, ast.Attribute)):
            res = self.resolve_attr_chain(mod, expr)
            if res is not None and res[0] == "symbol":
                sym_id = res[1]
                if sym_id in self.all_classes:
                    return ModelType(sym_id)
                sym_rel, sym_name = sym_id[3:].split("#", 1)
                key = (sym_rel, sym_name)
                if key not in visited:
                    visited.add(key)
                    target_mod = self.modules.get(sym_rel)
                    if target_mod is not None and sym_name in target_mod.const_exprs:
                        return self.parse_type_expr(target_mod, target_mod.const_exprs[sym_name], visited)
        return None

    def _collect_global_map_mutations(self) -> None:
        """Detect mutations of module-level dicts from any module in the repo."""
        for mod in self.modules.values():
            if mod.tree is None:
                continue
            for node in ast.walk(mod.tree):
                target_expr: ast.expr | None = None
                if isinstance(node, ast.Assign):
                    for t in node.targets:
                        if isinstance(t, ast.Subscript):
                            target_expr = t.value
                elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Subscript):
                    target_expr = node.target.value
                elif isinstance(node, ast.Delete):
                    for t in node.targets:
                        if isinstance(t, ast.Subscript):
                            target_expr = t.value
                elif (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr in _DICT_MUTATION_METHODS
                ):
                    target_expr = node.func.value

                if target_expr is not None:
                    res = self.resolve_attr_chain(mod, target_expr)
                    if res is not None and res[0] == "symbol":
                        sym_rel, sym_name = res[1][3:].split("#", 1)
                        self.globally_mutated_module_maps.add((sym_rel, sym_name))

    def _is_call_of_external(self, mod: ModuleInfo, expr: ast.expr, expected_name: str) -> bool:
        if not isinstance(expr, ast.Call):
            return False
        ext = self._external_name_for_expr(mod, expr.func)
        return ext == expected_name

    def _resolve_router_target(self, mod: ModuleInfo, expr: ast.expr) -> tuple[str, str] | None:
        if isinstance(expr, ast.Name):
            if (mod.rel_path, expr.id) in self.routers:
                return (mod.rel_path, expr.id)
            res = self.resolve_attr_chain(mod, expr)
            if res is not None and res[0] == "symbol":
                sym_rel, sym_name = res[1][3:].split("#", 1)
                if (sym_rel, sym_name) in self.routers:
                    return (sym_rel, sym_name)
        elif isinstance(expr, ast.Attribute):
            res = self.resolve_attr_chain(mod, expr)
            if res is not None and res[0] == "symbol":
                sym_rel, sym_name = res[1][3:].split("#", 1)
                if (sym_rel, sym_name) in self.routers:
                    return (sym_rel, sym_name)
        return None

    def _collect_fastapi_routers(self) -> None:
        for mod in self.modules.values():
            if mod.tree is None:
                continue
            for cname, rhs in mod.const_exprs.items():
                if self._is_call_of_external(mod, rhs, "APIRouter") and isinstance(rhs, ast.Call):
                    prefix_expr = rhs.args[0] if rhs.args else None
                    for kw in rhs.keywords:
                        if kw.arg == "prefix":
                            prefix_expr = kw.value
                    rnode = RouterNode(
                        rel_path=mod.rel_path,
                        var_name=cname,
                        is_app=False,
                        own_prefix_expr=prefix_expr,
                    )
                    if prefix_expr is not None:
                        ok, val = self.eval_static_str(mod, prefix_expr)
                        rnode.own_prefix = val if ok else "*"
                        rnode.own_prefix_resolved = ok
                    else:
                        rnode.own_prefix = ""
                        rnode.own_prefix_resolved = True
                    self.routers[(mod.rel_path, cname)] = rnode
                elif self._is_call_of_external(mod, rhs, "FastAPI") and isinstance(rhs, ast.Call):
                    prefix_expr = None
                    for kw in rhs.keywords:
                        if kw.arg == "root_path":
                            prefix_expr = kw.value
                    rnode = RouterNode(
                        rel_path=mod.rel_path,
                        var_name=cname,
                        is_app=True,
                        own_prefix_expr=prefix_expr,
                    )
                    if prefix_expr is not None:
                        ok, val = self.eval_static_str(mod, prefix_expr)
                        rnode.own_prefix = val if ok else "*"
                        rnode.own_prefix_resolved = ok
                    else:
                        rnode.own_prefix = ""
                        rnode.own_prefix_resolved = True
                    self.routers[(mod.rel_path, cname)] = rnode

        # Collect include_router edges across modules
        for mod in self.modules.values():
            if mod.tree is None:
                continue
            for node in ast.walk(mod.tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "include_router"
                    and node.args
                ):
                    parent_key = self._resolve_router_target(mod, node.func.value)
                    child_key = self._resolve_router_target(mod, node.args[0])
                    if parent_key is None or child_key is None:
                        self.unresolved_includes.setdefault(mod.rel_path, []).append(
                            (
                                _span_from_node(mod.rel_path, mod.line_bytes, node),
                                _truncate_detail(_expr_text(node)),
                            )
                        )
                    if parent_key is not None and child_key is not None:
                        prefix_expr = None
                        for kw in node.keywords:
                            if kw.arg == "prefix":
                                prefix_expr = kw.value
                        self.include_edges.append(
                            IncludeEdge(
                                parent=parent_key,
                                child=child_key,
                                prefix_expr=prefix_expr,
                                caller_rel_path=mod.rel_path,
                                span=_span_from_node(mod.rel_path, mod.line_bytes, node),
                            )
                        )

        # Propagate mount prefixes from root FastAPI apps (or unmounted top-level routers)
        children_set = {e.child for e in self.include_edges}
        edges_by_parent: dict[tuple[str, str], list[IncludeEdge]] = {}
        for edge in self.include_edges:
            edges_by_parent.setdefault(edge.parent, []).append(edge)

        roots = [k for k, r in self.routers.items() if r.is_app or k not in children_set]

        def propagate(
            cur_key: tuple[str, str],
            acc_prefix: str,
            acc_unresolved: bool,
            acc_files: frozenset[str],
            seen: set[tuple[str, str]],
        ) -> None:
            if cur_key in seen:
                return
            rnode = self.routers[cur_key]
            own = rnode.own_prefix or ""
            full_prefix = _join_url_paths(acc_prefix, own) if (acc_prefix or own) else ""
            if full_prefix not in rnode.mount_prefixes:
                rnode.mount_prefixes.append(full_prefix)
            if acc_unresolved or not rnode.own_prefix_resolved:
                rnode.unresolved_mount = True
            here_files = acc_files | {rnode.rel_path} | self._expr_dep_files(
                self.modules[rnode.rel_path], rnode.own_prefix_expr
            )
            rnode.dep_files.update(here_files)
            next_seen = seen | {cur_key}
            for edge in edges_by_parent.get(cur_key, ()):
                edge_mod = self.modules[edge.caller_rel_path]
                edge_prefix = ""
                edge_unresolved = False
                if edge.prefix_expr is not None:
                    ok, val = self.eval_static_str(edge_mod, edge.prefix_expr)
                    if ok:
                        edge_prefix = val
                    else:
                        edge_prefix = "*"
                        edge_unresolved = True
                        # The include's own file can't say which paths it mounts: a scoped uncertainty there, so a
                        # route copy that vanishes from it is uncertain, not a removal (re-review N-a, 2026-12-18).
                        # Also in the files the prefix expression reads (config.py for `settings.X`): the route
                        # copies live there too, and an edit there alone can make the prefix unreadable.
                        entry = (edge.span, _truncate_detail("include_router prefix is not a literal: "
                                                             + _expr_text(edge.prefix_expr)))
                        for unreadable_in in {edge.caller_rel_path} | self._expr_dep_files(edge_mod,
                                                                                            edge.prefix_expr):
                            bucket = self.unresolved_includes.setdefault(unreadable_in, [])
                            if entry not in bucket:
                                bucket.append(entry)
                next_prefix = _join_url_paths(full_prefix, edge_prefix) if (full_prefix or edge_prefix) else ""
                child_unresolved = acc_unresolved or not rnode.own_prefix_resolved or edge_unresolved
                edge_files = (
                    here_files
                    | {edge.caller_rel_path}
                    | self._expr_dep_files(edge_mod, edge.prefix_expr)
                )
                propagate(edge.child, next_prefix, child_unresolved, frozenset(edge_files), next_seen)

        for root_key in roots:
            propagate(root_key, "", False, frozenset(), set())

        for rnode in self.routers.values():
            if not rnode.mount_prefixes:
                rnode.mount_prefixes.append(rnode.own_prefix or "")


_FIELD_RECORD_DECORATORS = frozenset({"dataclass", "define", "frozen", "mutable"})
_FIELD_RECORD_DOTTED = frozenset({"attr.s", "attrs.define", "attrs.frozen", "attrs.mutable"})


def _is_field_record_decorator(dec: ast.expr) -> bool:
    """`@dataclass`, `@dataclass(...)`, `@attr.s`, `@attrs.define` and friends generate a field-based __init__."""
    target = dec.func if isinstance(dec, ast.Call) else dec
    text = _expr_text(target)
    return text.rsplit(".", 1)[-1] in _FIELD_RECORD_DECORATORS or text in _FIELD_RECORD_DOTTED


def _is_str_literal(node: ast.expr) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _dict_mode_suffixes(by_alias: bool | None) -> tuple[str, ...]:
    """Key modes a model-dict read may address; an unknown `by_alias` reads both."""
    if by_alias is True:
        return ("@alias",)
    if by_alias is False:
        return ("@python",)
    return ("@alias", "@python")


def _file_of_target(target: tuple[str, str]) -> str:
    kind, value = target
    if kind == "symbol":
        return value[3:].split("#", 1)[0]
    return value


def _build_route_records_for(index: _RepoIndex) -> list[RouteRecord]:
    records: list[RouteRecord] = []
    for mod in index.modules.values():
        if mod.tree is None:
            continue
        for fn in mod.functions.values():
            for target_obj, verb, path_expr, dec_node in fn.decorator_routes:
                dec_span = _span_from_node(mod.rel_path, mod.line_bytes, dec_node)
                contributors = {mod.rel_path} | index._expr_dep_files(mod, path_expr)
                router_key = index._resolve_router_target(mod, target_obj)
                prefixes: list[str] = [""]
                unresolved = False
                if router_key is not None and router_key in index.routers:
                    rnode = index.routers[router_key]
                    prefixes = rnode.mount_prefixes or [""]
                    unresolved = rnode.unresolved_mount
                    contributors |= rnode.dep_files
                ok_path, path_val = index.eval_static_str(mod, path_expr)
                if not ok_path:
                    path_val = "*"
                    unresolved = True
                full_paths: list[str] = []
                for pref in prefixes:
                    full = _join_url_paths(pref, path_val)
                    if full not in full_paths:
                        full_paths.append(full)
                records.append(
                    RouteRecord(
                        rel_path=mod.rel_path,
                        fn_symbol_id=fn.symbol_id,
                        span=dec_span,
                        verb=verb,
                        full_paths=tuple(full_paths),
                        unresolved=unresolved,
                        contributors=frozenset(contributors),
                        detail=_truncate_detail(_expr_text(dec_node)),
                    )
                )
    return records


def _classify_dict_maps(
    scope_stmts: Sequence[ast.stmt],
    mod: ModuleInfo,
    index: _RepoIndex,
    outer_env: dict[str, PyType],
    *,
    is_module_scope: bool,
) -> dict[str, PyType]:
    """Identify closed literal callable dict maps vs mutated/open callable maps in a scope."""
    assigns: dict[str, list[ast.Dict]] = {}
    name_assign_counts: dict[str, int] = {}
    mutated_names: set[str] = set()
    escaped_names: set[str] = set()

    def scan_stmt(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not is_module_scope:
            return
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    name_assign_counts[t.id] = name_assign_counts.get(t.id, 0) + 1
                    if isinstance(node.value, ast.Dict):
                        assigns.setdefault(t.id, []).append(node.value)
                elif isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
                    mutated_names.add(t.value.id)
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name):
                name_assign_counts[node.target.id] = name_assign_counts.get(node.target.id, 0) + 1
                if isinstance(node.value, ast.Dict):
                    assigns.setdefault(node.target.id, []).append(node.value)
            elif isinstance(node.target, ast.Subscript) and isinstance(node.target.value, ast.Name):
                mutated_names.add(node.target.value.id)
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Name):
                mutated_names.add(node.target.id)
            elif isinstance(node.target, ast.Subscript) and isinstance(node.target.value, ast.Name):
                mutated_names.add(node.target.value.id)
        elif isinstance(node, ast.Delete):
            for t in node.targets:
                if isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
                    mutated_names.add(t.value.id)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for n in node.names:
                mutated_names.add(n)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.attr in _DICT_MUTATION_METHODS:
                    mutated_names.add(node.func.value.id)
            for arg in node.args:
                if isinstance(arg, ast.Name):
                    escaped_names.add(arg.id)
                elif isinstance(arg, ast.Starred) and isinstance(arg.value, ast.Name):
                    escaped_names.add(arg.value.id)
            for kw in node.keywords:
                if isinstance(kw.value, ast.Name):
                    escaped_names.add(kw.value.id)
        elif isinstance(node, ast.Return) and isinstance(node.value, ast.Name):
            escaped_names.add(node.value.id)

        for child in ast.iter_child_nodes(node):
            if is_module_scope or not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                scan_stmt(child)

    for s in scope_stmts:
        scan_stmt(s)

    # Any load of a dict-literal name other than `name[...]` or a read-only accessor escapes
    # (aliasing, call arguments, containers, returns): treat the map as open.
    candidates = set(assigns.keys())
    if candidates:
        parents: dict[int, ast.AST] = {}
        for root_stmt in scope_stmts:
            for parent_node in ast.walk(root_stmt):
                for child in ast.iter_child_nodes(parent_node):
                    parents[id(child)] = parent_node
        for root_stmt in scope_stmts:
            for node in ast.walk(root_stmt):
                if not (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)):
                    continue
                if node.id not in candidates:
                    continue
                parent = parents.get(id(node))
                safe = (isinstance(parent, ast.Subscript) and parent.value is node) or (
                    isinstance(parent, ast.Attribute)
                    and parent.value is node
                    and parent.attr in ("get", "keys", "items", "values")
                )
                if not safe:
                    escaped_names.add(node.id)

    if is_module_scope:
        for rel_m, name_m in index.globally_mutated_module_maps:
            if rel_m == mod.rel_path:
                mutated_names.add(name_m)

    result: dict[str, PyType] = {}
    for name, dicts in assigns.items():
        if len(dicts) != 1 or name_assign_counts.get(name, 0) != 1:
            if dicts:
                mutated_names.add(name)
        dict_node = dicts[0]
        if not dict_node.keys:
            continue

        resolved_entries: list[tuple[Any, str]] = []
        target_files: set[str] = set()
        all_keys_literal = True
        all_vals_resolved = True
        saw_any_callable = False

        for k_node, v_node in zip(dict_node.keys, dict_node.values, strict=True):
            if k_node is None:
                all_keys_literal = False
                continue
            ok_k, k_val = _const_value(k_node)
            if not ok_k:
                all_keys_literal = False
            res = index.resolve_attr_chain(mod, v_node)
            if res is not None and res[0] == "symbol" and res[1] in index.all_functions:
                saw_any_callable = True
                fn_id = res[1]
                resolved_entries.append((k_val, fn_id))
                target_files.add(index.all_functions[fn_id].rel_path)
            elif isinstance(v_node, ast.Name) and isinstance(outer_env.get(v_node.id), CallableType):
                saw_any_callable = True
                ct = cast(CallableType, outer_env[v_node.id])
                resolved_entries.append((k_val, ct.symbol_id))
                if ct.symbol_id in index.all_functions:
                    target_files.add(index.all_functions[ct.symbol_id].rel_path)
            else:
                all_vals_resolved = False

        if not saw_any_callable:
            continue

        is_closed = (
            all_keys_literal
            and all_vals_resolved
            and name not in mutated_names
            and name not in escaped_names
        )
        if is_closed:
            result[name] = ClosedCallableMapType(
                name=name,
                entries=tuple(resolved_entries),
                target_files=frozenset(target_files),
            )
        else:
            result[name] = MutatedCallableMapType(
                name=name,
                target_files=frozenset(target_files) if target_files else frozenset({mod.rel_path}),
            )

    return result


def _internal_error_facts(mod: ModuleInfo, exc: Exception) -> FileFacts:
    """Facts for a file whose extraction raised: no symbols, refs, or contracts, one scoped uncertainty."""
    span = Span(file=mod.rel_path, line=1, col=1, end_line=1, end_col=1)
    digest = sha(enc("unc/py-internal", mod.rel_path, type(exc).__name__)).split(":", 1)[1][:16]
    return FileFacts(
        path=mod.rel_path,
        blob_sha=sha(mod.raw_bytes),
        symbols=(),
        references=(),
        contracts=(),
        uncertainties=(
            Uncertainty(
                id=f"unc:{digest}",
                scope_file=mod.rel_path,
                scope_symbol=None,
                kind="internal_extract_error",
                detail=_truncate_detail(f"{type(exc).__name__}: {exc}"),
                span=span,
            ),
        ),
    )


def _span_order(span: Span) -> tuple[int, int, int, int]:
    return (span.line, span.col, span.end_line, span.end_col)


def _ref_sort_key(ref: Reference) -> tuple[Any, ...]:
    return (*_span_order(ref.span), ref.kind, ref.source_id, ref.target_id or "", ref.detail)


def _contract_sort_key(ctr: Contract) -> tuple[Any, ...]:
    return (*_span_order(ctr.span), ctr.kind, ctr.owner_id, ctr.key_parts, ctr.mode, ctr.has_fallback)


def _uncertainty_sort_key(unc: Uncertainty) -> tuple[Any, ...]:
    return (*_span_order(unc.span), unc.kind, unc.scope_symbol or "", unc.detail)


class _FileExtractor:
    """Walks a single parsed module AST to emit `Reference`, `Contract`, and `Uncertainty` facts."""

    def __init__(self, mod: ModuleInfo, index: _RepoIndex) -> None:
        self.mod = mod
        self.index = index
        self._fn_by_node: dict[int, FunctionMeta] = {id(fm.node): fm for fm in mod.functions.values()}
        self._cls_by_node: dict[int, ClassMeta] = {id(cm.node): cm for cm in mod.classes.values()}
        self.references: list[Reference] = []
        self.contracts: list[Contract] = []
        self.uncertainties: list[Uncertainty] = []
        self._unc_keys: set[tuple[str, str | None, str, str, int, int]] = set()
        self._ctr_keys: set[tuple[str, str, tuple[str, ...], str, bool, str, int, int]] = set()
        self._module_source_id = f"py:{mod.rel_path}#<module>"
        self._current_cls_id: str | None = None
        self._unresolved_attr_seen: set[str] = set()
        self._decorator_depth = 0
        # Locals of the function being walked that are bound exactly once (`_single_bound_locals`), and every name
        # it or an enclosing function binds: such a name is never the module's constant of that name.
        self._local_values: Mapping[str, ast.expr] = {}
        self._local_names: Set[str] = index.module_rebound(mod)

    def extract(self) -> FileFacts:
        blob_sha = sha(self.mod.raw_bytes)
        if self.mod.syntax_uncertainty is not None:
            return FileFacts(
                path=self.mod.rel_path,
                blob_sha=blob_sha,
                symbols=(),
                references=(),
                contracts=(),
                uncertainties=(self.mod.syntax_uncertainty,),
            )

        assert self.mod.tree is not None
        self._emit_model_contracts()
        self._emit_route_contracts()
        for span, detail in self.index.unresolved_includes.get(self.mod.rel_path, []):
            self._add_uncertainty(
                scope_file=self.mod.rel_path,
                scope_symbol=None,
                kind="unresolved_include_router",
                detail=detail,
                span=span,
            )

        self._emit_unresolved_local_imports()
        for line, col, target_rel in self.index.unmapped_sites_for(self.mod.rel_path):
            self._add_uncertainty(
                scope_file=self.mod.rel_path,
                scope_symbol=f"py:{target_rel}#*",
                kind="unmapped_pyright_target",
                detail=target_rel,
                span=Span(file=self.mod.rel_path, line=line, col=col + 1, end_line=line, end_col=col + 1),
            )
        mod_env = self._build_module_env(self.mod.tree)
        self._walk_stmts(
            self.mod.tree.body,
            source_id=self._module_source_id,
            env=mod_env,
            owner_cls_id=None,
            catches_key_error=False,
        )

        return FileFacts(
            path=self.mod.rel_path,
            blob_sha=blob_sha,
            symbols=tuple(sorted(self.mod.symbols, key=lambda sym: sym.id)),
            references=tuple(sorted(self.references, key=_ref_sort_key)),
            contracts=tuple(sorted(self.contracts, key=_contract_sort_key)),
            uncertainties=tuple(sorted(self.uncertainties, key=_uncertainty_sort_key)),
        )

    def _add_contract(
        self,
        *,
        kind: Literal["query_key", "route", "env", "wire_field", "db_column"],
        owner_id: str,
        key_parts: tuple[str, ...],
        mode: ContractMode,
        span: Span,
        has_fallback: bool,
        handlers: tuple[str, ...] = (),
    ) -> None:
        dedup = (kind, owner_id, key_parts, mode, has_fallback, span.file, span.line, span.col)
        if dedup in self._ctr_keys:
            return
        self._ctr_keys.add(dedup)
        digest = sha(
            enc(
                "ctr/py",
                self.mod.rel_path,
                str(span.line),
                str(span.col),
                kind,
                owner_id,
                mode,
                str(has_fallback),
                *key_parts,
            )
        ).split(":", 1)[1][:16]
        self.contracts.append(
            Contract(
                id=f"ctr:{digest}",
                kind=kind,
                owner_id=owner_id,
                key_parts=key_parts,
                mode=mode,
                span=span,
                has_fallback=has_fallback,
                handlers=handlers,
            )
        )

    def _add_uncertainty(
        self,
        *,
        scope_file: str,
        scope_symbol: str | None,
        kind: str,
        detail: str,
        span: Span,
    ) -> None:
        dedup = (scope_file, scope_symbol, kind, detail, span.line, span.col)
        if dedup in self._unc_keys:
            return
        self._unc_keys.add(dedup)
        digest = sha(
            enc(
                "unc/py",
                self.mod.rel_path,
                scope_file,
                scope_symbol or "",
                str(span.line),
                str(span.col),
                kind,
                detail,
            )
        ).split(":", 1)[1][:16]
        self.uncertainties.append(
            Uncertainty(
                id=f"unc:{digest}",
                scope_file=scope_file,
                scope_symbol=scope_symbol,
                kind=kind,
                detail=detail,
                span=span,
            )
        )

    def _emit_unresolved_local_imports(self) -> None:
        """An import that looks project-local but Pyright cannot resolve fails closed, scoped to this file."""
        for binding in self.mod.imports.values():
            if binding.external_module.startswith(".") or binding.external_module == "":
                continue
            top = binding.external_module.split(".", 1)[0]
            if top not in self.index.local_top_names:
                continue
            if self.index.resolve_binding(self.mod, binding) is not None:
                continue
            self._add_uncertainty(
                scope_file=self.mod.rel_path,
                scope_symbol=None,
                kind="unresolved_local_import",
                detail=f"import {binding.external_module} is project-local but Pyright does not resolve it",
                span=Span(
                    file=self.mod.rel_path,
                    line=binding.lineno,
                    col=_col_1based(self.mod.line_bytes[binding.lineno - 1], binding.col_offset),
                    end_line=binding.lineno,
                    end_col=_col_1based(self.mod.line_bytes[binding.lineno - 1], binding.col_offset),
                ),
            )

    def _emit_model_contracts(self) -> None:
        # A model's wire keys are shaped by its own file and by every ancestor's file (inherited
        # fields and aliases), so the derived contracts are emitted into each contributing file.
        own_class_ids = set(self.mod.classes.keys())
        for cls in self.index.all_classes.values():
            if not cls.is_pydantic:
                continue
            if not any(anc in own_class_ids for anc in cls.mro_ids):
                continue
            eff_fields = self.index.effective_model_fields(cls.symbol_id)
            wire_keys = self.index.wire_keys_for(cls.symbol_id)
            any_unresolved = False
            for fname, fmeta in eff_fields.items():
                alias_key, unresolved = wire_keys[fname]
                any_unresolved = any_unresolved or unresolved
                if cls.is_settings and cls.rel_path == self.mod.rel_path:
                    # pydantic-settings reads each field from `env_prefix` + the upper-cased field name.
                    cfg = self.index.model_config(cls.symbol_id)
                    if cfg.env_prefix_unresolved:
                        self._add_uncertainty(
                            scope_file=cls.rel_path,
                            scope_symbol=cls.symbol_id,
                            kind="unresolved_env_prefix",
                            detail="env_prefix is not a literal; env keys are opaque",
                            span=_span_from_node(self.mod.rel_path, self.mod.line_bytes, cls.node),
                        )
                    else:
                        self._add_contract(
                            kind="env",
                            owner_id="env",
                            key_parts=(f"{cfg.env_prefix or ''}{fname}".upper(),),
                            mode="define",
                            span=fmeta.span,
                            has_fallback=False,
                        )
                self._add_contract(
                    kind="wire_field",
                    owner_id=f"{cls.symbol_id}@alias",
                    key_parts=(alias_key,),
                    mode="define",
                    span=fmeta.span,
                    has_fallback=False,
                )
                self._add_contract(
                    kind="wire_field",
                    owner_id=f"{cls.symbol_id}@python",
                    key_parts=(fname,),
                    mode="define",
                    span=fmeta.span,
                    has_fallback=False,
                )
            if any_unresolved and cls.rel_path == self.mod.rel_path:
                self._add_uncertainty(
                    scope_file=cls.rel_path,
                    scope_symbol=cls.symbol_id,
                    kind="unresolved_alias",
                    detail="alias_generator or alias is not a known literal; wire keys are opaque",
                    span=_span_from_node(self.mod.rel_path, self.mod.line_bytes, cls.node),
                )

    def _emit_route_contracts(self) -> None:
        for rec in self.index.route_records:
            if self.mod.rel_path not in rec.contributors:
                continue
            for full_path in rec.full_paths:
                self._add_contract(
                    kind="route",
                    owner_id="http:app",
                    key_parts=_route_key_parts(rec.verb, full_path),
                    mode="define",
                    span=rec.span,
                    has_fallback=False,
                    handlers=(rec.fn_symbol_id,),  # the decorated function answers the route
                )
            if rec.unresolved and rec.rel_path == self.mod.rel_path:
                self._add_uncertainty(
                    scope_file=self.mod.rel_path,
                    scope_symbol=rec.fn_symbol_id,
                    kind="dynamic_route",
                    detail=rec.detail,
                    span=rec.span,
                )

    def _build_module_env(self, tree: ast.Module) -> dict[str, PyType]:
        env: dict[str, PyType] = {}
        for local_name, binding in self.mod.imports.items():
            res = self.index.resolve_binding(self.mod, binding)
            if res is None:
                continue
            if res[0] == "module":
                env[local_name] = ModuleRefType(res[1])
            else:
                cands = self.index.same_name_declarations(res[1])
                if len(cands) > 1:
                    env[local_name] = CandidateCallableType(cands)
                    continue
                t = self._type_for_symbol(res[1])
                if t is not None:
                    env[local_name] = t
        for name, sym_id in self.mod.symbol_by_name.items():
            cands = self.index.same_name_declarations(sym_id)
            if len(cands) > 1:
                env[name] = CandidateCallableType(cands)
                continue
            t = self._type_for_symbol(sym_id)
            if t is not None:
                env[name] = t
        for cname, ann_expr in self.mod.const_ann_exprs.items():
            parsed = self.index.parse_type_expr(self.mod, ann_expr)
            if parsed is not None:
                env[cname] = parsed
        for cname, val_expr in self.mod.const_exprs.items():
            if cname not in env:
                inferred = self._infer_expr_type(val_expr, env)
                if inferred is not None:
                    env[cname] = inferred
        dict_maps = _classify_dict_maps(tree.body, self.mod, self.index, env, is_module_scope=True)
        env.update(dict_maps)
        return env

    def _type_for_symbol(self, sym_id: str) -> PyType | None:
        if sym_id in self.index.all_functions:
            return CallableType(sym_id)
        if sym_id in self.index.all_classes:
            return ClassRefType(sym_id)
        sym_rel, sym_name = sym_id[3:].split("#", 1)
        if (sym_rel, sym_name) in self.index.routers:
            rnode = self.index.routers[(sym_rel, sym_name)]
            return AppType(sym_rel, sym_name) if rnode.is_app else RouterType(sym_rel, sym_name)
        target_mod = self.index.modules.get(sym_rel)
        if target_mod is not None:
            if sym_name in target_mod.const_ann_exprs:
                t = self.index.parse_type_expr(target_mod, target_mod.const_ann_exprs[sym_name])
                if t is not None:
                    return t
            rhs = target_mod.const_exprs.get(sym_name)
            if isinstance(rhs, ast.Call):
                http_t = self.index.http_client_ctor(target_mod, rhs)
                if http_t is not None:
                    return http_t
            # Only a real module-level right-hand side; a synthetic Name has no position for Pyright.
            rhs_expr = target_mod.const_exprs.get(sym_name)
            if rhs_expr is not None:
                cls_id = self.index.infer_const_class(target_mod, rhs_expr)
                if cls_id is not None:
                    return ModelType(cls_id)
        return None

    def _wrap_model_dict(self, py_type: PyType | None, *, by_alias: bool | None) -> PyType | None:
        if isinstance(py_type, ModelType):
            return ModelDictType(py_type.class_id, by_alias=by_alias)
        if isinstance(py_type, ListType):
            inner = self._wrap_model_dict(py_type.elem, by_alias=by_alias)
            return ListType(inner) if inner is not None else None
        return py_type

    def _function_return_type(self, fn_id: str) -> PyType | None:
        fn = self.index.all_functions.get(fn_id)
        if fn is None:
            return None
        fn_mod = self.index.modules[fn.rel_path]
        if fn.response_model_expr is not None:
            t = self.index.parse_type_expr(fn_mod, fn.response_model_expr)
            if t is not None:
                return t
        if fn.return_annotation is not None:
            t = self.index.parse_type_expr(fn_mod, fn.return_annotation)
            if t is not None:
                return t
        return None

    def _bind_call_args(
        self,
        call: ast.Call,
        fn_meta: FunctionMeta,
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        explicit: list[str] = []
        explicit_set: set[str] = set()
        saw_starred = False

        for idx, arg in enumerate(call.args):
            if isinstance(arg, ast.Starred):
                saw_starred = True
                break
            if idx < len(fn_meta.positional_params):
                pname = fn_meta.positional_params[idx]
                if pname not in explicit_set:
                    explicit.append(pname)
                    explicit_set.add(pname)

        saw_kw_splat = False
        for kw in call.keywords:
            if kw.arg is None:
                saw_kw_splat = True
            else:
                if kw.arg not in explicit_set:
                    explicit.append(kw.arg)
                    explicit_set.add(kw.arg)

        all_params_ordered = [*fn_meta.positional_params, *fn_meta.kwonly_params]
        defaulted: list[str] = []
        for pname in all_params_ordered:
            if pname in fn_meta.defaults_set and pname not in explicit_set:
                defaulted.append(pname)

        # Even if *args / **kwargs splat was passed, unproved defaults remain in defaulted_args
        _ = (saw_starred, saw_kw_splat)
        return tuple(explicit), tuple(defaulted)

    def _emit_type_refs_from_expr(self, expr: ast.expr, source_id: str) -> None:
        for node in ast.walk(expr):
            if isinstance(node, (ast.Name, ast.Attribute)):
                res = self.index.resolve_attr_chain(self.mod, node)
                if res is not None and res[0] == "symbol":
                    sym_id = res[1]
                    if sym_id in self.index.all_classes:
                        self.references.append(
                            Reference(
                                source_id=source_id,
                                target_id=sym_id,
                                kind="type_ref",
                                span=_span_from_node(self.mod.rel_path, self.mod.line_bytes, node),
                                explicit_args=(),
                                defaulted_args=(),
                                confidence="exact",
                                scope=self.index.all_classes[sym_id].rel_path,
                                detail=_truncate_detail(_expr_text(node)),
                            )
                        )

    def _member_type(self, class_id: str, attr_name: str) -> PyType | None:
        member = self.index.lookup_class_member(class_id, attr_name)
        if member is None:
            return None
        kind, mem_id, meta = member
        if kind == "method":
            return CallableType(mem_id, bound_class_id=class_id)
        assert isinstance(meta, FieldMeta)
        fld_mod = self.index.modules[meta.rel_path]
        return self.index.parse_type_expr(fld_mod, meta.annotation)

    def _infer_expr_type(self, expr: ast.expr, env: dict[str, PyType]) -> PyType | None:
        if isinstance(expr, ast.Name):
            if expr.id in env:
                return env[expr.id]
            res = self.index.resolve_attr_chain(self.mod, expr)
            if res is not None:
                if res[0] == "module":
                    return ModuleRefType(res[1])
                return self._type_for_symbol(res[1])
            return None

        if isinstance(expr, ast.Attribute):
            recv_t = self._infer_expr_type(expr.value, env)
            if isinstance(recv_t, ModuleRefType):
                mod_res = self.index.resolve_attr_chain(self.mod, expr)
                if mod_res is not None and mod_res[1] is not None:
                    if mod_res[0] == "module":
                        return ModuleRefType(mod_res[1])
                    return self._type_for_symbol(mod_res[1])
            elif isinstance(recv_t, (ModelType, ClassRefType)):
                return self._member_type(recv_t.class_id, expr.attr)
            return None

        if isinstance(expr, ast.Call):
            http_t = self.index.http_client_ctor(self.mod, expr, self._local_values, self._local_names)
            if http_t is not None:
                return http_t
            if isinstance(expr.func, ast.Name) and expr.func.id == "getattr" and len(expr.args) >= 2:
                obj_t = self._infer_expr_type(expr.args[0], env)
                ok_attr, attr_name = _const_value(expr.args[1])
                if ok_attr and isinstance(attr_name, str):
                    if isinstance(obj_t, ModuleRefType):
                        # A literal attribute string has no token for Pyright: only own declarations count.
                        own_mod = self.index.modules.get(obj_t.rel_path)
                        own_sym = own_mod.symbol_by_name.get(attr_name) if own_mod is not None else None
                        if own_sym is not None:
                            return self._type_for_symbol(own_sym)
                    elif isinstance(obj_t, ModelType):
                        member = self.index.lookup_class_member(obj_t.class_id, attr_name)
                        if member is not None and member[0] == "field":
                            meta = cast(FieldMeta, member[2])
                            return self.index.parse_type_expr(self.index.modules[meta.rel_path], meta.annotation)
                    return None
                scope_file = self._scope_file_for_expr(expr.args[0], env)
                return DynamicCallValueType(
                    scope_file=scope_file,
                    scope_symbol=f"py:{scope_file}#*",
                    detail=_truncate_detail(_expr_text(expr)),
                )

            if (
                isinstance(expr.func, ast.Name)
                and expr.func.id == "super"
                and not expr.args
                and self._current_cls_id is not None
            ):
                cls_meta = self.index.all_classes.get(self._current_cls_id)
                if cls_meta is not None and len(cls_meta.mro_ids) > 1:
                    return ModelType(cls_meta.mro_ids[1])

            if isinstance(expr.func, ast.Attribute):
                recv_t = self._infer_expr_type(expr.func.value, env)
                if isinstance(recv_t, ModelType) and expr.func.attr in ("model_dump", "dict"):
                    by_alias: bool | None = self.index.model_config(recv_t.class_id).serialize_by_alias
                    for kw in expr.keywords:
                        if kw.arg == "by_alias":
                            ok_b, val_b = _const_value(kw.value)
                            by_alias = val_b if ok_b and isinstance(val_b, bool) else None
                    return ModelDictType(recv_t.class_id, by_alias=by_alias)
                if isinstance(recv_t, ClassRefType) and expr.func.attr == "model_validate":
                    return ModelType(recv_t.class_id)
                if isinstance(recv_t, ModelDictType) and expr.func.attr == "get" and expr.args:
                    ok_k, k_val = _const_value(expr.args[0])
                    if ok_k and isinstance(k_val, str):
                        return self._model_dict_field_type(recv_t, k_val)
                if isinstance(recv_t, ClosedCallableMapType) and expr.func.attr == "get" and expr.args:
                    ok_k, k_val = _const_value(expr.args[0])
                    if ok_k:
                        for ek, target_id in recv_t.entries:
                            if ek == k_val:
                                return CallableType(target_id)
                    return recv_t

            callee_t = self._infer_expr_type(expr.func, env)
            if isinstance(callee_t, CallableType):
                return self._function_return_type(callee_t.symbol_id)
            if isinstance(callee_t, ClassRefType):
                return ModelType(callee_t.class_id)
            if isinstance(callee_t, ClosedCallableMapType):
                ret_types = [self._function_return_type(tid) for _, tid in callee_t.entries]
                non_none = [rt for rt in ret_types if rt is not None]
                return non_none[0] if non_none else None
            return None

        if isinstance(expr, ast.Subscript):
            val_t = self._infer_expr_type(expr.value, env)
            if isinstance(val_t, ClosedCallableMapType):
                ok_k, k_val = _const_value(expr.slice)
                if ok_k:
                    for ek, target_id in val_t.entries:
                        if ek == k_val:
                            return CallableType(target_id)
                    return DynamicCallValueType(
                        scope_file=next(iter(sorted(val_t.target_files)), self.mod.rel_path),
                        scope_symbol=f"py:{next(iter(sorted(val_t.target_files)), self.mod.rel_path)}#*",
                        detail=_truncate_detail(_expr_text(expr)),
                    )
                return val_t
            if isinstance(val_t, MutatedCallableMapType):
                s_file = next(iter(sorted(val_t.target_files)), self.mod.rel_path)
                return DynamicCallValueType(
                    scope_file=s_file,
                    scope_symbol=f"py:{s_file}#*",
                    detail=_truncate_detail(_expr_text(expr)),
                )
            if isinstance(val_t, ModelDictType):
                ok_k, k_val = _const_value(expr.slice)
                if ok_k and isinstance(k_val, str):
                    return self._model_dict_field_type(val_t, k_val)
                return None
            if isinstance(val_t, ListType):
                return val_t.elem
            return None

        if isinstance(expr, ast.List) and expr.elts:
            first_t = self._infer_expr_type(expr.elts[0], env)
            return ListType(first_t) if first_t is not None else None

        if isinstance(expr, ast.ListComp):
            comp_env = dict(env)
            for gen in expr.generators:
                iter_t = self._infer_expr_type(gen.iter, comp_env)
                if isinstance(iter_t, ListType) and isinstance(gen.target, ast.Name):
                    comp_env[gen.target.id] = iter_t.elem
            elt_t = self._infer_expr_type(expr.elt, comp_env)
            return ListType(elt_t) if elt_t is not None else None

        if isinstance(expr, ast.BoolOp) and expr.values:
            return self._infer_expr_type(expr.values[0], env)
        if isinstance(expr, ast.IfExp):
            return self._infer_expr_type(expr.body, env) or self._infer_expr_type(expr.orelse, env)
        if isinstance(expr, ast.Await):
            return self._infer_expr_type(expr.value, env)
        return None

    def _model_dict_field_type(self, dict_t: ModelDictType, key: str) -> PyType | None:
        wire_keys = self.index.wire_keys_for(dict_t.class_id)
        for fname, fmeta in self.index.effective_model_fields(dict_t.class_id).items():
            alias_key = wire_keys[fname][0]
            matches = {
                True: alias_key == key,
                False: fname == key,
                None: alias_key == key or fname == key,
            }[dict_t.by_alias]
            if matches:
                fld_mod = self.index.modules[fmeta.rel_path]
                raw_t = self.index.parse_type_expr(fld_mod, fmeta.annotation)
                return self._wrap_model_dict(raw_t, by_alias=dict_t.by_alias)
        return None

    def _scope_file_for_expr(self, expr: ast.expr, env: dict[str, PyType]) -> str:
        t = self._infer_expr_type(expr, env)
        if isinstance(t, ModuleRefType):
            return t.rel_path
        if isinstance(t, (ModelType, ClassRefType, ModelDictType)):
            cls = self.index.all_classes.get(t.class_id)
            if cls is not None:
                return cls.rel_path
        if isinstance(t, CallableType) and t.symbol_id in self.index.all_functions:
            return self.index.all_functions[t.symbol_id].rel_path
        return self.mod.rel_path

    def _walk_stmts(
        self,
        stmts: Sequence[ast.stmt],
        *,
        source_id: str,
        env: dict[str, PyType],
        owner_cls_id: str | None,
        catches_key_error: bool,
    ) -> None:
        for stmt in stmts:
            self._walk_stmt(
                stmt,
                source_id=source_id,
                env=env,
                owner_cls_id=owner_cls_id,
                catches_key_error=catches_key_error,
            )

    def _bind_target_type(self, target: ast.expr, val_t: PyType | None, env: dict[str, PyType]) -> None:
        if isinstance(target, ast.Name):
            if val_t is not None:
                env[target.id] = val_t
            else:
                env.pop(target.id, None)

    def _walk_function(
        self,
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        outer_env: dict[str, PyType],
        owner_cls_id: str | None,
    ) -> None:
        # Look up Symbol ID matching collect_module_declarations
        fn_meta = self._fn_by_node.get(id(fn_node))
        if fn_meta is None:
            return

        fn_env = dict(outer_env)
        args = fn_node.args
        all_args = [*args.posonlyargs, *args.args, *args.kwonlyargs]
        for idx, arg in enumerate(all_args):
            if idx == 0 and fn_meta.is_method and not fn_meta.is_staticmethod and owner_cls_id is not None:
                if arg.arg == "cls" or fn_meta.is_classmethod:
                    fn_env[arg.arg] = ClassRefType(owner_cls_id)
                else:
                    fn_env[arg.arg] = ModelType(owner_cls_id)
            if arg.annotation is not None:
                self._emit_type_refs_from_expr(arg.annotation, fn_meta.symbol_id)
                parsed = self.index.parse_type_expr(self.mod, arg.annotation)
                if parsed is not None:
                    fn_env[arg.arg] = parsed

        if fn_node.returns is not None:
            self._emit_type_refs_from_expr(fn_node.returns, fn_meta.symbol_id)
        if fn_meta.response_model_expr is not None:
            self._emit_type_refs_from_expr(fn_meta.response_model_expr, fn_meta.symbol_id)

        for arg in all_args:
            if arg.annotation is not None:
                for node in ast.walk(arg.annotation):
                    if isinstance(node, ast.Call):
                        self._note_framework_registrations(node, fn_meta.symbol_id, outer_env)
                self._note_request_model_use(arg, fn_meta.symbol_id, args, outer_env)
            self._note_dependency_param(arg, _param_default_exprs_for(args).get(arg.arg), fn_meta.symbol_id)

        for dec in fn_node.decorator_list:
            if isinstance(dec, ast.Call) and _decorator_name(dec) == "on_event":
                self.references.append(
                    Reference(
                        source_id=self._module_source_id,
                        target_id=fn_meta.symbol_id,
                        kind="call",
                        span=_span_from_node(self.mod.rel_path, self.mod.line_bytes, dec),
                        explicit_args=(),
                        defaulted_args=(),
                        confidence="exact",
                        scope=self.mod.rel_path,
                        detail=_truncate_detail(_expr_text(dec)),
                    )
                )
            self._walk_decorator(dec, source_id=fn_meta.symbol_id, env=outer_env)
        for default in (*args.defaults, *args.kw_defaults):
            if default is not None:
                self._walk_expr(default, source_id=fn_meta.symbol_id, env=outer_env, catches_key_error=False)

        local_maps = _classify_dict_maps(fn_node.body, self.mod, self.index, fn_env, is_module_scope=False)
        fn_env.update(local_maps)

        prev_cls_id = self._current_cls_id
        prev_locals, prev_names = self._local_values, self._local_names
        self._current_cls_id = owner_cls_id
        self._local_values, bound = _single_bound_locals(fn_node)
        self._local_names = prev_names | bound
        try:
            self._walk_stmts(
                fn_node.body,
                source_id=fn_meta.symbol_id,
                env=fn_env,
                owner_cls_id=None,
                catches_key_error=False,
            )
        finally:
            self._current_cls_id = prev_cls_id
            self._local_values, self._local_names = prev_locals, prev_names

    def _note_dependency_param(self, arg: ast.arg, default: ast.expr | None, source_id: str) -> None:
        """FastAPI dependency parameters the function body never names but the runtime invokes.

        * `current: CurrentUser` where `CurrentUser = Annotated[User, Depends(get_current_user)]` (an alias
          module constant, resolved through Pyright) calls `get_current_user`.
        * `x: Deps = Depends()` (or `Annotated[Deps, Depends()]`) constructs `Deps`.
        """
        ann = arg.annotation
        if ann is None:
            return
        if isinstance(default, ast.Call) and _decorator_name(default.func) in ("Depends", "Security"):
            type_expr = _annotated_first_arg(ann) or ann
            if not default.args and not default.keywords and isinstance(type_expr, (ast.Name, ast.Attribute)):
                for kind, sym_id in self.index.resolve_attr_chain_all(self.mod, type_expr):
                    if kind == "symbol" and sym_id in self.index.all_classes:
                        self._emit_call_for_target(default, sym_id, source_id=source_id, confidence="exact")
        if isinstance(ann, (ast.Name, ast.Attribute)):
            for kind, sym_id in self.index.resolve_attr_chain_all(self.mod, ann):
                if kind != "symbol":
                    continue
                sym_rel, sym_name = sym_id[3:].split("#", 1)
                alias_mod = self.index.modules.get(sym_rel)
                rhs = alias_mod.const_exprs.get(sym_name) if alias_mod is not None else None
                if alias_mod is None or rhs is None:
                    continue
                for dep_call in _annotated_depends_calls(rhs):
                    for dep_expr in _framework_registered_exprs(dep_call):
                        for dkind, dep_id in self.index.resolve_attr_chain_all(alias_mod, dep_expr):
                            is_callable = dep_id in self.index.all_functions or dep_id in self.index.all_classes
                            if dkind == "symbol" and is_callable:
                                self.references.append(
                                    Reference(
                                        source_id=source_id,
                                        target_id=dep_id,
                                        kind="call",
                                        span=_span_from_node(self.mod.rel_path, self.mod.line_bytes, ann),
                                        explicit_args=(),
                                        defaulted_args=(),
                                        confidence="exact",
                                        scope=_file_of_target(("symbol", dep_id)),
                                        detail=_truncate_detail(f"{_expr_text(ann)} -> {_expr_text(dep_expr)}"),
                                    )
                                )

    def _note_request_model_use(
        self,
        arg: ast.arg,
        source_id: str,
        args: ast.arguments,
        env: dict[str, PyType],
    ) -> None:
        """`x: Annotated[Model, Query()]` or `x: Model = Depends()` makes FastAPI construct Model from defaults."""
        ann = arg.annotation
        assert ann is not None
        marked = isinstance(ann, ast.Subscript) and isinstance(ann.slice, ast.Tuple) and any(
            isinstance(elt, ast.Call) and _decorator_name(elt.func) in _REQUEST_PARAM_MARKERS
            for elt in ann.slice.elts[1:]
        )
        if not marked:
            default = _param_default_exprs_for(args).get(arg.arg)
            marked = isinstance(default, ast.Call) and _decorator_name(default.func) in _REQUEST_PARAM_MARKERS
        if not marked:
            return
        model_t = self.index.parse_type_expr(self.mod, ann)
        if isinstance(model_t, ModelType):
            cls = self.index.all_classes.get(model_t.class_id)
            if cls is not None and cls.is_pydantic:
                self._emit_pydantic_default_refs(
                    model_t.class_id,
                    (),
                    source_id=source_id,
                    span=_span_from_node(self.mod.rel_path, self.mod.line_bytes, ann),
                    detail=_truncate_detail(_expr_text(ann)),
                )

    def _walk_class(self, cls_node: ast.ClassDef, outer_env: dict[str, PyType]) -> None:
        cls_meta = self._cls_by_node.get(id(cls_node))
        if cls_meta is None:
            return

        for base in cls_node.bases:
            self._emit_type_refs_from_expr(base, cls_meta.symbol_id)
            self._walk_expr(base, source_id=cls_meta.symbol_id, env=outer_env, catches_key_error=False)
        for dec in cls_node.decorator_list:
            self._walk_decorator(dec, source_id=cls_meta.symbol_id, env=outer_env)

        for stmt in cls_node.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._walk_function(stmt, outer_env, owner_cls_id=cls_meta.symbol_id)
            elif isinstance(stmt, ast.ClassDef):
                self._walk_class(stmt, outer_env)
            elif isinstance(stmt, ast.AnnAssign):
                self._emit_type_refs_from_expr(stmt.annotation, cls_meta.symbol_id)
                if stmt.value is not None:
                    self._walk_expr(stmt.value, source_id=cls_meta.symbol_id, env=outer_env, catches_key_error=False)
            else:
                self._walk_stmt(
                    stmt,
                    source_id=cls_meta.symbol_id,
                    env=outer_env,
                    owner_cls_id=cls_meta.symbol_id,
                    catches_key_error=False,
                )

    def _walk_stmt(
        self,
        stmt: ast.stmt,
        *,
        source_id: str,
        env: dict[str, PyType],
        owner_cls_id: str | None,
        catches_key_error: bool,
    ) -> None:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            self._walk_function(stmt, env, owner_cls_id=owner_cls_id)
            return

        if isinstance(stmt, ast.ClassDef):
            self._walk_class(stmt, env)
            return

        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            self._emit_import_reads(stmt, source_id)
            return

        if isinstance(stmt, ast.Assign):
            self._walk_expr(stmt.value, source_id=source_id, env=env, catches_key_error=catches_key_error)
            val_t = self._infer_expr_type(stmt.value, env)
            for t in stmt.targets:
                if isinstance(t, ast.Name):
                    # Preserve dict map classification in env if present and unchanged
                    if isinstance(stmt.value, ast.Dict) and isinstance(
                        env.get(t.id), (ClosedCallableMapType, MutatedCallableMapType)
                    ):
                        continue
                    self._bind_target_type(t, val_t, env)
                else:
                    self._walk_expr(t, source_id=source_id, env=env, catches_key_error=catches_key_error)
            return

        if isinstance(stmt, ast.AnnAssign):
            self._emit_type_refs_from_expr(stmt.annotation, source_id)
            ann_t = self.index.parse_type_expr(self.mod, stmt.annotation)
            ann_val_t: PyType | None = None
            if stmt.value is not None:
                self._walk_expr(stmt.value, source_id=source_id, env=env, catches_key_error=catches_key_error)
                ann_val_t = self._infer_expr_type(stmt.value, env)
            if isinstance(stmt.target, ast.Name):
                if isinstance(stmt.value, ast.Dict) and isinstance(
                    env.get(stmt.target.id), (ClosedCallableMapType, MutatedCallableMapType)
                ):
                    return
                chosen = (
                    ann_val_t
                    if isinstance(
                        ann_val_t,
                        (
                            ModelDictType,
                            ClosedCallableMapType,
                            MutatedCallableMapType,
                            DynamicCallValueType,
                        ),
                    )
                    else (ann_t or ann_val_t)
                )
                self._bind_target_type(stmt.target, chosen, env)
            else:
                self._walk_expr(stmt.target, source_id=source_id, env=env, catches_key_error=catches_key_error)
            return

        if isinstance(stmt, ast.AugAssign):
            self._walk_expr(stmt.value, source_id=source_id, env=env, catches_key_error=catches_key_error)
            self._walk_expr(stmt.target, source_id=source_id, env=env, catches_key_error=catches_key_error)
            return

        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            self._walk_expr(stmt.iter, source_id=source_id, env=env, catches_key_error=catches_key_error)
            iter_t = self._infer_expr_type(stmt.iter, env)
            if isinstance(iter_t, ListType):
                self._bind_target_type(stmt.target, iter_t.elem, env)
            self._walk_stmts(
                stmt.body,
                source_id=source_id,
                env=env,
                owner_cls_id=owner_cls_id,
                catches_key_error=catches_key_error,
            )
            self._walk_stmts(
                stmt.orelse,
                source_id=source_id,
                env=env,
                owner_cls_id=owner_cls_id,
                catches_key_error=catches_key_error,
            )
            return

        if isinstance(stmt, ast.If):
            self._walk_expr(stmt.test, source_id=source_id, env=env, catches_key_error=catches_key_error)
            self._walk_stmts(
                stmt.body,
                source_id=source_id,
                env=env,
                owner_cls_id=owner_cls_id,
                catches_key_error=catches_key_error,
            )
            self._walk_stmts(
                stmt.orelse,
                source_id=source_id,
                env=env,
                owner_cls_id=owner_cls_id,
                catches_key_error=catches_key_error,
            )
            return

        if isinstance(stmt, ast.While):
            self._walk_expr(stmt.test, source_id=source_id, env=env, catches_key_error=catches_key_error)
            self._walk_stmts(
                stmt.body,
                source_id=source_id,
                env=env,
                owner_cls_id=owner_cls_id,
                catches_key_error=catches_key_error,
            )
            self._walk_stmts(
                stmt.orelse,
                source_id=source_id,
                env=env,
                owner_cls_id=owner_cls_id,
                catches_key_error=catches_key_error,
            )
            return

        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                self._walk_expr(item.context_expr, source_id=source_id, env=env, catches_key_error=catches_key_error)
                if item.optional_vars is not None:
                    ctx_t = self._infer_expr_type(item.context_expr, env)
                    self._bind_target_type(item.optional_vars, ctx_t, env)
            self._walk_stmts(
                stmt.body,
                source_id=source_id,
                env=env,
                owner_cls_id=owner_cls_id,
                catches_key_error=catches_key_error,
            )
            return

        if isinstance(stmt, ast.Try):
            catches_ke = catches_key_error or any(self._handler_catches_key_error(h) for h in stmt.handlers)
            self._walk_stmts(
                stmt.body,
                source_id=source_id,
                env=env,
                owner_cls_id=owner_cls_id,
                catches_key_error=catches_ke,
            )
            for handler in stmt.handlers:
                self._walk_stmts(
                    handler.body,
                    source_id=source_id,
                    env=env,
                    owner_cls_id=owner_cls_id,
                    catches_key_error=catches_key_error,
                )
            self._walk_stmts(
                stmt.orelse,
                source_id=source_id,
                env=env,
                owner_cls_id=owner_cls_id,
                catches_key_error=catches_key_error,
            )
            self._walk_stmts(
                stmt.finalbody,
                source_id=source_id,
                env=env,
                owner_cls_id=owner_cls_id,
                catches_key_error=catches_key_error,
            )
            return

        if isinstance(stmt, ast.Return) and stmt.value is not None:
            self._walk_expr(stmt.value, source_id=source_id, env=env, catches_key_error=catches_key_error)
            return

        if isinstance(stmt, ast.Expr):
            self._walk_expr(stmt.value, source_id=source_id, env=env, catches_key_error=catches_key_error)
            return

        if isinstance(stmt, ast.Raise):
            if stmt.exc is not None:
                self._walk_expr(stmt.exc, source_id=source_id, env=env, catches_key_error=catches_key_error)
            if stmt.cause is not None:
                self._walk_expr(stmt.cause, source_id=source_id, env=env, catches_key_error=catches_key_error)
            return

        if isinstance(stmt, ast.Assert):
            self._walk_expr(stmt.test, source_id=source_id, env=env, catches_key_error=catches_key_error)
            if stmt.msg is not None:
                self._walk_expr(stmt.msg, source_id=source_id, env=env, catches_key_error=catches_key_error)
            return

        if isinstance(stmt, ast.Delete):
            for t in stmt.targets:
                self._walk_expr(t, source_id=source_id, env=env, catches_key_error=catches_key_error)
            return

        # Fallback for Python 3.10+ compound statements such as `match`/`case` and `try`/`except*`
        for child in ast.iter_child_nodes(stmt):
            if isinstance(child, ast.stmt):
                self._walk_stmt(
                    child,
                    source_id=source_id,
                    env=env,
                    owner_cls_id=owner_cls_id,
                    catches_key_error=catches_key_error,
                )
            elif isinstance(child, ast.expr):
                self._walk_expr(child, source_id=source_id, env=env, catches_key_error=catches_key_error)
            elif isinstance(child, ast.match_case):
                if child.guard is not None:
                    self._walk_expr(
                        child.guard,
                        source_id=source_id,
                        env=env,
                        catches_key_error=catches_key_error,
                    )
                self._walk_stmts(
                    child.body,
                    source_id=source_id,
                    env=env,
                    owner_cls_id=owner_cls_id,
                    catches_key_error=catches_key_error,
                )
            elif isinstance(child, ast.ExceptHandler):
                self._walk_stmts(
                    child.body,
                    source_id=source_id,
                    env=env,
                    owner_cls_id=owner_cls_id,
                    catches_key_error=catches_key_error,
                )

    def _handler_catches_key_error(self, handler: ast.ExceptHandler) -> bool:
        """A `KeyError`/`LookupError` handler is a fallback unless it unconditionally re-raises.

        Bare `except:` and `except Exception` are not counted: they are too broad to be a
        deliberate wire-key fallback.
        """
        if handler.type is None:
            return False
        names: set[str] = set()
        if isinstance(handler.type, ast.Name):
            names.add(handler.type.id)
        elif isinstance(handler.type, ast.Tuple):
            for el in handler.type.elts:
                if isinstance(el, ast.Name):
                    names.add(el.id)
        if not names & {"KeyError", "LookupError"}:
            return False
        return not any(isinstance(st, ast.Raise) for st in handler.body)

    def _resolve_site(
        self,
        *,
        node: ast.expr | None = None,
        binding: ImportBinding | None = None,
    ) -> str | None:
        """Resolve a Name/Attribute use site or an import alias to a repo symbol id through Pyright."""
        if binding is not None:
            res = self.index.resolve_binding(self.mod, binding)
        elif node is not None:
            res = self.index.resolve_attr_chain(self.mod, node)
        else:
            return None
        if res is None or res[0] != "symbol":
            return None
        return res[1]

    def _resolve_sites(
        self,
        *,
        node: ast.expr | None = None,
        binding: ImportBinding | None = None,
    ) -> list[str]:
        """Every repo symbol a use site or import alias can name (several means a Pyright candidate set)."""
        if binding is not None:
            targets = self.index.resolve_binding_all(self.mod, binding)
        elif node is not None:
            targets = self.index.resolve_attr_chain_all(self.mod, node)
        else:
            return []
        out: list[str] = []
        for kind, sym_id in targets:
            if kind == "symbol":
                for cand in self.index.same_name_declarations(sym_id):
                    if cand not in out:
                        out.append(cand)
        return out

    def _emit_attr_callee_pyright(
        self,
        call: ast.Call,
        *,
        source_id: str,
        detail: str,
        call_span: Span,
    ) -> bool:
        """Pyright's targets for an attribute callee; False when Pyright names no project callable."""
        del detail, call_span  # unresolved-callee uncertainties come from the hand fallback or the receiver note
        assert isinstance(call.func, ast.Attribute)
        targets = [
            sym_id
            for sym_id in self._resolve_sites(node=call.func)
            if sym_id in self.index.all_functions or sym_id in self.index.all_classes
        ]
        if not targets:
            return False
        confidence: Literal["exact", "candidate_set"] = "exact" if len(targets) == 1 else "candidate_set"
        for sym_id in targets:
            self._emit_call_for_target(call, sym_id, source_id=source_id, confidence=confidence)
            if sym_id in self.index.all_classes:
                self._emit_ctor_field_writes(call, sym_id, source_id=source_id)
        return True

    def _emit_name_read(self, node: ast.Name, source_id: str, env: dict[str, PyType]) -> None:
        env_t = env.get(node.id)
        if isinstance(env_t, CandidateCallableType):
            sym_ids = list(env_t.symbol_ids)
        else:
            sym_ids = self._resolve_sites(node=node)
        confidence: Literal["exact", "candidate_set"] = "exact" if len(sym_ids) == 1 else "candidate_set"
        for sym_id in sym_ids:
            self.references.append(
                Reference(
                    source_id=source_id,
                    target_id=sym_id,
                    kind="read",
                    span=_span_from_node(self.mod.rel_path, self.mod.line_bytes, node),
                    explicit_args=(),
                    defaulted_args=(),
                    confidence=confidence,
                    scope=_file_of_target(("symbol", sym_id)),
                    detail=node.id,
                )
            )

    def _emit_import_reads(self, stmt: ast.Import | ast.ImportFrom, source_id: str) -> None:
        for alias in stmt.names:
            if alias.name == "*":
                continue
            local = alias.asname or alias.name.split(".")[0]
            binding = self.mod.imports.get(local)
            if binding is None:
                continue
            sym_ids = self._resolve_sites(binding=binding)
            confidence: Literal["exact", "candidate_set"] = "exact" if len(sym_ids) == 1 else "candidate_set"
            for sym_id in sym_ids:
                self.references.append(
                    Reference(
                        source_id=source_id,
                        target_id=sym_id,
                        kind="read",
                        span=_span_from_node(self.mod.rel_path, self.mod.line_bytes, stmt),
                        explicit_args=(),
                        defaulted_args=(),
                        confidence=confidence,
                        scope=_file_of_target(("symbol", sym_id)),
                        detail=f"import {alias.name}",
                    )
                )

    def _emit_call_for_target(
        self,
        call: ast.Call,
        target_id: str,
        *,
        source_id: str,
        confidence: Literal["exact", "candidate_set", "unknown"],
        bind_call: ast.Call | None = None,
    ) -> None:
        span = _span_from_node(self.mod.rel_path, self.mod.line_bytes, call)
        detail = _truncate_detail(_expr_text(call))
        bound = bind_call if bind_call is not None else call
        if target_id in self.index.all_functions:
            fn_meta = self.index.all_functions[target_id]
            explicit_args, defaulted_args = self._bind_call_args(bound, fn_meta)
            self.references.append(
                Reference(
                    source_id=source_id,
                    target_id=target_id,
                    kind="call",
                    span=span,
                    explicit_args=explicit_args,
                    defaulted_args=defaulted_args,
                    confidence=confidence,
                    scope=fn_meta.rel_path,
                    detail=detail,
                )
            )
        elif target_id in self.index.all_classes:
            cls_meta = self.index.all_classes[target_id]
            init_member = self.index.lookup_class_member(target_id, "__init__")
            if (cls_meta.is_pydantic or cls_meta.is_field_record) and init_member is None:
                # Generated constructors: omitted arguments are field defaults (class `defaults` namespace).
                self._emit_pydantic_default_refs(
                    target_id,
                    self._pydantic_explicit_fields(target_id, call),
                    source_id=source_id,
                    span=span,
                    confidence=confidence,
                    detail=detail,
                    self_kind="call",
                    complete=self._is_complete_construction(call, target_id),
                )
            else:
                if init_member is not None and init_member[0] == "method":
                    fn_meta = cast(FunctionMeta, init_member[2])
                    explicit_args, defaulted_args = self._bind_call_args(call, fn_meta)
                else:
                    explicit_args, defaulted_args = (), ()
                # With an explicit __init__ the class ref carries no argument binding: its params live on the
                # __init__ ref below. Class `defaults` are field defaults, a different namespace, so they must
                # never be compared against __init__ parameters (false holds).
                has_init = init_member is not None and init_member[0] == "method"
                class_explicit, class_defaulted = ((), ()) if has_init else (explicit_args, defaulted_args)
                self.references.append(
                    Reference(
                        source_id=source_id,
                        target_id=target_id,
                        kind="call",
                        span=span,
                        explicit_args=class_explicit,
                        defaulted_args=class_defaulted,
                        confidence=confidence,
                        scope=cls_meta.rel_path,
                        detail=detail,
                    )
                )
            # Constructors also reach __init__ / __post_init__, so their signature and body changes collide.
            if init_member is not None and init_member[0] == "method":
                init_fn = cast(FunctionMeta, init_member[2])
                self.references.append(
                    Reference(
                        source_id=source_id,
                        target_id=init_member[1],
                        kind="call",
                        span=span,
                        explicit_args=explicit_args,
                        defaulted_args=defaulted_args,
                        confidence=confidence,
                        scope=init_fn.rel_path,
                        detail=detail,
                    )
                )
            post_member = self.index.lookup_class_member(target_id, "__post_init__")
            if post_member is not None and post_member[0] == "method":
                post_fn = cast(FunctionMeta, post_member[2])
                self.references.append(
                    Reference(
                        source_id=source_id,
                        target_id=post_member[1],
                        kind="call",
                        span=span,
                        explicit_args=(),
                        defaulted_args=(),
                        confidence=confidence,
                        scope=post_fn.rel_path,
                        detail=detail,
                    )
                )

    def _pydantic_explicit_fields(self, class_id: str, call: ast.Call) -> tuple[str, ...]:
        """Field names a keyword call supplies, whether it names the field or its alias."""
        wire_keys = self.index.wire_keys_for(class_id)
        fields = self.index.effective_model_fields(class_id)
        out: set[str] = set()
        for kw in call.keywords:
            if kw.arg is None:
                continue
            if kw.arg in fields:
                out.add(kw.arg)
                continue
            for fname, (alias_key, unresolved) in wire_keys.items():
                if alias_key == kw.arg and not unresolved:
                    out.add(fname)
        return tuple(sorted(out))

    def _emit_pydantic_default_refs(
        self,
        class_id: str,
        explicit: tuple[str, ...],
        *,
        source_id: str,
        span: Span,
        confidence: Literal["exact", "candidate_set", "unknown"] = "exact",
        detail: str,
        self_kind: RefKind = "read",
        complete: bool = False,
    ) -> None:
        """A use of a model (construction or Annotated query/body param) relies on every omitted field default.

        `complete`: a keyword-only construction whose named fields are all it passes (see
        `_is_complete_construction`). Its references carry arity 0 and reach every in-repo ancestor, so a required
        field added anywhere in the MRO meets it (the delta's required-field rule).

        Each class in the MRO reports its own declared defaults, so a default changed in a base file still
        reaches a subclass constructor in another file. Ancestors are `read` uses, not calls: an inherited
        field edit must not turn every subclass constructor into a behaviour collision.
        """
        cls = self.index.all_classes.get(class_id)
        if cls is None:
            return
        explicit_set = set(explicit)
        for anc_id in cls.mro_ids:
            anc = self.index.all_classes.get(anc_id)
            if anc is None:
                continue
            omitted = tuple(
                sorted(
                    fname
                    for fname, fmeta in anc.direct_fields.items()
                    if not fmeta.is_classvar and _field_default_text(fmeta) is not None and fname not in explicit_set
                )
            )
            if not omitted and anc_id != class_id and not complete:
                continue
            self.references.append(
                Reference(
                    source_id=source_id,
                    target_id=anc_id,
                    kind=self_kind if anc_id == class_id else "read",
                    span=span,
                    explicit_args=tuple(sorted(explicit_set)),
                    defaulted_args=omitted,
                    confidence=confidence,
                    scope=anc.rel_path,
                    detail=detail,
                    arity=0 if complete else None,
                )
            )

    def _is_complete_construction(self, call: ast.Call, class_id: str) -> bool:
        """A construction whose missing required field certainly raises: keywords only (no positional args, no
        `**` spread), not a SQLModel table model (those skip validation), and no before-validator or unknown
        external base anywhere in the MRO that could fill a field."""
        if call.args or any(kw.arg is None for kw in call.keywords):
            return False
        cls = self.index.all_classes.get(class_id)
        if cls is None or cls.is_settings:  # settings fill fields from the environment
            return False
        # Every keyword must be a known field (or alias) here: an unknown one may be the other branch's new field.
        if len(self._pydantic_explicit_fields(class_id, call)) != len({kw.arg for kw in call.keywords}):
            return False
        for kw in cls.node.keywords:
            if kw.arg == "table" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                return False
        for anc_id in cls.mro_ids or [class_id]:
            anc = self.index.all_classes.get(anc_id)
            if anc is None:
                continue
            if any(ext.rsplit(".", 1)[-1] not in _CERTAIN_MODEL_BASES for ext in anc.external_bases):
                return False
            if _class_may_fill_fields(anc.node) or _dataclass_without_init(anc.node):
                return False
        return True

    def _emit_ctor_field_writes(self, call: ast.Call, class_id: str, *, source_id: str) -> None:
        cls = self.index.all_classes.get(class_id)
        if cls is None or not cls.is_pydantic:
            return
        wire_keys = self.index.wire_keys_for(class_id)
        for kw in call.keywords:
            if kw.arg is None:
                continue
            member = self.index.lookup_class_member(class_id, kw.arg)
            if member is None:
                # Constructing through the alias (validated by alias) writes the field it names.
                by_alias = [
                    fname
                    for fname, (alias_key, unresolved) in wire_keys.items()
                    if alias_key == kw.arg and not unresolved and fname != kw.arg
                ]
                if by_alias:
                    member = self.index.lookup_class_member(class_id, by_alias[0])
            if member is None or member[0] != "field":
                continue
            self.references.append(
                Reference(
                    source_id=source_id,
                    target_id=member[1],
                    kind="write",
                    span=_span_from_node(self.mod.rel_path, self.mod.line_bytes, kw),
                    explicit_args=(kw.arg,),
                    defaulted_args=(),
                    confidence="exact",
                    scope=_file_of_target(("symbol", member[1])),
                    detail=f"{cls.name}({kw.arg}=...)",
                )
            )

    def _walk_comprehension(
        self,
        generators: Sequence[ast.comprehension],
        elt_exprs: Sequence[ast.expr],
        *,
        source_id: str,
        env: dict[str, PyType],
        catches_key_error: bool,
    ) -> None:
        comp_env = dict(env)
        for gen in generators:
            self._walk_expr(gen.iter, source_id=source_id, env=comp_env, catches_key_error=catches_key_error)
            iter_t = self._infer_expr_type(gen.iter, comp_env)
            if isinstance(iter_t, ListType):
                self._bind_target_type(gen.target, iter_t.elem, comp_env)
            for if_expr in gen.ifs:
                self._walk_expr(if_expr, source_id=source_id, env=comp_env, catches_key_error=catches_key_error)
        for elt in elt_exprs:
            self._walk_expr(elt, source_id=source_id, env=comp_env, catches_key_error=catches_key_error)

    def _emit_attr_access_ref(
        self,
        recv_t: PyType | None,
        attr_name: str,
        *,
        source_id: str,
        ref_kind: RefKind,
        span: Span,
        detail: str,
        site: ast.Attribute | None = None,
    ) -> None:
        if isinstance(recv_t, (ModelType, ClassRefType)):
            member = self.index.lookup_class_member(recv_t.class_id, attr_name)
            if member is not None:
                _, target_id, meta = member
                self.references.append(
                    Reference(
                        source_id=source_id,
                        target_id=target_id,
                        kind=ref_kind,
                        span=span,
                        explicit_args=(),
                        defaulted_args=(),
                        confidence="exact",
                        scope=meta.rel_path,
                        detail=detail,
                    )
                )
        elif isinstance(recv_t, ModuleRefType):
            if site is not None:
                mod_res = self.index.resolve_attr_chain(self.mod, site)
            else:
                own = self.index.modules.get(recv_t.rel_path)
                own_id = own.symbol_by_name.get(attr_name) if own is not None else None
                mod_res = ("symbol", own_id) if own_id is not None else None
            if mod_res is not None and mod_res[0] == "symbol" and mod_res[1] is not None:
                sym_id = mod_res[1]
                self.references.append(
                    Reference(
                        source_id=source_id,
                        target_id=sym_id,
                        kind=ref_kind,
                        span=span,
                        explicit_args=(),
                        defaulted_args=(),
                        confidence="exact",
                        scope=sym_id[3:].split("#", 1)[0],
                        detail=detail,
                    )
                )

    def _emit_getattr_module_member(
        self,
        module_t: ModuleRefType,
        attr_name: str,
        *,
        source_id: str,
        span: Span,
        detail: str,
    ) -> None:
        """`getattr(mod, "name")` reads `name` of `mod`: its own declaration, or a re-export it imports."""
        target_mod = self.index.modules.get(module_t.rel_path)
        sym_id: str | None = None
        if target_mod is not None:
            own = target_mod.symbol_by_name.get(attr_name)
            if own is not None:
                sym_id = own
            elif attr_name in target_mod.imports:
                res = self.index.resolve_binding(target_mod, target_mod.imports[attr_name])
                if res is not None and res[0] == "symbol":
                    sym_id = res[1]
        if sym_id is not None:
            self.references.append(
                Reference(
                    source_id=source_id,
                    target_id=sym_id,
                    kind="read",
                    span=span,
                    explicit_args=(),
                    defaulted_args=(),
                    confidence="exact",
                    scope=_file_of_target(("symbol", sym_id)),
                    detail=detail,
                )
            )
            return
        self._add_uncertainty(
            scope_file=module_t.rel_path,
            scope_symbol=f"py:{module_t.rel_path}#*",
            kind="dynamic_call",
            detail=detail,
            span=span,
        )

    def _emit_mutated_map_uncertainty(
        self,
        map_t: MutatedCallableMapType,
        detail: str,
        span: Span,
    ) -> None:
        for s_file in sorted(map_t.target_files) or [self.mod.rel_path]:
            self._add_uncertainty(
                scope_file=s_file,
                scope_symbol=f"py:{s_file}#*",
                kind="dynamic_call",
                detail=detail,
                span=span,
            )

    def _walk_expr(
        self,
        expr: ast.expr,
        *,
        source_id: str,
        env: dict[str, PyType],
        catches_key_error: bool,
        in_or_fallback: bool = False,
        skip_direct_attr_ref: bool = False,
        skip_direct_name_ref: bool = False,
        skip_direct_dynamic_unc: bool = False,
    ) -> None:
        if isinstance(expr, ast.Name):
            if isinstance(expr.ctx, ast.Load) and not skip_direct_name_ref:
                self._emit_name_read(expr, source_id, env)
            return

        if isinstance(expr, ast.Call):
            self._handle_call_expr(
                expr,
                source_id=source_id,
                env=env,
                catches_key_error=catches_key_error,
                in_or_fallback=in_or_fallback,
            )
            return

        if isinstance(expr, ast.Attribute):
            self._walk_expr(
                expr.value,
                source_id=source_id,
                env=env,
                catches_key_error=catches_key_error,
            )
            self._note_settings_field_read(expr, self._infer_expr_type(expr.value, env))
            if not skip_direct_attr_ref:
                ref_kind: RefKind = "write" if isinstance(expr.ctx, (ast.Store, ast.Del)) else "read"
                span = _span_from_node(self.mod.rel_path, self.mod.line_bytes, expr)
                detail = _truncate_detail(_expr_text(expr))
                sym_ids = self._emit_pyright_attr_refs(
                    expr, source_id=source_id, ref_kind=ref_kind, span=span, detail=detail
                )
                if not sym_ids:
                    # Pyright answered nothing (e.g. a handler annotated `-> Any` whose response_model names the
                    # type). Only then does the hand-typed receiver answer, and only if it is a known model.
                    before = len(self.references)
                    recv_t = self._infer_expr_type(expr.value, env)
                    if isinstance(recv_t, (ModelType, ClassRefType, ModuleRefType)):
                        self._emit_attr_access_ref(
                            recv_t,
                            expr.attr,
                            source_id=source_id,
                            ref_kind=ref_kind,
                            span=span,
                            detail=detail,
                            site=expr,
                        )
                    if len(self.references) == before:
                        self._note_unresolved_receiver(expr)
            return

        if isinstance(expr, ast.Subscript):
            self._note_dynamic_namespace_subscript(expr, env)
            self._note_env_subscript(expr)
            self._walk_expr(
                expr.value,
                source_id=source_id,
                env=env,
                catches_key_error=catches_key_error,
            )
            self._walk_expr(
                expr.slice,
                source_id=source_id,
                env=env,
                catches_key_error=catches_key_error,
            )
            recv_t = self._infer_expr_type(expr.value, env)
            if isinstance(recv_t, ModelDictType):
                ok_k, k_val = _const_value(expr.slice)
                if ok_k and isinstance(k_val, str):
                    for mode_suffix in _dict_mode_suffixes(recv_t.by_alias):
                        self._add_contract(
                            kind="wire_field",
                            owner_id=f"{recv_t.class_id}{mode_suffix}",
                            key_parts=(k_val,),
                            mode="read",
                            span=_span_from_node(self.mod.rel_path, self.mod.line_bytes, expr),
                            has_fallback=catches_key_error,
                        )
            return

        if isinstance(expr, ast.BoolOp):
            is_or = isinstance(expr.op, ast.Or)
            for idx, v in enumerate(expr.values):
                # Left operand(s) of `or` guard `.get(...) or fallback`
                has_or_guard = in_or_fallback or (is_or and idx < len(expr.values) - 1)
                self._walk_expr(
                    v,
                    source_id=source_id,
                    env=env,
                    catches_key_error=catches_key_error,
                    in_or_fallback=has_or_guard,
                )
            return

        if isinstance(expr, ast.IfExp):
            self._walk_expr(
                expr.test,
                source_id=source_id,
                env=env,
                catches_key_error=catches_key_error,
                in_or_fallback=True,
            )
            self._walk_expr(expr.body, source_id=source_id, env=env, catches_key_error=catches_key_error)
            self._walk_expr(expr.orelse, source_id=source_id, env=env, catches_key_error=catches_key_error)
            return

        if isinstance(expr, ast.ListComp):
            self._walk_comprehension(
                expr.generators,
                (expr.elt,),
                source_id=source_id,
                env=env,
                catches_key_error=catches_key_error,
            )
            return

        if isinstance(expr, (ast.SetComp, ast.GeneratorExp)):
            self._walk_comprehension(
                expr.generators,
                (expr.elt,),
                source_id=source_id,
                env=env,
                catches_key_error=catches_key_error,
            )
            return

        if isinstance(expr, ast.DictComp):
            self._walk_comprehension(
                expr.generators,
                (expr.key, expr.value),
                source_id=source_id,
                env=env,
                catches_key_error=catches_key_error,
            )
            return

        if isinstance(expr, ast.NamedExpr):
            self._walk_expr(expr.value, source_id=source_id, env=env, catches_key_error=catches_key_error)
            val_t = self._infer_expr_type(expr.value, env)
            self._bind_target_type(expr.target, val_t, env)
            return

        for child in ast.iter_child_nodes(expr):
            if isinstance(child, ast.expr):
                self._walk_expr(
                    child,
                    source_id=source_id,
                    env=env,
                    catches_key_error=catches_key_error,
                    in_or_fallback=in_or_fallback,
                )

    def _emit_pyright_attr_refs(
        self,
        expr: ast.Attribute,
        *,
        source_id: str,
        ref_kind: RefKind,
        span: Span,
        detail: str,
    ) -> list[str]:
        """Attribute use site -> every symbol Pyright's definition names (several is a candidate set)."""
        sym_ids = self._resolve_sites(node=expr)
        confidence: Literal["exact", "candidate_set"] = "exact" if len(sym_ids) == 1 else "candidate_set"
        for sym_id in sym_ids:
            self.references.append(
                Reference(
                    source_id=source_id,
                    target_id=sym_id,
                    kind=ref_kind,
                    span=span,
                    explicit_args=(),
                    defaulted_args=(),
                    confidence=confidence,
                    scope=_file_of_target(("symbol", sym_id)),
                    detail=detail,
                )
            )
        return sym_ids

    def _note_unresolved_receiver(self, expr: ast.Attribute) -> None:
        """`x.attr` on a receiver Pyright cannot type, where `attr` names a project symbol.

        The uncertainty is scoped to every project symbol with that name, in every file, so a branch
        that renames or changes any of them meets it. Once per (file, attr) and baseline-subtracted.
        """
        if expr.attr not in self.index.declared_names or expr.attr in self._unresolved_attr_seen:
            return
        if self.index.external_dotted(self.mod, expr) is not None:
            # `email.send` on the stdlib module is an external name, not an untyped project receiver.
            return
        self._unresolved_attr_seen.add(expr.attr)
        span = _span_from_node(self.mod.rel_path, self.mod.line_bytes, expr)
        for sym_id in self.index.symbols_named(expr.attr):
            self._add_uncertainty(
                scope_file=self.mod.rel_path,
                scope_symbol=sym_id,
                kind="unresolved_receiver",
                detail=f".{expr.attr}",
                span=span,
            )

    def _note_dynamic_namespace_subscript(self, expr: ast.Subscript, env: dict[str, PyType]) -> None:
        """`globals()[name]` and `vars(module)[name]` with a non-literal key are open namespaces."""
        base = expr.value
        if not (isinstance(base, ast.Call) and isinstance(base.func, ast.Name)):
            return
        if _const_value(expr.slice)[0]:
            return
        target_file: str | None = None
        if base.func.id == "globals" and not base.args:
            target_file = self.mod.rel_path
        elif base.func.id == "vars" and len(base.args) == 1:
            arg_t = self._infer_expr_type(base.args[0], env)
            if isinstance(arg_t, ModuleRefType):
                target_file = arg_t.rel_path
        if target_file is None:
            return
        self._add_uncertainty(
            scope_file=target_file,
            scope_symbol=f"py:{target_file}#*",
            kind="dynamic_call",
            detail=_truncate_detail(_expr_text(expr)),
            span=_span_from_node(self.mod.rel_path, self.mod.line_bytes, expr),
        )

    def _is_os_member(self, expr: ast.expr, member: str) -> bool:
        """True for `os.<member>` or a name imported from `os` as `<member>` (stdlib, not a local module)."""
        if isinstance(expr, ast.Attribute) and expr.attr == member and isinstance(expr.value, ast.Name):
            binding = self.mod.imports.get("os")
            return expr.value.id == "os" and (binding is None or binding.external_module == "os")
        if isinstance(expr, ast.Name):
            binding = self.mod.imports.get(expr.id)
            return binding is not None and binding.external_module == "os" and binding.attr_name == member
        return False

    def _emit_env_access(
        self,
        node: ast.expr,
        key_node: ast.expr,
        *,
        mode: ContractMode,
        has_fallback: bool,
    ) -> None:
        span = _span_from_node(self.mod.rel_path, self.mod.line_bytes, node)
        ok, key = _const_value(key_node)
        if ok and isinstance(key, str):
            self._add_contract(
                kind="env",
                owner_id="env",
                key_parts=(key,),
                mode=mode,
                span=span,
                has_fallback=has_fallback,
            )
            return
        self._add_uncertainty(
            scope_file=self.mod.rel_path,
            scope_symbol=f"py:{self.mod.rel_path}#*",
            kind="dynamic_env",
            detail=_truncate_detail(_expr_text(node)),
            span=span,
        )

    def _note_env_subscript(self, expr: ast.Subscript) -> None:
        if not self._is_os_member(expr.value, "environ"):
            return
        mode: ContractMode = "write" if isinstance(expr.ctx, (ast.Store, ast.Del)) else "read"
        self._emit_env_access(expr, expr.slice, mode=mode, has_fallback=False)

    def _note_env_call(self, call: ast.Call) -> None:
        if self._is_os_member(call.func, "getenv") and call.args:
            has_default = len(call.args) >= 2 or any(kw.arg == "default" for kw in call.keywords)
            self._emit_env_access(call, call.args[0], mode="read", has_fallback=has_default)
            return
        if isinstance(call.func, ast.Attribute) and call.func.attr == "get":
            if self._is_os_member(call.func.value, "environ") and call.args:
                has_default = len(call.args) >= 2 or any(kw.arg == "default" for kw in call.keywords)
                self._emit_env_access(call, call.args[0], mode="read", has_fallback=has_default)
            return

    def _note_model_validate(self, call: ast.Call, source_id: str, env: dict[str, PyType]) -> None:
        """`Model.model_validate(obj)` with from_attributes reads `obj`'s attributes by the model's field names."""
        if not (isinstance(call.func, ast.Attribute) and call.func.attr == "model_validate" and call.args):
            return
        recv_t = self._infer_expr_type(call.func.value, env)
        if not isinstance(recv_t, ClassRefType):
            return
        target = self.index.all_classes.get(recv_t.class_id)
        if target is None or not target.is_pydantic:
            return
        from_kw = any(
            kw.arg == "from_attributes" and _const_value(kw.value) == (True, True) for kw in call.keywords
        )
        if not (from_kw or self.index.model_config(recv_t.class_id).from_attributes):
            return
        source = call.args[0]
        if isinstance(source, ast.Dict):
            # A dict is read by key, not by attribute: no attribute read to track.
            return
        span = _span_from_node(self.mod.rel_path, self.mod.line_bytes, call)
        src_t = self._infer_expr_type(source, env)
        if not isinstance(src_t, ModelType):
            # The attributes read are the model's fields: scope to each field symbol, not the whole file.
            field_ids: list[str | None] = [
                member[1]
                for fname in sorted(self.index.effective_model_fields(recv_t.class_id))
                if (member := self.index.lookup_class_member(recv_t.class_id, fname)) is not None
                and member[0] == "field"
            ]
            for field_id in field_ids or [None]:
                self._add_uncertainty(
                    scope_file=self.mod.rel_path,
                    scope_symbol=field_id,
                    kind="dynamic_attr_read",
                    detail=_truncate_detail(_expr_text(call)),
                    span=span,
                )
            return
        detail = _truncate_detail(_expr_text(call))
        for fname in self.index.effective_model_fields(recv_t.class_id):
            member = self.index.lookup_class_member(src_t.class_id, fname)
            if member is None or member[0] != "field":
                continue
            self.references.append(
                Reference(
                    source_id=source_id,
                    target_id=member[1],
                    kind="read",
                    span=span,
                    explicit_args=(),
                    defaulted_args=(),
                    confidence="exact",
                    scope=_file_of_target(("symbol", member[1])),
                    detail=detail,
                )
            )

    def _note_framework_registrations(self, call: ast.Call, source_id: str, env: dict[str, PyType]) -> None:
        """A callable passed to Depends/Security/add_task/add_api_route/add_event_handler is invoked later.

        Emitted as a bare `call` reference (no bound arguments), so a body change to it is behaviour.
        """
        for expr in _framework_registered_exprs(call):
            target = self._callable_target(expr, env)
            if target is None:
                continue
            self.references.append(
                Reference(
                    source_id=source_id,
                    target_id=target,
                    kind="call",
                    span=_span_from_node(self.mod.rel_path, self.mod.line_bytes, call),
                    explicit_args=(),
                    defaulted_args=(),
                    confidence="exact",
                    scope=_file_of_target(("symbol", target)),
                    detail=_truncate_detail(_expr_text(call)),
                )
            )

    def _callable_target(self, expr: ast.expr, env: dict[str, PyType]) -> str | None:
        """A project function or class a value expression names (Pyright-resolved), else None."""
        callee_t = self._infer_expr_type(expr, env)
        if isinstance(callee_t, CallableType) and callee_t.symbol_id in self.index.all_functions:
            return callee_t.symbol_id
        if isinstance(callee_t, ClassRefType) and callee_t.class_id in self.index.all_classes:
            return callee_t.class_id
        if isinstance(expr, (ast.Name, ast.Attribute)):
            sym_id = self._resolve_site(node=expr)
            if sym_id is not None and (sym_id in self.index.all_functions or sym_id in self.index.all_classes):
                return sym_id
        return None

    def _walk_decorator(self, dec: ast.expr, *, source_id: str, env: dict[str, PyType]) -> None:
        """Decorators are registrations (`@router.get("/x")`), never client calls."""
        self._decorator_depth += 1
        try:
            self._walk_expr(dec, source_id=source_id, env=env, catches_key_error=False)
        finally:
            self._decorator_depth -= 1

    def _note_http_request(self, call: ast.Call, env: dict[str, PyType]) -> None:
        """`httpx.get(url)`, `requests.post(url)`, `client.get(url)`, or `client.request("GET", url)`: a route read.

        A verb call with a URL-like first argument on a receiver we cannot type is a scoped dynamic route read.
        """
        method: str | None = None
        base_t: HttpClientType | None = None
        url_index = 0
        is_request_verb = False
        dotted = self.index.external_dotted(self.mod, call.func)
        if dotted is not None:
            root, _, verb = dotted.rpartition(".")
            if root in _HTTP_LIB_ROOTS and verb in _HTTP_VERBS:
                method = verb
            elif root in _HTTP_LIB_ROOTS and verb == "request":
                is_request_verb = True
        recv_t: PyType | None = None
        if method is None and not is_request_verb and isinstance(call.func, ast.Attribute):
            recv_t = self._infer_expr_type(call.func.value, env)
            if isinstance(recv_t, HttpClientType):
                if call.func.attr in _HTTP_VERBS:
                    method = call.func.attr
                    base_t = recv_t
                elif call.func.attr == "request":
                    is_request_verb = True
                    base_t = recv_t
        if is_request_verb:
            literal = _const_value(call.args[0]) if call.args else (False, None)
            if literal[0] and isinstance(literal[1], str) and literal[1].lower() in _HTTP_VERBS:
                method = literal[1].lower()
                url_index = 1
            elif base_t is not None or dotted is not None:
                self._add_uncertainty(
                    scope_file=self.mod.rel_path,
                    scope_symbol=None,
                    kind="dynamic_route_read",
                    detail=_truncate_detail(_expr_text(call)),
                    span=_span_from_node(self.mod.rel_path, self.mod.line_bytes, call),
                )
                return
        if method is None:
            if (
                self._decorator_depth == 0
                and isinstance(call.func, ast.Attribute)
                and call.func.attr in _HTTP_VERBS
                and call.args
                and _is_url_like_literal(call.args[0])
                and not isinstance(recv_t, (RouterType, AppType))
            ):
                self._add_uncertainty(
                    scope_file=self.mod.rel_path,
                    scope_symbol=None,
                    kind="dynamic_route_read",
                    detail=_truncate_detail(_expr_text(call)),
                    span=_span_from_node(self.mod.rel_path, self.mod.line_bytes, call),
                )
            return
        url_expr = (
            call.args[url_index]
            if len(call.args) > url_index
            else next((kw.value for kw in call.keywords if kw.arg == "url"), None)
        )
        if url_expr is None:
            return
        self._emit_http_read(call, method, url_expr, base_t)

    def _emit_http_read(
        self,
        call: ast.Call,
        method: str,
        url_expr: ast.expr,
        base_t: HttpClientType | None,
    ) -> None:
        span = _span_from_node(self.mod.rel_path, self.mod.line_bytes, call)
        detail = _truncate_detail(_expr_text(call))

        def scoped_unknown() -> None:
            self._add_uncertainty(
                scope_file=self.mod.rel_path,
                scope_symbol=None,
                kind="dynamic_route_read",
                detail=detail,
                span=span,
            )

        url_text = self.index.url_template(self.mod, url_expr, self._local_values, self._local_names)
        if url_text is None:
            scoped_unknown()
            return
        url_kind, url_path = _split_url_origin(url_text)
        if url_kind == "external":
            return
        if url_kind == "unknown":
            scoped_unknown()
            return
        if url_kind == "relative":
            base_path = ""
            if base_t is not None and base_t.base_shadowed:
                scoped_unknown()
                return
            if base_t is not None and base_t.base_unresolved:
                # The client's base is unreadable: it may hold any number of segments.
                base_path = "**"
            elif base_t is not None and base_t.base is not None:
                base_kind, base_path_text = _split_url_origin(base_t.base)
                if base_kind in ("external", "unknown"):
                    return
                base_path = base_path_text if base_kind == "internal" else base_t.base
            path = _join_url_paths(base_path, url_path)
        else:
            path = url_path
        self._add_contract(
            kind="route",
            owner_id="http:app",
            key_parts=_route_key_parts(method, path),
            mode="read",
            span=span,
            has_fallback=False,
        )

    def _note_settings_field_read(self, expr: ast.Attribute, recv_t: PyType | None) -> None:
        """`settings.FIELD` reads the environment variable FIELD (upper-cased) of a BaseSettings class."""
        if not isinstance(recv_t, ModelType) or not isinstance(expr.ctx, ast.Load):
            return
        cls = self.index.all_classes.get(recv_t.class_id)
        if cls is None or not cls.is_settings:
            return
        if expr.attr not in self.index.effective_model_fields(recv_t.class_id):
            return
        cfg = self.index.model_config(recv_t.class_id)
        if cfg.env_prefix_unresolved:
            self._add_uncertainty(
                scope_file=self.mod.rel_path,
                scope_symbol=None,
                kind="unresolved_env_prefix",
                detail=_truncate_detail(_expr_text(expr)),
                span=_span_from_node(self.mod.rel_path, self.mod.line_bytes, expr),
            )
            return
        self._add_contract(
            kind="env",
            owner_id="env",
            key_parts=(f"{cfg.env_prefix or ''}{expr.attr}".upper(),),
            mode="read",
            span=_span_from_node(self.mod.rel_path, self.mod.line_bytes, expr),
            has_fallback=False,
        )

    def _handle_call_expr(
        self,
        call: ast.Call,
        *,
        source_id: str,
        env: dict[str, PyType],
        catches_key_error: bool,
        in_or_fallback: bool,
    ) -> None:
        call_span = _span_from_node(self.mod.rel_path, self.mod.line_bytes, call)
        detail = _truncate_detail(_expr_text(call))
        self._note_env_call(call)
        self._note_http_request(call, env)
        self._note_framework_registrations(call, source_id, env)
        self._note_model_validate(call, source_id, env)

        # 0. importlib.import_module(<non-literal>) can load any module: open, scoped to this file.
        func_name = (
            call.func.attr
            if isinstance(call.func, ast.Attribute)
            else call.func.id
            if isinstance(call.func, ast.Name)
            else None
        )
        if func_name == "import_module" and call.args and not _is_str_literal(call.args[0]):
            self._add_uncertainty(
                scope_file=self.mod.rel_path,
                scope_symbol=f"py:{self.mod.rel_path}#*",
                kind="dynamic_import",
                detail=detail,
                span=call_span,
            )
        # setattr(<module>, ...) rebinds names in that module, so it is scoped to the module's file.
        if isinstance(call.func, ast.Name) and call.func.id == "setattr" and len(call.args) >= 2:
            target_t = self._infer_expr_type(call.args[0], env)
            if isinstance(target_t, ModuleRefType):
                self._add_uncertainty(
                    scope_file=target_t.rel_path,
                    scope_symbol=f"py:{target_t.rel_path}#*",
                    kind="dynamic_call",
                    detail=detail,
                    span=call_span,
                )

        # 1. Dynamic built-ins eval / exec / __import__
        if isinstance(call.func, ast.Name) and call.func.id in _DYNAMIC_EXEC_BUILTINS:
            self._add_uncertainty(
                scope_file=self.mod.rel_path,
                scope_symbol=f"py:{self.mod.rel_path}#*",
                kind="dynamic_call",
                detail=detail,
                span=call_span,
            )
            for arg in call.args:
                self._walk_expr(arg, source_id=source_id, env=env, catches_key_error=catches_key_error)
            for kw in call.keywords:
                self._walk_expr(kw.value, source_id=source_id, env=env, catches_key_error=catches_key_error)
            return

        if isinstance(call.func, ast.Name) and call.func.id == "__import__":
            is_lit = bool(call.args and isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str))
            if not is_lit:
                self._add_uncertainty(
                    scope_file=self.mod.rel_path,
                    scope_symbol=f"py:{self.mod.rel_path}#*",
                    kind="dynamic_call",
                    detail=detail,
                    span=call_span,
                )

        # 2. Dynamic getattr(obj, dynamic_attr)
        if isinstance(call.func, ast.Name) and call.func.id == "getattr" and len(call.args) >= 2:
            for arg in call.args:
                self._walk_expr(arg, source_id=source_id, env=env, catches_key_error=catches_key_error)
            for kw in call.keywords:
                self._walk_expr(kw.value, source_id=source_id, env=env, catches_key_error=catches_key_error)
            ok_attr, attr_name = _const_value(call.args[1])
            if ok_attr and isinstance(attr_name, str):
                obj_t = self._infer_expr_type(call.args[0], env)
                if isinstance(obj_t, ModuleRefType):
                    self._emit_getattr_module_member(
                        obj_t, attr_name, source_id=source_id, span=call_span, detail=detail
                    )
                    return
                self._emit_attr_access_ref(
                    obj_t,
                    attr_name,
                    source_id=source_id,
                    ref_kind="read",
                    span=call_span,
                    detail=detail,
                )
                return

            scope_file = self._scope_file_for_expr(call.args[0], env)
            self._add_uncertainty(
                scope_file=scope_file,
                scope_symbol=f"py:{scope_file}#*",
                kind="dynamic_call",
                detail=detail,
                span=call_span,
            )
            return

        # 3. Direct call on `getattr(obj, dyn)(...)`
        if (
            isinstance(call.func, ast.Call)
            and isinstance(call.func.func, ast.Name)
            and call.func.func.id == "getattr"
            and len(call.func.args) >= 2
        ):
            ok_attr, _ = _const_value(call.func.args[1])
            if not ok_attr:
                for arg in (*call.func.args, *call.args):
                    self._walk_expr(arg, source_id=source_id, env=env, catches_key_error=catches_key_error)
                for kw in (*call.func.keywords, *call.keywords):
                    self._walk_expr(kw.value, source_id=source_id, env=env, catches_key_error=catches_key_error)
                scope_file = self._scope_file_for_expr(call.func.args[0], env)
                self._add_uncertainty(
                    scope_file=scope_file,
                    scope_symbol=f"py:{scope_file}#*",
                    kind="dynamic_call",
                    detail=detail,
                    span=call_span,
                )
                return

        # 4. ModelDict.get("field", default) wire_field read
        if isinstance(call.func, ast.Attribute) and call.func.attr == "get" and call.args:
            recv_t = self._infer_expr_type(call.func.value, env)
            if isinstance(recv_t, ModelDictType):
                ok_k, k_val = _const_value(call.args[0])
                if ok_k and isinstance(k_val, str):
                    has_default_arg = len(call.args) >= 2 or any(kw.arg == "default" for kw in call.keywords)
                    for mode_suffix in _dict_mode_suffixes(recv_t.by_alias):
                        self._add_contract(
                            kind="wire_field",
                            owner_id=f"{recv_t.class_id}{mode_suffix}",
                            key_parts=(k_val,),
                            mode="read",
                            span=call_span,
                            has_fallback=has_default_arg or in_or_fallback or catches_key_error,
                        )

        # Walk arguments first (and callee subexpressions, skipping direct attr ref if callee is Attribute)
        if isinstance(call.func, ast.Attribute):
            self._walk_expr(
                call.func,
                source_id=source_id,
                env=env,
                catches_key_error=catches_key_error,
                skip_direct_attr_ref=True,
            )
        else:
            self._walk_expr(
                call.func,
                source_id=source_id,
                env=env,
                catches_key_error=catches_key_error,
                skip_direct_name_ref=True,
            )

        # functools.partial(f, *a, **kw) is modelled as a call to f with the bound arguments.
        if self.index._external_name_for_expr(self.mod, call.func) == "partial" and call.args:
            partial_target = self._resolve_site(node=call.args[0])
            if partial_target is not None and partial_target in self.index.all_functions:
                bound_call = ast.Call(func=call.args[0], args=call.args[1:], keywords=call.keywords)
                self._emit_call_for_target(
                    call,
                    partial_target,
                    source_id=source_id,
                    confidence="exact",
                    bind_call=bound_call,
                )

        for arg in call.args:
            self._walk_expr(arg, source_id=source_id, env=env, catches_key_error=catches_key_error)
        for kw in call.keywords:
            self._walk_expr(kw.value, source_id=source_id, env=env, catches_key_error=catches_key_error)

        # 5. Subscript call `map[key](...)`
        if isinstance(call.func, ast.Subscript):
            map_t = self._infer_expr_type(call.func.value, env)
            if isinstance(map_t, ClosedCallableMapType):
                ok_k, k_val = _const_value(call.func.slice)
                if ok_k:
                    for ek, target_id in map_t.entries:
                        if ek == k_val:
                            self._emit_call_for_target(
                                call,
                                target_id,
                                source_id=source_id,
                                confidence="exact",
                            )
                            return
                    s_file = next(iter(sorted(map_t.target_files)), self.mod.rel_path)
                    self._add_uncertainty(
                        scope_file=s_file,
                        scope_symbol=f"py:{s_file}#*",
                        kind="dynamic_call",
                        detail=detail,
                        span=call_span,
                    )
                    return

                for _, target_id in map_t.entries:
                    self._emit_call_for_target(
                        call,
                        target_id,
                        source_id=source_id,
                        confidence="candidate_set",
                    )
                return

            if isinstance(map_t, MutatedCallableMapType):
                self._emit_mutated_map_uncertainty(map_t, detail, call_span)
                return

            # Unknown subscript call (e.g., `handlers[k]()`) -> scoped uncertainty
            scope_file = self._scope_file_for_expr(call.func.value, env)
            self._add_uncertainty(
                scope_file=scope_file,
                scope_symbol=f"py:{scope_file}#*",
                kind="dynamic_call",
                detail=detail,
                span=call_span,
            )
            return

        # 6a. Attribute callees (`obj.method(...)`, `module.Cls(...)`) are Pyright sites: every
        # target is a candidate, never the first type the hand walker happened to pick.
        if isinstance(call.func, ast.Attribute) and self._emit_attr_callee_pyright(
            call, source_id=source_id, detail=detail, call_span=call_span
        ):
            return

        # 6. Resolve callee expression (direct fn, method, class ctor, selected map var, or dynamic taint)
        callee_t = self._infer_expr_type(call.func, env)
        if isinstance(callee_t, CandidateCallableType):
            for cand in callee_t.symbol_ids:
                if cand in self.index.all_functions or cand in self.index.all_classes:
                    self._emit_call_for_target(call, cand, source_id=source_id, confidence="candidate_set")
            return
        if isinstance(callee_t, CallableType):
            self._emit_call_for_target(call, callee_t.symbol_id, source_id=source_id, confidence="exact")
            return
        if isinstance(callee_t, ClassRefType):
            self._emit_call_for_target(call, callee_t.class_id, source_id=source_id, confidence="exact")
            self._emit_ctor_field_writes(call, callee_t.class_id, source_id=source_id)
            return
        if isinstance(callee_t, ClosedCallableMapType):
            for _, target_id in callee_t.entries:
                self._emit_call_for_target(
                    call,
                    target_id,
                    source_id=source_id,
                    confidence="candidate_set",
                )
            return
        if isinstance(callee_t, MutatedCallableMapType):
            self._emit_mutated_map_uncertainty(callee_t, detail, call_span)
            return
        if isinstance(callee_t, DynamicCallValueType):
            self._add_uncertainty(
                scope_file=callee_t.scope_file,
                scope_symbol=callee_t.scope_symbol,
                kind="dynamic_call",
                detail=detail,
                span=call_span,
            )
            return

        # Fallback: Pyright resolves the callee; several project targets are a candidate set, never dropped.
        targets = [
            sym_id
            for kind, sym_id in self.index.resolve_attr_chain_all(self.mod, call.func)
            if kind == "symbol" and (sym_id in self.index.all_functions or sym_id in self.index.all_classes)
        ]
        confidence: Literal["exact", "candidate_set"] = "exact" if len(targets) == 1 else "candidate_set"
        for sym_id in targets:
            self._emit_call_for_target(call, sym_id, source_id=source_id, confidence=confidence)
        if not targets and isinstance(call.func, ast.Attribute):
            # A method call on a receiver neither Pyright nor the hand walker can type: scoped, not silent.
            self._note_unresolved_receiver(call.func)


@dataclass
class _PyrightAnchor:
    """Cached raw Pyright `textDocument/definition` results from an anchor commit for incremental warming."""

    config_digest: str
    import_roots: tuple[str, ...]
    py_blobs: dict[str, bytes]
    raw_targets_by_file: dict[str, dict[tuple[int, int], list[tuple[str, int, int]]]]
    importers_of: dict[str, set[str]]
    import_tokens_by_file: dict[str, frozenset[str]]


def _file_import_tokens(tree: ast.Module | None) -> frozenset[str]:
    """Syntactic module/name tokens referenced by import statements in `tree` (for added/removed module dirtying)."""
    if tree is None:
        return frozenset()
    tokens: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                tokens.update(alias.name.split("."))
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                tokens.update(node.module.split("."))
            for alias in node.names:
                if alias.name != "*":
                    tokens.add(alias.name)
    return frozenset(tokens)


def _build_pyright_anchor(
    config_digest: str,
    import_roots: tuple[str, ...],
    py_blobs: dict[str, bytes],
    index: _RepoIndex,
) -> _PyrightAnchor:
    importers_of: dict[str, set[str]] = {}
    for rel, sites in index.raw_targets_by_file.items():
        for targets in sites.values():
            for tgt_rel, _, _ in targets:
                if tgt_rel != rel and tgt_rel in py_blobs:
                    importers_of.setdefault(tgt_rel, set()).add(rel)
    import_tokens_by_file = {rel: _file_import_tokens(mod.tree) for rel, mod in index.modules.items()}
    return _PyrightAnchor(
        config_digest=config_digest,
        import_roots=import_roots,
        py_blobs=dict(py_blobs),
        raw_targets_by_file=dict(index.raw_targets_by_file),
        importers_of=importers_of,
        import_tokens_by_file=import_tokens_by_file,
    )


def _preseed_from_anchor(
    anchor: _PyrightAnchor,
    config_digest: str,
    import_roots: tuple[str, ...],
    py_blobs: dict[str, bytes],
) -> dict[str, dict[tuple[int, int], list[tuple[str, int, int]]]] | None:
    if anchor.config_digest != config_digest or anchor.import_roots != import_roots:
        return None
    changed = {p for p in (anchor.py_blobs.keys() | py_blobs.keys()) if anchor.py_blobs.get(p) != py_blobs.get(p)}
    if not changed:
        return anchor.raw_targets_by_file
    dirty = set(changed)
    for p in list(changed):
        if p == "__init__.py" or p.endswith("/__init__.py"):
            pkg_prefix = p.rsplit("/", 1)[0] + "/" if "/" in p else ""
            for rel in anchor.py_blobs:
                if not pkg_prefix or rel.startswith(pkg_prefix):
                    dirty.add(rel)
    added_or_removed = anchor.py_blobs.keys() ^ py_blobs.keys()
    if added_or_removed:
        touched_tokens: set[str] = set()
        for p in added_or_removed:
            stem = p.rsplit("/", 1)[-1][:-3]
            if stem == "__init__":
                parts = p.rsplit("/", 2)
                if len(parts) >= 2:
                    touched_tokens.add(parts[-2])
            else:
                touched_tokens.add(stem)
        if touched_tokens:
            for rel, toks in anchor.import_tokens_by_file.items():
                if toks & touched_tokens:
                    dirty.add(rel)
    worklist = list(dirty)
    while worklist:
        cur = worklist.pop()
        for imp in anchor.importers_of.get(cur, ()):
            if imp not in dirty:
                dirty.add(imp)
                worklist.append(imp)
    return {
        rel: sites
        for rel, sites in anchor.raw_targets_by_file.items()
        if rel not in dirty and rel in py_blobs
    }


class PythonAdapter:
    """Python semantic adapter: the AST walk finds sites and a warm Pyright LSP resolves them."""

    def __init__(
        self,
        repo_root: Path,
        *,
        pyright_bin: str | None = None,
        pyright_timeout_s: float | None = None,
    ) -> None:
        self._repo_root = repo_root.resolve()
        self._pyright_bin = pyright_bin
        self._pyright_timeout_s = pyright_timeout_s if pyright_timeout_s is not None else DEFAULT_TIMEOUT_S
        self._langserver: Path | None = None
        self._pyright_version: str | None = None
        self._scratch: ScratchTree | None = None
        self._session: PyrightSession | None = None
        ts_state = "1" if _tree_sitter_available() else "0"
        self._py_tool = f"{sys.version_info.major}.{sys.version_info.minor}+ts{ts_state}+facts{_PY_FACTS_REV}"
        # Parsed modules keyed by (rel_path, blob digest): unchanged files are never re-parsed.
        self._parse_cache: dict[tuple[str, str], _ParsedSource] = {}
        # Anchor commit raw Pyright targets: unchanged files outside the reverse-import closure skip LSP queries.
        self._pyright_anchor: _PyrightAnchor | None = None
        # One-entry memo so env_hash() and extract() on the same commit read blobs once.
        self._blob_memo: tuple[str, str, dict[str, bytes]] | None = None
        self._env_hash_cache: dict[tuple[str, str], str] = {}

    def _ensure_pyright(self) -> tuple[Path, str]:
        """Discover `pyright-langserver` (raises `AdapterUnavailable` with an install hint if missing)."""
        if self._langserver is None or self._pyright_version is None:
            self._langserver, self._pyright_version = resolve_pyright_langserver(
                self._repo_root, self._pyright_bin
            )
        return self._langserver, self._pyright_version

    def _tool_version(self) -> str:
        _, pyright_version = self._ensure_pyright()
        analysis = pyright_settings((), pyright_version)["python"]["analysis"]
        pinned = sorted((k, repr(v)) for k, v in analysis.items() if k != "extraPaths")
        settings_digest = sha(enc("py-analysis/1", *(f"{k}={v}" for k, v in pinned))).split(":", 1)[1][:16]
        return f"{self._py_tool}+pyright{pyright_version}+analysis{settings_digest}"

    def _adopt_root(self, repo_root: Path) -> None:
        resolved = repo_root.resolve()
        if resolved != self._repo_root:
            self.close()
            self._repo_root = resolved
            self._blob_memo = None
            self._pyright_anchor = None

    def _ensure_session(self) -> PyrightSession:
        if self._session is None:
            langserver, _ = self._ensure_pyright()
            self._scratch = ScratchTree(self._repo_root)
            self._session = PyrightSession(langserver, self._scratch, timeout=self._pyright_timeout_s)
        return self._session

    def _load_blobs(self, repo_root: Path, commit_sha: str) -> dict[str, bytes]:
        key = str(repo_root)
        if self._blob_memo is not None and self._blob_memo[0] == key and self._blob_memo[1] == commit_sha:
            return self._blob_memo[2]
        blobs = read_blobs(repo_root, commit_sha)
        self._blob_memo = (key, commit_sha, blobs)
        return blobs

    def __enter__(self) -> PythonAdapter:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def env_hash(self, repo_root: Path, commit_sha: str) -> str:
        """Compute canonical environment fingerprint across Python and Pyright versions and project config."""
        self._adopt_root(repo_root)
        key = (str(self._repo_root), commit_sha)
        cached = self._env_hash_cache.get(key)
        if cached is not None:
            return cached
        if self._blob_memo is not None and self._blob_memo[0] == key[0] and self._blob_memo[1] == commit_sha:
            config_blobs = {path: raw for path, raw in self._blob_memo[2].items() if _is_config_path(path)}
        else:
            config_paths = [p for p in list_tree_paths(self._repo_root, commit_sha) if _is_config_path(p)]
            config_blobs = read_blobs(self._repo_root, commit_sha, paths=config_paths) if config_paths else {}
        result = env_fingerprint("py", self._tool_version(), config_blobs)
        self._env_hash_cache[key] = result
        return result

    def extract(
        self,
        repo_root: Path,
        commit_sha: str,
        paths: Sequence[str] | None = None,
    ) -> CommitGraph:
        """Extract a typed `CommitGraph` for Python files at `commit_sha`, resolved by the warm Pyright session."""
        self._adopt_root(repo_root)
        blobs = self._load_blobs(self._repo_root, commit_sha)
        config_blobs = {path: raw for path, raw in blobs.items() if _is_config_path(path)}
        computed_env_hash = env_fingerprint("py", self._tool_version(), config_blobs)

        try:
            return self._extract_resolved(commit_sha, paths, computed_env_hash, config_blobs, blobs)
        except (PyrightTimeout, _SessionDied) as exc:
            self.close()
            raise AdapterUnavailable(f"Pyright failed while resolving {commit_sha[:12]}: {exc}") from exc

    def _extract_resolved(
        self,
        commit_sha: str,
        paths: Sequence[str] | None,
        computed_env_hash: str,
        config_blobs: dict[str, bytes],
        blobs: dict[str, bytes],
    ) -> CommitGraph:
        py_blobs = {path: raw for path, raw in blobs.items() if _is_py_source(path)}
        session = self._ensure_session()
        assert self._scratch is not None
        scratch_files: dict[str, bytes] = {}
        texts: dict[str, str] = {}
        for path, raw in py_blobs.items():
            decoded = _decode_source(raw)
            if decoded is not None:
                scratch_files[path] = decoded.encode("utf-8")
                texts[path] = decoded
        for path, raw in config_blobs.items():
            if path.rsplit("/", 1)[-1] in ("pyproject.toml", "pyrightconfig.json"):
                scratch_files[path] = raw
        changes = self._scratch.sync(scratch_files)
        roots = tuple(_import_roots(scratch_files.keys()))
        session.set_extra_paths(
            str(self._scratch.root / root) if root else str(self._scratch.root)
            for root in roots
        )
        session.watched_changes(changes)
        session.sync_documents(texts)

        cfg_digest = sha(enc("py-cfg/1", *(f"{k}\0{sha(v)}" for k, v in sorted(config_blobs.items()))))
        preseeded = (
            _preseed_from_anchor(self._pyright_anchor, cfg_digest, roots, py_blobs)
            if self._pyright_anchor is not None
            else None
        )
        index = _RepoIndex(
            py_blobs,
            session=session,
            parse_cache=self._parse_cache,
            preseeded_raw=preseeded,
        )
        if preseeded is None:
            self._pyright_anchor = _build_pyright_anchor(cfg_digest, roots, py_blobs, index)

        if paths is None:
            target_paths = sorted(index.modules.keys())
        else:
            seen: set[str] = set()
            target_paths = []
            for raw_p in paths:
                norm_p = normalize_posix_path(raw_p)
                if norm_p in seen:
                    continue
                seen.add(norm_p)
                if norm_p in index.modules:
                    target_paths.append(norm_p)

        file_facts: dict[str, FileFacts] = {}
        for rel_path in target_paths:
            mod = index.modules[rel_path]
            try:
                file_facts[rel_path] = _FileExtractor(mod, index).extract()
            except (AdapterUnavailable, PyrightTimeout, _SessionDied):
                raise
            except Exception as exc:  # any per-file internal fault is scoped to that file, never the commit
                file_facts[rel_path] = _internal_error_facts(mod, exc)

        return CommitGraph(
            commit_sha=commit_sha,
            env_hash=computed_env_hash,
            adapter="py",
            schema_version=SCHEMA_VERSION,
            files=file_facts,
        )

    def close(self) -> None:
        """Shut down the warm Pyright session (the scratch tree is an external cache and stays)."""
        if self._session is not None:
            self._session.close()
            self._session = None


__all__ = ["PythonAdapter"]
