"""Core Rust structural & semantic IR extractor (`rust-analyzer` LSP + Tree-sitter)."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rung.factory.adapters import AdapterUnavailable
from rung.factory.adapters.rust_analyzer_lsp import (
    RustAnalyzerSession,
    RustAnalyzerTimeout,
    RustScratchTree,
    _SessionDied,
    cargo_resolves_offline,
    resolve_cargo,
    resolve_rust_analyzer,
    resolve_rustc_version,
    synthesize_rust_project,
    utf16_col,
)
from rung.factory.canon import enc, env_fingerprint, normalize_posix_path, sha
from rung.factory.git_ops import list_tree_paths, read_blobs
from rung.factory.ir import (
    SCHEMA_VERSION,
    CommitGraph,
    FileFacts,
    Reference,
    RefKind,
    Span,
    Symbol,
    SymbolKind,
    Uncertainty,
)

_RUST_FACTS_REV: str = "rs-facts-10"

_IGNORED_DIRS: frozenset[str] = frozenset({".git", "node_modules", ".venv", "venv"})
_CONFIG_FILENAMES: frozenset[str] = frozenset(
    {"Cargo.toml", "Cargo.lock", "rust-toolchain", "rust-toolchain.toml"}
)
_PRELUDE_VALUE_NAMES: frozenset[str] = frozenset(
    {"None", "Some", "Ok", "Err", "true", "false", "self", "super", "crate"}
)
_OPTION_PATH_NAMES: frozenset[str] = frozenset({"Option", "std::option::Option", "core::option::Option"})
_NONE_VARIANT_NAMES: frozenset[str] = frozenset(
    {"None", "Option::None", "std::option::Option::None", "core::option::Option::None"}
)
_SOME_VARIANT_NAMES: frozenset[str] = frozenset(
    {"Some", "Option::Some", "std::option::Option::Some", "core::option::Option::Some"}
)
_DEFAULT_TRAIT_NAMES: frozenset[str] = frozenset({"Default", "std::default::Default", "core::default::Default"})
_DESERIALIZE_FN_NAMES: frozenset[str] = frozenset(
    {"from_str", "from_slice", "from_reader", "from_value", "deserialize"}
)
_DESERIALIZE_WRAPPER_TYPES: frozenset[str] = frozenset({"Json", "Query", "Form", "Path"})

_EXEMPT_MACROS: frozenset[str] = frozenset(
    {
        "println",
        "eprintln",
        "print",
        "eprint",
        "format",
        "format_args",
        "vec",
        "assert",
        "assert_eq",
        "assert_ne",
        "debug_assert",
        "debug_assert_eq",
        "debug_assert_ne",
        "panic",
        "todo",
        "unimplemented",
        "unreachable",
        "write",
        "writeln",
        "matches",
        "include",
        "include_str",
        "include_bytes",
        "env",
        "option_env",
        "cfg",
        "concat",
        "stringify",
        "file",
        "line",
        "column",
        "module_path",
        "compile_error",
        "dbg",
        "try",
        "select",
        "join",
        "pin",
        "async_trait",
        "json",
        "query",
        "query_as",
        "query_scalar",
        "query_unchecked",
        "query_as_unchecked",
    }
)
_EXEMPT_MACRO_PREFIXES: tuple[str, ...] = (
    "std::",
    "core::",
    "alloc::",
    "tracing::",
    "log::",
    "serde_json::",
    "sqlx::",
    "tokio::",
    "futures::",
    "anyhow::",
    "thiserror::",
    "axum::",
    "serde::",
)
_IDENT_RE = re.compile(r"\A[A-Za-z_][A-Za-z0-9_]*\Z")


def _is_ignored_path(posix_path: str) -> bool:
    parts = posix_path.split("/")
    if any(part in _IGNORED_DIRS for part in parts[:-1]):
        return True
    return len(parts) > 1 and parts[0] == "target"


def _is_rs_source(path: str) -> bool:
    """Return True if `path` is a non-ignored Rust `.rs` source file."""
    norm = normalize_posix_path(path)
    return not _is_ignored_path(norm) and norm.endswith(".rs")


def _is_config_path(posix_path: str) -> bool:
    if _is_ignored_path(posix_path):
        return False
    name = posix_path.rsplit("/", 1)[-1]
    if name in _CONFIG_FILENAMES:
        return True
    return posix_path == ".cargo/config.toml" or posix_path.endswith("/.cargo/config.toml")


def _is_scratch_materialized(posix_path: str) -> bool:
    if _is_ignored_path(posix_path):
        return False
    if _is_rs_source(posix_path) or _is_config_path(posix_path):
        return True
    return posix_path.rsplit("/", 1)[-1] == "build.rs"


def _load_rust_parser() -> Any:
    try:
        from tree_sitter_language_pack import get_parser
    except ImportError as exc:
        raise AdapterUnavailable(
            "tree-sitter-language-pack is required for Rust extraction; install with `uv sync --extra graph`."
        ) from exc
    try:
        return get_parser("rust")
    except Exception as exc:
        raise AdapterUnavailable(f"failed to initialize tree-sitter Rust parser: {exc}") from exc


def _decode_source(raw: bytes) -> str | None:
    if b"\x00" in raw:
        return None
    return raw.decode("utf-8", errors="replace")


def _truncate_detail(text: str, max_len: int = 160) -> str:
    single = " ".join(text.split())
    if len(single) <= max_len:
        return single
    return single[: max_len - 3] + "..."


def _unc_id(*parts: str) -> str:
    return "unc:" + sha(enc("unc/rs", *parts)).split(":", 1)[1][:16]


def _col_1based(line_bytes: bytes, byte_col: int) -> int:
    if byte_col <= 0:
        return 1
    prefix = line_bytes[:byte_col].decode("utf-8", errors="replace")
    return len(prefix) + 1


def _span_from_node(rel_path: str, line_bytes: list[bytes], node: Any) -> Span:
    s_row, s_bcol = node.start_point
    e_row, e_bcol = node.end_point
    line = s_row + 1
    end_line = e_row + 1
    s_lb = line_bytes[s_row] if 0 <= s_row < len(line_bytes) else b""
    e_lb = line_bytes[e_row] if 0 <= e_row < len(line_bytes) else b""
    col = _col_1based(s_lb, s_bcol)
    end_col = _col_1based(e_lb, e_bcol)
    if end_line < line:
        end_line = line
        end_col = col
    elif end_line == line and end_col < col:
        end_col = col
    return Span(file=rel_path, line=line, col=col, end_line=end_line, end_col=end_col)


def _node_pos0(line_bytes: list[bytes], node: Any) -> tuple[int, int]:
    row0, bcol = node.start_point
    lb = line_bytes[row0] if 0 <= row0 < len(line_bytes) else b""
    return (int(row0), utf16_col(lb, int(bcol)))


def _node_text(source_bytes: bytes, node: Any) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _normalize_tokens(
    node: Any,
    source_bytes: bytes,
    *,
    masked_ranges: set[tuple[int, int]] | None = None,
) -> str:
    tokens: list[str] = []

    def walk(cur: Any) -> None:
        if cur.type in ("line_comment", "block_comment"):
            return
        if masked_ranges and (cur.start_byte, cur.end_byte) in masked_ranges:
            tokens.append("_")
            return
        if cur.child_count == 0:
            tok = _node_text(source_bytes, cur).strip()
            if tok:
                tokens.append(tok)
            return
        for ch in cur.children:
            walk(ch)

    walk(node)
    return " ".join(tokens)


def _hash_cst_body(
    rel_path: str,
    node: Any | None,
    source_bytes: bytes,
    *,
    masked_ranges: AbstractSet[tuple[int, int]] = frozenset(),
    excluded_route_spans: AbstractSet[tuple[str, int, int]] = frozenset(),
) -> str:
    if node is None:
        return sha(enc("rs-body/1", "none"))

    chunks: list[bytes] = [enc("rs-body/1")]

    def walk(cur: Any) -> None:
        if cur.type in ("line_comment", "block_comment"):
            return
        if (cur.start_byte, cur.end_byte) in masked_ranges:
            chunks.append(enc("mask"))
            return
        if excluded_route_spans and (rel_path, cur.start_byte, cur.end_byte) in excluded_route_spans:
            if cur.type == "call_expression":
                fn_node = cur.child_by_field_name("function")
                if fn_node is not None and fn_node.type == "field_expression":
                    recv = fn_node.child_by_field_name("value")
                    if recv is not None:
                        walk(recv)
                        return
            chunks.append(enc("route-skip"))
            return
        if cur.child_count == 0:
            chunks.append(enc("tok", cur.type, _node_text(source_bytes, cur)))
            return
        kept = [
            ch
            for ch in cur.children
            if ch.type not in ("line_comment", "block_comment")
            and not (
                cur.type == "block"
                and excluded_route_spans
                and (rel_path, ch.start_byte, ch.end_byte) in excluded_route_spans
            )
        ]
        chunks.append(enc("node", cur.type, str(len(kept))))
        for ch in kept:
            walk(ch)

    walk(node)
    return sha(b"".join(chunks))


def _visibility_text(node: Any, source_bytes: bytes) -> str:
    for ch in node.children:
        if ch.type == "visibility_modifier":
            return _normalize_tokens(ch, source_bytes)
    return ""


def _is_pub_exported(vis_text: str) -> bool:
    return vis_text == "pub"


def _collect_preceding_attrs(node: Any) -> list[Any]:
    parent = node.parent
    if parent is None:
        return []
    siblings = parent.children
    idx = -1
    for i, ch in enumerate(siblings):
        if ch.start_byte == node.start_byte and ch.end_byte == node.end_byte and ch.type == node.type:
            idx = i
            break
    if idx <= 0:
        return []
    attrs: list[Any] = []
    j = idx - 1
    while j >= 0:
        prev = siblings[j]
        if prev.type == "attribute_item":
            attrs.append(prev)
            j -= 1
            continue
        if prev.type in ("line_comment", "block_comment"):
            j -= 1
            continue
        break
    attrs.reverse()
    return attrs


_WORD_END_RE = re.compile(r"[A-Za-z0-9_]")
_WORD_START_RE = re.compile(r"[A-Za-z0-9_']")


def _compact_tokens(node: Any | None, source_bytes: bytes) -> str:
    """Comment-free token text with spaces kept only between two word tokens (`From<&'a str>`, `dyn Store`)."""
    if node is None:
        return ""
    out = ""
    for tok in _normalize_tokens(node, source_bytes).split(" "):
        if out and _WORD_END_RE.match(out[-1]) and _WORD_START_RE.match(tok[:1]):
            out += " "
        out += tok
    return out


def _id_safe(text: str) -> str:
    """Disambiguator text that cannot split a dotted qualified name (`_nearest_symbol` walks `.` boundaries)."""
    return text.replace(".", "_").replace("#", "_")


def _cfg_text(node: Any, source_bytes: bytes) -> str:
    """The item's own `#[cfg(...)]` attributes, compacted (`cfg(not(feature="alt"))`), comma-joined."""
    parts: list[str] = []
    for attr_item in _collect_preceding_attrs(node):
        attr = next((ch for ch in attr_item.children if ch.type == "attribute"), None)
        if attr is None:
            continue
        name = next((ch for ch in attr.children if ch.type in ("identifier", "scoped_identifier")), None)
        if name is not None and _node_text(source_bytes, name).strip() == "cfg":
            parts.append(_compact_tokens(attr, source_bytes))
    return _id_safe(",".join(parts))


@dataclass(frozen=True)
class _SerdeMeta:
    has_derive_default: bool = False
    has_derive_deserialize: bool = False
    has_derive_serialize: bool = False
    has_serde_default: bool = False
    serde_default_fn: str | None = None
    serde_rename: str | None = None
    serde_rename_all: str | None = None
    serde_skip: bool = False
    serde_flatten: bool = False
    derive_default_pos0: tuple[int, int] | None = None
    serde_skip_deserializing: bool = False  # `skip` / `skip_deserializing`: never read from input


def _strip_quotes(raw: str) -> str:
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        return raw[1:-1]
    return raw


def _split_top_level_csv(text: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    in_str = False
    escaped = False
    for ch in text:
        if escaped:
            cur.append(ch)
            escaped = False
            continue
        if in_str:
            cur.append(ch)
            if ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            cur.append(ch)
        elif ch in ("(", "[", "{"):
            depth += 1
            cur.append(ch)
        elif ch in (")", "]", "}"):
            depth = max(0, depth - 1)
            cur.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if cur:
        parts.append("".join(cur))
    return parts


def _parse_serde_attrs(
    attrs: Sequence[Any],
    source_bytes: bytes,
    line_bytes: list[bytes],
) -> _SerdeMeta:
    has_derive_default = False
    has_derive_deserialize = False
    has_derive_serialize = False
    has_serde_default = False
    serde_default_fn: str | None = None
    serde_rename: str | None = None
    serde_rename_all: str | None = None
    serde_skip = False
    serde_skip_de = False
    serde_flatten = False
    derive_default_pos0: tuple[int, int] | None = None

    for attr_item in attrs:
        attr_node = next((ch for ch in attr_item.children if ch.type == "attribute"), None)
        if attr_node is None:
            continue
        ident = next(
            (ch for ch in attr_node.children if ch.type in ("identifier", "scoped_identifier")),
            None,
        )
        if ident is None:
            continue
        attr_name = _node_text(source_bytes, ident).strip()
        args = attr_node.child_by_field_name("arguments")
        if args is None:
            args = next((ch for ch in attr_node.children if ch.type == "token_tree"), None)
        if attr_name == "derive" and args is not None:
            inner = _node_text(source_bytes, args).strip("()")
            for item in inner.split(","):
                stem = item.strip().rsplit("::", 1)[-1]
                if stem == "Default":
                    has_derive_default = True
                    derive_default_pos0 = _node_pos0(line_bytes, attr_node)
                elif stem == "Deserialize":
                    has_derive_deserialize = True
                elif stem == "Serialize":
                    has_derive_serialize = True
        elif attr_name == "serde" and args is not None:
            inner = _node_text(source_bytes, args).strip()
            if inner.startswith("(") and inner.endswith(")"):
                inner = inner[1:-1]
            # Split top-level comma items inside #[serde(...)]
            for raw_part in _split_top_level_csv(inner):
                part = raw_part.strip()
                if not part:
                    continue
                if part == "default":
                    has_serde_default = True
                elif part.startswith("default") and "=" in part:
                    _, rhs = part.split("=", 1)
                    has_serde_default = True
                    serde_default_fn = _strip_quotes(rhs.strip())
                elif part.startswith("rename_all") and "=" in part:
                    _, rhs = part.split("=", 1)
                    serde_rename_all = _strip_quotes(rhs.strip())
                elif part.startswith("rename") and "=" in part:
                    _, rhs = part.split("=", 1)
                    serde_rename = _strip_quotes(rhs.strip())
                elif part in ("skip", "skip_deserializing", "skip_serializing"):
                    serde_skip = True
                    serde_skip_de = serde_skip_de or part != "skip_serializing"
                elif part == "flatten":
                    serde_flatten = True

    return _SerdeMeta(
        has_derive_default=has_derive_default,
        has_derive_deserialize=has_derive_deserialize,
        has_derive_serialize=has_derive_serialize,
        has_serde_default=has_serde_default,
        serde_default_fn=serde_default_fn,
        serde_rename=serde_rename,
        serde_rename_all=serde_rename_all,
        serde_skip=serde_skip,
        serde_flatten=serde_flatten,
        derive_default_pos0=derive_default_pos0,
        serde_skip_deserializing=serde_skip_de,
    )


def _type_stem(type_node: Any | None, source_bytes: bytes) -> str:
    if type_node is None:
        return ""
    t = type_node.type
    if t in ("type_identifier", "primitive_type", "identifier"):
        return _node_text(source_bytes, type_node).strip()
    if t == "scoped_type_identifier":
        name = type_node.child_by_field_name("name")
        if name is not None:
            return _node_text(source_bytes, name).strip()
        return _normalize_tokens(type_node, source_bytes)
    if t == "generic_type":
        inner = type_node.child_by_field_name("type")
        return _type_stem(inner, source_bytes)
    if t in ("reference_type", "pointer_type"):
        inner = type_node.child_by_field_name("type")
        return _type_stem(inner, source_bytes)
    return _normalize_tokens(type_node, source_bytes)


def _is_option_type(type_node: Any | None, source_bytes: bytes) -> bool:
    if type_node is None or type_node.type != "generic_type":
        return False
    base = type_node.child_by_field_name("type")
    if base is None:
        return False
    base_txt = _normalize_tokens(base, source_bytes).replace(" ", "")
    return base_txt in _OPTION_PATH_NAMES


def _unwrap_parens(node: Any) -> Any:
    cur = node
    while cur is not None and cur.type == "parenthesized_expression":
        inner = next((ch for ch in cur.children if ch.is_named), None)
        if inner is None:
            break
        cur = inner
    return cur


def _unwrap_single_expr_block(node: Any) -> Any | None:
    cur = _unwrap_parens(node)
    if cur is None:
        return None
    if cur.type != "block":
        return cur
    named = [ch for ch in cur.children if ch.is_named and ch.type not in ("line_comment", "block_comment")]
    if len(named) != 1:
        return None
    only = named[0]
    if only.type == "return_expression":
        return next((ch for ch in only.children if ch.is_named), None)
    if only.type == "expression_statement":
        return next((ch for ch in only.children if ch.is_named), None)
    return only


def _param_name(pattern_node: Any | None, source_bytes: bytes, idx: int) -> str:
    if pattern_node is None:
        return f"_{idx}"
    cur = pattern_node
    if cur.type == "mut_pattern":
        inner = next((ch for ch in cur.children if ch.is_named and ch.type != "mutable_specifier"), None)
        if inner is not None:
            cur = inner
    if cur.type == "identifier":
        name = _node_text(source_bytes, cur).strip()
        return name if name and name != "_" else f"_{idx}"
    return f"_{idx}"


def _detect_option_defaults(
    body_node: Any | None,
    opt_params: set[str],
    source_bytes: bytes,
) -> tuple[tuple[tuple[str, str], ...], set[tuple[int, int]]]:
    if body_node is None or not opt_params:
        return (), set()

    found: dict[str, str] = {}
    masked: set[tuple[int, int]] = set()

    def record(param: str, expr_node: Any | None) -> None:
        if param not in opt_params or expr_node is None:
            return
        expr = _unwrap_single_expr_block(expr_node)
        if expr is None:
            return
        if param not in found:
            found[param] = _normalize_tokens(expr, source_bytes)
        masked.add((expr.start_byte, expr.end_byte))

    def walk(node: Any) -> None:
        if node.type == "function_item":
            return
        if node.type == "call_expression":
            fn_node = node.child_by_field_name("function")
            args_node = node.child_by_field_name("arguments")
            if fn_node is not None and fn_node.type == "field_expression" and args_node is not None:
                recv = _unwrap_parens(fn_node.child_by_field_name("value"))
                method = fn_node.child_by_field_name("field")
                if recv is not None and recv.type == "identifier" and method is not None:
                    pname = _node_text(source_bytes, recv).strip()
                    mname = _node_text(source_bytes, method).strip()
                    arg_exprs = [ch for ch in args_node.children if ch.is_named]
                    if pname in opt_params and len(arg_exprs) == 1:
                        arg = arg_exprs[0]
                        if mname == "unwrap_or":
                            record(pname, arg)
                        elif mname == "unwrap_or_else" and arg.type == "closure_expression":
                            cparams = arg.child_by_field_name("parameters")
                            has_params = cparams is not None and any(ch.is_named for ch in cparams.children)
                            if not has_params:
                                record(pname, arg.child_by_field_name("body"))
        elif node.type == "if_expression":
            cond = node.child_by_field_name("condition")
            alt = node.child_by_field_name("alternative")
            if cond is not None and cond.type == "let_condition" and alt is not None:
                pat = cond.child_by_field_name("pattern")
                val = _unwrap_parens(cond.child_by_field_name("value"))
                if val is not None and val.type == "identifier":
                    pname = _node_text(source_bytes, val).strip()
                    pat_type = pat.child_by_field_name("type") if pat is not None else None
                    pat_stem = (
                        _normalize_tokens(pat_type, source_bytes).replace(" ", "")
                        if pat_type is not None
                        else ""
                    )
                    if pname in opt_params and pat_stem in _SOME_VARIANT_NAMES:
                        else_block = next((ch for ch in alt.children if ch.type == "block"), None)
                        if else_block is not None:
                            record(pname, else_block)
        elif node.type == "match_expression":
            val = _unwrap_parens(node.child_by_field_name("value"))
            mbody = node.child_by_field_name("body")
            if val is not None and val.type == "identifier" and mbody is not None:
                pname = _node_text(source_bytes, val).strip()
                if pname in opt_params:
                    for arm in mbody.children:
                        if arm.type != "match_arm":
                            continue
                        pat = arm.child_by_field_name("pattern")
                        pat_txt = _normalize_tokens(pat, source_bytes).replace(" ", "") if pat is not None else ""
                        if pat_txt in _NONE_VARIANT_NAMES:
                            record(pname, arm.child_by_field_name("value"))

        for ch in node.children:
            walk(ch)

    walk(body_node)
    return tuple(sorted(found.items())), masked


def _find_returned_struct_expr(body_node: Any | None) -> Any | None:
    if body_node is None or body_node.type != "block":
        return None
    named = [ch for ch in body_node.children if ch.is_named and ch.type not in ("line_comment", "block_comment")]
    if not named:
        return None
    tail = named[-1]
    if tail.type == "struct_expression":
        return tail
    if tail.type == "return_expression":
        inner = next((ch for ch in tail.children if ch.is_named), None)
        if inner is not None and inner.type == "struct_expression":
            return inner
    return None


def _detect_impl_default_fields(
    body_node: Any | None,
    source_bytes: bytes,
) -> tuple[tuple[tuple[str, str], ...], set[tuple[int, int]]]:
    struct_expr = _find_returned_struct_expr(body_node)
    if struct_expr is None:
        return (), set()
    field_list = struct_expr.child_by_field_name("body")
    if field_list is None or field_list.type != "field_initializer_list":
        return (), set()
    defaults: dict[str, str] = {}
    masked: set[tuple[int, int]] = set()
    # When the literal is only `field: value` / `field` entries, `defaults` describes it completely: mask the whole
    # list so a field added to it (with its default) is a defaults change, not a body change every
    # `..Default::default()` caller would meet as behaviour.
    entry_types = ("field_initializer", "shorthand_field_initializer", "line_comment", "block_comment")
    if all(ch.type in entry_types for ch in field_list.named_children):
        masked.add((field_list.start_byte, field_list.end_byte))
    for ch in field_list.children:
        if ch.type == "field_initializer":
            fnode = ch.child_by_field_name("field")
            vnode = ch.child_by_field_name("value")
            if fnode is not None and vnode is not None:
                fname = _node_text(source_bytes, fnode).strip()
                defaults[fname] = _normalize_tokens(vnode, source_bytes)
                masked.add((vnode.start_byte, vnode.end_byte))
        elif ch.type == "shorthand_field_initializer":
            ident = next((c for c in ch.children if c.type == "identifier"), None)
            if ident is not None:
                fname = _node_text(source_bytes, ident).strip()
                defaults[fname] = fname
    return tuple(sorted(defaults.items())), masked


def _is_none_arg(expr_node: Any, source_bytes: bytes) -> bool:
    cur = _unwrap_parens(expr_node)
    if cur is None:
        return False
    txt = _normalize_tokens(cur, source_bytes).replace(" ", "")
    return txt in _NONE_VARIANT_NAMES


def _type_contains_dyn(node: Any | None, source_bytes: bytes) -> set[str]:
    """Return trait stem names appearing inside `dyn Trait` in `node`."""
    traits: set[str] = set()
    if node is None:
        return traits

    def walk(cur: Any) -> None:
        if cur.type == "dynamic_type":
            tr = cur.child_by_field_name("trait")
            if tr is not None:
                stem = _type_stem(tr, source_bytes)
                if stem:
                    traits.add(stem)
            return
        for ch in cur.children:
            walk(ch)

    walk(node)
    return traits


def _has_node_type(node: Any | None, node_type: str) -> bool:
    stack = [node] if node is not None else []
    while stack:
        cur = stack.pop()
        if cur.type == node_type:
            return True
        stack.extend(cur.children)
    return False


def _is_default_call_expr(call_node: Any, source_bytes: bytes) -> bool:
    fn_node = call_node.child_by_field_name("function")
    if fn_node is None:
        return False
    if fn_node.type == "generic_function":
        fn_node = fn_node.child_by_field_name("function")
        if fn_node is None:
            return False
    txt = _normalize_tokens(fn_node, source_bytes).replace(" ", "")
    return txt == "Default::default" or txt.endswith("::default")


def _extract_macro_name(macro_node: Any, source_bytes: bytes) -> tuple[str, str]:
    full = _normalize_tokens(macro_node, source_bytes).replace(" ", "")
    stem = full.rsplit("::", 1)[-1]
    return full, stem


def _is_exempt_macro(full_name: str, stem: str) -> bool:
    if stem in _EXEMPT_MACROS or full_name in _EXEMPT_MACROS:
        return True
    return any(full_name.startswith(prefix) for prefix in _EXEMPT_MACRO_PREFIXES)


def _deserialize_call_target_name(fn_node: Any, source_bytes: bytes) -> str:
    cur = fn_node
    if cur.type == "generic_function":
        cur = cur.child_by_field_name("function")
    if cur is None:
        return ""
    if cur.type == "identifier":
        return _node_text(source_bytes, cur).strip()
    if cur.type == "scoped_identifier":
        name = cur.child_by_field_name("name")
        return _node_text(source_bytes, name).strip() if name is not None else ""
    if cur.type == "field_expression":
        field_node = cur.child_by_field_name("field")
        return _node_text(source_bytes, field_node).strip() if field_node is not None else ""
    return ""


@dataclass(frozen=True)
class _FieldMeta:
    name: str
    symbol_id: str
    normalized_type: str
    is_option: bool
    has_serde_default: bool
    serde_default_fn: str | None
    serde_rename: str | None
    serde_skip: bool
    serde_flatten: bool
    span: Span
    ident_pos0: tuple[int, int]


@dataclass(frozen=True)
class _StructMeta:
    symbol_id: str
    name: str
    qual_name: str
    is_tuple_struct: bool
    has_derive_default: bool
    has_derive_deserialize: bool
    has_derive_serialize: bool
    serde_rename_all: str | None
    fields: tuple[_FieldMeta, ...]
    all_fields: tuple[str, ...]
    required_fields: tuple[str, ...]
    derive_default_pos0: tuple[int, int] | None = None


@dataclass(frozen=True)
class _FnMeta:
    symbol_id: str
    name: str
    qual_name: str
    body_node: Any | None
    masked_ranges: frozenset[tuple[int, int]]
    return_type_text: str
    is_trait_decl: bool
    trait_method_name: str | None
    impl_trait_name: str | None
    impl_target_name: str | None


@dataclass(frozen=True)
class _QuerySite:
    """A source location to query with `rust-analyzer` `textDocument/definition`."""

    pos0: tuple[int, int]
    kind: str  # call | method_call | struct_name | field_init | shorthand_field | field_access | ...
    source_id: str
    span: Span
    detail: str
    ref_kind: RefKind
    arg_texts: tuple[str, ...] = ()
    arg_is_none: tuple[bool, ...] = ()
    arity: int | None = None
    explicit_fields: tuple[str, ...] = ()
    has_base_initializer: bool = False
    is_default_base: bool = False
    default_call_pos0: tuple[int, int] | None = None
    # How a method call's receiver dispatches when the call resolves to a trait method declaration, decided from the
    # receiver's own declared type: "dyn" (a `dyn Trait` binding or cast), "static" (a typed binding without `dyn`,
    # such as a generic `T`), "probe" (a field or call result: look up what `receiver_pos0` resolves to), or ""
    # (unknown, treated as dynamic: an uncertainty never holds).
    receiver_mode: str = ""
    receiver_pos0: tuple[int, int] | None = None
    is_deserialize_site: bool = False
    field_name: str = ""
    struct_pos0: tuple[int, int] | None = None
    impl_method_ids: tuple[str, ...] = ()
    has_rest_pattern: bool = False  # a `..` in a tuple-struct pattern: it survives a layout change
    match_group: int = -1  # `match_arm_variant`: start byte of the match whose arms all name enum variants


@dataclass(frozen=True)
class _MacroCallSite:
    full_name: str
    stem: str
    source_id: str
    span: Span
    detail: str
    macro_pos0: tuple[int, int]


@dataclass
class _ParsedRustFile:
    rel_path: str
    blob_sha: str
    source_bytes: bytes
    line_bytes: list[bytes]
    tree: Any
    symbols: list[Symbol] = field(default_factory=list)
    symbol_by_id: dict[str, Symbol] = field(default_factory=dict)
    ident_to_sym: dict[tuple[int, int], Symbol] = field(default_factory=dict)
    enum_variant_ranges: list[tuple[int, int, str]] = field(default_factory=list)  # (start, end, variant id)
    variant_enum: dict[str, str] = field(default_factory=dict)  # variant symbol id -> enum symbol id
    struct_meta: dict[str, _StructMeta] = field(default_factory=dict)
    fn_meta: dict[str, _FnMeta] = field(default_factory=dict)
    trait_method_ids: set[str] = field(default_factory=set)
    query_sites: list[_QuerySite] = field(default_factory=list)
    macro_defs: dict[str, str] = field(default_factory=dict)
    macro_calls: list[_MacroCallSite] = field(default_factory=list)
    serde_default_fns: list[tuple[str, str, Span]] = field(default_factory=list)  # (source_id, fn_name, span)
    local_fn_by_name: dict[str, str] = field(default_factory=dict)
    # Fields whose declared type holds a `dyn Trait`, and functions/methods whose return type does: a method call on
    # such a field or call result dispatches dynamically.
    dyn_typed_ids: set[str] = field(default_factory=set)
    # Functions/methods returning an opaque `impl Trait`: a call on the result has an unknown concrete receiver.
    opaque_return_ids: set[str] = field(default_factory=set)

    def build_symbols(
        self,
        excluded_route_spans: AbstractSet[tuple[str, int, int]] | None = None,
    ) -> tuple[Symbol, ...]:
        """Return symbols, recomputing function body hashes if static Axum route spans are excluded."""
        if not excluded_route_spans:
            return tuple(self.symbols)
        out: list[Symbol] = []
        for sym in self.symbols:
            fmeta = self.fn_meta.get(sym.id)
            if fmeta is not None and fmeta.body_node is not None:
                new_hash = _hash_cst_body(
                    self.rel_path,
                    fmeta.body_node,
                    self.source_bytes,
                    masked_ranges=fmeta.masked_ranges,
                    excluded_route_spans=excluded_route_spans,
                )
                if new_hash != sym.body_hash:
                    sym = Symbol(
                        id=sym.id,
                        kind=sym.kind,
                        name=sym.name,
                        span=sym.span,
                        signature=sym.signature,
                        defaults=sym.defaults,
                        body_hash=new_hash,
                        exports=sym.exports,
                        positional=sym.positional,
                    )
            out.append(sym)
        return tuple(out)


def _format_fn_signature(
    fn_node: Any,
    source_bytes: bytes,
    *,
    is_trait_impl_method: bool = False,
) -> tuple[str, tuple[str, ...], set[str], str]:
    vis = _visibility_text(fn_node, source_bytes)
    mods: list[str] = []
    for ch in fn_node.children:
        if ch.type == "function_modifiers":
            mods.append(_normalize_tokens(ch, source_bytes))
    tparams_node = fn_node.child_by_field_name("type_parameters")
    tparams = _normalize_tokens(tparams_node, source_bytes) if tparams_node is not None else ""
    params_node = fn_node.child_by_field_name("parameters")
    param_sigs: list[str] = []
    positional: list[str] = []
    opt_params: set[str] = set()
    if params_node is not None:
        pos_idx = 0
        for ch in params_node.children:
            if ch.type == "self_parameter":
                param_sigs.append(_normalize_tokens(ch, source_bytes))
            elif ch.type == "parameter":
                pat = ch.child_by_field_name("pattern")
                ty = ch.child_by_field_name("type")
                pname = _param_name(pat, source_bytes, pos_idx)
                positional.append(pname)
                pos_idx += 1
                if _is_option_type(ty, source_bytes):
                    opt_params.add(pname)
                param_sigs.append(_normalize_tokens(ty, source_bytes) if ty is not None else "_")
            elif ch.type == "variadic_parameter":
                param_sigs.append("...")
    ret_node = fn_node.child_by_field_name("return_type")
    ret_str = _normalize_tokens(ret_node, source_bytes) if ret_node is not None else "()"
    where_node = next((ch for ch in fn_node.children if ch.type == "where_clause"), None)
    where_str = f" {_normalize_tokens(where_node, source_bytes)}" if where_node is not None else ""

    prefix_parts = [p for p in (vis, *mods, "fn" + tparams) if p]
    if is_trait_impl_method and vis:
        prefix_parts = [p for p in (*mods, "fn" + tparams) if p]
    sig = f"{' '.join(prefix_parts)} ({', '.join(param_sigs)}) -> {ret_str}{where_str}"
    return sig, tuple(positional), opt_params, ret_str


_UNTYPED_BINDING = "<untyped>"  # marker in a binding's trait set: some binding of the name has no declared type


def _collect_local_bindings(params_node: Any | None, body_node: Any | None, source_bytes: bytes) -> dict[str, set[str]]:
    """Map local variable / parameter names in a function scope to any `dyn Trait` names in their types.

    A `let` without a type annotation (and no `dyn` in its value) or an untyped closure parameter adds
    `_UNTYPED_BINDING`: its receiver type is unknown to the syntax, so it is never taken as statically dispatched.
    """
    bindings: dict[str, set[str]] = {}

    def add_pat(pat: Any | None, dyn_traits: set[str]) -> None:
        if pat is None:
            return
        if pat.type == "identifier":
            name = _node_text(source_bytes, pat).strip()
            if name and name != "_":
                bindings.setdefault(name, set()).update(dyn_traits)
            return
        for ch in pat.children:
            if ch.type in ("identifier", "mut_pattern", "tuple_pattern", "struct_pattern", "tuple_struct_pattern"):
                add_pat(ch, dyn_traits)

    if params_node is not None:
        for ch in params_node.children:
            if ch.type == "parameter":
                pat = ch.child_by_field_name("pattern")
                ty = ch.child_by_field_name("type")
                add_pat(pat, _type_contains_dyn(ty, source_bytes))
            elif ch.type == "self_parameter":
                bindings.setdefault("self", set())

    if body_node is not None:
        stack: list[Any] = [body_node]
        while stack:
            cur = stack.pop()
            if cur.type == "function_item":
                continue
            if cur.type == "let_declaration":
                pat = cur.child_by_field_name("pattern")
                ty = cur.child_by_field_name("type")
                val = cur.child_by_field_name("value")
                dyn = _type_contains_dyn(ty, source_bytes) | _type_contains_dyn(val, source_bytes)
                add_pat(pat, dyn if ty is not None or dyn else {_UNTYPED_BINDING})
            elif cur.type == "closure_expression":
                cparams = cur.child_by_field_name("parameters")
                if cparams is not None:
                    for ch in cparams.children:
                        if ch.type == "parameter":
                            c_ty = ch.child_by_field_name("type")
                            add_pat(
                                ch.child_by_field_name("pattern"),
                                _type_contains_dyn(c_ty, source_bytes) if c_ty is not None else {_UNTYPED_BINDING},
                            )
                        elif ch.type == "identifier":
                            add_pat(ch, {_UNTYPED_BINDING})
            stack.extend(reversed(cur.children))

    return bindings


def _call_target_name_node(fn_node: Any) -> Any | None:
    cur = fn_node
    while cur is not None and cur.type == "generic_function":
        cur = cur.child_by_field_name("function")
    if cur is None:
        return None
    if cur.type == "identifier":
        return cur
    if cur.type == "scoped_identifier":
        return cur.child_by_field_name("name")
    if cur.type == "field_expression":
        return cur.child_by_field_name("field")
    return None


def _is_write_lvalue(node: Any) -> bool:
    cur = node
    parent = cur.parent
    while parent is not None and parent.type == "parenthesized_expression":
        cur = parent
        parent = cur.parent
    if parent is None:
        return False
    if parent.type in ("assignment_expression", "compound_assignment_expr"):
        left = parent.child_by_field_name("left")
        return left is not None and left.start_byte == cur.start_byte and left.end_byte == cur.end_byte
    return False


def _parse_rust_file(
    rel_path: str,
    raw_bytes: bytes,
    parser: Any,
    *,
    blob_sha: str | None = None,
) -> _ParsedRustFile:
    b_sha = blob_sha if blob_sha is not None else sha(raw_bytes)
    text = _decode_source(raw_bytes)
    if text is None:
        empty_tree = parser.parse(b"")
        return _ParsedRustFile(
            rel_path=rel_path,
            blob_sha=b_sha,
            source_bytes=b"",
            line_bytes=[b""],
            tree=empty_tree,
        )

    source_bytes = raw_bytes
    line_bytes = source_bytes.splitlines() or [b""]
    tree = parser.parse(source_bytes)
    parsed = _ParsedRustFile(
        rel_path=rel_path,
        blob_sha=b_sha,
        source_bytes=source_bytes,
        line_bytes=line_bytes,
        tree=tree,
    )
    seen_ids: set[str] = set()

    def unique_id(base: str, disambig: str) -> str:
        """`base`, or for a later twin with the same base `base[<disambig>]` (its cfg / impl header / item kind
        text), then `~2`, `~3`... among textually identical twins. Never a line number: ids survive line shifts."""
        if base not in seen_ids:
            return base
        cand = f"{base}[{disambig}]" if disambig else base
        if cand not in seen_ids:
            return cand
        n = 2
        while f"{cand}~{n}" in seen_ids:
            n += 1
        return f"{cand}~{n}"

    def disambig(node: Any, kind_word: str, extra: str = "") -> str:
        """Stable twin-disambiguating content: the item's cfg attributes plus `extra` (an impl header), else the
        item kind (a field and a same-named getter method share `S.name`)."""
        text = ",".join(p for p in (extra, _cfg_text(node, source_bytes)) if p)
        return _id_safe(text) if text else kind_word

    def add_sym(sym: Symbol, ident_node: Any | None = None) -> None:
        seen_ids.add(sym.id)
        parsed.symbols.append(sym)
        parsed.symbol_by_id[sym.id] = sym
        if ident_node is not None:
            parsed.ident_to_sym[_node_pos0(line_bytes, ident_node)] = sym

    def collect_decls(node: Any, mod_prefix: str) -> None:
        for ch in node.children:
            t = ch.type
            if t == "mod_item":
                m_ident = ch.child_by_field_name("name")
                m_body = ch.child_by_field_name("body")
                if m_ident is not None and m_body is not None:
                    m_name = _node_text(source_bytes, m_ident).strip()
                    next_prefix = f"{mod_prefix}{m_name}."
                    collect_decls(m_body, next_prefix)
            elif t == "function_item":
                collect_fn(ch, qual_prefix=mod_prefix, kind="fn", parent_fn=None)
            elif t == "struct_item":
                collect_struct(ch, mod_prefix=mod_prefix)
            elif t == "enum_item":
                collect_enum(ch, mod_prefix=mod_prefix)
            elif t == "trait_item":
                collect_trait(ch, mod_prefix=mod_prefix)
            elif t == "type_item":
                collect_type_alias(ch, mod_prefix=mod_prefix)
            elif t in ("const_item", "static_item"):
                collect_const(ch, mod_prefix=mod_prefix)
            elif t == "impl_item":
                collect_impl(ch, mod_prefix=mod_prefix)
            elif t == "macro_definition":
                m_name_node = ch.child_by_field_name("name")
                if m_name_node is not None:
                    parsed.macro_defs[_node_text(source_bytes, m_name_node).strip()] = rel_path

    def collect_fn(
        fn_node: Any,
        *,
        qual_prefix: str,
        kind: SymbolKind,
        parent_fn: str | None,
        is_trait_decl: bool = False,
        is_trait_impl_method: bool = False,
        impl_trait_name: str | None = None,
        impl_target_name: str | None = None,
        impl_header: str = "",
    ) -> None:
        name_node = fn_node.child_by_field_name("name")
        if name_node is None:
            return
        short_name = _node_text(source_bytes, name_node).strip()
        qual = f"{qual_prefix}{short_name}"
        span = _span_from_node(rel_path, line_bytes, fn_node)
        sym_id = unique_id(f"rs:{rel_path}#{qual}", disambig(fn_node, "fn", impl_header))
        sig, positional, opt_params, ret_str = _format_fn_signature(
            fn_node, source_bytes, is_trait_impl_method=is_trait_impl_method
        )
        body_node = fn_node.child_by_field_name("body")

        impl_default_fields: tuple[tuple[str, str], ...] | None = None
        defaults: tuple[tuple[str, str], ...]
        masked: set[tuple[int, int]]
        if impl_trait_name in _DEFAULT_TRAIT_NAMES and short_name == "default":
            # The field defaults ride on a `<default_fields>` class member (below), not on the method: a field
            # removed from the struct and its `impl Default` is then no default change (delta skips a key a class
            # drops), while a changed or added default still meets the `..Default::default()` callers that omit it.
            impl_default_fields, masked = _detect_impl_default_fields(body_node, source_bytes)
            defaults = ()
        else:
            defaults, masked = _detect_option_defaults(body_node, opt_params, source_bytes)

        body_hash = _hash_cst_body(rel_path, body_node, source_bytes, masked_ranges=masked)
        vis = _visibility_text(fn_node, source_bytes)
        exports = (short_name,) if (_is_pub_exported(vis) or is_trait_impl_method or is_trait_decl) else ()
        sym = Symbol(
            id=sym_id,
            kind=kind,
            name=qual,
            span=span,
            signature=sig,
            defaults=defaults,
            body_hash=body_hash,
            exports=exports,
            positional=positional,
        )
        add_sym(sym, name_node)
        if impl_default_fields is not None:
            # Always present for an `impl Default` (empty when the body is not a struct literal), so a body that
            # stops being a literal removes no member a caller references. Constant signature and body: only the
            # defaults change, and only delta's default rule meets them (the references to it are reads).
            add_sym(
                Symbol(
                    id=f"{sym_id}.<default_fields>",
                    kind="class",
                    name=f"{qual}.<default_fields>",
                    span=span,
                    signature="<default_fields>",
                    defaults=impl_default_fields,
                    body_hash=sha(enc("rs-default-fields/1")),
                    exports=(),
                )
            )
        if parent_fn is None and kind == "fn":
            parsed.local_fn_by_name.setdefault(short_name, sym_id)

        ret_node = fn_node.child_by_field_name("return_type")
        if _type_contains_dyn(ret_node, source_bytes):
            parsed.dyn_typed_ids.add(sym_id)
        if _has_node_type(ret_node, "abstract_type"):
            parsed.opaque_return_ids.add(sym_id)
        parsed.fn_meta[sym_id] = _FnMeta(
            symbol_id=sym_id,
            name=short_name,
            qual_name=qual,
            body_node=body_node,
            masked_ranges=frozenset(masked),
            return_type_text=ret_str,
            is_trait_decl=is_trait_decl,
            trait_method_name=short_name if is_trait_decl else None,
            impl_trait_name=impl_trait_name,
            impl_target_name=impl_target_name,
        )
        if is_trait_decl:
            parsed.trait_method_ids.add(sym_id)

        if body_node is not None:
            for ch in body_node.children:
                if ch.type == "function_item":
                    collect_fn(ch, qual_prefix=f"{sym_id.split('#', 1)[1]}.", kind="fn", parent_fn=sym_id)

    def collect_struct(struct_node: Any, *, mod_prefix: str) -> None:
        name_node = struct_node.child_by_field_name("name")
        if name_node is None:
            return
        short_name = _node_text(source_bytes, name_node).strip()
        qual = f"{mod_prefix}{short_name}"
        span = _span_from_node(rel_path, line_bytes, struct_node)
        sym_id = unique_id(f"rs:{rel_path}#{qual}", disambig(struct_node, "struct"))

        attrs = _collect_preceding_attrs(struct_node)
        s_serde = _parse_serde_attrs(attrs, source_bytes, line_bytes)

        vis = _visibility_text(struct_node, source_bytes)
        tparams_node = struct_node.child_by_field_name("type_parameters")
        tparams = _normalize_tokens(tparams_node, source_bytes) if tparams_node is not None else ""
        where_node = next((ch for ch in struct_node.children if ch.type == "where_clause"), None)
        where_str = f" {_normalize_tokens(where_node, source_bytes)}" if where_node is not None else ""
        exports = (short_name,) if _is_pub_exported(vis) else ()

        body_node = struct_node.child_by_field_name("body")
        if body_node is not None and body_node.type == "field_declaration_list":
            outer_sig = " ".join(p for p in (vis, "struct" + tparams) if p) + where_str
            fields_meta: list[_FieldMeta] = []
            req_field_sigs: list[str] = []
            req_name_set: set[str] = set()
            field_syms: list[Symbol] = []
            for fnode in body_node.children:
                if fnode.type != "field_declaration":
                    continue
                f_ident = fnode.child_by_field_name("name")
                f_ty = fnode.child_by_field_name("type")
                if f_ident is None or f_ty is None:
                    continue
                fname = _node_text(source_bytes, f_ident).strip()
                fvis = _visibility_text(fnode, source_bytes)
                fattrs = _collect_preceding_attrs(fnode)
                f_serde = _parse_serde_attrs(fattrs, source_bytes, line_bytes)
                is_opt = _is_option_type(f_ty, source_bytes)
                norm_ty = _normalize_tokens(f_ty, source_bytes)
                fsig = " ".join(p for p in (fvis, norm_ty) if p)
                opt_tag = "opt" if (is_opt or f_serde.has_serde_default) else "req"
                fhash = sha(enc("rs-field/1", fsig, opt_tag, f_serde.serde_default_fn or ""))
                fqual = f"{qual}.{fname}"
                fid = unique_id(f"{sym_id}.{fname}", disambig(fnode, "field"))
                fspan = _span_from_node(rel_path, line_bytes, fnode)
                fpos0 = _node_pos0(line_bytes, f_ident)
                if _type_contains_dyn(f_ty, source_bytes):
                    parsed.dyn_typed_ids.add(fid)
                fsym = Symbol(
                    id=fid,
                    kind="field",
                    name=fqual,
                    span=fspan,
                    signature=fsig,
                    defaults=(("serde_default", f_serde.serde_default_fn),) if f_serde.serde_default_fn else (),
                    body_hash=fhash,
                    exports=(fname,) if _is_pub_exported(fvis) else (),
                )
                field_syms.append(fsym)
                add_sym(fsym, f_ident)
                fields_meta.append(
                    _FieldMeta(
                        name=fname,
                        symbol_id=fid,
                        normalized_type=norm_ty,
                        is_option=is_opt,
                        has_serde_default=f_serde.has_serde_default,
                        serde_default_fn=f_serde.serde_default_fn,
                        serde_rename=f_serde.serde_rename,
                        serde_skip=f_serde.serde_skip,
                        serde_flatten=f_serde.serde_flatten,
                        span=fspan,
                        ident_pos0=fpos0,
                    )
                )
                if f_serde.serde_default_fn:
                    parsed.serde_default_fns.append((fid, f_serde.serde_default_fn, fspan))
                # Required on input: not Option, no serde default (field or struct level), read from input, and
                # not flattened (a flattened field's keys belong to its own type).
                if not (
                    is_opt
                    or f_serde.has_serde_default
                    or s_serde.has_serde_default
                    or f_serde.serde_skip_deserializing
                    or f_serde.serde_flatten
                ):
                    req_field_sigs.append(f"{fname}:{fsig}")
                    req_name_set.add(fname)

            all_names = tuple(sorted(fm.name for fm in fields_meta))
            req_names = tuple(sorted(req_name_set))
            outer_body_hash = sha(enc("rs-struct-req/1", *req_field_sigs))
            outer_sym = Symbol(
                id=sym_id,
                kind="type",
                name=qual,
                span=span,
                signature=outer_sig,
                defaults=(),
                body_hash=outer_body_hash,
                exports=exports,
            )
            add_sym(outer_sym, name_node)

            all_fields_id = f"{sym_id}.<fields>"
            add_sym(
                Symbol(
                    id=all_fields_id,
                    kind="field",
                    name=f"{qual}.<fields>",
                    span=span,
                    signature="(" + ", ".join(all_names) + ")",
                    defaults=(),
                    body_hash=sha(enc("rs-fields/1", *all_names)),
                    exports=exports,
                )
            )
            # The required set rides in `defaults` (each name -> "", "no default") under a constant signature, as a
            # model class: delta rule 2b meets a Deserialize consumer (an arity-0 reference) only for a field that
            # became required, while a field made Option / given a serde default / removed changes nothing it meets.
            req_fields_id = f"{sym_id}.<required_fields>"
            add_sym(
                Symbol(
                    id=req_fields_id,
                    kind="class",
                    name=f"{qual}.<required_fields>",
                    span=span,
                    signature="<required_fields>",
                    defaults=tuple((name, "") for name in req_names),
                    body_hash=sha(enc("rs-req-fields/1", *req_names)),
                    exports=exports,
                )
            )
            parsed.struct_meta[sym_id] = _StructMeta(
                symbol_id=sym_id,
                name=short_name,
                qual_name=qual,
                is_tuple_struct=False,
                has_derive_default=s_serde.has_derive_default,
                has_derive_deserialize=s_serde.has_derive_deserialize,
                has_derive_serialize=s_serde.has_derive_serialize,
                serde_rename_all=s_serde.serde_rename_all,
                fields=tuple(fields_meta),
                all_fields=all_names,
                required_fields=req_names,
                derive_default_pos0=s_serde.derive_default_pos0,
            )
        elif body_node is not None and body_node.type == "ordered_field_declaration_list":
            elem_sigs: list[str] = []
            for ch in body_node.children:
                if ch.type in ("(", ")", ",", "visibility_modifier", "line_comment", "block_comment", "attribute_item"):
                    continue
                if ch.is_named:
                    elem_sigs.append(_normalize_tokens(ch, source_bytes))
            tuple_sig = "(" + ", ".join(elem_sigs) + ")"
            # The positional layout lives on `<fields>` only (met by constructors and patterns), so a mere mention
            # or `use` of a tuple struct or newtype does not meet a layout change.
            outer_sig = " ".join(p for p in (vis, "struct" + tparams) if p) + where_str
            add_sym(
                Symbol(
                    id=sym_id,
                    kind="type",
                    name=qual,
                    span=span,
                    signature=outer_sig,
                    defaults=(),
                    body_hash=sha(enc("rs-tuple/1", *elem_sigs)),
                    exports=exports,
                ),
                name_node,
            )
            add_sym(
                Symbol(
                    id=f"{sym_id}.<fields>",
                    kind="field",
                    name=f"{qual}.<fields>",
                    span=span,
                    signature=tuple_sig,
                    defaults=(),
                    body_hash=sha(enc("rs-tuple-fields/1", *elem_sigs)),
                    exports=exports,
                )
            )
            parsed.struct_meta[sym_id] = _StructMeta(
                symbol_id=sym_id,
                name=short_name,
                qual_name=qual,
                is_tuple_struct=True,
                has_derive_default=s_serde.has_derive_default,
                has_derive_deserialize=s_serde.has_derive_deserialize,
                has_derive_serialize=s_serde.has_derive_serialize,
                serde_rename_all=s_serde.serde_rename_all,
                fields=(),
                all_fields=(),
                required_fields=(),
                derive_default_pos0=s_serde.derive_default_pos0,
            )
        else:
            outer_sig = " ".join(p for p in (vis, "struct" + tparams) if p) + where_str
            add_sym(
                Symbol(
                    id=sym_id,
                    kind="type",
                    name=qual,
                    span=span,
                    signature=outer_sig,
                    defaults=(),
                    body_hash=sha(enc("rs-unit/1")),
                    exports=exports,
                ),
                name_node,
            )
            parsed.struct_meta[sym_id] = _StructMeta(
                symbol_id=sym_id,
                name=short_name,
                qual_name=qual,
                is_tuple_struct=False,
                has_derive_default=s_serde.has_derive_default,
                has_derive_deserialize=s_serde.has_derive_deserialize,
                has_derive_serialize=s_serde.has_derive_serialize,
                serde_rename_all=s_serde.serde_rename_all,
                fields=(),
                all_fields=(),
                required_fields=(),
                derive_default_pos0=s_serde.derive_default_pos0,
            )

    def collect_enum(enum_node: Any, *, mod_prefix: str) -> None:
        name_node = enum_node.child_by_field_name("name")
        if name_node is None:
            return
        short_name = _node_text(source_bytes, name_node).strip()
        qual = f"{mod_prefix}{short_name}"
        span = _span_from_node(rel_path, line_bytes, enum_node)
        sym_id = unique_id(f"rs:{rel_path}#{qual}", disambig(enum_node, "enum"))
        vis = _visibility_text(enum_node, source_bytes)
        tparams_node = enum_node.child_by_field_name("type_parameters")
        tparams = _normalize_tokens(tparams_node, source_bytes) if tparams_node is not None else ""
        where_node = next((ch for ch in enum_node.children if ch.type == "where_clause"), None)
        where_str = f" {_normalize_tokens(where_node, source_bytes)}" if where_node is not None else ""
        body_node = enum_node.child_by_field_name("body")
        variants_sig = _normalize_tokens(body_node, source_bytes) if body_node is not None else "{}"
        # Variants stay out of the outer signature: a mention, parameter type or `use` of the enum still compiles
        # after a variant is added. Each variant is its own member, and `<variants>` (the variant names) is met
        # only by an exhaustive `match` with no catch-all arm (E0004 when a variant is added).
        sig = " ".join(p for p in (vis, "enum" + tparams) if p) + where_str
        exports = (short_name,) if _is_pub_exported(vis) else ()
        add_sym(
            Symbol(
                id=sym_id,
                kind="type",
                name=qual,
                span=span,
                signature=sig,
                defaults=(),
                body_hash=sha(enc("rs-enum/1", variants_sig)),
                exports=exports,
            ),
            name_node,
        )
        variant_names: list[str] = []
        for ch in body_node.children if body_node is not None else ():
            if ch.type != "enum_variant":
                continue
            v_name_node = ch.child_by_field_name("name")
            if v_name_node is None:
                continue
            v_name = _node_text(source_bytes, v_name_node).strip()
            v_body = ch.child_by_field_name("body")
            v_value = ch.child_by_field_name("value")
            # Shape only (name + fields): a discriminant (`Red = 1`) changes no construction or pattern.
            v_sig = v_name + _compact_tokens(v_body, source_bytes)
            v_id = unique_id(f"{sym_id}.{v_name}", disambig(ch, "variant"))
            add_sym(
                Symbol(
                    id=v_id,
                    kind="field",
                    name=f"{qual}.{v_name}",
                    span=_span_from_node(rel_path, line_bytes, ch),
                    signature=v_sig,
                    defaults=(),
                    body_hash=sha(enc("rs-variant/1", v_sig, _compact_tokens(v_value, source_bytes))),
                    exports=exports,
                ),
                v_name_node,
            )
            parsed.enum_variant_ranges.append((ch.start_byte, ch.end_byte, v_id))
            parsed.variant_enum[v_id] = sym_id
            variant_names.append(v_name)
        names = sorted(set(variant_names))
        add_sym(
            Symbol(
                id=f"{sym_id}.<variants>",
                kind="field",
                name=f"{qual}.<variants>",
                span=span,
                signature="(" + ", ".join(names) + ")",
                defaults=(),
                body_hash=sha(enc("rs-variants/1", *names)),
                exports=exports,
            )
        )

    def collect_trait(trait_node: Any, *, mod_prefix: str) -> None:
        name_node = trait_node.child_by_field_name("name")
        if name_node is None:
            return
        short_name = _node_text(source_bytes, name_node).strip()
        qual = f"{mod_prefix}{short_name}"
        span = _span_from_node(rel_path, line_bytes, trait_node)
        sym_id = unique_id(f"rs:{rel_path}#{qual}", disambig(trait_node, "trait"))
        vis = _visibility_text(trait_node, source_bytes)
        tparams_node = trait_node.child_by_field_name("type_parameters")
        tparams = _normalize_tokens(tparams_node, source_bytes) if tparams_node is not None else ""
        bounds_node = trait_node.child_by_field_name("bounds")
        bounds_str = f": {_normalize_tokens(bounds_node, source_bytes)}" if bounds_node is not None else ""
        where_node = next((ch for ch in trait_node.children if ch.type == "where_clause"), None)
        where_str = f" {_normalize_tokens(where_node, source_bytes)}" if where_node is not None else ""
        body_node = trait_node.child_by_field_name("body")
        items_sig = _normalize_tokens(body_node, source_bytes) if body_node is not None else "{}"
        sig = " ".join(p for p in (vis, "trait" + tparams) if p) + bounds_str + where_str
        add_sym(
            Symbol(
                id=sym_id,
                kind="type",
                name=qual,
                span=span,
                signature=sig,
                defaults=(),
                body_hash=sha(enc("rs-trait/1", items_sig)),
                exports=(short_name,) if _is_pub_exported(vis) else (),
            ),
            name_node,
        )
        if body_node is not None:
            for ch in body_node.children:
                if ch.type in ("function_item", "function_signature_item"):
                    collect_fn(
                        ch,
                        qual_prefix=f"{qual}.",
                        kind="method",
                        parent_fn=None,
                        is_trait_decl=True,
                    )

    def collect_type_alias(type_node: Any, *, mod_prefix: str) -> None:
        name_node = type_node.child_by_field_name("name")
        if name_node is None:
            return
        short_name = _node_text(source_bytes, name_node).strip()
        qual = f"{mod_prefix}{short_name}"
        span = _span_from_node(rel_path, line_bytes, type_node)
        sym_id = unique_id(f"rs:{rel_path}#{qual}", disambig(type_node, "type"))
        vis = _visibility_text(type_node, source_bytes)
        tparams_node = type_node.child_by_field_name("type_parameters")
        tparams = _normalize_tokens(tparams_node, source_bytes) if tparams_node is not None else ""
        where_node = next((ch for ch in type_node.children if ch.type == "where_clause"), None)
        where_str = f" {_normalize_tokens(where_node, source_bytes)}" if where_node is not None else ""
        target_node = type_node.child_by_field_name("type")
        target_str = _normalize_tokens(target_node, source_bytes) if target_node is not None else ""
        sig = " ".join(p for p in (vis, "type" + tparams) if p) + where_str + f" = {target_str}"
        add_sym(
            Symbol(
                id=sym_id,
                kind="type",
                name=qual,
                span=span,
                signature=sig,
                defaults=(),
                body_hash=sha(enc("rs-type/1", target_str)),
                exports=(short_name,) if _is_pub_exported(vis) else (),
            ),
            name_node,
        )

    def collect_const(item_node: Any, *, mod_prefix: str) -> None:
        name_node = item_node.child_by_field_name("name")
        if name_node is None:
            return
        short_name = _node_text(source_bytes, name_node).strip()
        qual = f"{mod_prefix}{short_name}"
        span = _span_from_node(rel_path, line_bytes, item_node)
        sym_id = unique_id(f"rs:{rel_path}#{qual}", disambig(item_node, "const"))
        vis = _visibility_text(item_node, source_bytes)
        kw = "static" if item_node.type == "static_item" else "const"
        is_mut = any(ch.type == "mutable_specifier" for ch in item_node.children)
        if is_mut:
            kw = f"{kw} mut"
        ty_node = item_node.child_by_field_name("type")
        val_node = item_node.child_by_field_name("value")
        ty_str = _normalize_tokens(ty_node, source_bytes) if ty_node is not None else ""
        val_str = _normalize_tokens(val_node, source_bytes) if val_node is not None else ""
        sig = " ".join(p for p in (vis, kw, ty_str) if p)
        add_sym(
            Symbol(
                id=sym_id,
                kind="const",
                name=qual,
                span=span,
                signature=sig,
                defaults=(),
                body_hash=sha(enc("rs-const/1", val_str)),
                exports=(short_name,) if _is_pub_exported(vis) else (),
            ),
            name_node,
        )

    def collect_impl(impl_node: Any, *, mod_prefix: str) -> None:
        type_node = impl_node.child_by_field_name("type")
        body_node = impl_node.child_by_field_name("body")
        if type_node is None or body_node is None:
            return
        type_stem = _type_stem(type_node, source_bytes)
        method_prefix, trait_stem = _impl_method_prefix(impl_node, source_bytes, mod_prefix)
        is_trait_impl = trait_stem is not None
        # `impl Foo<u32>` / `impl Foo<u64>` twins (and cfg'd impls) differ by header and attributes, not by line.
        header = _id_safe(
            ",".join(
                p
                for p in (
                    " ".join(
                        source_bytes[impl_node.start_byte : body_node.start_byte].decode("utf-8", "replace").split()
                    ),
                    _cfg_text(impl_node, source_bytes),
                )
                if p
            )
        )

        for ch in body_node.children:
            if ch.type == "function_item":
                collect_fn(
                    ch,
                    qual_prefix=method_prefix,
                    kind="method",
                    parent_fn=None,
                    is_trait_impl_method=is_trait_impl,
                    impl_trait_name=trait_stem,
                    impl_target_name=type_stem,
                    impl_header=header,
                )

    collect_decls(tree.root_node, "")
    _collect_query_sites(parsed, parser)
    return parsed


def _impl_method_prefix(impl_node: Any, source_bytes: bytes, mod_prefix: str) -> tuple[str, str | None]:
    """Qualified-name prefix of an impl's methods and its trait stem (None for an inherent impl).

    A trait's generic arguments are part of the trait's identity, so `impl From<A> for E` and `impl From<B> for E`
    give `E::From<A>.from` and `E::From<B>.from` whatever else the file holds.
    """
    type_stem = _type_stem(impl_node.child_by_field_name("type"), source_bytes)
    trait_node = impl_node.child_by_field_name("trait")
    if trait_node is None:
        return f"{mod_prefix}{type_stem}.", None
    trait_stem = _type_stem(trait_node, source_bytes)
    trait_key = trait_stem
    if trait_node.type == "generic_type":
        trait_key += _id_safe(_compact_tokens(trait_node.child_by_field_name("type_arguments"), source_bytes))
    return f"{mod_prefix}{type_stem}::{trait_key}.", trait_stem


def _type_ident_node(type_node: Any | None) -> Any | None:
    cur = type_node
    while cur is not None:
        t = cur.type
        if t in ("type_identifier", "identifier"):
            return cur
        if t == "scoped_type_identifier":
            return cur.child_by_field_name("name")
        if t == "generic_type":
            cur = cur.child_by_field_name("type")
            continue
        if t in ("reference_type", "pointer_type"):
            cur = cur.child_by_field_name("type")
            continue
        if t == "scoped_identifier":
            return cur.child_by_field_name("name")
        return None
    return None


def _match_arm_variant_names(match_node: Any) -> list[Any]:
    """Variant-name nodes of a `match` whose every arm pattern names a path variant (`E::A`, `E::B(..)`,
    `E::C { .. }`, or alternatives of those); empty when any arm is anything else (`_`, a binding, a literal,
    a tuple, `Some(..)`...), since such an arm may catch a variant added later."""
    body = match_node.child_by_field_name("body")
    arms = [ch for ch in body.children if ch.type == "match_arm"] if body is not None else []
    names: list[Any] = []
    for arm in arms:
        mp = arm.child_by_field_name("pattern")
        pat = (
            next((ch for ch in mp.named_children if ch.type not in ("line_comment", "block_comment")), None)
            if mp is not None
            else None
        )
        stack = [pat]
        while stack:
            cur = stack.pop()
            if cur is None:
                return []
            if cur.type == "or_pattern":
                stack.extend(ch for ch in cur.named_children if ch.type not in ("line_comment", "block_comment"))
                continue
            path = cur.child_by_field_name("type") if cur.type in ("tuple_struct_pattern", "struct_pattern") else cur
            if path is None or path.type not in ("scoped_identifier", "scoped_type_identifier"):
                return []
            name = path.child_by_field_name("name")
            if name is None:
                return []
            names.append(name)
    return names


def _collect_query_sites(parsed: _ParsedRustFile, parser: Any) -> None:
    source_bytes = parsed.source_bytes
    line_bytes = parsed.line_bytes
    rel_path = parsed.rel_path
    mod_source_id = f"rs:{rel_path}#<module>"

    def add_site(site: _QuerySite) -> None:
        parsed.query_sites.append(site)

    def walk_type(
        type_node: Any | None,
        *,
        source_id: str,
        is_deserialize: bool = False,
    ) -> None:
        if type_node is None:
            return
        t = type_node.type
        if t in ("line_comment", "block_comment"):
            return
        if t in ("type_identifier", "scoped_type_identifier"):
            ident = _type_ident_node(type_node)
            if ident is not None:
                name_txt = _node_text(source_bytes, ident).strip()
                if name_txt not in ("Self",):
                    add_site(
                        _QuerySite(
                            pos0=_node_pos0(line_bytes, ident),
                            kind="type_ref",
                            source_id=source_id,
                            span=_span_from_node(rel_path, line_bytes, type_node),
                            detail=_truncate_detail(_node_text(source_bytes, type_node)),
                            ref_kind="type_ref",
                            is_deserialize_site=is_deserialize,
                        )
                    )
            return
        if t == "generic_type":
            base = type_node.child_by_field_name("type")
            base_stem = _type_stem(base, source_bytes)
            child_de = is_deserialize or (base_stem in _DESERIALIZE_WRAPPER_TYPES)
            walk_type(base, source_id=source_id, is_deserialize=False)
            targs = type_node.child_by_field_name("type_arguments")
            if targs is not None:
                for ch in targs.children:
                    if ch.is_named:
                        walk_type(ch, source_id=source_id, is_deserialize=child_de)
            return
        for ch in type_node.children:
            if ch.is_named:
                walk_type(ch, source_id=source_id, is_deserialize=is_deserialize)

    def walk_use_arg(node: Any) -> None:
        if node.type == "identifier":
            txt = _node_text(source_bytes, node).strip()
            if txt not in ("crate", "self", "super"):
                add_site(
                    _QuerySite(
                        pos0=_node_pos0(line_bytes, node),
                        kind="use_item",
                        source_id=mod_source_id,
                        span=_span_from_node(rel_path, line_bytes, node),
                        detail=txt,
                        ref_kind="read",
                    )
                )
            return
        if node.type == "scoped_identifier":
            name_node = node.child_by_field_name("name")
            if name_node is not None:
                add_site(
                    _QuerySite(
                        pos0=_node_pos0(line_bytes, name_node),
                        kind="use_item",
                        source_id=mod_source_id,
                        span=_span_from_node(rel_path, line_bytes, node),
                        detail=_truncate_detail(_node_text(source_bytes, node)),
                        ref_kind="read",
                    )
                )
            return
        if node.type == "use_as_clause":
            p = node.child_by_field_name("path")
            if p is not None:
                walk_use_arg(p)
            return
        if node.type == "scoped_use_list":
            lst = node.child_by_field_name("list")
            if lst is not None:
                for ch in lst.children:
                    walk_use_arg(ch)
            return
        if node.type == "use_list":
            for ch in node.children:
                walk_use_arg(ch)
            return
        if node.type == "use_wildcard":
            for ch in node.children:
                if ch.is_named:
                    walk_use_arg(ch)

    def walk_expr(
        node: Any,
        *,
        source_id: str,
        locals_map: dict[str, set[str]],
        in_default_base: tuple[tuple[str, ...], bool] | None = None,
        byte_offset: int = 0,
        override_source_bytes: bytes | None = None,
        override_line_bytes: list[bytes] | None = None,
    ) -> None:
        sb = override_source_bytes if override_source_bytes is not None else source_bytes
        lb = override_line_bytes if override_line_bytes is not None else line_bytes

        def mapped_pos0(n: Any) -> tuple[int, int]:
            if override_source_bytes is None:
                return _node_pos0(lb, n)
            orig_byte = n.start_byte - byte_offset
            if orig_byte < 0 or orig_byte > len(source_bytes):
                return (0, 0)
            row0 = source_bytes[:orig_byte].count(b"\n")
            line_start = source_bytes.rfind(b"\n", 0, orig_byte) + 1
            raw_line = line_bytes[row0] if 0 <= row0 < len(line_bytes) else b""
            return (row0, utf16_col(raw_line, orig_byte - line_start))

        def mapped_span(n: Any) -> Span:
            if override_source_bytes is None:
                return _span_from_node(rel_path, line_bytes, n)
            s_byte = max(0, min(len(source_bytes), n.start_byte - byte_offset))
            e_byte = max(s_byte, min(len(source_bytes), n.end_byte - byte_offset))
            s_row = source_bytes[:s_byte].count(b"\n")
            e_row = source_bytes[:e_byte].count(b"\n")
            s_ls = source_bytes.rfind(b"\n", 0, s_byte) + 1
            e_ls = source_bytes.rfind(b"\n", 0, e_byte) + 1
            s_raw = line_bytes[s_row] if 0 <= s_row < len(line_bytes) else b""
            e_raw = line_bytes[e_row] if 0 <= e_row < len(line_bytes) else b""
            return Span(
                file=rel_path,
                line=s_row + 1,
                col=_col_1based(s_raw, s_byte - s_ls),
                end_line=e_row + 1,
                end_col=_col_1based(e_raw, e_byte - e_ls),
            )

        def rec(ch: Any, **kw: Any) -> None:
            walk_expr(
                ch,
                source_id=source_id,
                locals_map=locals_map,
                in_default_base=kw.get("in_default_base"),
                byte_offset=byte_offset,
                override_source_bytes=override_source_bytes,
                override_line_bytes=override_line_bytes,
            )

        t = node.type
        if t in ("line_comment", "block_comment"):
            return

        if t == "call_expression":
            fn_node = node.child_by_field_name("function")
            args_node = node.child_by_field_name("arguments")
            arg_nodes = [ch for ch in args_node.children if ch.is_named] if args_node is not None else []
            arg_texts = tuple(_normalize_tokens(a, sb) for a in arg_nodes)
            arg_none = tuple(_is_none_arg(a, sb) for a in arg_nodes)
            arity = len(arg_nodes)

            is_de_fn = _deserialize_call_target_name(fn_node, sb) in _DESERIALIZE_FN_NAMES
            if fn_node is not None and fn_node.type == "generic_function":
                targs = fn_node.child_by_field_name("type_arguments")
                if targs is not None and override_source_bytes is None:
                    for ch in targs.children:
                        if ch.is_named:
                            walk_type(ch, source_id=source_id, is_deserialize=is_de_fn)
                base_fn = fn_node.child_by_field_name("function")
            else:
                base_fn = fn_node

            name_tok = _call_target_name_node(fn_node) if fn_node is not None else None
            if name_tok is not None:
                is_method = base_fn is not None and base_fn.type == "field_expression"
                recv_mode = ""
                recv_pos0: tuple[int, int] | None = None
                if is_method and base_fn is not None:
                    recv = _unwrap_parens(base_fn.child_by_field_name("value"))
                    if recv is not None and recv.type == "self":
                        recv_mode = "static"
                    elif recv is not None and recv.type == "identifier":
                        hints = locals_map.get(_node_text(sb, recv).strip())
                        if hints is not None and hints - {_UNTYPED_BINDING}:
                            recv_mode = "dyn"
                        elif hints is not None and _UNTYPED_BINDING not in hints:
                            recv_mode = "static"
                    elif recv is not None and _type_contains_dyn(recv, sb):
                        recv_mode = "dyn"  # `(x as &dyn T).m()`
                    elif recv is not None and recv.type == "field_expression":
                        probe = recv.child_by_field_name("field")
                        if probe is not None:
                            recv_mode, recv_pos0 = "probe", mapped_pos0(probe)
                    elif recv is not None and recv.type == "call_expression":
                        probe = _call_target_name_node(recv.child_by_field_name("function"))
                        if probe is not None:
                            recv_mode, recv_pos0 = "probe", mapped_pos0(probe)

                explicit_fields: tuple[str, ...] = ()
                is_def_base = False
                if in_default_base is not None and fn_node is not None and _is_default_call_expr(node, sb):
                    explicit_fields, is_def_base = in_default_base
                elif fn_node is not None and _is_default_call_expr(node, sb):
                    is_def_base = True

                add_site(
                    _QuerySite(
                        pos0=mapped_pos0(name_tok),
                        kind="method_call" if is_method else "call",
                        source_id=source_id,
                        span=mapped_span(node),
                        detail=_truncate_detail(_node_text(sb, node)),
                        ref_kind="call",
                        arg_texts=arg_texts,
                        arg_is_none=arg_none,
                        arity=arity if not is_def_base else None,
                        explicit_fields=explicit_fields,
                        is_default_base=is_def_base,
                        receiver_mode=recv_mode,
                        receiver_pos0=recv_pos0,
                    )
                )

            if base_fn is not None and base_fn.type == "field_expression":
                recv = base_fn.child_by_field_name("value")
                if recv is not None:
                    rec(recv)
            elif base_fn is not None and base_fn.type == "scoped_identifier":
                qpath = base_fn.child_by_field_name("path")
                if (
                    qpath is not None
                    and qpath.type in ("identifier", "scoped_identifier")
                    and override_source_bytes is None
                ):
                    q_ident = _type_ident_node(qpath)
                    if q_ident is not None and _node_text(sb, q_ident).strip() not in (
                        "crate",
                        "self",
                        "super",
                        "Self",
                        "Default",
                    ):
                        add_site(
                            _QuerySite(
                                pos0=mapped_pos0(q_ident),
                                kind="type_ref",
                                source_id=source_id,
                                span=mapped_span(qpath),
                                detail=_truncate_detail(_node_text(sb, qpath)),
                                ref_kind="type_ref",
                            )
                        )
            for a in arg_nodes:
                rec(a)
            return

        if t == "struct_expression":
            sname_node = node.child_by_field_name("name")
            sbody = node.child_by_field_name("body")
            s_ident = _type_ident_node(sname_node)
            s_pos0 = mapped_pos0(s_ident) if s_ident is not None else None

            explicit_fnames: list[str] = []
            base_init_node: Any | None = None
            if sbody is not None:
                for ch in sbody.children:
                    if ch.type == "field_initializer":
                        fnode = ch.child_by_field_name("field")
                        if fnode is not None:
                            explicit_fnames.append(_node_text(sb, fnode).strip())
                    elif ch.type == "shorthand_field_initializer":
                        fident = next((c for c in ch.children if c.type == "identifier"), None)
                        if fident is not None:
                            explicit_fnames.append(_node_text(sb, fident).strip())
                    elif ch.type == "base_field_initializer":
                        base_init_node = ch

            has_base = base_init_node is not None
            base_expr = (
                next((c for c in base_init_node.children if c.is_named), None)
                if base_init_node is not None
                else None
            )
            base_is_default = (
                base_expr is not None
                and base_expr.type == "call_expression"
                and _is_default_call_expr(base_expr, sb)
            )
            default_call_pos0: tuple[int, int] | None = None
            if base_is_default and base_expr is not None:
                dtok = _call_target_name_node(base_expr.child_by_field_name("function"))
                if dtok is not None:
                    default_call_pos0 = mapped_pos0(dtok)

            if s_pos0 is not None:
                add_site(
                    _QuerySite(
                        pos0=s_pos0,
                        kind="struct_name",
                        source_id=source_id,
                        span=mapped_span(node),
                        detail=_truncate_detail(_node_text(sb, node)),
                        ref_kind="read",
                        explicit_fields=tuple(sorted(explicit_fnames)),
                        has_base_initializer=has_base,
                        is_default_base=base_is_default,
                        default_call_pos0=default_call_pos0,
                    )
                )

            if sbody is not None:
                for ch in sbody.children:
                    if ch.type == "field_initializer":
                        fnode = ch.child_by_field_name("field")
                        vnode = ch.child_by_field_name("value")
                        if fnode is not None:
                            add_site(
                                _QuerySite(
                                    pos0=mapped_pos0(fnode),
                                    kind="field_init",
                                    source_id=source_id,
                                    span=mapped_span(ch),
                                    detail=_truncate_detail(_node_text(sb, ch)),
                                    ref_kind="write",
                                    field_name=_node_text(sb, fnode).strip(),
                                    struct_pos0=s_pos0,
                                )
                            )
                        if vnode is not None:
                            rec(vnode)
                    elif ch.type == "shorthand_field_initializer":
                        fident = next((c for c in ch.children if c.type == "identifier"), None)
                        if fident is not None:
                            add_site(
                                _QuerySite(
                                    pos0=mapped_pos0(fident),
                                    kind="shorthand_field",
                                    source_id=source_id,
                                    span=mapped_span(ch),
                                    detail=_node_text(sb, fident).strip(),
                                    ref_kind="write",
                                    field_name=_node_text(sb, fident).strip(),
                                    struct_pos0=s_pos0,
                                )
                            )
                    elif ch.type == "base_field_initializer" and base_expr is not None:
                        default_ctx = (tuple(sorted(explicit_fnames)), True) if base_is_default else None
                        rec(base_expr, in_default_base=default_ctx)
            return

        if t == "tuple_struct_pattern":
            pat_ty = node.child_by_field_name("type")
            pat_ident = _type_ident_node(pat_ty)
            if pat_ident is not None:
                pat_txt = _node_text(sb, pat_ident).strip()
                if pat_txt not in _PRELUDE_VALUE_NAMES:
                    add_site(
                        _QuerySite(
                            pos0=mapped_pos0(pat_ident),
                            kind="tuple_pattern_struct",
                            source_id=source_id,
                            span=mapped_span(node),
                            detail=_truncate_detail(_node_text(sb, node)),
                            ref_kind="type_ref",
                            has_rest_pattern=any(ch.type == "remaining_field_pattern" for ch in node.children),
                        )
                    )
            for ch in node.children:
                if ch != pat_ty and ch.is_named:
                    rec(ch)
            return

        if t == "field_expression":
            val = node.child_by_field_name("value")
            fld = node.child_by_field_name("field")
            if val is not None:
                rec(val)
            if fld is not None:
                ref_k: RefKind = "write" if _is_write_lvalue(node) else "read"
                add_site(
                    _QuerySite(
                        pos0=mapped_pos0(fld),
                        kind="field_access",
                        source_id=source_id,
                        span=mapped_span(node),
                        detail=_truncate_detail(_node_text(sb, node)),
                        ref_kind=ref_k,
                    )
                )
            return

        if t == "let_declaration" and override_source_bytes is None:
            ty = node.child_by_field_name("type")
            val = node.child_by_field_name("value")
            if ty is not None:
                rhs_is_de = False
                if val is not None and val.type == "call_expression":
                    de_name = _deserialize_call_target_name(val.child_by_field_name("function"), sb)
                    rhs_is_de = de_name in _DESERIALIZE_FN_NAMES
                walk_type(ty, source_id=source_id, is_deserialize=rhs_is_de)
            if val is not None:
                rec(val)
            return

        if t == "type_cast_expression":
            val = node.child_by_field_name("value")
            ty = node.child_by_field_name("type")
            if val is not None:
                rec(val)
            if ty is not None and override_source_bytes is None:
                walk_type(ty, source_id=source_id)
            return

        if t == "macro_invocation" and override_source_bytes is None:
            mac = node.child_by_field_name("macro")
            tt = next((ch for ch in node.children if ch.type == "token_tree"), None)
            if mac is not None:
                full_name, stem = _extract_macro_name(mac, sb)
                if _is_exempt_macro(full_name, stem):
                    if tt is not None and tt.end_byte - tt.start_byte >= 2:
                        inner = source_bytes[tt.start_byte + 1 : tt.end_byte - 1]
                        prefix = b"fn __m() { _m("
                        wrapped = prefix + inner + b"); }"
                        sub_tree = parser.parse(wrapped)
                        sub_root = sub_tree.root_node
                        sub_fn = next((c for c in sub_root.children if c.type == "function_item"), None)
                        sub_blk = sub_fn.child_by_field_name("body") if sub_fn is not None else None
                        sub_stmt = (
                            next((c for c in sub_blk.children if c.type == "expression_statement"), None)
                            if sub_blk is not None
                            else None
                        )
                        sub_call = (
                            next((c for c in sub_stmt.children if c.type == "call_expression"), None)
                            if sub_stmt is not None
                            else None
                        )
                        sub_args = sub_call.child_by_field_name("arguments") if sub_call is not None else None
                        if sub_args is not None and not sub_tree.root_node.has_error:
                            shift = len(prefix) - (tt.start_byte + 1)
                            for arg_ch in sub_args.children:
                                if arg_ch.is_named:
                                    walk_expr(
                                        arg_ch,
                                        source_id=source_id,
                                        locals_map=locals_map,
                                        byte_offset=shift,
                                        override_source_bytes=wrapped,
                                        override_line_bytes=wrapped.splitlines() or [b""],
                                    )
                else:
                    parsed.macro_calls.append(
                        _MacroCallSite(
                            full_name=full_name,
                            stem=stem,
                            source_id=source_id,
                            span=_span_from_node(rel_path, line_bytes, node),
                            detail=_truncate_detail(_node_text(source_bytes, node)),
                            macro_pos0=_node_pos0(line_bytes, mac),
                        )
                    )
            return

        if t == "match_expression" and override_source_bytes is None:
            scrutinee = node.child_by_field_name("value")
            m_detail = _truncate_detail("match " + (_node_text(sb, scrutinee) if scrutinee is not None else ""))
            for v_name in _match_arm_variant_names(node):
                add_site(
                    _QuerySite(
                        pos0=mapped_pos0(v_name),
                        kind="match_arm_variant",
                        source_id=source_id,
                        span=mapped_span(node),
                        detail=m_detail,
                        ref_kind="type_ref",
                        match_group=node.start_byte,
                    )
                )
            for ch in node.children:
                rec(ch)
            return

        if t == "scoped_identifier":
            name_node = node.child_by_field_name("name")
            if name_node is not None:
                add_site(
                    _QuerySite(
                        pos0=mapped_pos0(name_node),
                        kind="value",
                        source_id=source_id,
                        span=mapped_span(node),
                        detail=_truncate_detail(_node_text(sb, node)),
                        ref_kind="read",
                    )
                )
            return

        if t == "identifier":
            ident_txt = _node_text(sb, node).strip()
            if ident_txt and ident_txt not in locals_map and ident_txt not in _PRELUDE_VALUE_NAMES:
                add_site(
                    _QuerySite(
                        pos0=mapped_pos0(node),
                        kind="value",
                        source_id=source_id,
                        span=mapped_span(node),
                        detail=ident_txt,
                        ref_kind="read",
                    )
                )
            return

        for ch in node.children:
            rec(ch)

    def walk_items(node: Any, mod_prefix: str) -> None:
        for ch in node.children:
            t = ch.type
            if t == "mod_item":
                m_ident = ch.child_by_field_name("name")
                m_body = ch.child_by_field_name("body")
                if m_ident is not None and m_body is not None:
                    walk_items(m_body, f"{mod_prefix}{_node_text(source_bytes, m_ident).strip()}.")
            elif t == "use_declaration":
                arg = ch.child_by_field_name("argument")
                if arg is not None:
                    walk_use_arg(arg)
            elif t == "function_item":
                walk_fn(ch, qual_prefix=mod_prefix)
            elif t == "struct_item":
                walk_struct(ch, mod_prefix=mod_prefix)
            elif t == "enum_item":
                walk_enum(ch, mod_prefix=mod_prefix)
            elif t == "trait_item":
                walk_trait(ch, mod_prefix=mod_prefix)
            elif t == "type_item":
                walk_type_item(ch, mod_prefix=mod_prefix)
            elif t in ("const_item", "static_item"):
                walk_const(ch, mod_prefix=mod_prefix)
            elif t == "impl_item":
                walk_impl(ch, mod_prefix=mod_prefix)
            elif t == "macro_invocation":
                walk_expr(ch, source_id=mod_source_id, locals_map={})

    def _sym_id_for_ident(ident_node: Any | None, fallback: str) -> str:
        if ident_node is not None:
            sym = parsed.ident_to_sym.get(_node_pos0(line_bytes, ident_node))
            if sym is not None:
                return sym.id
        return fallback

    def walk_fn(fn_node: Any, *, qual_prefix: str) -> None:
        name_node = fn_node.child_by_field_name("name")
        short_name = _node_text(source_bytes, name_node).strip() if name_node is not None else ""
        fn_id = _sym_id_for_ident(name_node, f"rs:{rel_path}#{qual_prefix}{short_name}")

        params_node = fn_node.child_by_field_name("parameters")
        if params_node is not None:
            for pch in params_node.children:
                if pch.type == "parameter":
                    ty = pch.child_by_field_name("type")
                    walk_type(ty, source_id=fn_id)
        ret_node = fn_node.child_by_field_name("return_type")
        walk_type(ret_node, source_id=fn_id)
        where_node = next((c for c in fn_node.children if c.type == "where_clause"), None)
        if where_node is not None:
            walk_type(where_node, source_id=fn_id)

        body_node = fn_node.child_by_field_name("body")
        if body_node is not None:
            locals_map = _collect_local_bindings(params_node, body_node, source_bytes)
            for ch in body_node.children:
                if ch.type == "function_item":
                    walk_fn(ch, qual_prefix=f"{qual_prefix}{short_name}.")
                else:
                    walk_expr(ch, source_id=fn_id, locals_map=locals_map)

    def walk_struct(struct_node: Any, *, mod_prefix: str) -> None:
        name_node = struct_node.child_by_field_name("name")
        short_name = _node_text(source_bytes, name_node).strip() if name_node is not None else ""
        struct_id = _sym_id_for_ident(name_node, f"rs:{rel_path}#{mod_prefix}{short_name}")
        smeta = parsed.struct_meta.get(struct_id)
        is_de_struct = smeta.has_derive_deserialize if smeta is not None else False
        body_node = struct_node.child_by_field_name("body")
        if body_node is not None and body_node.type == "field_declaration_list":
            for fnode in body_node.children:
                if fnode.type == "field_declaration":
                    fident = fnode.child_by_field_name("name")
                    fty = fnode.child_by_field_name("type")
                    fid = _sym_id_for_ident(fident, struct_id)
                    walk_type(fty, source_id=fid, is_deserialize=is_de_struct)
        elif body_node is not None and body_node.type == "ordered_field_declaration_list":
            skip_toks = ("visibility_modifier", "line_comment", "block_comment", "attribute_item")
            for ch in body_node.children:
                if ch.is_named and ch.type not in skip_toks:
                    walk_type(ch, source_id=struct_id, is_deserialize=is_de_struct)

    def walk_enum(enum_node: Any, *, mod_prefix: str) -> None:
        name_node = enum_node.child_by_field_name("name")
        short_name = _node_text(source_bytes, name_node).strip() if name_node is not None else ""
        enum_id = _sym_id_for_ident(name_node, f"rs:{rel_path}#{mod_prefix}{short_name}")
        attrs = _collect_preceding_attrs(enum_node)
        is_de = _parse_serde_attrs(attrs, source_bytes, line_bytes).has_derive_deserialize
        body_node = enum_node.child_by_field_name("body")
        if body_node is not None:
            for ch in body_node.children:
                if ch.type == "enum_variant":
                    vbody = ch.child_by_field_name("body")
                    if vbody is not None:
                        walk_type(vbody, source_id=enum_id, is_deserialize=is_de)

    def walk_trait(trait_node: Any, *, mod_prefix: str) -> None:
        name_node = trait_node.child_by_field_name("name")
        short_name = _node_text(source_bytes, name_node).strip() if name_node is not None else ""
        trait_id = _sym_id_for_ident(name_node, f"rs:{rel_path}#{mod_prefix}{short_name}")
        bounds = trait_node.child_by_field_name("bounds")
        walk_type(bounds, source_id=trait_id)
        body_node = trait_node.child_by_field_name("body")
        if body_node is not None:
            for ch in body_node.children:
                if ch.type in ("function_item", "function_signature_item"):
                    walk_fn(ch, qual_prefix=f"{mod_prefix}{short_name}.")

    def walk_type_item(type_node: Any, *, mod_prefix: str) -> None:
        name_node = type_node.child_by_field_name("name")
        short_name = _node_text(source_bytes, name_node).strip() if name_node is not None else ""
        tid = _sym_id_for_ident(name_node, f"rs:{rel_path}#{mod_prefix}{short_name}")
        walk_type(type_node.child_by_field_name("type"), source_id=tid)

    def walk_const(item_node: Any, *, mod_prefix: str) -> None:
        name_node = item_node.child_by_field_name("name")
        short_name = _node_text(source_bytes, name_node).strip() if name_node is not None else ""
        cid = _sym_id_for_ident(name_node, f"rs:{rel_path}#{mod_prefix}{short_name}")
        walk_type(item_node.child_by_field_name("type"), source_id=cid)
        val = item_node.child_by_field_name("value")
        if val is not None:
            walk_expr(val, source_id=cid, locals_map={})

    def walk_impl(impl_node: Any, *, mod_prefix: str) -> None:
        trait_node = impl_node.child_by_field_name("trait")
        type_node = impl_node.child_by_field_name("type")
        body_node = impl_node.child_by_field_name("body")
        method_prefix, _trait_stem = _impl_method_prefix(impl_node, source_bytes, mod_prefix)
        if trait_node is not None:
            trait_ident = _type_ident_node(trait_node)
            impl_methods: list[str] = []
            if body_node is not None:
                for ch in body_node.children:
                    if ch.type == "function_item":
                        impl_methods.append(_sym_id_for_ident(ch.child_by_field_name("name"), mod_source_id))
            impl_source = impl_methods[0] if impl_methods else mod_source_id
            if trait_ident is not None:
                add_site(
                    _QuerySite(
                        pos0=_node_pos0(line_bytes, trait_ident),
                        kind="impl_trait",
                        source_id=impl_source,
                        span=_span_from_node(rel_path, line_bytes, trait_node),
                        detail=_truncate_detail(_node_text(source_bytes, trait_node)),
                        ref_kind="type_ref",
                        impl_method_ids=tuple(impl_methods),
                    )
                )

        if type_node is not None:
            walk_type(type_node, source_id=mod_source_id)

        if body_node is not None:
            for ch in body_node.children:
                if ch.type == "function_item":
                    walk_fn(ch, qual_prefix=method_prefix)

    walk_items(parsed.tree.root_node, "")


# --- Incremental extraction anchor --------------------------------------------------------------------------------

_RawTargets = list[tuple[str, int, int]]

# Outline units whose change can move name resolution anywhere in the crate (trait/method resolution, the module
# tree, macro expansion, crate attributes): any such change refreshes every file's answers. A change to the other
# units re-asks only the files that mention one of the unit's names, plus every file depending on those.
_NAME_SCOPED_UNITS: frozenset[str] = frozenset(
    {
        "function_item",
        "function_signature_item",
        "struct_item",
        "enum_item",
        "union_item",
        "type_item",
        "const_item",
        "static_item",
        "use_declaration",
        "attrs",
    }
)
# Items whose attributes (`#[cfg]` included) only gate the item's own name, which the name rule follows. An
# attribute change on any other item (`impl`, `trait`, `use`, `mod`, macros, ...) can drop or add an impl, a
# re-export or a whole module file that other, unchanged files resolve through: crate-wide.
_NAME_GATED_ATTR_ITEMS: frozenset[str] = frozenset(
    {"function_item", "struct_item", "enum_item", "union_item", "type_item", "const_item", "static_item"}
)
_GLOBAL_ATTR_WORDS: tuple[str, ...] = ("derive", "macro_use", "macro_export", "path", "cfg_attr")
_IDENT_NODE_TYPES: frozenset[str] = frozenset(
    {"identifier", "type_identifier", "field_identifier", "shorthand_field_identifier"}
)
_UNIT_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True)
class _RustOutline:
    """A file's declarations with function bodies masked: a body-only edit leaves it unchanged."""

    units: tuple[tuple[str, str], ...]  # sorted `(unit kind, compact token text)` multiset
    has_nested_global_item: bool  # an `impl` / `macro_rules!` outside item level (crate-wide, yet inside a body)


def _function_body_ranges(node: Any) -> set[tuple[int, int]]:
    """Byte ranges of every function body within `node` (masked out of outline units)."""
    out: set[tuple[int, int]] = set()

    def walk(cur: Any) -> None:
        if cur.type == "function_item":
            body = cur.child_by_field_name("body")
            if body is not None:
                out.add((body.start_byte, body.end_byte))
                return
        for ch in cur.children:
            walk(ch)

    walk(node)
    return out


def _rust_outline(pf: _ParsedRustFile) -> _RustOutline:
    src = pf.source_bytes
    units: list[tuple[str, str]] = []

    def item_units(container: Any, prefix: str) -> None:
        pending_attrs: list[str] = []
        for ch in container.children:
            t = ch.type
            if not ch.is_named or t in ("line_comment", "block_comment", "empty_statement"):
                continue
            if t == "attribute_item":
                pending_attrs.append(_normalize_tokens(ch, src))
                continue
            name_node = ch.child_by_field_name("name")
            key = f"{prefix}{t}:{_node_text(src, name_node).strip() if name_node is not None else ''}"
            if pending_attrs:
                attrs = " ".join(pending_attrs)
                is_global = t not in _NAME_GATED_ATTR_ITEMS or any(w in attrs for w in _GLOBAL_ATTR_WORDS)
                kind = "global_attrs" if is_global else "attrs"
                units.append((kind, f"{key} {attrs}"))
                pending_attrs = []
            if t == "mod_item":
                body = ch.child_by_field_name("body")
                units.append((t, f"{key} {_visibility_text(ch, src)} {'{}' if body is not None else ';'}"))
                if body is not None:
                    item_units(body, f"{key}::")
                continue
            text = _normalize_tokens(ch, src, masked_ranges=_function_body_ranges(ch))
            if t == "use_declaration" and "*" in text:
                t = "glob_use"
            units.append((t, f"{key} {text}"))
        if pending_attrs:
            units.append(("global_attrs", f"{prefix}<trailing> {' '.join(pending_attrs)}"))

    nested = False

    def find_nested(cur: Any) -> None:
        nonlocal nested
        if nested:
            return
        if cur.type in ("impl_item", "macro_definition"):
            parent = cur.parent
            if parent is None or parent.type not in ("source_file", "declaration_list"):
                nested = True
                return
        for ch in cur.children:
            find_nested(ch)

    root = pf.tree.root_node
    item_units(root, "")
    find_nested(root)
    return _RustOutline(units=tuple(sorted(units)), has_nested_global_item=nested)


def _file_identifiers(pf: _ParsedRustFile) -> frozenset[str]:
    """Every identifier token the file spells (the names whose meaning it may depend on)."""
    out: set[str] = set()
    src = pf.source_bytes

    def walk(cur: Any) -> None:
        if cur.type in _IDENT_NODE_TYPES:
            out.add(_node_text(src, cur).strip())
            return
        for ch in cur.children:
            walk(ch)

    walk(pf.tree.root_node)
    return frozenset(out)


def _scratch_config_digest(scratch_blobs: Mapping[str, bytes]) -> str:
    """Digest over the non-`.rs` workspace inputs (Cargo manifests, lockfiles, `.cargo/config.toml`, toolchain)."""
    return sha(
        enc(
            "rs-scratch-cfg/1",
            *sorted(f"{p}={sha(b)}" for p, b in scratch_blobs.items() if not p.endswith(".rs")),
        )
    )


@dataclass
class _RustAnalyzerAnchor:
    """Raw `rust-analyzer` answers from the previous extraction, reused for files outside the dirty closure.

    Answers are raw `(rel, line0, utf16_col)` targets aligned with each file's `query_sites`, so a reused answer maps
    through the current commit's parse exactly as a fresh one would (its targets lie in unchanged files)."""

    config_digest: str
    file_blobs: dict[str, str]  # rel -> blob sha of every `.rs` file
    parsed_files: dict[str, _ParsedRustFile]
    lsp_defs_by_file: dict[str, list[_RawTargets]]
    lsp_impls_by_file: dict[str, dict[int, _RawTargets]]  # rel -> query-site index -> implementations
    reverse_deps: dict[str, set[str]]  # rel -> files with an answer pointing into `rel`


def _build_rust_anchor(
    config_digest: str,
    parsed_files: Mapping[str, _ParsedRustFile],
    defs_by_file: Mapping[str, list[_RawTargets]],
    impls_by_file: Mapping[str, dict[int, _RawTargets]],
) -> _RustAnalyzerAnchor:
    reverse: dict[str, set[str]] = {}

    def note(src_rel: str, targets: Sequence[tuple[str, int, int]]) -> None:
        for t_rel, _, _ in targets:
            if t_rel != src_rel and t_rel in parsed_files:
                reverse.setdefault(t_rel, set()).add(src_rel)

    for rel, answers in defs_by_file.items():
        for targets in answers:
            note(rel, targets)
    for rel, by_idx in impls_by_file.items():
        for targets in by_idx.values():
            note(rel, targets)
    return _RustAnalyzerAnchor(
        config_digest=config_digest,
        file_blobs={rel: pf.blob_sha for rel, pf in parsed_files.items()},
        parsed_files=dict(parsed_files),
        lsp_defs_by_file={rel: list(v) for rel, v in defs_by_file.items()},
        lsp_impls_by_file={rel: dict(v) for rel, v in impls_by_file.items()},
        reverse_deps=reverse,
    )


def _rust_dirty_files(
    anchor: _RustAnalyzerAnchor | None,
    config_digest: str,
    parsed_files: Mapping[str, _ParsedRustFile],
    identifiers_of: Callable[[_ParsedRustFile], frozenset[str]],
) -> set[str] | None:
    """Files whose cached answers cannot be reused, or None when every file must be re-asked (a clean refresh).

    Refresh: no anchor, a workspace input changed (Cargo.toml, Cargo.lock, `.cargo/config.toml`, toolchain), a
    `.rs` file was added or removed, `build.rs` changed, or a changed file's outline changed in a crate-wide way
    (`impl`/`trait`, `mod`, macros, derives, glob imports, crate attributes, unparsed items).
    Otherwise the dirty set is the changed files, plus (after a name-scoped declaration change) every file that
    spells one of the changed declarations' names, closed over reverse dependencies; after body-only edits, the
    files whose answers point into a changed file (their target positions may have shifted)."""
    # Known limitation: a macro invoked inside a function body that expands to an `impl` (or another crate-visible
    # item) can change what it generates while the outline (bodies masked) stays the same; such an edit takes the
    # body-only path. Item-level macro invocations and `macro_rules!` definitions do force a refresh.
    if anchor is None or anchor.config_digest != config_digest:
        return None
    if anchor.file_blobs.keys() != parsed_files.keys():
        return None
    changed = {rel for rel, pf in parsed_files.items() if anchor.file_blobs[rel] != pf.blob_sha}
    if not changed:
        return set()
    names: set[str] = set()
    declarations_changed = False
    for rel in changed:
        if rel.rsplit("/", 1)[-1] == "build.rs":
            return None
        old = _rust_outline(anchor.parsed_files[rel])
        new = _rust_outline(parsed_files[rel])
        if old.has_nested_global_item or new.has_nested_global_item:
            return None
        if old.units == new.units:
            continue
        declarations_changed = True
        old_count, new_count = Counter(old.units), Counter(new.units)
        for kind, text in ((old_count - new_count) + (new_count - old_count)).elements():
            if kind not in _NAME_SCOPED_UNITS:
                return None
            names.update(_UNIT_WORD_RE.findall(text))
    dirty = set(changed)
    if not declarations_changed:
        for rel in changed:
            dirty.update(anchor.reverse_deps.get(rel, ()))
        return dirty
    for rel, pf in parsed_files.items():
        if rel not in dirty and identifiers_of(pf) & names:
            dirty.add(rel)
    worklist = list(dirty)
    while worklist:
        cur = worklist.pop()
        for dep in anchor.reverse_deps.get(cur, ()):
            if dep not in dirty:
                dirty.add(dep)
                worklist.append(dep)
    return dirty


class RustAdapter:
    """Compiler-backed Rust `SemanticAdapter` using Tree-sitter + a warm offline `rust-analyzer` session."""

    def __init__(
        self,
        repo_root: Path,
        *,
        rust_analyzer_bin: str | None = None,
        timeout_s: float | None = None,
    ) -> None:
        self._repo_root = repo_root.resolve()
        self._rust_analyzer_bin = rust_analyzer_bin
        # None reaches the session unchanged so it applies `$RUNG_RUST_ANALYZER_TIMEOUT_S` (then its default).
        self._timeout_s = timeout_s
        self._ra_path: Path | None = None
        self._ra_version: str | None = None
        self._cargo_bin: Path | None = None
        self._cargo_checked = False
        self._rustc_version: str | None = None
        self._parser: Any | None = None
        self._scratch: RustScratchTree | None = None
        self._session: RustAnalyzerSession | None = None
        self._project_initialized = False
        self._prev_rs_set: frozenset[str] = frozenset()
        self._parse_cache: dict[tuple[str, str], _ParsedRustFile] = {}
        self._blob_memo: tuple[str, str, dict[str, bytes]] | None = None
        self._env_hash_cache: dict[tuple[str, str], str] = {}
        # Config digest -> how rust-analyzer loads the workspace: "cargo" (every dependency resolves offline, external
        # crates included) or "rust-project" (a synthesized `rust-project.json` without them). The IR differs between
        # the two, so the mode is part of `env_hash`.
        self._dep_mode: dict[str, str] = {}
        self._ident_cache: dict[tuple[str, str], frozenset[str]] = {}
        self._anchor: _RustAnalyzerAnchor | None = None
        # Files re-asked by the last extraction (None: a clean refresh of every file); for tests and diagnostics.
        self._last_dirty: frozenset[str] | None = None

    def __enter__(self) -> RustAdapter:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _ensure_rust_analyzer(self) -> tuple[Path, str]:
        if self._ra_path is None or self._ra_version is None:
            self._ra_path, self._ra_version = resolve_rust_analyzer(self._rust_analyzer_bin)
        return self._ra_path, self._ra_version

    def _ensure_cargo(self) -> Path | None:
        if not self._cargo_checked:
            self._cargo_bin = resolve_cargo()
            self._cargo_checked = True
        return self._cargo_bin

    def _ensure_parser(self) -> Any:
        if self._parser is None:
            self._parser = _load_rust_parser()
        return self._parser

    def _tool_version(self) -> str:
        _, ra_version = self._ensure_rust_analyzer()
        if self._rustc_version is None:
            self._rustc_version = resolve_rustc_version()
        return f"ra={ra_version}+rustc={self._rustc_version}+facts={_RUST_FACTS_REV}"

    def _adopt_root(self, repo_root: Path) -> None:
        resolved = repo_root.resolve()
        if resolved != self._repo_root:
            self.close()
            self._repo_root = resolved
            self._blob_memo = None
            self._env_hash_cache.clear()

    def _load_blobs(self, repo_root: Path, commit_sha: str) -> dict[str, bytes]:
        key = str(repo_root)
        if self._blob_memo is not None and self._blob_memo[0] == key and self._blob_memo[1] == commit_sha:
            return self._blob_memo[2]
        blobs = read_blobs(repo_root, commit_sha)
        self._blob_memo = (key, commit_sha, blobs)
        return blobs

    def _dependency_mode(self, config_blobs: Mapping[str, bytes], source_paths: Sequence[str]) -> str:
        """The workspace loading mode for these inputs, memoized per config digest (probed once when unknown)."""
        digest = _scratch_config_digest(config_blobs)
        mode = self._dep_mode.get(digest)
        if mode is None:
            native = cargo_resolves_offline(config_blobs, source_paths, self._ensure_cargo())
            mode = self._dep_mode[digest] = "cargo" if native else "rust-project"
        return mode

    def _env_fingerprint(self, config_blobs: Mapping[str, bytes], mode: str) -> str:
        return env_fingerprint("rs", f"{self._tool_version()}+deps={mode}", config_blobs)

    def env_hash(self, repo_root: Path, commit_sha: str) -> str:
        """Compute deterministic environment fingerprint across `rust-analyzer`, `rustc`, Cargo manifests and the
        dependency mode (native Cargo with fetched crates, or a synthesized `rust-project.json` without them)."""
        self._adopt_root(repo_root)
        key = (str(self._repo_root), commit_sha)
        cached = self._env_hash_cache.get(key)
        if cached is not None:
            return cached
        if self._blob_memo is not None and self._blob_memo[0] == key[0] and self._blob_memo[1] == commit_sha:
            tree_paths = list(self._blob_memo[2])
            config_blobs = {p: b for p, b in self._blob_memo[2].items() if _is_config_path(p)}
        else:
            tree_paths = list_tree_paths(self._repo_root, commit_sha)
            config_paths = [p for p in tree_paths if _is_config_path(p)]
            config_blobs = read_blobs(self._repo_root, commit_sha, paths=config_paths) if config_paths else {}
        sources = [p for p in tree_paths if _is_scratch_materialized(p) and not _is_config_path(p)]
        result = self._env_fingerprint(config_blobs, self._dependency_mode(config_blobs, sources))
        self._env_hash_cache[key] = result
        return result

    def _ensure_session(
        self, scratch_blobs: dict[str, bytes], rs_paths: list[str], config_digest: str
    ) -> RustAnalyzerSession:
        self._ensure_rust_analyzer()
        if self._scratch is None:
            self._scratch = RustScratchTree(self._repo_root)
        added, modified, removed = self._scratch.sync(scratch_blobs)
        rs_set = frozenset(rs_paths)
        # Any workspace input (Cargo manifests and lockfiles, `.cargo/config.toml`, toolchain files, `build.rs`).
        manifest_changed = any(
            not p.endswith(".rs") or p.rsplit("/", 1)[-1] == "build.rs" for p in (*added, *modified, *removed)
        )
        need_reload = not self._project_initialized or manifest_changed or rs_set != self._prev_rs_set
        if need_reload:
            project = synthesize_rust_project(self._scratch.root, rs_paths, self._ensure_cargo())
            self._dep_mode[config_digest] = "cargo" if project is None else "rust-project"
            self._project_initialized = True
            self._prev_rs_set = rs_set

        if self._session is None:
            self._session = RustAnalyzerSession(
                self._scratch.root,
                rust_analyzer_bin=self._rust_analyzer_bin,
                timeout_s=self._timeout_s,
                repo_root=self._repo_root,
            )
            self._session.sync_and_wait(added, modified, removed, scratch_blobs, reload_workspace=False)
        else:
            self._session.sync_and_wait(
                added,
                modified,
                removed,
                scratch_blobs,
                reload_workspace=need_reload,
            )
        return self._session

    def extract(
        self,
        repo_root: Path,
        commit_sha: str,
        paths: Sequence[str] | None = None,
    ) -> CommitGraph:
        """Extract typed `CommitGraph` for Rust files at `commit_sha`, resolved via `rust-analyzer`."""
        self._adopt_root(repo_root)
        self._ensure_rust_analyzer()
        parser = self._ensure_parser()

        blobs = self._load_blobs(self._repo_root, commit_sha)
        config_blobs = {p: b for p, b in blobs.items() if _is_config_path(p)}

        rs_paths = sorted(p for p in blobs if _is_rs_source(p))
        if paths is None:
            target_paths = rs_paths
        else:
            wanted = {normalize_posix_path(p) for p in paths}
            target_paths = [p for p in rs_paths if p in wanted]

        if not rs_paths:
            self._last_dirty = None
            sources = [p for p in blobs if _is_scratch_materialized(p) and not _is_config_path(p)]
            computed_env_hash = self._env_fingerprint(config_blobs, self._dependency_mode(config_blobs, sources))
            self._env_hash_cache[(str(self._repo_root), commit_sha)] = computed_env_hash
            return CommitGraph(
                commit_sha=commit_sha,
                env_hash=computed_env_hash,
                adapter="rs",
                schema_version=SCHEMA_VERSION,
                files={},
            )

        parsed_files: dict[str, _ParsedRustFile] = {}
        for rel in rs_paths:
            raw = blobs[rel]
            bsha = sha(raw)
            cached_parsed = self._parse_cache.get((rel, bsha))
            if cached_parsed is None:
                cached_parsed = _parse_rust_file(rel, raw, parser, blob_sha=bsha)
                self._parse_cache[(rel, bsha)] = cached_parsed
            parsed_files[rel] = cached_parsed

        scratch_blobs = {p: b for p, b in blobs.items() if _is_scratch_materialized(p)}
        config_digest = _scratch_config_digest(scratch_blobs)
        try:
            session = self._ensure_session(scratch_blobs, rs_paths, config_digest)
            # The mode the session actually loaded this workspace in (set by the last `rust-project.json` synthesis).
            computed_env_hash = self._env_fingerprint(config_blobs, self._dependency_mode(config_blobs, rs_paths))
            self._env_hash_cache[(str(self._repo_root), commit_sha)] = computed_env_hash
            dirty = _rust_dirty_files(self._anchor, config_digest, parsed_files, self._identifiers)
            anchor = self._anchor if dirty is not None else None
            self._last_dirty = None if dirty is None else frozenset(dirty)
            # Every file of the crate is resolved (cached or fresh), not only `paths`: the route graph and other
            # crate-wide facts read router builders and models in files outside the targets.
            query_files = rs_paths if dirty is None else [rel for rel in rs_paths if rel in dirty]
            fresh_defs = self._query_definitions(session, parsed_files, query_files)
            defs_by_file: dict[str, list[_RawTargets]] = {}
            for rel in rs_paths:
                if rel in fresh_defs:
                    defs_by_file[rel] = fresh_defs[rel]
                elif anchor is not None:
                    defs_by_file[rel] = anchor.lsp_defs_by_file[rel]
            cached_impls: dict[str, dict[int, _RawTargets]] = {}
            if anchor is not None and dirty is not None:
                cached_impls = {rel: v for rel, v in anchor.lsp_impls_by_file.items() if rel not in dirty}
            graph, impls_by_file = self._extract_with_session(
                commit_sha=commit_sha,
                env_hash=computed_env_hash,
                target_paths=target_paths,
                parsed_files=parsed_files,
                defs_by_file=defs_by_file,
                cached_impls=cached_impls,
                session=session,
            )
            self._anchor = _build_rust_anchor(config_digest, parsed_files, defs_by_file, impls_by_file)
            return graph
        except (RustAnalyzerTimeout, _SessionDied) as exc:
            self.close()
            raise AdapterUnavailable(f"rust-analyzer failed while extracting {commit_sha[:12]}: {exc}") from exc

    def _identifiers(self, pf: _ParsedRustFile) -> frozenset[str]:
        key = (pf.rel_path, pf.blob_sha)
        cached = self._ident_cache.get(key)
        if cached is None:
            cached = _file_identifiers(pf)
            self._ident_cache[key] = cached
        return cached

    @staticmethod
    def _query_definitions(
        session: RustAnalyzerSession,
        parsed_files: Mapping[str, _ParsedRustFile],
        query_files: Sequence[str],
    ) -> dict[str, list[_RawTargets]]:
        """One batched `textDocument/definition` round over every query site of `query_files`, split per file.

        rust-analyzer also answers with nothing while it isn't ready. A call that must mean a function of its own module
        shows that: those are asked again, and if one is answered now, so is everything else."""
        queries: list[tuple[str, int, int]] = []
        owners: list[str] = []
        for rel in query_files:
            for site in parsed_files[rel].query_sites:
                queries.append((rel, site.pos0[0], site.pos0[1]))
                owners.append(rel)
        answers = session.definitions_many(queries) if queries else []
        silent = _unanswered_calls(parsed_files, {q: bool(a) for q, a in zip(queries, answers, strict=True)})
        if silent and any(session.definitions_many(sorted(silent))):
            answers = session.definitions_many(queries)
        out: dict[str, list[_RawTargets]] = {rel: [] for rel in query_files}
        for rel, targets in zip(owners, answers, strict=True):
            out[rel].append(targets)
        return out

    def _extract_with_session(
        self,
        *,
        commit_sha: str,
        env_hash: str,
        target_paths: list[str],
        parsed_files: dict[str, _ParsedRustFile],
        defs_by_file: Mapping[str, list[_RawTargets]],
        cached_impls: Mapping[str, dict[int, _RawTargets]],
        session: RustAnalyzerSession,
    ) -> tuple[CommitGraph, dict[str, dict[int, _RawTargets]]]:
        # Global symbol lookup indices across all parsed files in the commit.
        all_symbols: dict[str, Symbol] = {}
        all_struct_meta: dict[str, _StructMeta] = {}
        all_fn_meta: dict[str, _FnMeta] = {}
        all_trait_methods: set[str] = set()
        all_macro_defs: dict[str, str] = {}
        all_variant_enum: dict[str, str] = {}
        dyn_ids: set[str] = set()
        opaque_ids: set[str] = set()
        for pf in parsed_files.values():
            all_variant_enum.update(pf.variant_enum)
            dyn_ids.update(pf.dyn_typed_ids)
            opaque_ids.update(pf.opaque_return_ids)
            all_symbols.update(pf.symbol_by_id)
            all_struct_meta.update(pf.struct_meta)
            all_fn_meta.update(pf.fn_meta)
            all_trait_methods.update(pf.trait_method_ids)
            all_macro_defs.update(pf.macro_defs)

        # Definition answers (cached or fresh) for every query site of the crate; the target files' sites are the
        # ones that become references.
        batch_queries: list[tuple[str, int, int]] = []
        site_refs: list[tuple[str, _QuerySite]] = []
        resolved_defs_by_site: list[_RawTargets] = []
        site_local_idx: list[int] = []
        for rel in target_paths:
            pf = parsed_files[rel]
            for local_idx, (site, targets) in enumerate(zip(pf.query_sites, defs_by_file[rel], strict=True)):
                batch_queries.append((rel, site.pos0[0], site.pos0[1]))
                site_refs.append((rel, site))
                resolved_defs_by_site.append(targets)
                site_local_idx.append(local_idx)

        resolved_pos_map: dict[tuple[str, int, int], str] = {}
        for rel in sorted(parsed_files):
            for site, targets in zip(parsed_files[rel].query_sites, defs_by_file[rel], strict=True):
                sym_id = _map_targets_to_symbol(targets, parsed_files)
                if sym_id is not None:
                    resolved_pos_map[(rel, site.pos0[0], site.pos0[1])] = sym_id

        # `implementations` for trait method call sites in target files: cached per file while its answers are.
        impl_sites_by_file: dict[str, list[int]] = {}
        for idx, (q_rel, q_l0, q_c16) in enumerate(batch_queries):
            _, site = site_refs[idx]
            if site.kind != "method_call":
                continue
            target_sym_id = resolved_pos_map.get((q_rel, q_l0, q_c16))
            if target_sym_id is not None and target_sym_id in all_trait_methods:
                impl_sites_by_file.setdefault(q_rel, []).append(idx)

        impls_out: dict[str, dict[int, _RawTargets]] = dict(cached_impls)
        impl_query_indices: list[int] = []
        impl_queries: list[tuple[str, int, int]] = []
        for rel, idxs in impl_sites_by_file.items():
            cached_file = cached_impls.get(rel)
            if cached_file is not None and set(cached_file) == {site_local_idx[i] for i in idxs}:
                continue
            impls_out.pop(rel, None)
            for i in idxs:
                impl_query_indices.append(i)
                impl_queries.append(batch_queries[i])
        raw_impls = session.implementations_many(impl_queries) if impl_queries else []
        for site_idx, impl_targets in zip(impl_query_indices, raw_impls, strict=True):
            impls_out.setdefault(site_refs[site_idx][0], {})[site_local_idx[site_idx]] = impl_targets
        for rel in target_paths:
            if rel not in impl_sites_by_file:
                impls_out[rel] = {}

        impls_by_site_idx: dict[int, list[str]] = {}
        for rel, idxs in impl_sites_by_file.items():
            by_local = impls_out[rel]
            for site_idx in idxs:
                impl_targets = by_local[site_local_idx[site_idx]]
                mapped_impls: list[str] = []
                for t in impl_targets:
                    sid = _map_targets_to_symbol([t], parsed_files)
                    if sid is not None and sid not in mapped_impls:
                        mapped_impls.append(sid)
                impls_by_site_idx[site_idx] = mapped_impls

        # Axum route and Serde wire contracts over the whole crate; static route registrations leave body hashes.
        from rung.factory.adapters.rust_contracts import extract_rust_contracts

        unanswered = _unanswered_calls(
            parsed_files,
            {
                (rel, *site.pos0): bool(targets)
                for rel in parsed_files
                for site, targets in zip(parsed_files[rel].query_sites, defs_by_file[rel], strict=True)
            },
        )
        contracts_by_file, contract_uncertainties_by_file, static_route_stmt_spans = extract_rust_contracts(
            parsed_files, resolved_pos_map, unanswered
        )

        # Group site indices by file.
        sites_by_file: dict[str, list[int]] = {rel: [] for rel in target_paths}
        for idx, (rel, _) in enumerate(site_refs):
            sites_by_file[rel].append(idx)

        file_facts: dict[str, FileFacts] = {}
        for rel in target_paths:
            pf = parsed_files[rel]
            symbols = pf.build_symbols(static_route_stmt_spans)
            refs: list[Reference] = []
            uncertainties: list[Uncertainty] = []
            match_arms: dict[int, list[tuple[str | None, _QuerySite]]] = {}

            # Build per-file refs from resolved query sites.
            for idx in sites_by_file[rel]:
                _, site = site_refs[idx]
                targets = resolved_defs_by_site[idx]
                target_id = _map_targets_to_symbol(
                    targets,
                    parsed_files,
                    prefer_field=(site.kind == "shorthand_field"),
                )

                silent_fn = unanswered.get((rel, *site.pos0)) if site.kind == "call" else None
                if silent_fn is not None:
                    uncertainties.append(
                        Uncertainty(
                            id=_unc_id(rel, str(site.span.line), str(site.span.col), "unanswered_call", silent_fn),
                            scope_file=rel,
                            scope_symbol=silent_fn,
                            kind="unanswered_call",
                            detail=site.detail,
                            span=site.span,
                        )
                    )

                if site.kind == "match_arm_variant":
                    match_arms.setdefault(site.match_group, []).append((target_id, site))
                    continue

                if site.kind == "struct_name":
                    if target_id is None:
                        continue
                    smeta = all_struct_meta.get(target_id)
                    # Always record type_ref/read on the struct (or enum) itself.
                    refs.append(
                        Reference(
                            source_id=site.source_id,
                            target_id=target_id,
                            kind="read",
                            span=site.span,
                            explicit_args=(),
                            defaulted_args=(),
                            confidence="exact",
                            scope=_file_of_id(target_id),
                            detail=site.detail,
                            arity=None,
                        )
                    )
                    # Exhaustive struct literal catches E0063 when any field is added. A functional update
                    # (`..base`, `..Default::default()`) fills every unnamed field, so it still compiles after a
                    # field is added: it references neither `<fields>` nor `<required_fields>`.
                    if smeta is not None and not smeta.is_tuple_struct and not site.has_base_initializer:
                        fields_id = _member_id(target_id, "<fields>", all_symbols)
                        if fields_id is not None:
                            refs.append(
                                Reference(
                                    source_id=site.source_id,
                                    target_id=fields_id,
                                    kind="type_ref",
                                    span=site.span,
                                    explicit_args=site.explicit_fields,
                                    defaulted_args=(),
                                    confidence="exact",
                                    scope=_file_of_id(fields_id),
                                    detail=site.detail,
                                    arity=None,
                                )
                            )
                    continue

                if site.kind in ("field_init", "shorthand_field"):
                    if target_id is None:
                        # Fallback to struct's field symbol if resolved struct is known.
                        if site.struct_pos0 is not None and site.field_name:
                            struct_sid = resolved_pos_map.get((rel, site.struct_pos0[0], site.struct_pos0[1]))
                            if struct_sid is not None:
                                target_id = _struct_field_id(struct_sid, site.field_name, all_struct_meta)
                    if target_id is not None and all_symbols.get(target_id) is not None:
                        sym_obj = all_symbols[target_id]
                        if sym_obj.kind == "field":
                            refs.append(
                                Reference(
                                    source_id=site.source_id,
                                    target_id=target_id,
                                    kind="write",
                                    span=site.span,
                                    explicit_args=(),
                                    defaulted_args=(),
                                    confidence="exact",
                                    scope=_file_of_id(target_id),
                                    detail=site.detail,
                                    arity=None,
                                )
                            )
                    if site.kind == "shorthand_field":
                        # Also record a read if the shorthand identifier resolved to a non-field symbol (e.g. const).
                        non_field = _map_targets_to_symbol(targets, parsed_files, prefer_field=False)
                        if non_field is not None and non_field != target_id:
                            sym_nf = all_symbols.get(non_field)
                            if sym_nf is not None and sym_nf.kind != "field":
                                refs.append(
                                    Reference(
                                        source_id=site.source_id,
                                        target_id=non_field,
                                        kind="read",
                                        span=site.span,
                                        explicit_args=(),
                                        defaulted_args=(),
                                        confidence="exact",
                                        scope=_file_of_id(non_field),
                                        detail=site.detail,
                                        arity=None,
                                    )
                                )
                    continue

                if site.kind == "type_ref":
                    if target_id is None:
                        continue
                    refs.append(
                        Reference(
                            source_id=site.source_id,
                            target_id=target_id,
                            kind="type_ref",
                            span=site.span,
                            explicit_args=(),
                            defaulted_args=(),
                            confidence="exact",
                            scope=_file_of_id(target_id),
                            detail=site.detail,
                            arity=None,
                        )
                    )
                    if site.is_deserialize_site:
                        req_id = _member_id(target_id, "<required_fields>", all_symbols)
                        if req_id is not None:
                            # Arity 0 with nothing passed: a complete construction from input (delta rule 2b).
                            refs.append(
                                Reference(
                                    source_id=site.source_id,
                                    target_id=req_id,
                                    kind="type_ref",
                                    span=site.span,
                                    explicit_args=(),
                                    defaulted_args=(),
                                    confidence="exact",
                                    scope=_file_of_id(req_id),
                                    detail=site.detail,
                                    arity=0,
                                )
                            )
                    continue

                if site.kind in ("call", "method_call"):
                    if target_id is None:
                        continue
                    target_sym = all_symbols.get(target_id)
                    if target_sym is None:
                        continue

                    # Tuple struct constructor `Pair(a, b)` -> reference `Pair.<fields>` too.
                    smeta = all_struct_meta.get(target_id)
                    if smeta is not None and smeta.is_tuple_struct:
                        fields_id = _member_id(target_id, "<fields>", all_symbols)
                        if fields_id is not None:
                            refs.append(
                                Reference(
                                    source_id=site.source_id,
                                    target_id=fields_id,
                                    kind="type_ref",
                                    span=site.span,
                                    explicit_args=(),
                                    defaulted_args=(),
                                    confidence="exact",
                                    scope=_file_of_id(fields_id),
                                    detail=site.detail,
                                    arity=site.arity,
                                )
                            )

                    explicit_args, defaulted_args = _compute_call_arg_defaults(site, target_sym)
                    refs.append(
                        Reference(
                            source_id=site.source_id,
                            target_id=target_id,
                            kind="call",
                            span=site.span,
                            explicit_args=explicit_args,
                            defaulted_args=defaulted_args,
                            confidence="exact",
                            scope=_file_of_id(target_id),
                            detail=site.detail,
                            arity=site.arity,
                        )
                    )
                    df_id = _member_id(target_id, "<default_fields>", all_symbols) if site.is_default_base else None
                    if df_id is not None:
                        # `..Default::default()` / `S::default()`: the fields it leaves to the impl's defaults.
                        df_explicit, df_defaulted = _compute_call_arg_defaults(site, all_symbols[df_id])
                        refs.append(
                            Reference(
                                source_id=site.source_id,
                                target_id=df_id,
                                kind="read",
                                span=site.span,
                                explicit_args=df_explicit,
                                defaulted_args=df_defaulted,
                                confidence="exact",
                                scope=_file_of_id(df_id),
                                detail=site.detail,
                                arity=None,
                            )
                        )

                    if target_id in all_trait_methods:
                        impl_ids = impls_by_site_idx.get(idx, [])
                        t_file = _file_of_id(target_id)
                        if not _receiver_is_static(site, rel, resolved_pos_map, all_symbols, dyn_ids, opaque_ids):
                            # Target-scoped `dynamic_dispatch` on the trait method + every concrete impl.
                            uncertainties.append(
                                Uncertainty(
                                    id=_unc_id(rel, str(site.span.line), str(site.span.col), "dyn", target_id),
                                    scope_file=t_file,
                                    scope_symbol=target_id,
                                    kind="dynamic_dispatch",
                                    detail=site.detail,
                                    span=site.span,
                                )
                            )
                            for impl_id in impl_ids:
                                uncertainties.append(
                                    Uncertainty(
                                        id=_unc_id(rel, str(site.span.line), str(site.span.col), "dyn", impl_id),
                                        scope_file=_file_of_id(impl_id),
                                        scope_symbol=impl_id,
                                        kind="dynamic_dispatch",
                                        detail=site.detail,
                                        span=site.span,
                                    )
                                )
                        else:
                            # Static generic trait call: candidate_set call edges to concrete impls.
                            for impl_id in impl_ids:
                                refs.append(
                                    Reference(
                                        source_id=site.source_id,
                                        target_id=impl_id,
                                        kind="call",
                                        span=site.span,
                                        explicit_args=explicit_args,
                                        defaulted_args=defaulted_args,
                                        confidence="candidate_set",
                                        scope=_file_of_id(impl_id),
                                        detail=site.detail,
                                        arity=site.arity,
                                    )
                                )
                    continue

                if site.kind == "impl_trait":
                    if target_id is None:
                        continue
                    refs.append(
                        Reference(
                            source_id=site.source_id,
                            target_id=target_id,
                            kind="type_ref",
                            span=site.span,
                            explicit_args=(),
                            defaulted_args=(),
                            confidence="exact",
                            scope=_file_of_id(target_id),
                            detail=site.detail,
                            arity=None,
                        )
                    )
                    # Connect every trait impl method to its trait declaration method.
                    for sym_id in site.impl_method_ids:
                        sym = all_symbols.get(sym_id)
                        fmeta = all_fn_meta.get(sym_id)
                        if sym is not None and fmeta is not None and fmeta.impl_trait_name is not None:
                            trait_m = _member_id(target_id, fmeta.name, all_symbols)
                            if trait_m is not None:
                                refs.append(
                                    Reference(
                                        source_id=sym.id,
                                        target_id=trait_m,
                                        kind="type_ref",
                                        span=sym.span,
                                        explicit_args=(),
                                        defaulted_args=(),
                                        confidence="exact",
                                        scope=_file_of_id(trait_m),
                                        detail=f"{fmeta.impl_trait_name}::{fmeta.name}",
                                        arity=None,
                                    )
                                )
                    continue

                if site.kind == "tuple_pattern_struct":
                    if target_id is None or (site.has_rest_pattern and target_id in all_variant_enum):
                        # `E::V(..)` survives a reshaped variant; its removal is a silent miss here.
                        continue
                    refs.append(
                        Reference(
                            source_id=site.source_id,
                            target_id=target_id,
                            kind="type_ref",
                            span=site.span,
                            explicit_args=(),
                            defaulted_args=(),
                            confidence="exact",
                            scope=_file_of_id(target_id),
                            detail=site.detail,
                            arity=None,
                        )
                    )
                    smeta = all_struct_meta.get(target_id)
                    if smeta is not None and smeta.is_tuple_struct and not site.has_rest_pattern:
                        fields_id = _member_id(target_id, "<fields>", all_symbols)
                        if fields_id is not None:
                            refs.append(
                                Reference(
                                    source_id=site.source_id,
                                    target_id=fields_id,
                                    kind="type_ref",
                                    span=site.span,
                                    explicit_args=(),
                                    defaulted_args=(),
                                    confidence="exact",
                                    scope=_file_of_id(fields_id),
                                    detail=site.detail,
                                    arity=None,
                                )
                            )
                    continue

                if target_id is not None:
                    refs.append(
                        Reference(
                            source_id=site.source_id,
                            target_id=target_id,
                            kind=site.ref_kind,
                            span=site.span,
                            explicit_args=(),
                            defaulted_args=(),
                            confidence="exact",
                            scope=_file_of_id(target_id),
                            detail=site.detail,
                            arity=None,
                        )
                    )

            # A match whose arms all resolve to variants of one in-repo enum is exhaustive without a catch-all:
            # it meets that enum's `<variants>` (adding or removing a variant breaks it). Anything unresolved or
            # mixed references nothing (a silent miss, never a guess).
            for arms in match_arms.values():
                enum_ids = {all_variant_enum.get(t) if t is not None else None for t, _ in arms}
                enum_id = next(iter(enum_ids)) if len(enum_ids) == 1 else None
                variants_id = _member_id(enum_id, "<variants>", all_symbols) if enum_id is not None else None
                if variants_id is None:
                    continue
                m_site = arms[0][1]
                refs.append(
                    Reference(
                        source_id=m_site.source_id,
                        target_id=variants_id,
                        kind="type_ref",
                        span=m_site.span,
                        explicit_args=(),
                        defaulted_args=(),
                        confidence="exact",
                        scope=_file_of_id(variants_id),
                        detail=m_site.detail,
                        arity=None,
                    )
                )

            # `#[serde(default = "fn_name")]` call edges.
            for src_id, fn_name, fspan in pf.serde_default_fns:
                target_fn_id = _resolve_serde_default_fn(fn_name, pf, all_symbols)
                if target_fn_id is not None:
                    refs.append(
                        Reference(
                            source_id=src_id,
                            target_id=target_fn_id,
                            kind="call",
                            span=fspan,
                            explicit_args=(),
                            defaulted_args=(),
                            confidence="exact",
                            scope=_file_of_id(target_fn_id),
                            detail=f'#[serde(default = "{fn_name}")]',
                            arity=0,
                        )
                    )

            # Scoped `unexpanded_macro` uncertainty for intra-crate `macro_rules!` invocations only.
            for msite in pf.macro_calls:
                def_file = all_macro_defs.get(msite.stem)
                if def_file is not None:
                    uncertainties.append(
                        Uncertainty(
                            id=_unc_id(rel, str(msite.span.line), str(msite.span.col), "macro", msite.stem),
                            scope_file=def_file,
                            scope_symbol=None,
                            kind="unexpanded_macro",
                            detail=msite.detail,
                            span=msite.span,
                        )
                    )

            uncertainties.extend(contract_uncertainties_by_file.get(rel, ()))
            deduped_refs = _dedup_refs(refs)
            deduped_uncs = _dedup_uncs(uncertainties)
            file_facts[rel] = FileFacts(
                path=rel,
                blob_sha=pf.blob_sha,
                symbols=symbols,
                references=deduped_refs,
                contracts=tuple(contracts_by_file.get(rel, ())),
                uncertainties=deduped_uncs,
            )

        graph = CommitGraph(
            commit_sha=commit_sha,
            env_hash=env_hash,
            adapter="rs",
            schema_version=SCHEMA_VERSION,
            files=file_facts,
        )
        return graph, impls_out

    def close(self) -> None:
        """Close the warm `rust-analyzer` LSP session and delete its external scratch directory."""
        if self._session is not None:
            self._session.close()
            self._session = None
        if self._scratch is not None:
            self._scratch.close()
            self._scratch = None
        self._project_initialized = False
        self._prev_rs_set = frozenset()
        self._anchor = None


def _receiver_is_static(
    site: _QuerySite,
    rel: str,
    resolved_pos_map: Mapping[tuple[str, int, int], str],
    all_symbols: Mapping[str, Symbol],
    dyn_ids: AbstractSet[str],
    opaque_ids: AbstractSet[str],
) -> bool:
    """Whether a call resolved to a trait method declaration dispatches statically (a generic receiver, so
    `candidate_set` edges to the impls) rather than dynamically (`dynamic_dispatch` uncertainties).

    Decided from the receiver's own declared type only; anything unknown counts as dynamic, which serializes the
    pair instead of holding it.
    """
    if site.receiver_mode != "probe":
        return site.receiver_mode == "static"
    if site.receiver_pos0 is None:
        return False
    recv_id = resolved_pos_map.get((rel, site.receiver_pos0[0], site.receiver_pos0[1]))
    recv_sym = all_symbols.get(recv_id) if recv_id is not None else None
    if recv_sym is None or recv_sym.kind not in ("field", "fn", "method"):
        return False
    return recv_sym.id not in dyn_ids and recv_sym.id not in opaque_ids


def _resolve_serde_default_fn(
    fn_name: str,
    pf: _ParsedRustFile,
    all_symbols: Mapping[str, Symbol],
) -> str | None:
    parts = [p for p in fn_name.split("::") if p and p not in ("crate", "self", "super")]
    if not parts:
        return None
    fn_short = parts[-1]
    if len(parts) == 1:
        local = pf.local_fn_by_name.get(fn_short)
        if local is not None:
            return local
    else:
        mod_hint = parts[-2]
        for sym in sorted(all_symbols.values(), key=lambda s: s.id):
            if sym.kind == "fn" and sym.name.rsplit(".", 1)[-1] == fn_short:
                file_stem = Path(_file_of_id(sym.id)).stem
                if file_stem == mod_hint or f"{mod_hint}." in sym.name:
                    return sym.id
    for sym in sorted(all_symbols.values(), key=lambda s: s.id):
        if sym.kind == "fn" and sym.name.rsplit(".", 1)[-1] == fn_short:
            return sym.id
    return None


def _file_of_id(sym_id: str) -> str:
    if ":" in sym_id and "#" in sym_id:
        return sym_id.split(":", 1)[1].split("#", 1)[0]
    return ""


def _member_id(parent_id: str, member_suffix: str, all_symbols: Mapping[str, Symbol]) -> str | None:
    cand = f"{parent_id}.{member_suffix}"
    return cand if cand in all_symbols else None


def _struct_field_id(struct_id: str, field_name: str, all_struct_meta: Mapping[str, _StructMeta]) -> str | None:
    """A named struct's field symbol by name (a same-named getter method may hold the bare `S.name` id)."""
    smeta = all_struct_meta.get(struct_id)
    if smeta is None:
        return None
    return next((fm.symbol_id for fm in smeta.fields if fm.name == field_name), None)


def _compute_call_arg_defaults(
    site: _QuerySite,
    target_sym: Symbol,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if site.is_default_base:
        default_keys = {k for k, _ in target_sym.defaults}
        explicit_set = set(site.explicit_fields) & default_keys if default_keys else set(site.explicit_fields)
        defaulted = tuple(sorted(default_keys - explicit_set))
        return tuple(sorted(explicit_set)), defaulted

    if not target_sym.positional:
        return (), ()
    explicit: list[str] = []
    defaulted_list: list[str] = []
    default_keys = {k for k, _ in target_sym.defaults}
    for idx, pname in enumerate(target_sym.positional):
        if idx < len(site.arg_is_none):
            if site.arg_is_none[idx]:
                defaulted_list.append(pname)
            else:
                explicit.append(pname)
        elif pname in default_keys:
            defaulted_list.append(pname)
    return tuple(sorted(explicit)), tuple(sorted(defaulted_list))


def _pos0_to_byte(pf: _ParsedRustFile, line0: int, col16: int) -> int | None:
    lines_kept = pf.source_bytes.splitlines(keepends=True)
    if line0 < 0 or line0 >= len(lines_kept):
        return None
    offset = sum(len(lines_kept[i]) for i in range(line0))
    raw_line = pf.line_bytes[line0].decode("utf-8", errors="replace")
    # Convert UTF-16 code units back to UTF-8 byte offset within line.
    u16_count = 0
    char_idx = 0
    for ch in raw_line:
        if u16_count >= col16:
            break
        u16_count += len(ch.encode("utf-16-le")) // 2
        char_idx += 1
    byte_in_line = len(raw_line[:char_idx].encode("utf-8"))
    return offset + byte_in_line


def _unanswered_calls(
    parsed_files: Mapping[str, _ParsedRustFile], answered: Mapping[tuple[str, int, int], bool]
) -> dict[tuple[str, int, int], str]:
    """Each plain call that must mean a function of its own module but got no answer -> that function."""
    from rung.factory.adapters.rust_contracts import same_module_fn

    out: dict[tuple[str, int, int], str] = {}
    for (rel, line0, col16), has_answer in answered.items():
        if not has_answer:
            fn_id = same_module_fn(parsed_files[rel], (line0, col16))
            if fn_id is not None:
                out[(rel, line0, col16)] = fn_id
    return out


def _map_targets_to_symbol(
    targets: Sequence[tuple[str, int, int]],
    parsed_files: Mapping[str, _ParsedRustFile],
    *,
    prefer_field: bool = False,
) -> str | None:
    if not targets:
        return None
    matched_syms: list[Symbol] = []
    for t_rel, t_line0, t_col16 in targets:
        pf = parsed_files.get(t_rel)
        if pf is None:
            continue
        sym = pf.ident_to_sym.get((t_line0, t_col16))
        if sym is not None:
            matched_syms.append(sym)
    if matched_syms:
        if prefer_field:
            for sym in matched_syms:
                if sym.kind == "field":
                    return sym.id
        return matched_syms[0].id

    # Fallback: a location inside an enum variant maps to that variant's symbol.
    for t_rel, t_line0, t_col16 in targets:
        pf = parsed_files.get(t_rel)
        if pf is None:
            continue
        bpos = _pos0_to_byte(pf, t_line0, t_col16)
        if bpos is None:
            continue
        for v_start, v_end, enum_id in pf.enum_variant_ranges:
            if v_start <= bpos <= v_end:
                return enum_id
    return None


def _dedup_refs(refs: Sequence[Reference]) -> tuple[Reference, ...]:
    seen: set[
        tuple[str, str | None, RefKind, Span, tuple[str, ...], tuple[str, ...], str, str, int | None]
    ] = set()
    out: list[Reference] = []
    for r in sorted(
        refs,
        key=lambda item: (
            item.span.line,
            item.span.col,
            item.span.end_line,
            item.span.end_col,
            item.kind,
            item.target_id or "",
            item.source_id,
        ),
    ):
        key = (
            r.source_id,
            r.target_id,
            r.kind,
            r.span,
            r.explicit_args,
            r.defaulted_args,
            r.confidence,
            r.scope,
            r.arity,
        )
        if key not in seen:
            seen.add(key)
            out.append(r)
    return tuple(out)


def _dedup_uncs(uncs: Sequence[Uncertainty]) -> tuple[Uncertainty, ...]:
    seen: set[tuple[str, str | None, str, int, int, str]] = set()
    out: list[Uncertainty] = []
    for u in sorted(
        uncs,
        key=lambda item: (item.span.line, item.span.col, item.kind, item.scope_file, item.scope_symbol or "", item.id),
    ):
        key = (u.scope_file, u.scope_symbol, u.kind, u.span.line, u.span.col, u.id)
        if key not in seen:
            seen.add(key)
            out.append(u)
    return tuple(out)


__all__ = [
    "RustAdapter",
    "_ParsedRustFile",
    "_RUST_FACTS_REV",
    "_is_rs_source",
]
