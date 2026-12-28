"""A route that answers differently (docs/evidence/2026-12-23-route-behaviour/HANDOFF.md).

One side changes what a route's handler answers (its body, a default, or code the handler reaches) and leaves the
route's path and fields alone. The other side newly reads that route: directly, or through a call it adds that reaches
code reading it. The two meet only through the route. Whether the new answer is wrong depends on intent, so the pair
is sent to serialized verification (`behaviour`), never held.

Built from the IR alone: a route define names its handlers (`Contract.handlers`), the handler's reach is the call
graph, and a read's code is the symbol whose span holds it. An inline handler is named by the declaration holding its
registration (an MSW mock list); then only the registration's own code counts (`Contract.body_hash`, and the calls
inside its span), not its siblings'.
"""

from __future__ import annotations

from rung.factory.delta import compute_delta
from rung.factory.graph import route_meetings
from rung.factory.ir import SCHEMA_VERSION, CommitGraph, Contract, FileFacts, Interaction, Reference, Span, Symbol

ROUTES = "app/routes.py"
CRUD = "app/crud.py"
CLIENT = "web/client.py"
USE = "web/use.py"


def _span(file: str, line: int, end_line: int | None = None) -> Span:
    return Span(file=file, line=line, col=1, end_line=end_line or line, end_col=9)


def _id(file: str, name: str) -> str:
    return f"py:{file}#{name}"


def _fn(file: str, name: str, line: int, end_line: int, body: str = "b0",
        defaults: tuple[tuple[str, str], ...] = ()) -> Symbol:
    return Symbol(id=_id(file, name), kind="fn", name=name, span=_span(file, line, end_line), signature="()",
                  defaults=defaults, body_hash=body, exports=(name,))


def _call(file: str, src: str, dst_file: str, dst: str, line: int, kind: str = "call",
          value_only: bool = False) -> Reference:
    return Reference(source_id=_id(file, src), target_id=_id(dst_file, dst), kind=kind,  # type: ignore[arg-type]
                     span=_span(file, line), explicit_args=(), defaulted_args=(), confidence="exact", scope=file,
                     detail=f"{dst}()", value_only=value_only)


def _define(method: str, *path: str, handlers: tuple[str, ...], line: int = 3) -> Contract:
    return Contract(id=f"ctr:d-{method}-{'-'.join(path)}", kind="route", owner_id="http:app",
                    key_parts=(method, *path), mode="define", span=_span(ROUTES, line), has_fallback=False,
                    handlers=handlers)


def _read(file: str, method: str, *path: str, line: int) -> Contract:
    return Contract(id=f"ctr:r-{file}-{line}", kind="route", owner_id="http:app", key_parts=(method, *path),
                    mode="read", span=_span(file, line), has_fallback=False)


def _graph(sha: str, files: dict[str, FileFacts]) -> CommitGraph:
    return CommitGraph(commit_sha=sha, env_hash="sha256:e", adapter="py", schema_version=SCHEMA_VERSION, files=files)


# The server: `list_items` answers GET /items and calls `crud.fetch`, which calls `crud.order`.
# `show_item` answers GET /items/{id}.
def _server(list_body: str = "b0", order_body: str = "b0", fetch_defaults: tuple[tuple[str, str], ...] = (),
            routes_blob: str = "r0", crud_blob: str = "c0", new_route: bool = False,
            named: bool = True) -> dict[str, FileFacts]:
    list_items, show_item = _id(ROUTES, "list_items"), _id(ROUTES, "show_item")
    defines = [_define("GET", "items", handlers=(list_items,) if named else ()),
               _define("GET", "items", "*", handlers=(show_item,) if named else (), line=9)]
    if new_route:
        defines.append(_define("GET", "tags", handlers=(_id(ROUTES, "list_tags"),), line=15))
    routes = FileFacts(
        ROUTES, routes_blob,
        (_fn(ROUTES, "list_items", 4, 7, list_body), _fn(ROUTES, "show_item", 10, 12)),
        (_call(ROUTES, "list_items", CRUD, "fetch", 5),),
        tuple(defines), (),
    )
    crud = FileFacts(
        CRUD, crud_blob,
        (_fn(CRUD, "fetch", 1, 4, defaults=fetch_defaults), _fn(CRUD, "order", 6, 8, order_body)),
        (_call(CRUD, "fetch", CRUD, "order", 2),),
        (), (),
    )
    return {ROUTES: routes, CRUD: crud}


# The client: `get_items` (lines 1-3) reads GET /items; nothing calls it yet.
def _client() -> FileFacts:
    return FileFacts(CLIENT, "k0", (_fn(CLIENT, "get_items", 1, 3),), (), (_read(CLIENT, "GET", "items", line=2),), ())


def _fork(named: bool = True) -> CommitGraph:
    return _graph("f", {**_server(named=named), CLIENT: _client()})


def _meetings(a_files: dict[str, FileFacts], a_paths: list[str], b_files: dict[str, FileFacts],
              b_paths: list[str], named: bool = True) -> list[Interaction]:
    fork = _fork(named)
    head_a = _graph("a", {**fork.files, **a_files})
    head_b = _graph("b", {**fork.files, **b_files})
    da = compute_delta("work/a", fork, head_a, a_paths)
    db = compute_delta("work/b", fork, head_b, b_paths)
    return route_meetings("work/a", da, fork, head_a, "work/b", db, head_b)


def _reader(*reads: Contract, refs: tuple[Reference, ...] = ()) -> dict[str, FileFacts]:
    return {USE: FileFacts(USE, "u1", (_fn(USE, "test_first_item", 1, 9),), refs, reads, ())}


_READS_ITEMS = _reader(_read(USE, "GET", "items", line=4))


def test_a_changed_handler_meets_a_new_read_of_its_route() -> None:
    ixs = _meetings(_server(list_body="b1", routes_blob="r1"), [ROUTES], _READS_ITEMS, [USE])
    assert [(i.kind, i.target, i.left, i.right) for i in ixs] == [
        ("behaviour", "route:http:app:GET/items", "work/a", "work/b")
    ]
    assert _id(ROUTES, "list_items") in ixs[0].detail
    assert [s.file for s in ixs[0].right_spans] == [USE]
    assert ixs[0].value is None


def test_code_the_handler_reaches_meets_with_its_path() -> None:
    # crud.order changed: list_items -> fetch -> order
    ixs = _meetings(_server(order_body="b1", crud_blob="c1"), [CRUD], _READS_ITEMS, [USE])
    assert [(i.kind, i.target) for i in ixs] == [("behaviour", "route:http:app:GET/items")]
    path = " -> ".join((_id(ROUTES, "list_items"), _id(CRUD, "fetch"), _id(CRUD, "order")))
    assert path in ixs[0].detail


def test_a_handler_rewritten_with_its_body_hash_unchanged_meets_through_a_changed_default() -> None:
    # Go's page size fallback (`limit_int = 20` -> 10) is a default; the body hash masks it and stays the same.
    ixs = _meetings(_server(fetch_defaults=(("limit", "10"),), crud_blob="c1"), [CRUD], _READS_ITEMS, [USE])
    assert [(i.kind, i.target) for i in ixs] == [("behaviour", "route:http:app:GET/items")]


def test_a_handler_rewritten_without_changing_its_body_hash_or_defaults_meets_nothing() -> None:
    # A new blob (reformatted), the same symbols: nothing the route answers has changed.
    assert _meetings(_server(routes_blob="r1", crud_blob="c1"), [ROUTES, CRUD], _READS_ITEMS, [USE]) == []


def test_a_changed_handler_does_not_meet_a_read_of_another_route() -> None:
    other = _reader(_read(USE, "GET", "users", line=4), _read(USE, "POST", "items", line=5))
    assert _meetings(_server(list_body="b1", routes_blob="r1"), [ROUTES], other, [USE]) == []


def test_a_read_of_a_path_parameter_route_meets_only_its_own_handler() -> None:
    one = _reader(_read(USE, "GET", "items", "*", line=4))
    assert _meetings(_server(list_body="b1", routes_blob="r1"), [ROUTES], one, [USE]) == []


def test_a_new_call_that_reaches_code_reading_the_route_meets() -> None:
    # B adds `test_first_item` calling the existing client `get_items`, which reads GET /items.
    calls = _reader(refs=(_call(USE, "test_first_item", CLIENT, "get_items", 3),))
    ixs = _meetings(_server(list_body="b1", routes_blob="r1"), [ROUTES], calls, [USE])
    assert [(i.kind, i.target) for i in ixs] == [("behaviour", "route:http:app:GET/items")]
    assert f"{_id(USE, 'test_first_item')} -> {_id(CLIENT, 'get_items')}" in ixs[0].detail
    assert [s.file for s in ixs[0].right_spans] == [USE]


def test_a_value_read_of_a_function_does_not_reach_a_route_read() -> None:
    # Passing `get_items` on as a value does not run it.
    passes = _reader(refs=(_call(USE, "test_first_item", CLIENT, "get_items", 3, kind="read"),))
    assert _meetings(_server(list_body="b1", routes_blob="r1"), [ROUTES], passes, [USE]) == []


def test_a_read_that_names_no_path_meets_nothing() -> None:
    # `GET **`: an unknown URL. It says nothing about which route; it is a scoped uncertainty elsewhere.
    unknown = _reader(_read(USE, "GET", "**", line=4))
    assert _meetings(_server(list_body="b1", routes_blob="r1"), [ROUTES], unknown, [USE]) == []


def test_a_route_the_change_adds_is_not_a_changed_answer() -> None:
    tags = _reader(_read(USE, "GET", "tags", line=4))
    a = {**_server(routes_blob="r1", new_route=True)}
    a[ROUTES] = FileFacts(ROUTES, "r1", (*a[ROUTES].symbols, _fn(ROUTES, "list_tags", 16, 18)),
                          a[ROUTES].references, a[ROUTES].contracts, ())
    assert _meetings(a, [ROUTES], tags, [USE]) == []


def test_the_reader_with_the_same_change_already_meets_nothing() -> None:
    # B was written on top of A's handler change: it reads the route with that very answer.
    same = {**_server(list_body="b1", routes_blob="r1"), **_READS_ITEMS}
    assert _meetings(_server(list_body="b1", routes_blob="r1"), [ROUTES], same, [ROUTES, USE]) == []


def test_a_define_without_handlers_meets_nothing() -> None:
    # An adapter that can't name the handler (inline code at module level) links nothing: as before, no meeting.
    a = _server(list_body="b1", routes_blob="r1", named=False)
    assert _meetings(a, [ROUTES], _READS_ITEMS, [USE], named=False) == []


def test_handlers_round_trip_through_json_and_default_to_none() -> None:
    from rung.factory.ir import commit_graph_from_dict, to_dict

    g = _fork()
    assert commit_graph_from_dict(to_dict(g)) == g
    raw = to_dict(g)
    for ff in raw["files"].values():
        for c in ff["contracts"]:
            c.pop("handlers")
    back = commit_graph_from_dict(raw)
    assert all(c.handlers == () for ff in back.files.values() for c in ff.contracts)


def test_a_constant_the_handler_reads_by_value_meets() -> None:
    # list_items reads PAGE_SIZE by name (a value-only read); A changes the constant.
    def with_const(value_body: str, blob: str) -> dict[str, FileFacts]:
        files = _server(routes_blob=blob)
        page = Symbol(id=_id(ROUTES, "PAGE_SIZE"), kind="const", name="PAGE_SIZE", span=_span(ROUTES, 1),
                      signature="int", defaults=(), body_hash=value_body, exports=())
        read = _call(ROUTES, "list_items", ROUTES, "PAGE_SIZE", 6, kind="read", value_only=True)
        r = files[ROUTES]
        files[ROUTES] = FileFacts(ROUTES, blob, (page, *r.symbols), (*r.references, read), r.contracts, ())
        return files

    fork = _graph("f", {**with_const("v20", "r0"), CLIENT: _client()})
    head_a = _graph("a", {**fork.files, **with_const("v10", "r1")})
    head_b = _graph("b", {**fork.files, **_READS_ITEMS})
    da = compute_delta("work/a", fork, head_a, [ROUTES])
    db = compute_delta("work/b", fork, head_b, [USE])
    ixs = route_meetings("work/a", da, fork, head_a, "work/b", db, head_b)
    assert [(i.kind, i.target) for i in ixs] == [("behaviour", "route:http:app:GET/items")]
    assert _id(ROUTES, "PAGE_SIZE") in ixs[0].detail


def test_the_gate_note_names_the_route_and_what_answers_it() -> None:
    # Not "its body changed ... called at": the target is a route, and the detail says why it answers differently.
    from rung.factory.gate import _serialized_note
    from rung.factory.ir import WavePlan

    ix = _meetings(_server(order_body="b1", crud_blob="c1"), [CRUD], _READS_ITEMS, [USE])[0]
    plan = WavePlan(base_ref="main", base_sha="s", env_hash="e", plan_hash="p", mrs=(), interactions=(ix,),
                    waves=(), held=(), repair_tickets=())
    note = _serialized_note(plan, "work/b")
    assert "its body changed" not in note
    assert "route:http:app:GET/items (work/a changes what GET /items answers: " in note
    assert note.endswith("; work/b reads it)")



# --- Inline handlers: one declaration holds several routes' registrations (an MSW mock list) -------------------------
MOCKS = "src/mocks.ts"


def _mocks(items_body: str = "i0", stats: bool = False, list_body: str = "m0") -> FileFacts:
    """`handlers` (lines 1-20) registers GET /items (lines 2-6, calls crud.fetch at 4) and GET /tags (lines 8-12,
    calls crud.order at 10); with `stats`, also GET /items/stats (lines 14-18)."""
    holder = _id(MOCKS, "handlers")
    sym = Symbol(id=holder, kind="const", name="handlers", span=_span(MOCKS, 1, 20), signature="", defaults=(),
                 body_hash=list_body, exports=("handlers",))

    def reg(path: tuple[str, ...], start: int, body: str) -> Contract:
        return Contract(id=f"ctr:m-{'-'.join(path)}", kind="route", owner_id="http:app", key_parts=("GET", *path),
                        mode="define", span=_span(MOCKS, start, start + 4), has_fallback=False, handlers=(holder,),
                        body_hash=body)

    defines = [reg(("items",), 2, items_body), reg(("tags",), 8, "t0")]
    if stats:
        defines.append(reg(("items", "stats"), 14, "s0"))
    refs = (_call(MOCKS, "handlers", CRUD, "fetch", 4), _call(MOCKS, "handlers", CRUD, "order", 10))
    refs = tuple(Reference(**{**r.__dict__, "source_id": holder}) for r in refs)
    return FileFacts(MOCKS, f"{list_body}{items_body}{stats}", (sym,), refs, tuple(defines), ())


def _inline(a_files: dict[str, FileFacts], reads: tuple[str, ...] = ("items",)) -> list[Interaction]:
    fork = _graph("f", {**_server(), MOCKS: _mocks()})
    head_a = _graph("a", {**fork.files, **a_files})
    head_b = _graph("b", {**fork.files, **_reader(_read(USE, "GET", *reads, line=4))})
    da = compute_delta("work/a", fork, head_a, sorted(a_files))
    db = compute_delta("work/b", fork, head_b, [USE])
    return route_meetings("work/a", da, fork, head_a, "work/b", db, head_b)


def test_an_inline_handler_whose_own_code_changed_meets() -> None:
    ixs = _inline({MOCKS: _mocks(items_body="i1", list_body="m1")})
    assert [(i.kind, i.target) for i in ixs] == [("behaviour", "route:http:app:GET/items")]


def test_a_sibling_registration_added_to_the_same_list_does_not_change_the_others() -> None:
    # The list's body changes, but GET /items's own registration is the same.
    assert _inline({MOCKS: _mocks(stats=True, list_body="m1")}) == []


def test_an_inline_handler_meets_through_a_call_inside_its_own_registration() -> None:
    # crud.fetch (called at line 4, inside GET /items) reaches crud.order, which changed.
    ixs = _inline({CRUD: _server(order_body="b1", crud_blob="c1")[CRUD]})
    assert [(i.kind, i.target) for i in ixs] == [("behaviour", "route:http:app:GET/items")]


def test_a_call_inside_a_sibling_registration_does_not_reach_the_route() -> None:
    # GET /tags's handler calls crud.order directly; a reader of GET /tags meets, a reader of GET /items does not.
    a = {CRUD: FileFacts(CRUD, "c1", (_fn(CRUD, "fetch", 1, 4), _fn(CRUD, "order", 6, 8, "b1")), (), (), ())}
    assert _inline(a) == []
    assert [i.target for i in _inline(a, reads=("tags",))] == ["route:http:app:GET/tags"]


def test_an_inline_handler_without_a_code_hash_counts_its_holder_whole() -> None:
    # An adapter that gives no hash for the registration: the holder's change counts, as for a named handler.
    fork = _graph("f", {**_server(), MOCKS: _mocks(items_body="")})
    head_a = _graph("a", {**fork.files, MOCKS: _mocks(items_body="", stats=True, list_body="m1")})
    head_b = _graph("b", {**fork.files, **_READS_ITEMS})
    da = compute_delta("work/a", fork, head_a, [MOCKS])
    db = compute_delta("work/b", fork, head_b, [USE])
    ixs = route_meetings("work/a", da, fork, head_a, "work/b", db, head_b)
    assert [i.target for i in ixs] == ["route:http:app:GET/items"]
