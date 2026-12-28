"""Evaluating a reference against two graphs, and comparing what it gets (rung.factory.values)."""

from __future__ import annotations

import time
from dataclasses import replace

from rung.factory.ir import SCHEMA_VERSION, CommitGraph, FileFacts, Reference, Span, Symbol, ValueExpr, ValueFact
from rung.factory.values import Changed, Equal, Unread, ValueIndex, Verdict, compare, evaluate, reaching

_SPAN = Span("src/a.ts", 1, 1, 1, 9)
F = "ts:src/a.ts#f"
G = "ts:src/a.ts#g"
H = "ts:src/a.ts#h"


def num(n: int) -> ValueExpr:
    return ValueExpr("const", f"num:{n}")


def text(s: str) -> ValueExpr:
    return ValueExpr("const", f"str:{s}")


def param(key: str) -> ValueExpr:
    return ValueExpr("param", key)


def ref(sid: str) -> ValueExpr:
    return ValueExpr("ref", sid)


def ext(name: str, *args: ValueExpr) -> ValueExpr:
    return ValueExpr("ext", name, args)


def obj(**fields: ValueExpr) -> ValueExpr:
    return ValueExpr("obj", args=tuple(fields.values()), keys=tuple(fields))


def arr(*items: ValueExpr) -> ValueExpr:
    return ValueExpr("arr", args=items)


def call(sid: str, **args: ValueExpr) -> ValueExpr:
    return ValueExpr("call", sid, tuple(args.values()), tuple(args))


def get(name: str, of: ValueExpr) -> ValueExpr:
    return ValueExpr("get", name, (of,))


def opaque(text_hash: str, *deps: ValueExpr, spot: str = "src/a.ts:4: for loop") -> ValueExpr:
    return ValueExpr("opaque", text_hash, deps, (spot,))


def index(facts: dict[tuple[str, str], ValueExpr], positional: dict[str, tuple[str, ...]] | None = None) -> ValueIndex:
    names = {owner for owner, _ in facts} | set(positional or {})
    symbols = tuple(
        Symbol(id=n, kind="fn", name=n.split("#")[1], span=_SPAN, signature="", defaults=(), body_hash="h",
               exports=(), positional=(positional or {}).get(n, ()))
        for n in sorted(names)
    )
    values = tuple(ValueFact(owner, output, expr) for (owner, output), expr in facts.items())
    ff = FileFacts("src/a.ts", "b", symbols, (), (), (), values)
    return ValueIndex.of(CommitGraph("c", "e", "ts", SCHEMA_VERSION, {"src/a.ts": ff}))


def use(target: str = F, uses: tuple[str, ...] | None = None, **args: ValueExpr) -> Reference:
    return Reference(source_id="ts:src/b.ts#u", target_id=target, kind="call", span=_SPAN,
                     explicit_args=tuple(args), defaulted_args=(), confidence="exact", scope="src/a.ts", detail="",
                     arity=len(args), args=tuple(args.items()), uses=uses)


def verdict(r: Reference, old: ValueIndex, new: ValueIndex) -> Verdict:
    before, after = evaluate(r, old), evaluate(r, new)
    assert before is not None and after is not None
    return compare(before, after)


def _returns(old: ValueExpr, new: ValueExpr, r: Reference | None = None) -> Verdict:
    return verdict(r or use(), index({(F, "return"): old}), index({(F, "return"): new}))


def _known(v: Verdict) -> tuple[str, str, bool]:
    assert isinstance(v, Changed), v
    return v.old, v.new, v.known


def _limit(default: int) -> ValueIndex:
    return index({(F, "return"): ext("db.list()", param("limit")), (F, "default:limit"): num(default)},
                 {F: ("limit",)})


def test_no_facts_is_none() -> None:
    assert evaluate(use(), index({(G, "return"): num(1)})) is None


def test_default_change_reaches_omitted_argument() -> None:
    assert _known(verdict(use(), _limit(20), _limit(10))) == ("20", "10", True)


def test_undefined_argument_takes_the_default() -> None:
    r = use(limit=ValueExpr("const", "undefined"))
    assert _known(verdict(r, _limit(20), _limit(10))) == ("20", "10", True)


def test_explicit_argument_hides_default_change() -> None:
    assert verdict(use(limit=num(20)), _limit(20), _limit(10)) == Equal()


def test_an_argument_that_may_be_undefined_does_not_hide_it() -> None:
    r = use(limit=ext("op:maybe", param("n")))
    assert _known(verdict(r, _limit(20), _limit(10))) == ("20", "10", True)


def test_arguments_bind_by_position_when_a_parameter_is_renamed_or_moved() -> None:
    r = replace(use(), args=(("#0", text("x")), ("#1", text("y"))), arity=2)
    old = index({(F, "return"): arr(param("a"), param("b"))}, {F: ("a", "b")})
    renamed = index({(F, "return"): arr(param("c"), param("b"))}, {F: ("c", "b")})
    moved = index({(F, "return"): arr(param("a"), param("b"))}, {F: ("b", "a")})
    assert verdict(r, old, renamed) == Equal()
    assert isinstance(verdict(r, old, moved), Changed)


def test_inlined_helper_is_equal() -> None:
    old = index({(F, "return"): arr(text("comments"), param("id"))}, {F: ("id",)})
    new = index({(F, "return"): call(G, x=param("id")), (G, "return"): arr(text("comments"), param("x"))},
                {F: ("id",), G: ("x",)})
    assert verdict(use(id=param("d")), old, new) == Equal()


def test_named_constant_is_equal() -> None:
    new = index({(F, "return"): ref(G), (G, "value"): num(10)})
    assert verdict(use(), index({(F, "return"): num(10)}), new) == Equal()


def test_constants_fold() -> None:
    assert _returns(num(20), ext("op:*", num(4), num(5))) == Equal()
    assert _returns(text("a-1"), ext("op:template", text("a-"), num(1))) == Equal()
    assert _returns(num(1), ValueExpr("cond", args=(ext("op:>", num(3), num(2)), num(1), num(2)))) == Equal()


def test_unused_field_is_equal() -> None:
    old, new = obj(items=param("i"), total=num(1)), obj(items=param("i"), total=num(2))
    assert _returns(old, new, use(uses=("items",))) == Equal()


def test_unknown_uses_count_everything() -> None:
    old, new = obj(items=param("i"), total=num(1)), obj(items=param("i"), total=num(2))
    assert _known(_returns(old, new)) == ("1", "2", True)


def test_an_unused_result_that_calls_out_is_not_proven_unused() -> None:
    old = obj(items=num(1), saved=ext("db.save()", num(1)))
    new = obj(items=num(1), saved=ext("db.save()", num(2)))
    assert isinstance(_returns(old, new, use(uses=("items",))), Unread)


def test_a_spread_keeps_the_fields_it_does_not_override() -> None:
    found = param("found")
    old = found
    new = ValueExpr("obj", args=(found, ext(".toLowerCase(=)", get("email", found))), keys=("...", "email"))
    r = use(found=param("row"))
    assert _returns(old, new, replace(r, uses=("id",))) == Equal()
    v = _returns(old, new, replace(r, uses=("email",)))
    assert isinstance(v, Changed) and not v.known


def test_change_three_calls_away() -> None:
    def chain(inner: ValueExpr) -> ValueIndex:
        return index({(F, "return"): call(G), (G, "return"): call(H), (H, "return"): inner})

    old, new = ext("api.get()", obj(page=num(1))), ext("api.get()", obj(page=num(1), limit=num(5)))
    assert _known(verdict(use(), chain(old), chain(new))) == ("not set", "5", True)


def test_added_operation_is_not_known() -> None:
    v = _returns(param("email"), ext(".toLowerCase(=)", param("email")), use(email=param("e")))
    assert isinstance(v, Changed) and not v.known and "toLowerCase" in v.new and len(v.new) <= 80


def test_different_opaque_is_unread() -> None:
    v = _returns(opaque("h1"), opaque("h2", spot="src/a.ts:9: for loop"))
    assert v == Unread(("src/a.ts:4: for loop", "src/a.ts:9: for loop"))


def test_same_opaque_on_a_moved_line_is_equal() -> None:
    assert _returns(opaque("h1"), opaque("h1", spot="src/a.ts:9: for loop")) == Equal()


def test_same_opaque_with_changed_dependency() -> None:
    def at(n: int) -> ValueIndex:
        return index({(F, "return"): opaque("h1", ref(G)), (G, "value"): num(n)})

    assert _known(verdict(use(), at(20), at(10))) == ("20", "10", True)


def test_change_outranks_unread_but_is_not_known() -> None:
    v = _returns(obj(a=num(1), b=opaque("h1")), obj(a=num(2), b=opaque("h2")))
    assert isinstance(v, Changed) and not v.known


def test_new_effect_is_a_change() -> None:
    old = index({(F, "return"): num(1), (F, "effects"): arr()})
    new = index({(F, "return"): num(1), (F, "effects"): arr(ext("notify()"))})
    v = verdict(use(uses=()), old, new)
    assert isinstance(v, Changed) and not v.known


def test_an_effect_inside_a_called_helper_counts() -> None:
    def at(code: int) -> ValueIndex:
        return index({(F, "return"): call(G), (G, "return"): num(1), (G, "effects"): arr(ext("log()", num(code)))})

    assert _known(verdict(use(uses=()), at(1), at(2))) == ("1", "2", True)


def test_a_changed_error_counts_even_when_the_result_is_not_read() -> None:
    def at(code: int) -> ValueIndex:
        return index({(F, "return"): num(1), (F, "throws"): arr(ext("new HttpError()", num(code)))})

    assert _known(verdict(use(uses=()), at(400), at(422))) == ("400", "422", True)


def test_renaming_a_lambda_parameter_is_equal() -> None:
    def at(name: str) -> ValueExpr:
        body = ValueExpr("param", f"^0.{name}")
        return ext(".map()", param("xs"), ValueExpr("lambda", args=(body, arr()), keys=(name,)))

    assert _returns(at("i"), at("item"), use(xs=param("rows"))) == Equal()


def test_a_symbol_with_no_facts_is_unread_when_its_code_changed() -> None:
    old = index({(F, "return"): call(G)}, {G: ()})
    ff = old.graph.files["src/a.ts"]
    symbols = tuple(replace(s, body_hash="h2") if s.id == G else s for s in ff.symbols)
    new = ValueIndex.of(replace(old.graph, files={"src/a.ts": replace(ff, symbols=symbols)}))
    assert verdict(use(), old, old) == Equal()
    assert isinstance(verdict(use(), old, new), Unread)


def test_mutual_recursion_terminates() -> None:
    facts = {(F, "return"): obj(a=call(G), n=num(1)), (G, "return"): obj(b=call(F), c=call(F))}
    started = time.perf_counter()
    assert verdict(use(), index(facts), index(facts)) == Equal()
    assert time.perf_counter() - started < 1


def test_a_change_inside_a_recursion_is_never_equal() -> None:
    def at(n: int) -> ValueIndex:
        return index({(F, "return"): obj(a=call(G)), (G, "return"): obj(b=call(F), n=num(n))})

    assert verdict(use(), at(1), at(2)) != Equal()


def test_node_limit_is_unread_not_equal() -> None:
    def at(n: int) -> ValueIndex:
        wide = ValueExpr("arr", args=(*(num(i) for i in range(5000)), call(G)))
        return index({(F, "return"): wide, (G, "return"): num(n)})

    assert verdict(use(), at(1), at(1)) == Equal()
    assert isinstance(verdict(use(), at(1), at(2)), Unread)


def test_very_deep_nesting_does_not_crash() -> None:
    def at(n: int) -> ValueExpr:
        e = num(n)
        for _ in range(400):
            e = ext("wrap()", e)
        return e

    assert _returns(at(1), at(1)) == Equal()
    assert _returns(at(1), at(2)) != Equal()


def test_the_digest_follows_the_values() -> None:
    a, b, c = (verdict(use(), _limit(20), _limit(n)) for n in (10, 10, 50))
    assert isinstance(a, Changed) and isinstance(b, Changed) and isinstance(c, Changed)
    assert a.digest == b.digest != c.digest


def test_reaching_gives_shortest_path() -> None:
    ui, hook, options, fetch = (f"ts:src/a.ts#{n}" for n in ("ui", "hook", "options", "fetch"))
    idx = index({(ui, "return"): call(hook), (hook, "return"): ext("useQuery()", call(options)),
                 (options, "return"): obj(fn=ValueExpr("lambda", args=(call(fetch), arr()))),
                 (fetch, "return"): num(1)})
    paths = reaching(idx, {fetch})
    assert paths[ui] == (ui, hook, options, fetch)
    assert paths[fetch] == (fetch,)


def test_changed_owners_ignore_moved_lines() -> None:
    old = index({(F, "return"): opaque("h1"), (G, "value"): num(1)})
    new = index({(F, "return"): opaque("h1", spot="src/a.ts:90: for loop"), (G, "value"): num(2)})
    assert old.changed(new) == {G}


def test_a_function_used_as_a_value_is_what_it_does() -> None:
    def at(n: int) -> ValueIndex:
        return index({(F, "return"): opaque("h1", ref(G)), (G, "return"): obj(a=param("x"), n=num(n))}, {G: ("x",)})

    assert verdict(use(), at(1), at(1)) == Equal()
    assert _known(verdict(use(), at(1), at(2))) == ("1", "2", True)


def test_the_may_be_undefined_mark_is_not_a_difference() -> None:
    assert _returns(arr(ext("op:maybe", param("p"))), arr(param("p")), use(p=param("q"))) == Equal()
    v = _returns(arr(ext("op:maybe", get("a", param("p")))), arr(get("b", param("p"))), use(p=param("q")))
    assert isinstance(v, Changed)


def test_unread_names_only_the_parts_that_differ() -> None:
    inner = opaque("same", spot="src/b.ts:2: try")
    v = _returns(arr(inner, opaque("h1", inner)), arr(inner, opaque("h2", inner)))
    assert v == Unread(("src/a.ts:4: for loop",))
    v = _returns(arr(inner), ext("wrap()", arr(inner)))
    assert isinstance(v, Changed)  # the unread part is the same on both sides


def test_a_long_value_is_shown_by_its_shape() -> None:
    rows = arr(*(obj(id=num(i), email=text(f"user{i}@example.com")) for i in range(9)))
    old = ext("op:||", ext(".find()", rows, param("p")), ValueExpr("const", "null"))
    v = _returns(old, ext(".toLowerCase(=)", old), use(p=param("q")))
    assert isinstance(v, Changed) and len(v.new) <= 80 and ".toLowerCase()" in v.new and "null" in v.old
