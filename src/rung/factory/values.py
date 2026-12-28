"""What a reference gets from the symbol it uses, worked out from value facts, and whether that changed.

`evaluate` follows a reference into its target in one commit's graph: it binds the arguments, fills in defaults, expands
in-repo calls and constants, folds constants, and keeps only what the reference reads. `compare` puts two such results
side by side. Pure: no git, and no knowledge of any language beyond the literals and operators named in `ValueOp`.

A clear must be proven, so every gap stays visible. Code an adapter couldn't read is `opaque`, and so is anything past a
limit or inside a recursion: its hash then covers every fact it can reach, so it is equal only when all of them are.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, field, replace

from rung.factory.canon import enc, sha
from rung.factory.ir import CommitGraph, Reference, Span, Symbol, ValueExpr

MAX_DEPTH = 12  # calls expanded inside one another
MAX_NODES = 4000  # expressions worked out per output
MAX_SIZE = 4000  # expressions in one result, counting a shared part each time it appears
_MAX_NESTING = 120  # expressions inside one another, to stay clear of Python's recursion limit
_MAX_TEXT = 80

UNDEFINED = ValueExpr("const", "undefined")
_NOTHING = ValueExpr("arr")
_SURE = frozenset({"const", "obj", "arr", "lambda"})  # never undefined, `const undefined` aside


@dataclass(frozen=True)
class Equal:
    pass


@dataclass(frozen=True)
class Changed:
    old: str
    new: str
    known: bool
    digest: str


@dataclass(frozen=True)
class Unread:
    spots: tuple[str, ...]


Verdict = Equal | Changed | Unread


def _digest(expr: ValueExpr, memo: dict[int, str]) -> str:
    """Structural hash. An opaque part's `keys` (where it is) don't count: moving code changes nothing."""
    got = memo.get(id(expr))
    if got is None and expr.op == "ext" and expr.text == "op:maybe":
        got = memo[id(expr)] = _digest(expr.args[0], memo)  # what its type allows is not part of the value
    if got is None:
        h = hashlib.blake2b(digest_size=16)
        keys = () if expr.op == "opaque" else expr.keys
        h.update(enc("expr/1", expr.op, expr.text, str(len(keys)), *keys, *[_digest(a, memo) for a in expr.args]))
        got = memo[id(expr)] = h.hexdigest()
    return got


def _mentions(expr: ValueExpr, out: set[str]) -> set[str]:
    if expr.op in ("ref", "call"):
        out.add(expr.text)
    for a in expr.args:
        _mentions(a, out)
    return out


@dataclass(frozen=True)
class ValueIndex:
    """One commit's value facts by symbol and output."""

    graph: CommitGraph
    facts: Mapping[str, Mapping[str, ValueExpr]]
    symbols: Mapping[str, Symbol]
    lines: Mapping[str, int] = field(default_factory=dict)
    _closures: dict[str, tuple[str, bool, bool]] = field(default_factory=dict, repr=False, compare=False)
    _prints: dict[str, str] = field(default_factory=dict, repr=False, compare=False)
    _deps: dict[str, frozenset[str]] = field(default_factory=dict, repr=False, compare=False)
    _params: dict[str, frozenset[str]] = field(default_factory=dict, repr=False, compare=False)

    @classmethod
    def of(cls, graph: CommitGraph) -> ValueIndex:
        facts: dict[str, dict[str, ValueExpr]] = {}
        symbols: dict[str, Symbol] = {}
        lines: dict[str, int] = {}
        for ff in graph.files.values():
            for fact in ff.values:
                facts.setdefault(fact.owner_id, {})[fact.output] = fact.expr
                if fact.line:
                    lines[fact.owner_id] = fact.line
            for sym in ff.symbols:
                symbols[sym.id] = sym
        return cls(graph, facts, symbols, lines)

    def span(self, sid: str) -> Span:
        """Where a symbol is declared."""
        if sid in self.symbols:
            return self.symbols[sid].span
        line = self.lines.get(sid, 1)
        return Span(sid.split("#", 1)[0].split(":", 1)[-1], line, 1, line, 1)

    def dependencies(self, sid: str) -> frozenset[str]:
        """The in-repo symbols this symbol's facts mention."""
        if sid not in self._deps:
            out: set[str] = set()
            for expr in self.facts.get(sid, {}).values():
                _mentions(expr, out)
            self._deps[sid] = frozenset(out)
        return self._deps[sid]

    def unused_arguments(self, call: ValueExpr) -> list[ValueExpr]:
        """The arguments of an in-repo call that the callee never uses."""
        if call.text not in self.facts:
            return []
        sym, used = self.symbols.get(call.text), self.parameters(call.text)
        positional = sym.positional if sym is not None else ()
        out: list[ValueExpr] = []
        for key, arg in zip(call.keys, call.args, strict=True):
            i = int(key[1:]) if key[:1] == "#" and key[1:].isdigit() else -1
            name = key if i < 0 else positional[i] if i < len(positional) else "..."
            if name not in used:
                out.append(arg)
        return out

    def _wastes(self, sid: str) -> bool:
        """Whether a symbol passes on something that may call out where nobody uses it."""
        todo = list(self.facts.get(sid, {}).values())
        while todo:
            expr = todo.pop()
            if expr.op == "call" and any(a.op not in ("const", "param") for a in self.unused_arguments(expr)):
                return True
            todo.extend(expr.args)
        return False

    def parameters(self, sid: str) -> frozenset[str]:
        """The parameters a symbol's facts mention."""
        if sid not in self._params:
            found: set[str] = set()
            todo = list(self.facts.get(sid, {}).values())
            while todo:
                expr = todo.pop()
                if expr.op == "param":
                    found.add(expr.text)
                todo.extend(expr.args)
            self._params[sid] = frozenset(found)
        return self._params[sid]

    def fingerprint(self, sid: str) -> str:
        """Hash of what this symbol itself says: its facts, else its code, else the file it is in."""
        if sid not in self._prints:
            facts = self.facts.get(sid)
            if facts:
                parts = [p for output in sorted(facts) for p in (output, _digest(facts[output], {}))]
                positional = self.symbols[sid].positional if sid in self.symbols else ()
                self._prints[sid] = sha(enc("facts/1", *positional, "|", *parts))
            elif sid in self.symbols:
                self._prints[sid] = self.symbols[sid].body_hash
            else:
                ff = self.graph.files.get(sid.split("#", 1)[0].split(":", 1)[-1])
                self._prints[sid] = f"file {ff.blob_sha}" if ff is not None else "missing"
        return self._prints[sid]

    def closure(self, sid: str) -> tuple[str, bool, bool]:
        """Everything reachable from a symbol: its hash, and whether any of it may have effects or throw."""
        if sid not in self._closures:
            seen, todo = {sid}, [sid]
            while todo:
                for dep in self.dependencies(todo.pop()):
                    if dep not in seen:
                        seen.add(dep)
                        todo.append(dep)
            loud = {
                output: any(self.facts[s].get(output, _NOTHING) != _NOTHING for s in seen if s in self.facts)
                for output in ("effects", "throws")
            }
            loud["effects"] = loud["effects"] or any(self._wastes(s) for s in seen)
            pairs = [p for s in sorted(seen) for p in (s, self.fingerprint(s))]
            self._closures[sid] = (sha(enc("closure/1", *pairs)), loud["effects"], loud["throws"])
        return self._closures[sid]

    def changed(self, other: ValueIndex) -> frozenset[str]:
        """Symbols whose own facts, or code where they have none, differ in `other` or are only on one side."""
        ids = self.facts.keys() | other.facts.keys()
        for side in (self, other):
            ids = ids | {dep for sid in side.facts for dep in side.dependencies(sid)}
        return frozenset(s for s in ids if not self._same(s, other) and self.fingerprint(s) != other.fingerprint(s))

    def _same(self, sid: str, other: ValueIndex) -> bool:
        """Whether a symbol's facts are plainly equal, which spares most symbols the hashing."""
        mine, theirs = self.symbols.get(sid), other.symbols.get(sid)
        facts = self.facts.get(sid)
        return facts is not None and facts == other.facts.get(sid) and \
            (mine.positional if mine else ()) == (theirs.positional if theirs else ())


@dataclass(frozen=True)
class _At:
    """Where an expression is being worked out: its parameters' values, the lambdas around it, the calls it is in."""

    env: Mapping[str, ValueExpr] = field(default_factory=dict)
    lambdas: tuple[tuple[int, tuple[str, ...]], ...] = ()
    level: int = 0
    calls: tuple[str, ...] = ()
    nesting: int = 0


def _undefined(e: ValueExpr) -> bool:
    return e.op == "const" and e.text == "undefined"


def _maybe(e: ValueExpr) -> bool:
    return e.op == "ext" and e.text == "op:maybe"


def _strip_maybe(e: ValueExpr) -> ValueExpr:
    return e.args[0] if _maybe(e) else e


def _is_op(e: ValueExpr, name: str) -> bool:
    return e.op == "ext" and e.text == name


def _held(e: ValueExpr) -> bool:
    """A value worked out once and then used more than once (`op:held 0`), or used after other calls (`op:held 0.2`).
    The text says which one it is, and how many calls came before it."""
    return e.op == "ext" and e.text.startswith("op:held ")


def _still(e: ValueExpr) -> bool:
    """Whether a value is the same whenever it is worked out: constants, and operators and lists over them."""
    if e.op in ("const", "param", "lambda"):
        return True
    plain = e.op in ("obj", "arr", "cond") or (e.op == "ext" and e.text.startswith("op:") and
                                               not e.text.endswith("()") and not _held(e))
    return plain and all(_still(a) for a in e.args)


def _awaited(e: ValueExpr) -> ValueExpr:
    """What waiting for a value gives."""
    if _maybe(e) or _is_op(e, "op:async"):
        return _awaited(e.args[0])
    if e.op == "cond":
        return ValueExpr("cond", args=(e.args[0], _awaited(e.args[1]), _awaited(e.args[2])))
    if _held(e):
        return ValueExpr("ext", e.text, (_awaited(e.args[0]),))
    return e if e.op in _SURE or _is_op(e, "op:await") else ValueExpr("ext", "op:await", (e,))


def _asynchronous(e: ValueExpr) -> bool:
    return _is_op(e, "op:async") or (e.op == "cond" and any(_asynchronous(a) for a in e.args[1:]))


def _with_default(value: ValueExpr, default: ValueExpr) -> ValueExpr:
    """`value === undefined ? default : value`, settled where that is certain."""
    if _undefined(value):
        return default
    if value.op == "cond":
        test, then, other = value.args
        return ValueExpr("cond", args=(test, _with_default(then, default), _with_default(other, default)))
    # A bare parameter was passed by a caller whose type says it is set (the adapter marks the others `op:maybe`).
    if value.op in _SURE or value.op == "param":
        return value
    return ValueExpr("ext", "op:default", (_strip_maybe(value), default))


def _number(e: ValueExpr) -> float | None:
    if e.op != "const" or not e.text.startswith("num:"):
        return None
    try:
        n = float(e.text[4:])
    except ValueError:
        return None
    return n if math.isfinite(n) else None


def _as_text(e: ValueExpr) -> str | None:
    if e.op != "const":
        return None
    kind, _, raw = e.text.partition(":")
    return raw if kind in ("str", "num", "bool") else e.text


def _truth(e: ValueExpr) -> bool | None:
    if e.op in ("obj", "arr", "lambda"):
        return True
    if e.op != "const":
        return None
    n = _number(e)
    if n is not None:
        return n != 0
    if e.text.startswith("big:"):
        return e.text[4:].removesuffix("n").strip("0") != ""
    return e.text not in ("undefined", "null", "str:", "bool:false", "num:NaN")


def _const_number(n: float) -> ValueExpr | None:
    if not math.isfinite(n) or (n == 0 and math.copysign(1, n) < 0):  # -0 is not 0: 1 / -0 is -Infinity
        return None
    if n == int(n) and abs(n) < 2**53:
        return ValueExpr("const", f"num:{int(n)}")
    raw = repr(n)
    return None if "e" in raw else ValueExpr("const", f"num:{raw}")


def _boolean(b: bool) -> ValueExpr:
    return ValueExpr("const", f"bool:{'true' if b else 'false'}")


def _fold(name: str, args: tuple[ValueExpr, ...]) -> ValueExpr | None:
    """An operator over constants, or None when it stays as it is."""
    if name == "default" and len(args) == 2:
        return _with_default(*args)
    if name == "maybe" and len(args) == 1:
        inner = _strip_maybe(args[0])
        return inner if inner.op in _SURE else ValueExpr("ext", "op:maybe", (inner,))
    if name == "async" and len(args) == 1:  # `return await x` and `return x` settle alike
        inner = args[0]
        if inner.op == "cond":
            sides = [_fold("async", (a,)) or ValueExpr("ext", "op:async", (a,)) for a in inner.args[1:]]
            return ValueExpr("cond", args=(inner.args[0], *sides))
        if _is_op(inner, "op:await") or _is_op(inner, "op:async"):
            return _fold("async", inner.args) or ValueExpr("ext", "op:async", inner.args)
        return None
    if name == "await" and len(args) == 1:
        return _awaited(args[0])
    if name == "?." and len(args) == 1:
        return args[0] if args[0].op in _SURE and args[0].text not in ("undefined", "null") else None
    if name.startswith("held ") and len(args) == 1:
        return args[0] if _still(args[0]) else None
    if name == "template":
        texts = [_as_text(a) for a in args]
        return None if None in texts else ValueExpr("const", "str:" + "".join(t for t in texts if t is not None))
    if name == "!" and len(args) == 1:
        truth = _truth(args[0])
        return None if truth is None else _boolean(not truth)
    if len(args) == 1:
        n = _number(args[0])
        return _const_number(-n) if name == "neg" and n is not None else None
    if len(args) != 2:
        return None
    a, b = args
    if name in ("&&", "||"):
        truth = _truth(a)
        return None if truth is None else (b if truth == (name == "&&") else a)
    if name == "??":
        if a.op == "const":
            return b if a.text in ("undefined", "null") else a
        return a if a.op in _SURE else None
    if a.op != "const" or b.op != "const":
        return None
    if name in ("===", "!=="):
        if any(e.text == "num:NaN" or e.text.startswith("re:") for e in args):  # not even equal to themselves
            return None
        return _boolean((a.text == b.text) == (name == "==="))
    if name == "+" and (a.text.startswith("str:") or b.text.startswith("str:")):
        return ValueExpr("const", f"str:{_as_text(a)}{_as_text(b)}")
    x, y = _number(a), _number(b)
    if x is None or y is None:
        return None
    if name in ("<", "<=", ">", ">="):
        return _boolean({"<": x < y, "<=": x <= y, ">": x > y, ">=": x >= y}[name])
    if name in ("/", "%") and y == 0:
        return None
    if name == "%":
        return _const_number(math.fmod(x, y))
    if name in ("+", "-", "*", "/"):
        return _const_number({"+": x + y, "-": x - y, "*": x * y, "/": x / y if y else 0.0}[name])
    return None


def _get(name: str, of: ValueExpr) -> ValueExpr:
    of = _strip_maybe(of)
    if _held(of):
        inner = _get(name, of.args[0])
        return inner if _still(inner) else ValueExpr("ext", of.text, (inner,))
    if of.op == "obj":
        for i in range(len(of.keys) - 1, -1, -1):
            if of.keys[i] == name:
                return of.args[i]
            if of.keys[i] == "...":
                if any(k in (name, "...") for k in of.keys[:i]):
                    return ValueExpr("get", name, (ValueExpr("obj", "", of.args[: i + 1], of.keys[: i + 1]),))
                return _get(name, of.args[i])
        return UNDEFINED
    if of.op == "arr" and "..." not in of.keys:
        if name == "length":
            return ValueExpr("const", f"num:{len(of.args)}")
        if name.isdigit():
            return of.args[int(name)] if int(name) < len(of.args) else UNDEFINED
    if of.op == "cond":
        return ValueExpr("cond", args=(of.args[0], _get(name, of.args[1]), _get(name, of.args[2])))
    return ValueExpr("get", name, (of,))


def _object(keys: Sequence[str], args: Sequence[ValueExpr]) -> ValueExpr:
    """An object with its readable spreads merged in. Between the rest, the last of a key wins, in the first's place."""
    out: list[tuple[str, ValueExpr]] = []
    run: dict[str, ValueExpr] = {}
    for key, value in zip(keys, args, strict=True):
        if key != "...":
            run[key] = value
            continue
        spread = _strip_maybe(value)
        if spread.op == "obj" and "..." not in spread.keys:
            run.update(zip(spread.keys, spread.args, strict=True))
            continue
        out.extend(run.items())
        run = {}
        if spread.op == "obj":
            out.extend(zip(spread.keys, spread.args, strict=True))
        elif not _undefined(spread):
            out.append(("...", spread))
    out.extend(run.items())
    return ValueExpr("obj", args=tuple([v for _, v in out]), keys=tuple([k for k, _ in out]))


def _array(keys: Sequence[str], args: Sequence[ValueExpr]) -> ValueExpr:
    items: list[tuple[str, ValueExpr]] = []
    for i, value in enumerate(args):
        if (keys[i] if i < len(keys) else "") != "...":
            items.append(("", value))
        elif value.op == "arr":
            items.extend((value.keys[j] if j < len(value.keys) else "", v) for j, v in enumerate(value.args))
        else:
            items.append(("...", value))
    marked = tuple([k for k, _ in items]) if any(k for k, _ in items) else ()
    return ValueExpr("arr", args=tuple([v for _, v in items]), keys=marked)


class _Run:
    """Works out one output of one reference in one graph."""

    def __init__(self, index: ValueIndex) -> None:
        self.index = index
        self.nodes = 0
        self._memo: dict[int, str] = {}
        self._sizes: dict[int, int] = {}
        self._kept: list[ValueExpr] = []  # keeps memoized expressions alive, so an id is never reused

    def _hash(self, expr: ValueExpr) -> str:
        self._kept.append(expr)
        return _digest(expr, self._memo)

    def size(self, expr: ValueExpr) -> int:
        """How many expressions a value is made of, a shared one counted each time."""
        got = self._sizes.get(id(expr))
        if got is None:
            self._kept.append(expr)
            got = self._sizes[id(expr)] = 1 + sum(self.size(a) for a in expr.args)
        return got

    def _cut(self, expr: ValueExpr, at: _At, why: str) -> ValueExpr:
        """Stop here: equal only to the same code with the same inputs, over the same reachable facts."""
        parts = [self._hash(expr), str(at.level), repr(at.lambdas)]
        for key in sorted(at.env):
            parts += [key, self._hash(at.env[key])]
        parts += [self.index.closure(s)[0] for s in sorted(_mentions(expr, set()))]
        return ValueExpr("opaque", sha(enc("cut/1", *parts)), (), (why,))

    def _where(self, sid: str, why: str) -> str:
        sym = self.index.symbols.get(sid)
        where = f"{sym.span.file}:{sym.span.line}" if sym is not None else sid.split("#", 1)[0].split(":", 1)[-1]
        return f"{where}: {sid.split('#', 1)[-1]} {why}"

    def _unread_symbol(self, sid: str, args: tuple[ValueExpr, ...]) -> ValueExpr:
        return ValueExpr("opaque", self.index.fingerprint(sid), args, (self._where(sid, "can't be read"),))

    def bind(self, callee: str, pairs: Sequence[tuple[str, ValueExpr]], at: _At) -> dict[str, ValueExpr]:
        """The callee's parameters for these arguments. `#i` is the i-th, whatever its name is now."""
        sym = self.index.symbols.get(callee)
        positional = sym.positional if sym is not None else ()
        facts = self.index.facts[callee]
        env: dict[str, ValueExpr] = {}
        for key, value in pairs:
            name = key
            if key[:1] == "#" and key[1:].isdigit():
                i = int(key[1:])
                name = positional[i] if i < len(positional) else "..."
            env[name] = value
        defaults = {o[len("default:"):]: e for o, e in facts.items() if o.startswith("default:")}
        for name in dict.fromkeys([*positional, *sorted(defaults)]):
            given = env.get(name, UNDEFINED)
            if name in defaults and (_undefined(given) or given.op == "cond" or _maybe(given)):
                default = self.value(defaults[name], _At(env, (), at.level, (*at.calls, callee), at.nesting + 1))
                given = _with_default(given, default)
            env[name] = given
        return env

    def _enter(self, expr: ValueExpr, at: _At) -> _At | None:
        """The callee's own place for a call, or None when it must not be followed."""
        callee = expr.text
        if callee in at.calls or len(at.calls) >= MAX_DEPTH or self.nodes > MAX_NODES or at.nesting > _MAX_NESTING:
            return None
        args = [self.value(a, at) for a in expr.args]
        env = self.bind(callee, list(zip(expr.keys, args, strict=True)), at)
        return _At(env, (), at.level, (*at.calls, callee), at.nesting + 1)

    def value(self, expr: ValueExpr, at: _At) -> ValueExpr:
        out = self._value(expr, at)
        if out.args and self.size(out) > MAX_SIZE:
            return self._cut(expr, at, self._where(at.calls[-1], "is too large to follow"))
        return out

    def _value(self, expr: ValueExpr, at: _At) -> ValueExpr:
        op = expr.op
        self.nodes += 1
        if op == "const":
            return expr
        if op == "param":
            return self._param(expr, at)
        if self.nodes > MAX_NODES or at.nesting > _MAX_NESTING:
            return self._cut(expr, at, self._where(at.calls[-1], "is too large to follow"))
        inner = replace(at, nesting=at.nesting + 1)
        if op == "ref":
            facts = self.index.facts.get(expr.text)
            if not facts:
                return self._unread_symbol(expr.text, ())
            if expr.text in at.calls or len(at.calls) >= MAX_DEPTH:
                return self._cut(expr, at, self._where(expr.text, "is nested too deeply to follow"))
            calls = (*at.calls, expr.text)
            if "value" in facts:
                return self.value(facts["value"], _At({}, (), at.level, calls, at.nesting + 1))
            sym = self.index.symbols.get(expr.text)
            env = {name: ValueExpr("param", f"@{at.level}.{i}") for i, name in enumerate(sym.positional if sym else ())}
            body = _At(env, (), at.level + 1, calls, at.nesting + 1)
            done = [e for output in ("effects", "throws") for e in self.outcome(expr.text, body, output)]
            return ValueExpr("lambda", args=(self.value(facts.get("return", UNDEFINED), body),
                                             ValueExpr("arr", args=tuple(done))))
        if op == "call":
            facts = self.index.facts.get(expr.text)
            if not facts:
                return self._unread_symbol(expr.text, tuple([self.value(a, inner) for a in expr.args]))
            entered = self._enter(expr, inner)
            if entered is None:
                return self._cut(expr, at, self._where(expr.text, "is nested too deeply to follow"))
            return self.value(facts.get("return", UNDEFINED), entered)
        if op == "lambda":
            body = replace(inner, lambdas=(*at.lambdas, (at.level, expr.keys)), level=at.level + 1)
            result = self.value(expr.args[0], body) if expr.args else UNDEFINED
            effects = [*self.loud(expr.args[1], body, "effects"), *self.gather(expr.args[0], body, "effects")] \
                if len(expr.args) > 1 else []
            return ValueExpr("lambda", args=(result, ValueExpr("arr", args=tuple(effects))))
        if op == "cond":
            test = self.value(expr.args[0], inner)
            truth = _truth(test)
            if truth is not None:
                return self.value(expr.args[1 if truth else 2], inner)
            then, other = self.value(expr.args[1], inner), self.value(expr.args[2], inner)
            if self._hash(then) == self._hash(other) and not _calls_out(test, []):
                return then
            return ValueExpr("cond", args=(test, then, other))
        args = tuple([self.value(a, inner) for a in expr.args])
        if op == "get":
            part = _get(expr.text, args[0])
            whole = _strip_maybe(args[0])
            if whole.op in ("obj", "arr") and len(whole.args) > 1 and \
                    any(call_ not in _calls_out(part, []) for call_ in _calls_out(whole, [])):
                return ValueExpr("get", expr.text, args)  # what the other parts call still runs
            return part
        if op == "obj":
            return _object(expr.keys, args)
        if op == "arr":
            return _array(expr.keys, args)
        if op == "ext" and expr.text.startswith("op:"):
            folded = _fold(expr.text[3:], args)
            if folded is not None:
                return folded
        return ValueExpr(op, expr.text, args, expr.keys)

    def _param(self, expr: ValueExpr, at: _At) -> ValueExpr:
        if not expr.text.startswith("^"):
            return at.env.get(expr.text, expr)
        up, _, key = expr.text[1:].partition(".")
        if not up.isdigit() or int(up) >= len(at.lambdas):
            return expr
        level, keys = at.lambdas[-1 - int(up)]
        return ValueExpr("param", f"@{level}.{keys.index(key) if key in keys else key}")

    def loud(self, items: ValueExpr, at: _At, output: str) -> list[ValueExpr]:
        """What an `effects` or `throws` list comes to, with in-repo calls replaced by what they do."""
        if items.op != "arr":
            return [self.value(items, at)]
        out: list[ValueExpr] = []
        for item in items.args:
            if item.op == "cond":
                test = self.value(item.args[0], at)
                out += self.gather(item.args[0], at, output)
                truth = _truth(test)
                branches = [self.loud(b, at, output) for b in item.args[1:]]
                if truth is not None:
                    out += branches[0 if truth else 1]
                elif any(branches):
                    out.append(ValueExpr("cond", args=(test, *[ValueExpr("arr", args=tuple(b)) for b in branches])))
                continue
            out += self.gather(item, at, output)
            made, marks = item, []
            while _is_op(made, "op:await") or _is_op(made, "op:?."):
                marks.append(made.text)
                made = made.args[0]
            if made.op != "call" or not self.index.facts.get(made.text):
                out.append(self.value(item, at))
            else:  # nobody reads what it gives, only whether it is waited for, or made at all
                out += [ValueExpr("ext", mark) for mark in marks]
        return out

    def gather(self, expr: ValueExpr, at: _At, output: str) -> list[ValueExpr]:
        """The effects (or errors) of the in-repo calls inside an expression."""
        if expr.op == "lambda" or not expr.args and expr.op != "call":
            return []
        self.nodes += 1
        if expr.op == "cond":
            test, *branches = expr.args
            out = self.gather(test, at, output)
            found = [self.gather(b, at, output) for b in branches]
            if any(found):
                out.append(ValueExpr("cond", args=(self.value(test, at),
                                                   *[ValueExpr("arr", args=tuple(b)) for b in found])))
            return out
        out = [e for a in expr.args for e in self.gather(a, at, output)]
        if expr.op == "call" and output == "effects" and self.index.facts.get(expr.text):
            out += self._ignored(expr, at)
        if expr.op == "call" and self.index.facts.get(expr.text):
            if self.index.closure(expr.text)[1 if output == "effects" else 2]:
                entered = self._enter(expr, at)
                if entered is None:
                    out.append(self._cut(expr, at, self._where(expr.text, "is nested too deeply to follow")))
                else:
                    out += self.outcome(expr.text, entered, output)
        return out

    def _ignored(self, expr: ValueExpr, at: _At) -> list[ValueExpr]:
        """What working out the arguments calls, for those the callee never uses."""
        return [c for arg in self.index.unused_arguments(expr) for c in _calls_out(self.value(arg, at), [])]

    def outcome(self, sid: str, at: _At, output: str) -> list[ValueExpr]:
        """Every effect (or error) of running a symbol, its own and those of what it calls."""
        facts = self.index.facts[sid]
        out = self.loud(facts.get(output, _NOTHING), at, output)
        for other in ("effects", "throws", "return"):
            if other == output or other not in facts:
                continue
            out += self.gather(facts[other], at, output)
        return out


def _calls_out(expr: ValueExpr, out: list[ValueExpr]) -> list[ValueExpr]:
    """Outermost external calls and unread parts, any of which may do something besides give a value."""
    if expr.op == "opaque" or (expr.op == "ext" and expr.text.endswith("()")):
        out.append(expr)
    elif expr.op != "lambda":
        for a in expr.args:
            _calls_out(a, out)
    return out


def _project(expr: ValueExpr, uses: tuple[str, ...]) -> tuple[ValueExpr, ValueExpr]:
    """The parts of a result that are read, and what the rest calls (an `arr`)."""
    parts: list[ValueExpr] = []
    for path in uses:
        part = _awaited(expr) if _asynchronous(expr) else expr
        for name in path.split("."):
            part = _get(name, part)
        parts.append(part)
    read = ValueExpr("obj", args=tuple(parts), keys=uses)
    memo: dict[int, str] = {}
    seen: set[str] = set()

    def walk(e: ValueExpr) -> None:
        seen.add(_digest(e, memo))
        for a in e.args:
            walk(a)

    walk(read)
    rest = {_digest(e, memo): e for e in _calls_out(expr, [])}
    return read, ValueExpr("arr", args=tuple([rest[d] for d in sorted(rest) if d not in seen]))


def _place(run: _Run, ref: Reference) -> _At:
    target = ref.target_id or ""
    sym = run.index.symbols.get(target)
    free = {name: ValueExpr("param", f"#{i}") for i, name in enumerate(sym.positional)} if sym else {}
    if ref.kind == "read":
        return _At(free, (), 0, (target,))
    if ref.args is not None:
        return _At(run.bind(target, ref.args, _At()), (), 0, (target,))
    # The adapter saw a call but recorded no values for it: only what it left out is known.
    given = [(name, free[name]) for name in free if name not in ref.defaulted_args]
    return _At(run.bind(target, given, _At()), (), 0, (target,))


def evaluate(ref: Reference, index: ValueIndex) -> dict[str, ValueExpr] | None:
    """What `ref` gets from its target in this graph: the value it reads, and the effects and errors it sets off.
    None when the target has no value facts. The arguments stay as written: each symbol in them is its own reference."""
    facts = index.facts.get(ref.target_id or "")
    if not facts or ref.target_id is None:
        return None
    out: dict[str, ValueExpr] = {}
    for output in ("value", "return"):
        if output in facts:
            run = _Run(index)
            out[output] = run.value(facts[output], _place(run, ref))
    result = "value" if "value" in out else "return"
    if ref.uses is not None and result in out:
        out[result], out["unused"] = _project(out[result], ref.uses)
    for i, output in enumerate(("effects", "throws")):
        if index.closure(ref.target_id)[1 + i]:
            run = _Run(index)
            done = ValueExpr("arr", args=tuple(run.outcome(ref.target_id, _place(run, ref), output)))
            if run.size(done) > MAX_SIZE:
                where = run._where(ref.target_id, "is too large to follow")
                given = [run._hash(v) for _, v in ref.args or ()]
                cut = sha(enc("cut/2", index.closure(ref.target_id)[0], *given))
                done = ValueExpr("arr", args=(ValueExpr("opaque", cut, (), (where,)),))
            out[output] = done
    return out


def _show(e: ValueExpr) -> str:
    """A value as short source-like text: as much of its inside as fits."""
    for depth in range(6, 1, -1):
        shown = " ".join(_render(e, depth).split())
        if len(shown) <= _MAX_TEXT:
            return shown
    return _shorten(_render(e, 2))


def _render(e: ValueExpr, depth: int) -> str:
    if depth < 0 and e.op not in ("const", "param", "ref"):
        return "…"
    args = [_render(a, depth - 1) for a in e.args[:12]]
    name = e.text.rsplit("#", 1)[-1]
    if e.op == "const":
        kind, _, raw = e.text.partition(":")
        return "not set" if kind == "undefined" else f"'{raw}'" if kind == "str" else raw or kind
    if e.op == "param":
        return "item" if e.text.startswith("@") else f"argument {int(name) + 1}" if name.isdigit() else \
            name.rsplit(".", 1)[-1]
    if e.op == "ref":
        return name
    if e.op == "call":
        return f"{name}({', '.join(args)})"
    if e.op == "get":
        return f"{args[0]}{'?.' if _is_op(e.args[0], 'op:?.') else '.'}{e.text}"
    if e.op == "cond":
        return f"{args[0]} ? {args[1]} : {args[2]}"
    if e.op == "lambda":
        return f"() => {args[0]}" if args else "() => …"
    if e.op == "arr":
        return f"[{', '.join(args)}]"
    if e.op == "obj":
        fields = [f"...{a}" if k == "..." else f"{k}: {a}" for k, a in zip(e.keys, args, strict=False)]
        return "{" + ", ".join(fields) + "}"
    if e.op == "opaque":
        return "…"
    if e.text in ("op:maybe", "op:default", "op:async", "op:?.") or _held(e):
        return args[0] if args else "…"
    if e.text == "op:await":
        return f"await {args[0] if args else '…'}"
    if e.text == "op:template":
        parts = [a[1:-1] if e.args[i].text.startswith("str:") else "${" + a + "}" for i, a in enumerate(args)]
        return "`" + "".join(parts) + "`"
    if e.text.startswith("op:"):
        sign = e.text[3:]
        return f" {sign} ".join(args) if len(args) > 1 else f"{'-' if sign == 'neg' else sign}{''.join(args)}"
    if e.text.startswith("jsx:"):
        return f"<{e.text[4:]}>"
    member = e.text.rsplit(":", 1)[-1]
    called = member.endswith(("()", "(=)"))
    member = member.removesuffix("()").removesuffix("(=)")
    if member.startswith("."):
        return f"{args[0]}{member}({', '.join(args[1:])})" if called and args else member
    return f"{member}({', '.join(args)})" if called else member


def _shorten(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _MAX_TEXT else text[: _MAX_TEXT - 1] + "…"


class _Diff:
    def __init__(self, left: Sequence[ValueExpr], right: Sequence[ValueExpr]) -> None:
        self.left, self.right = left, right  # everything there is on each side
        self.memo: dict[int, str] = {}
        self.found: list[tuple[ValueExpr, ValueExpr]] = []
        self.spots: list[str] = []
        self.alike = 0  # values written in two ways that come to the same
        self.resized = False  # an outside call got more or fewer arguments, perhaps only spelling out its default

    def same(self, a: ValueExpr, b: ValueExpr) -> bool:
        return _digest(a, self.memo) == _digest(b, self.memo)

    def _repeats(self, e: ValueExpr, side: Sequence[ValueExpr]) -> bool:
        """Whether any call in a value is made more than once on its side."""
        wanted = {_digest(c, self.memo) for c in _calls_out(e, [])}
        counts: dict[str, int] = {}
        todo = list(side)
        while todo:
            at = todo.pop()
            digest = _digest(at, self.memo)
            if digest in wanted:
                counts[digest] = counts.get(digest, 0) + 1
            todo.extend(at.args)
        return any(n > 1 for n in counts.values())

    def _unread(self, e: ValueExpr, out: dict[str, ValueExpr]) -> dict[str, ValueExpr]:
        """The outermost unread parts, by hash."""
        if e.op == "opaque":
            out[_digest(e, self.memo)] = e
        else:
            for a in e.args:
                self._unread(a, out)
        return out

    def differ(self, a: ValueExpr, b: ValueExpr) -> None:
        """Two values that aren't alike and can't be split further."""
        left, right = self._unread(a, {}), self._unread(b, {})
        spots = [s for mine, other in ((left, right), (right, left)) for d in mine if d not in other
                 for s in mine[d].keys]
        if spots:
            self.spots += spots
        else:
            self.found.append((a, b))

    def walk(self, a: ValueExpr, b: ValueExpr) -> None:
        a, b = _strip_maybe(a), _strip_maybe(b)
        if self.same(a, b):
            return
        before = len(self.found) + len(self.spots)
        alike = self.alike
        self._parts(a, b)
        if len(self.found) + len(self.spots) == before:
            # Every part is alike, so it is their order, or one that is there but not set.
            shape = a.op != b.op or a.keys != b.keys or len(a.args) != len(b.args)
            if (shape and a.op != "opaque" and not (_held(a) or _held(b))) or self.alike == alike:
                self.spots.append(f"the order or presence of the parts of {_show(b)}")

    def _parts(self, a: ValueExpr, b: ValueExpr) -> None:
        if (_held(a) or _held(b)) and a.text != b.text:
            inner = (a.args[0] if _held(a) else a, b.args[0] if _held(b) else b)
            if (_held(a) and _held(b)) or "." in (a if _held(a) else b).text or \
                    self._repeats(*((b, self.right) if _held(a) else (a, self.left))):
                self.spots.append(f"when {_show(inner[1])} is worked out")
            self.alike += 1
            return self.walk(*inner)
        if a.op != b.op or (a.op != "obj" and a.text != b.text) or a.op in ("const", "param", "ref"):
            return self.differ(a, b)
        if a.op == "obj":
            if "..." in a.keys or "..." in b.keys:
                if a.keys != b.keys:
                    return self.differ(a, b)
                pairs = list(zip(a.args, b.args, strict=True))
            else:
                old, new = dict(zip(a.keys, a.args, strict=True)), dict(zip(b.keys, b.args, strict=True))
                pairs = [(old.get(k, UNDEFINED), new.get(k, UNDEFINED)) for k in sorted(old.keys() | new.keys())]
        elif len(a.args) == len(b.args):
            if a.op != "opaque" and a.keys != b.keys:
                return self.differ(a, b)
            pairs = list(zip(a.args, b.args, strict=True))
        elif a.op in ("arr", "ext") and not a.keys and not b.keys:
            self.resized = self.resized or a.op == "ext"
            n = max(len(a.args), len(b.args))
            pairs = [(a.args[i] if i < len(a.args) else UNDEFINED, b.args[i] if i < len(b.args) else UNDEFINED)
                     for i in range(n)]
        else:
            return self.differ(a, b)
        for x, y in pairs:
            self.walk(x, y)


def compare(old: Mapping[str, ValueExpr], new: Mapping[str, ValueExpr]) -> Verdict:
    """Whether two results of the same reference are the same value. A certain change outranks a part that can't be
    read. It is `known` only when it is one constant in place of another (or of nothing) in otherwise the same
    expression: with two of them swapped, a pattern, or an argument added to an outside call (`parseInt(n, 10)`), an
    equal rewrite can look the same."""
    left, right = ([e for o, e in side.items() if o != "unused"] for side in (old, new))
    diff, unused = _Diff(left, right), _Diff(left, right)
    outputs = [o for o in ("value", "return", "effects", "throws", "unused") if o in old or o in new]
    for output in outputs:
        nothing = _NOTHING if output in ("effects", "throws", "unused") else UNDEFINED
        (unused if output == "unused" else diff).walk(old.get(output, nothing), new.get(output, nothing))
    if diff.found:
        texts: Iterable[tuple[str, str]] = dict.fromkeys((_show(a), _show(b)) for a, b in diff.found)
        swaps = {(a.text, b.text) for a, b in diff.found if a.op == b.op == "const"}
        known = not diff.spots and not diff.resized and len(swaps) == 1 \
            and all(a.op == b.op == "const" for a, b in diff.found) \
            and not any(text.startswith("re:") for swap in swaps for text in swap)
        sides = [_digest(side[o], diff.memo) if o in side else "" for side in (old, new) for o in outputs]
        return Changed(_shorten(", ".join(a for a, _ in texts)), _shorten(", ".join(b for _, b in texts)), known,
                       sha(enc("value/1", *sides)))
    spots = diff.spots + unused.spots + [f"an unused result that calls {_show(b if _undefined(a) else a)}"
                                         for a, b in unused.found]
    return Unread(tuple(dict.fromkeys(spots))) if spots else Equal()


def reaching(index: ValueIndex, changed: Set[str]) -> dict[str, tuple[str, ...]]:
    """Every symbol whose facts depend on a changed one, at any distance, with its shortest path: itself first, the
    changed symbol last. A changed symbol is its own path. Ties are broken by id."""
    users: dict[str, set[str]] = {}
    for sid in index.facts:
        for dep in index.dependencies(sid):
            users.setdefault(dep, set()).add(sid)
    paths: dict[str, tuple[str, ...]] = {c: (c,) for c in sorted(changed)}
    frontier = list(paths)
    while frontier:
        found: list[str] = []
        for node in frontier:
            for user in sorted(users.get(node, ())):
                if user not in paths:
                    paths[user] = (user, *paths[node])
                    found.append(user)
        frontier = found
    return paths
