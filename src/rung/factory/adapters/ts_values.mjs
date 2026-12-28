// Value facts for TypeScript: what each symbol produces, what each reference passes, and what it reads of the result.
// Expressions are the lists `[op, text, args, keys]` of `ValueExpr` in ir.py, which says what each op means.
//
// Everything here reads one commit on its own. Code that can't be read is `opaque`: a hash of its text, plus every
// in-repo symbol it uses, so a change in one of those is still seen. Nothing is ever left out without a trace.

const MAX_FACT_NODES = 1500; // expressions in one symbol's facts
const MAX_ARG_NODES = 300; // expressions in one reference's arguments
const MAX_DEPTH = 40;

const UNDEFINED = ["const", "undefined"];
const FALL = Symbol("falls through to the next statement");
const THROWN = Symbol("throws");

class TooLarge extends Error {}

// Built-in methods that change what they are called on.
const MUTATORS = new Set([
  "push", "pop", "shift", "unshift", "splice", "sort", "reverse", "fill", "copyWithin", "set", "add", "delete",
  "clear", "append",
]);
// Built-in types whose methods, those above aside, only give a value.
const VALUE_TYPES = new Set([
  "String", "Number", "Boolean", "Math", "Array", "ReadonlyArray", "JSON", "ObjectConstructor", "ArrayConstructor",
  "NumberConstructor", "StringConstructor", "Map", "ReadonlyMap", "Set", "ReadonlySet", "Date",
]);

// Those whose values never change once made.
const STEADY_TYPES = new Set(["String", "Number", "Boolean", "Math", "NumberConstructor", "StringConstructor"]);

export function createValueReader(ts, h) {
  const { sf, relPath, checker, printer } = h;
  const usages = new WeakMap(); // a root node -> what it does with each local
  const named = new WeakMap(); // an identifier -> what it names
  const orders = new WeakMap(); // a root node -> its calls, and the locals that hold what a call gave, in order
  const covers = new WeakMap(); // a root node -> what each unread piece of code in it rests on
  const files = new Set(); // imported files that aren't code
  let budget = 0;

  const e = (op, text = "", args = [], keys = []) => {
    budget -= 1;
    if (budget < 0) throw new TooLarge();
    const out = [op, text, args, keys];
    while (out.length > 1 && out[out.length - 1].length === 0) out.pop();
    return out;
  };
  const ext = (name, ...args) => e("ext", name, args);
  const text = (node) => h.canonicalNodeText(node, sf, printer);
  const lineOf = (node) => sf.getLineAndCharacterOfPosition(node.getStart(sf)).line + 1;
  const skip = (node) => {
    let cur = h.unwrapTypeAndParens(node);
    while (cur && ts.isAwaitExpression(cur)) cur = h.unwrapTypeAndParens(cur.expression);
    return cur;
  };
  const hasModifier = (n, kind) => Boolean(n.modifiers?.some((m) => m.kind === kind));
  const isFn = (n) =>
    ts.isArrowFunction(n) || ts.isFunctionExpression(n) || ts.isFunctionDeclaration(n) || ts.isMethodDeclaration(n) ||
    ts.isConstructorDeclaration(n) || ts.isGetAccessorDeclaration(n) || ts.isSetAccessorDeclaration(n);
  const isAssign = (n) =>
    ts.isBinaryExpression(n) &&
    n.operatorToken.kind >= ts.SyntaxKind.FirstAssignment && n.operatorToken.kind <= ts.SyntaxKind.LastAssignment;
  const isStep = (n) =>
    (ts.isPrefixUnaryExpression(n) || ts.isPostfixUnaryExpression(n)) &&
    (n.operator === ts.SyntaxKind.PlusPlusToken || n.operator === ts.SyntaxKind.MinusMinusToken);

  const symbolAt = (id) => {
    if (!named.has(id)) named.set(id, findSymbol(id));
    return named.get(id);
  };
  const findSymbol = (id) =>
    id.parent && ts.isShorthandPropertyAssignment(id.parent) && id.parent.name === id
      ? checker.getShorthandAssignmentValueSymbol(id.parent)
      : checker.getSymbolAtLocation(id);

  // The identifier (or `this`) an access chain starts from, or null.
  const rootOf = (node) => {
    let cur = skip(node);
    while (cur && (ts.isPropertyAccessExpression(cur) || ts.isElementAccessExpression(cur))) cur = skip(cur.expression);
    return cur && (ts.isIdentifier(cur) || cur.kind === ts.SyntaxKind.ThisKeyword) ? cur : null;
  };

  const fromLib = (sym) => {
    const d = sym?.declarations?.[0];
    return Boolean(d && h.isDefaultLibrary(d.getSourceFile()));
  };

  const isMutatorCall = (node) =>
    ts.isCallExpression(node) && ts.isPropertyAccessExpression(node.expression) &&
    MUTATORS.has(node.expression.name.text) && fromLib(checker.getSymbolAtLocation(node.expression.name));

  // Everything a root does with names: where each is used, and which are changed after they are set.
  const usageOf = (root) => {
    let u = usages.get(root);
    if (u) return u;
    u = { uses: new Map(), written: new Map() };
    const note = (sym, at) => u.written.set(sym, [...(u.written.get(sym) ?? []), at]);
    const write = (target, by) => {
      const t = skip(target);
      if (ts.isArrayLiteralExpression(t) || ts.isObjectLiteralExpression(t)) {
        const each = (n) => {
          if (ts.isIdentifier(n)) note(symbolAt(n), by);
          else ts.forEachChild(n, each);
        };
        ts.forEachChild(t, each);
        return;
      }
      const base = rootOf(t);
      if (base && ts.isIdentifier(base)) note(symbolAt(base), by);
    };
    const visit = (n) => {
      if (ts.isIdentifier(n)) {
        const sym = symbolAt(n);
        if (sym) {
          const at = u.uses.get(sym);
          if (at) at.push(n);
          else u.uses.set(sym, [n]);
        }
      } else if (isAssign(n)) write(n.left, n);
      else if (isStep(n)) write(n.operand, n);
      else if (ts.isDeleteExpression(n)) write(n.expression, n);
      else if (isMutatorCall(n)) write(n.expression.expression, n);
      ts.forEachChild(n, visit);
    };
    visit(root);
    // Changing part of something changes whatever else it may be: `const b = a; b.n = 1` changes `a` too.
    const parts = [...u.written].flatMap(([sym, at]) => at.filter((n) => !isRebind(n, sym)).map((n) => [sym, n]));
    const seen = new Set(parts.map(([sym]) => sym));
    while (parts.length) {
      const [sym, by] = parts.pop();
      for (const other of sourcesOf(sym, u)) {
        if (seen.has(other)) continue;
        seen.add(other);
        note(other, by);
        parts.push([other, by]);
      }
    }
    usages.set(root, u);
    return u;
  };

  const targetOf = (n) =>
    isAssign(n) ? n.left : isStep(n) ? n.operand : ts.isDeleteExpression(n) ? n.expression : n.expression.expression;
  // Whether a write gives a name another value, rather than changing part of the one it has.
  const isRebind = (n, sym) => {
    if (isMutatorCall(n)) return false;
    const t = skip(targetOf(n));
    return ts.isIdentifier(t) ? symbolAt(t) === sym : ts.isArrayLiteralExpression(t) || ts.isObjectLiteralExpression(t);
  };
  // The names a local's value may be, or be part of.
  const sourcesOf = (sym, u) => {
    const from = [];
    const d = sym.valueDeclaration && declarationRoot(sym.valueDeclaration);
    if (d && ts.isVariableDeclaration(d)) {
      if (d.initializer) from.push(d.initializer);
      else if (ts.isIterationStatement(d.parent.parent, false)) from.push(d.parent.parent.expression);
    }
    for (const n of u.written.get(sym) ?? []) if (isAssign(n) && isRebind(n, sym)) from.push(n.right);
    const names = new Set();
    const visit = (n) => {
      if (ts.isIdentifier(n) && !(n.parent && ts.isPropertyAccessExpression(n.parent) && n.parent.name === n)) {
        const named = symbolAt(n);
        if (named) names.add(named);
      }
      ts.forEachChild(n, visit);
    };
    for (const n of from) if (n) visit(n);
    return names;
  };

  const inRepoId = (sym) => {
    const resolved = h.resolveSymbol(sym, checker);
    return resolved ? h.symbolToId(resolved) : null;
  };

  // Whether an import names a file of the repository rather than a package.
  const isFile = (from) => from.startsWith(".") || (from.includes("/") && /\.(?!(?:[cm]?[jt]sx?|d)$)[a-z0-9]+$/i.test(from));

  // `react:useState` for something imported from outside the repository, else null.
  const importedName = (sym) => {
    let cur = sym;
    for (let i = 0; cur && i < 10; i += 1) {
      for (const d of cur.declarations ?? []) {
        let decl = d;
        while (decl && !ts.isImportDeclaration(decl) && !ts.isExportDeclaration(decl) && !ts.isStatement(decl)) {
          decl = decl.parent;
        }
        if (!decl || !(ts.isImportDeclaration(decl) || ts.isExportDeclaration(decl)) || !decl.moduleSpecifier) continue;
        const from = decl.moduleSpecifier.text;
        const name = ts.isNamespaceImport(d) ? "*" : ts.isImportClause(d) ? "default" : (d.propertyName ?? d.name)?.text;
        const next = cur.flags & ts.SymbolFlags.Alias ? checker.getImmediateAliasedSymbol?.(cur) : undefined;
        const nextFile = next?.declarations?.[0]?.getSourceFile();
        if (!nextFile || !h.getRelPathForSourceFile(nextFile)) return isFile(from) ? null : `${from}:${name}`;
      }
      const next = cur.flags & ts.SymbolFlags.Alias ? checker.getImmediateAliasedSymbol?.(cur) : undefined;
      cur = next === cur ? undefined : next;
    }
    return null;
  };

  // --- Code that can't be read --------------------------------------------------------------------------------------

  // `at.root` is the symbol's own node; `at.fns` the functions inside it that hold the place, outermost first.
  const opaque = (node, at, why) => {
    const { hash, args } = covered(node, at.root);
    return e("opaque", hash, args, [`${relPath}:${lineOf(node)}: ${why}`]);
  };

  // Everything a piece of code rests on: its own text and that of every local it uses, at any distance, plus each
  // in-repo symbol, parameter and file any of them names. It uses a stack, so no nesting is too deep for it.
  const covered = (node, root) => {
    let byRoot = covers.get(root);
    if (!byRoot) covers.set(root, (byRoot = new Map()));
    const known = byRoot.get(node);
    if (known) return known;
    const texts = [];
    const args = new Map();
    const pieces = [];
    const add = (piece) => {
      if (pieces.some((p) => within(piece, p))) return;
      pieces.push(piece);
      texts.push(piece.getSourceFile() === sf && !ts.isSourceFile(piece) ? text(piece) : piece.getText());
      todo.push(piece);
    };
    const name = (n) => {
      const p = n.parent;
      if (p && p.name === n && (ts.isPropertyAssignment(p) || p === root)) return;
      const sym = symbolAt(n);
      const info = inRepoId(sym);
      if (info) {
        if (!h.isTypeOnly(info.decl)) args.set(info.id, ["ref", info.id]);
        return;
      }
      if (p && ts.isPropertyAccessExpression(p) && p.name === n) return;
      const imported = importedName(sym);
      if (imported) {
        texts.push(imported);
        return;
      }
      const target = h.resolveSymbol(sym, checker)?.valueDeclaration;
      if (!target) {
        const file = missingFile(sym);
        if (file) args.set(file[1], file);
        return;
      }
      if (!h.getRelPathForSourceFile(target.getSourceFile())) return;
      const d = declarationRoot(target);
      if (target.getSourceFile() === sf && usageOf(root).written.has(sym)) add(ts.isParameter(d) ? d.parent : root);
      if (ts.isParameter(d)) {
        const key = paramKey(d);
        if (d.parent !== root) {
          texts.push(`${n.text} is ${key} of ${d.parent.pos - root.pos}`);
          add(d);
        } else if (d === target) args.set(`param ${key}`, ["param", key]);
        else args.set(`param ${key} ${n.text}`, taken(target, ["param", key], start(root)));
      } else if (ts.isVariableDeclaration(d)) {
        const loop = d.parent.parent;
        add(ts.isIterationStatement(loop, false) ? loop : d.initializer || !within(d, root) ? d : root);
      }
      else if (ts.isFunctionDeclaration(d) || ts.isClassLike(d)) add(d);
    };
    const todo = [];
    add(node);
    while (todo.length) {
      const n = todo.pop();
      if (ts.isTypeNode(n) && !ts.isExpressionWithTypeArguments(n)) continue;
      if (ts.isIdentifier(n)) name(n);
      else if (n.kind === ts.SyntaxKind.SuperKeyword) {
        const base = heritageOf(n);
        if (base) todo.push(base);
      }
      ts.forEachChild(n, (child) => void todo.push(child));
    }
    const out = {
      hash: h.sha256Text([texts[0], ...texts.slice(1).sort()].join("\u0000")),
      args: [...args.keys()].sort().map((k) => args.get(k)),
    };
    byRoot.set(node, out);
    return out;
  };

  // What the class around a node extends.
  const heritageOf = (node) => {
    let cls = node;
    while (cls && !ts.isClassLike(cls)) cls = cls.parent;
    return cls?.heritageClauses?.find((c) => c.token === ts.SyntaxKind.ExtendsKeyword)?.types[0]?.expression;
  };

  // An imported file that isn't code, such as JSON. The adapter puts its contents' hash in place of `file:`.
  const missingFile = (sym) => {
    for (const d of sym?.declarations ?? []) {
      let decl = d;
      while (decl && !ts.isImportDeclaration(decl) && !ts.isStatement(decl)) decl = decl.parent;
      if (!decl || !ts.isImportDeclaration(decl)) continue;
      const from = decl.moduleSpecifier.text;
      if (!isFile(from)) continue;
      files.add(from);
      return ["opaque", `file:${from}`, [], [`${relPath}:${lineOf(decl)}: ${from} can't be read`]];
    }
    return null;
  };
  const within = (node, outer) => {
    for (let cur = node; cur; cur = cur.parent) if (cur === outer) return true;
    return false;
  };
  const declarationRoot = (d) => {
    let cur = d;
    while (ts.isBindingElement(cur)) cur = cur.parent.parent;
    return cur;
  };

  // --- Names --------------------------------------------------------------------------------------------------------

  const paramKey = (param) =>
    param.dotDotDotToken ? "..." : h.paramKeyOf(param, param.parent.parameters.indexOf(param));

  const parameter = (param, at) => {
    const key = paramKey(param);
    if (param.parent === at.root) return e("param", key);
    const i = at.fns.lastIndexOf(param.parent);
    if (i < 0) return e("param", key); // a function around the reference being read: free, by name
    let value = e("param", `^${at.fns.length - 1 - i}.${key}`);
    if (param.initializer) value = ext("op:default", value, read(param.initializer, at));
    return value;
  };

  // A name taken out of a value by destructuring.
  const taken = (element, value, at) => {
    const steps = [];
    for (let cur = element; ts.isBindingElement(cur); cur = cur.parent.parent) steps.unshift(cur);
    let out = value;
    for (const step of steps) {
      if (step.dotDotDotToken) {
        const others = step.parent.elements.filter((o) => o !== step).map((o) => text(o.propertyName ?? o.name));
        out = ext(`op:rest ${others.sort().join(",")}`, out);
        continue;
      }
      const name = step.propertyName ?? step.name;
      const key = ts.isArrayBindingPattern(step.parent)
        ? String(step.parent.elements.indexOf(step))
        : ts.isIdentifier(name) || ts.isStringLiteral(name) || ts.isNumericLiteral(name) ? name.text : null;
      if (key === null) return opaque(step, at, "a computed property name");
      out = e("get", key, [out]);
      if (step.initializer) out = ext("op:default", out, read(step.initializer, at));
    }
    return out;
  };

  const identifier = (node, at) => {
    if (node.text === "undefined") return UNDEFINED;
    if (node.text === "NaN" || node.text === "Infinity") return e("const", `num:${node.text}`);
    const sym = symbolAt(node);
    const info = inRepoId(sym);
    if (info && !h.isTypeOnly(info.decl)) return e("ref", info.id);
    const imported = importedName(sym);
    if (imported) return ext(imported);
    const decl = h.resolveSymbol(sym, checker)?.valueDeclaration;
    if (!decl || !h.getRelPathForSourceFile(decl.getSourceFile())) {
      return sym && sym.flags & ts.SymbolFlags.Alias ? missingFile(sym) ?? opaque(node, at, `${node.text} can't be found`)
        : ext(`global:${node.text}`);
    }
    if (info) return ext(`global:${node.text}`);
    const from = declarationRoot(decl);
    if (decl.getSourceFile() !== sf) {
      return elsewhere(from, node.text);
    }
    const written = usageOf(at.root).written.has(sym);
    if (ts.isParameter(from)) {
      if (written) return changed(from, at, node.text);
      const value = parameter(from, at);
      return decl === from ? value : taken(decl, value, at);
    }
    if (ts.isVariableDeclaration(from)) {
      const loop = from.parent.parent && ts.isIterationStatement(from.parent.parent, false);
      if (written || loop || !from.initializer) return changed(from, at, node.text);
      if (at.reading.includes(from)) return opaque(from, at, `${node.text} depends on itself`);
      const kept = heldAs(node, from, at);
      const first = read(from.initializer, { ...at, reading: [...at.reading, from] });
      const value = kept === null ? first : ext(`op:held ${kept}`, first);
      return decl === from ? value : taken(decl, value, { ...at, reading: [...at.reading, from] });
    }
    if (ts.isFunctionDeclaration(from)) {
      if (at.reading.includes(from)) return opaque(from, at, `${node.text} calls itself`);
      return lambda(from, { ...at, reading: [...at.reading, from] });
    }
    return opaque(from, at, `${node.text} can't be read`);
  };

  // Whether an expression gives the same value whenever it is worked out.
  const isSteady = (node, at) => {
    const n = h.unwrapTypeAndParens(node);
    if (ts.isLiteralExpression(n) || [ts.SyntaxKind.TrueKeyword, ts.SyntaxKind.FalseKeyword, ts.SyntaxKind.NullKeyword]
      .includes(n.kind)) return true;
    if (ts.isArrowFunction(n) || ts.isFunctionExpression(n)) return true;
    if (ts.isIdentifier(n)) {
      const sym = symbolAt(n);
      const d = h.resolveSymbol(sym, checker)?.valueDeclaration;
      if (!d) return true;
      const from = declarationRoot(d);
      if (from.getSourceFile() === sf && usageOf(within(from, at.root) ? at.root : sf).written.has(sym)) return false;
      if (!ts.isVariableDeclaration(from) || !within(from, at.root)) {
        return !ts.isVariableDeclaration(from) || Boolean(ts.getCombinedNodeFlags(from) & ts.NodeFlags.Const);
      }
      return Boolean(from.initializer) && !at.reading.includes(from) &&
        isSteady(from.initializer, { ...at, reading: [...at.reading, from] });
    }
    if (ts.isConditionalExpression(n)) return [n.condition, n.whenTrue, n.whenFalse].every((x) => isSteady(x, at));
    if (ts.isTemplateExpression(n)) return n.templateSpans.every((x) => isSteady(x.expression, at));
    if (ts.isBinaryExpression(n) && !isAssign(n)) return isSteady(n.left, at) && isSteady(n.right, at);
    if (ts.isPrefixUnaryExpression(n) && !isStep(n)) return isSteady(n.operand, at);
    if (ts.isCallExpression(n) && ts.isPropertyAccessExpression(n.expression)) {
      const sym = checker.getSymbolAtLocation(n.expression.name);
      return fromLib(sym) && STEADY_TYPES.has(sym.declarations[0].parent?.name?.text) && n.expression.name.text !== "random" &&
        isSteady(n.expression.expression, at) && n.arguments.every((a) => isSteady(a, at));
    }
    return false;
  };

  // A local whose value depends on when it was worked out can't simply be read again where it is used. Returns which
  // one of the function's it is, with how many calls came before it if others come between it and its use, or null
  // where neither makes a difference.
  const heldAs = (use, decl, at) => {
    if (isSteady(decl.initializer, { ...at, reading: [...at.reading, decl] })) return null;
    const order = orderOf(at.root);
    const names = [];
    const collect = (n) => {
      if (ts.isIdentifier(n)) names.push(checker.getSymbolAtLocation(n));
      else for (const el of n.elements) if (ts.isBindingElement(el)) collect(el.name);
    };
    collect(decl.name);
    const uses = names.reduce((n, s) => n + (usageOf(at.root).uses.get(s) ?? []).length - 1, 0);
    const between = order.calls.some((c) => c.pos >= decl.end && c.end <= use.pos);
    const which = order.decls.indexOf(decl);
    if (between || fnAround(use) !== fnAround(decl)) return `${which}.${order.calls.filter((c) => c.end <= decl.pos).length}`;
    return uses > 1 && doesSomething(decl.initializer) ? `${which}` : null;
  };
  const fnAround = (node) => {
    let cur = node.parent;
    while (cur && !isFn(cur)) cur = cur.parent;
    return cur;
  };
  const orderOf = (root) => {
    let o = orders.get(root);
    if (o) return o;
    o = { calls: [], decls: [] };
    const visit = (n) => {
      if (ts.isVariableDeclaration(n) && n.initializer && doesSomething(n.initializer)) o.decls.push(n);
      if (ts.isCallExpression(n) || ts.isNewExpression(n) || isAssign(n) || isStep(n) || ts.isDeleteExpression(n) ||
        ts.isTaggedTemplateExpression(n)) {
        if (!isSteady(n, start(root))) o.calls.push(n);
      }
      ts.forEachChild(n, visit);
    };
    visit(root);
    orders.set(root, o);
    return o;
  };

  // A name another file declares without a symbol of its own (`export const { useUser } = make(config)`).
  const elsewhere = (decl, name) => {
    const deps = new Set();
    const visit = (n) => {
      if (ts.isIdentifier(n)) {
        const info = inRepoId(symbolAt(n));
        if (info && !h.isTypeOnly(info.decl)) deps.add(info.id);
      }
      ts.forEachChild(n, visit);
    };
    visit(decl);
    const from = decl.getSourceFile();
    const line = from.getLineAndCharacterOfPosition(decl.getStart(from)).line + 1;
    return e("opaque", h.sha256Text(`${name} of ${decl.getText(from)}`), [...deps].sort().map((d) => ["ref", d]),
      [`${h.getRelPathForSourceFile(from)}:${line}: ${name} can't be read`]);
  };

  // A name that changes after it is set: worth no less than all the code that could change it.
  const changed = (decl, at, name) => {
    let holder = decl.parent;
    while (holder && holder !== at.root && !isFn(holder) && !ts.isSourceFile(holder)) holder = holder.parent;
    const body = holder && isFn(holder) ? holder.body : ts.isSourceFile(holder) ? decl.parent.parent : holder;
    return opaque(body, at, `${name} is changed after it is set (line ${lineOf(decl)})`);
  };

  // --- Expressions --------------------------------------------------------------------------------------------------

  const read = (node, at) => {
    if (at.depth > MAX_DEPTH) throw new TooLarge();
    const inner = { ...at, depth: at.depth + 1 };
    const n = h.unwrapTypeAndParens(node);
    return ts.isAwaitExpression(n) ? ext("op:await", read(n.expression, inner)) : expression(n, inner);
  };

  const mayBeUndefined = (node) => {
    const t = checker.getTypeAtLocation(node);
    const parts = t.isUnion?.() ? t.types : [t];
    return parts.some((p) => p.flags & ts.TypeFlags.Undefined);
  };
  const passed = (node, at) => {
    const value = read(node, at);
    return value[0] !== "const" && mayBeUndefined(node) ? ext("op:maybe", value) : value;
  };

  const propertyName = (name) =>
    ts.isIdentifier(name) || ts.isStringLiteral(name) || ts.isNumericLiteral(name) ||
    ts.isNoSubstitutionTemplateLiteral(name) ? name.text : null;

  const object = (node, at) => {
    const keys = [];
    const args = [];
    for (const prop of node.properties) {
      if (ts.isSpreadAssignment(prop)) {
        keys.push("...");
        args.push(read(prop.expression, at));
        continue;
      }
      const key = propertyName(prop.name);
      if (key === null || ts.isAccessor(prop)) return opaque(node, at, "an object with a computed name or an accessor");
      const info = h.declToSymbolId(prop);
      keys.push(key);
      if (ts.isMethodDeclaration(prop)) args.push(info ? e("ref", info.id) : lambda(prop, at));
      else if (ts.isShorthandPropertyAssignment(prop)) args.push(passed(prop.name, at));
      else {
        const value = skip(prop.initializer);
        const fn = ts.isArrowFunction(value) || ts.isFunctionExpression(value);
        args.push(fn && info ? e("ref", info.id) : passed(prop.initializer, at));
      }
    }
    return e("obj", "", args, keys);
  };

  const list = (nodes, at) => {
    const keys = nodes.map((n) => (ts.isSpreadElement(n) ? "..." : ""));
    const args = nodes.map((n) =>
      ts.isOmittedExpression(n) ? UNDEFINED : read(ts.isSpreadElement(n) ? n.expression : n, at));
    return e("arr", "", args, keys.some(Boolean) ? keys : []);
  };

  const isAsync = (fn) => hasModifier(fn, ts.SyntaxKind.AsyncKeyword);

  const lambda = (fn, at) => {
    if (fn.asteriskToken) return opaque(fn, at, "a generator");
    const inner = { ...at, fns: [...at.fns, fn] };
    const { ret, effects } = body(fn, inner); // a throw is among the effects
    return e("lambda", "", [isAsync(fn) ? ext("op:async", ret) : ret, e("arr", "", effects)],
      fn.parameters.map(paramKey));
  };

  // Something reached by name from outside the repository, `react:useState` or `global:window.location`.
  const isModuleName = (v) =>
    v[0] === "ext" && v[1].includes(":") && !v[1].startsWith("op:") && !v[2] && !v[1].endsWith("()");

  const access = (node, at) => {
    const sym = checker.getSymbolAtLocation(node.name);
    const decl = h.resolveSymbol(sym, checker)?.valueDeclaration;
    const base = skip(node.expression);
    const root = rootOf(node);
    if (decl && ts.isEnumMember(decl)) {
      const info = h.declToSymbolId(decl);
      if (info) return e("ref", info.id);
    }
    if (decl && root && ts.isIdentifier(root) && !usageOf(at.root).written.has(symbolAt(root))) {
      // A member of a module's own object, reached through that object by name (not through its type).
      const info = h.declToSymbolId(decl);
      const owner = inRepoId(symbolAt(root));
      if (info && owner && info.id.startsWith(`${owner.id}.`) && !ts.isClassLike(decl.parent) && ts.isObjectLiteralExpression(decl.parent)) {
        return e("ref", info.id);
      }
      const ns = h.resolveSymbol(symbolAt(root), checker);
      if (info && base === root && ns && ns.flags & ts.SymbolFlags.ValueModule) return e("ref", info.id);
      if (info && ts.isPropertyDeclaration(decl) && ts.getCombinedModifierFlags(decl) & ts.ModifierFlags.Static) {
        return field(decl, info, at);
      }
    }
    if (base.kind === ts.SyntaxKind.ThisKeyword && decl && within(decl, sf)) return thisField(decl, at);
    const of = read(node.expression, at);
    if (node.questionDotToken) return e("get", node.name.text, [ext("op:?.", of)]);
    if (isModuleName(of)) return ext(`${of[1]}.${node.name.text}`);
    return e("get", node.name.text, [of]);
  };

  // A class field: its first value, plus every place its class changes it.
  const field = (decl, info, at) => {
    const writes = [];
    const cls = decl.parent;
    const visit = (n) => {
      const target = isAssign(n) ? n.left : isStep(n) ? n.operand : isMutatorCall(n) ? n.expression.expression : null;
      if (target) {
        let cur = skip(target);
        while (cur && (ts.isPropertyAccessExpression(cur) || ts.isElementAccessExpression(cur))) {
          if (ts.isPropertyAccessExpression(cur) && h.resolveSymbol(checker.getSymbolAtLocation(cur.name), checker)
            ?.valueDeclaration === decl) writes.push(n);
          cur = skip(cur.expression);
        }
      }
      ts.forEachChild(n, visit);
    };
    visit(cls);
    if (writes.length === 0) return e("ref", info.id);
    return ext("op:state", ...(decl.initializer ? [e("ref", info.id)] : []),
      ...writes.map((w) => opaque(w, at, `${info.id.split("#")[1]} is set here`)));
  };

  const thisField = (decl, at) => {
    const info = h.declToSymbolId(decl);
    if (info && ts.isPropertyDeclaration(decl)) {
      const fn = decl.initializer && skip(decl.initializer);
      if (fn && (ts.isArrowFunction(fn) || ts.isFunctionExpression(fn))) return e("ref", info.id);
      return field(decl, info, at);
    }
    if (info && (ts.isMethodDeclaration(decl) || ts.isGetAccessorDeclaration(decl))) return e("ref", info.id);
    return e("get", decl.name && ts.isIdentifier(decl.name) ? decl.name.text : "?", [e("param", "this")]);
  };

  // Arguments by position. A rest parameter gets the rest as one list. Null when a spread hides which is which.
  const byPosition = (args, params, at, one) => {
    const keys = [];
    const values = [];
    for (let i = 0; i < args.length; i += 1) {
      if (params?.[i]?.dotDotDotToken) {
        keys.push("...");
        values.push(list(args.slice(i), at));
        break;
      }
      if (ts.isSpreadElement(args[i])) return null;
      keys.push(`#${i}`);
      values.push(one(args[i], at));
    }
    return { keys, values };
  };

  // `f?.()` and `a?.f()` may not call at all.
  const call = (node, at) => {
    const maybe = node.questionDotToken || node.expression.questionDotToken;
    const made = calling(node, at);
    return maybe ? ext("op:?.", made) : made;
  };
  const calling = (node, at) => {
    const callee = skip(node.expression);
    if (callee.kind === ts.SyntaxKind.ImportKeyword) return ext("global:import()", ...node.arguments.map((a) => read(a, at)));
    const args = [...(node.arguments ?? [])];
    if (callee.kind === ts.SyntaxKind.SuperKeyword) {
      const base = heritageOf(node);
      if (!base || args.some(ts.isSpreadElement)) return opaque(node, at, "a call to super");
      return ext("op:super()", read(base, at), ...args.map((a) => read(a, at)));
    }
    const sym = h.resolveSymbol(checker.getSymbolAtLocation(callee), checker);
    const sig = checker.getResolvedSignature(node);
    const info = h.resolveTargetInfoFromCall(sym, sig);
    const decl = h.getCalleeCallableDecl(sym, sig);
    const method = ts.isPropertyAccessExpression(callee) ? callee.name.text : null;
    if (info && !h.isTypeOnly(info.decl)) {
      const bound = byPosition(args, decl?.parameters, at, passed);
      if (!bound) return opaque(node, at, "a call with spread arguments");
      if (method && decl && ts.isClassLike(decl.parent)) {
        const self = skip(callee.expression);
        if (self.kind !== ts.SyntaxKind.ThisKeyword) {
          bound.keys.push("this");
          bound.values.push(read(self, at));
        }
      }
      return e("call", info.id, bound.values, bound.keys);
    }
    const values = args.map((a) => (ts.isSpreadElement(a) ? ext("op:spread", read(a.expression, at)) : read(a, at)));
    if (method === null) {
      const of = read(callee, at);
      if (isModuleName(of)) {
        return ext(`${of[1]}()`, ...values);
      }
      return ext("op:apply()", of, ...values);
    }
    const of = read(callee.expression, at);
    const quiet = fromLib(sym) && !MUTATORS.has(method) && method !== "random" &&
      VALUE_TYPES.has(sym.declarations[0].parent?.name?.text) && !values.some((v) => v[0] !== "const" && calls(v));
    if (isModuleName(of)) {
      return ext(`${of[1]}.${method}${quiet ? "(=)" : "()"}`, ...values);
    }
    return ext(`.${method}${quiet ? "(=)" : "()"}`, of, ...values);
  };

  // Whether working a value out may do something: it calls out, or is a function that isn't plainly quiet.
  const calls = (v) => {
    const [op, name = "", args = []] = v;
    if (op === "call" || op === "opaque" || op === "param") return op !== "param";
    if (op === "ref" || (op === "ext" && name.endsWith("()"))) return true;
    return args.some(calls);
  };

  const jsx = (node, at) => {
    if (ts.isJsxText(node)) return node.containsOnlyTriviaWhiteSpaces ? null : e("const", `str:${node.text.replace(/\s+/g, " ").trim()}`);
    if (ts.isJsxExpression(node)) return node.expression ? read(node.expression, at) : null;
    const children = (nodes) => nodes.map((c) => jsx(c, at)).filter(Boolean);
    if (ts.isJsxFragment(node)) return ext("jsx:", ...children(node.children));
    if (!ts.isJsxElement(node) && !ts.isJsxSelfClosingElement(node)) return read(node, at);
    const open = ts.isJsxElement(node) ? node.openingElement : node;
    const keys = [];
    const args = [];
    for (const attr of open.attributes.properties) {
      if (ts.isJsxSpreadAttribute(attr)) {
        keys.push("...");
        args.push(read(attr.expression, at));
      } else {
        keys.push(attr.name.getText(sf));
        const init = attr.initializer;
        args.push(!init ? e("const", "bool:true") : (ts.isStringLiteral(init) ? read(init, at) : jsx(init, at)) ?? UNDEFINED);
      }
    }
    if (!keys.includes("...")) {
      const sorted = keys.map((k, i) => [k, args[i]]).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
      sorted.forEach(([k, v], i) => { keys[i] = k; args[i] = v; });
    }
    return ext(`jsx:${open.tagName.getText(sf)}`, e("obj", "", args, keys),
      ...(ts.isJsxElement(node) ? children(node.children) : []));
  };

  const expression = (node, at) => {
    const K = ts.SyntaxKind;
    if (ts.isIdentifier(node)) return identifier(node, at);
    if (ts.isStringLiteral(node) || ts.isNoSubstitutionTemplateLiteral(node)) return e("const", `str:${node.text}`);
    if (ts.isNumericLiteral(node)) return e("const", `num:${String(Number(node.text))}`);
    if (ts.isBigIntLiteral(node)) return e("const", `big:${node.text}`);
    if (ts.isRegularExpressionLiteral(node)) return e("const", `re:${node.text}`);
    if (node.kind === K.TrueKeyword) return e("const", "bool:true");
    if (node.kind === K.FalseKeyword) return e("const", "bool:false");
    if (node.kind === K.NullKeyword) return e("const", "null");
    if (node.kind === K.ThisKeyword) return e("param", "this");
    if (ts.isObjectLiteralExpression(node)) return object(node, at);
    if (ts.isArrayLiteralExpression(node)) return list(node.elements, at);
    if (ts.isArrowFunction(node) || ts.isFunctionExpression(node)) return lambda(node, at);
    if (ts.isPropertyAccessExpression(node)) return access(node, at);
    if (ts.isElementAccessExpression(node)) {
      const key = skip(node.argumentExpression);
      const maybe = (v) => (node.questionDotToken ? ext("op:?.", v) : v);
      if (ts.isStringLiteral(key) || ts.isNumericLiteral(key)) return e("get", key.text, [maybe(read(node.expression, at))]);
      return ext("op:index", maybe(read(node.expression, at)), read(node.argumentExpression, at));
    }
    if (ts.isCallExpression(node)) return call(node, at);
    if (ts.isNewExpression(node)) {
      const args = (node.arguments ?? []).map((a) => (ts.isSpreadElement(a) ? ext("op:spread", read(a.expression, at)) : read(a, at)));
      const of = read(node.expression, at);
      if (isModuleName(of)) return ext(`${of[1].replace(":", ":new ")}()`, ...args);
      if (of[0] === "ref") return ext(`new ${of[1]}()`, ...args, of);
      return ext("op:new()", of, ...args);
    }
    if (ts.isConditionalExpression(node)) {
      return e("cond", "", [read(node.condition, at), read(node.whenTrue, at), read(node.whenFalse, at)]);
    }
    if (ts.isTemplateExpression(node)) {
      const parts = node.head.text ? [e("const", `str:${node.head.text}`)] : [];
      for (const span of node.templateSpans) {
        parts.push(read(span.expression, at));
        if (span.literal.text) parts.push(e("const", `str:${span.literal.text}`));
      }
      return ext("op:template", ...parts);
    }
    if (ts.isBinaryExpression(node) && !isAssign(node) && node.operatorToken.kind !== K.CommaToken) {
      return ext(`op:${ts.tokenToString(node.operatorToken.kind)}`, read(node.left, at), read(node.right, at));
    }
    if (ts.isPrefixUnaryExpression(node) && !isStep(node)) {
      const sign = ts.tokenToString(node.operator);
      return ext(sign === "-" ? "op:neg" : `op:${sign}`, read(node.operand, at));
    }
    if (ts.isTypeOfExpression(node)) return ext("op:typeof", read(node.expression, at));
    if (ts.isVoidExpression(node)) return ext("op:void", read(node.expression, at));
    if (ts.isMetaProperty(node)) return ext(`global:${node.getText(sf)}`);
    if (ts.isJsxElement(node) || ts.isJsxSelfClosingElement(node) || ts.isJsxFragment(node)) return jsx(node, at);
    if (ts.isTaggedTemplateExpression(node)) {
      const quasis = ts.isTemplateExpression(node.template)
        ? [e("const", `str:${text(node.template)}`), ...node.template.templateSpans.map((s) => read(s.expression, at))]
        : [e("const", `str:${node.template.text}`)];
      return ext("op:tag()", read(node.tag, at), ...quasis);
    }
    return opaque(node, at, "code that can't be read");
  };

  // --- Statements ---------------------------------------------------------------------------------------------------

  // Replaces every place that falls through with what comes next.
  const then = (ret, next) => {
    if (ret === FALL) return next;
    return ret?.test ? { test: ret.test, yes: then(ret.yes, next), no: then(ret.no, next) } : ret;
  };
  // What is returned where it doesn't throw, or THROWN when it always does.
  const returned = (ret) => {
    if (ret === FALL) return UNDEFINED;
    if (!ret?.test) return ret;
    const yes = returned(ret.yes);
    const no = returned(ret.no);
    if (yes === THROWN) return no;
    return no === THROWN ? yes : e("cond", "", [ret.test, yes, no]);
  };
  // Effects that only happen where the code before them fell through.
  const guarded = (ret, effects) => {
    if (ret === FALL || effects.length === 0) return effects;
    if (!ret?.test) return [];
    if (ret.yes === THROWN) return guarded(ret.no, effects);
    if (ret.no === THROWN) return guarded(ret.yes, effects);
    return branch(ret.test, guarded(ret.yes, effects), guarded(ret.no, effects));
  };
  const branch = (test, yes, no) =>
    yes.length + no.length === 0 ? (calls(test) ? [test] : []) : [e("cond", "", [test, e("arr", "", yes), e("arr", "", no)])];

  const doesSomething = (node) => {
    let found = false;
    const visit = (n) => {
      if (found || (isFn(n) && n !== node)) return;
      if (ts.isCallExpression(n) || ts.isNewExpression(n) || isAssign(n) || ts.isAwaitExpression(n) || ts.isThrowStatement(n) ||
        ts.isDeleteExpression(n) || ts.isTaggedTemplateExpression(n) || ts.isYieldExpression?.(n)) found = true;
      else ts.forEachChild(n, visit);
    };
    visit(node);
    return found;
  };
  const returns = (node) => {
    let found = false;
    const visit = (n) => {
      if (found || isFn(n)) return;
      if (ts.isReturnStatement(n)) found = true;
      else ts.forEachChild(n, visit);
    };
    visit(node);
    return found;
  };
  // Giving a local another value, or changing something the function has just made and calls by one name only, shows in
  // the value of that local, not as an effect.
  const isLocal = (target, at) => {
    const t = skip(target);
    const base = rootOf(target);
    const sym = base && ts.isIdentifier(base) ? symbolAt(base) : null;
    const d = sym?.valueDeclaration && declarationRoot(sym.valueDeclaration);
    if (!d || !(ts.isVariableDeclaration(d) || ts.isParameter(d)) || h.symbolToId(sym) || !within(d, at.root)) return false;
    if (base === t && !isMutatorCall(target.parent?.parent)) return true;
    const { written } = usageOf(at.root);
    if (!ts.isVariableDeclaration(d) || d !== sym.valueDeclaration || !d.initializer || !isFresh(d.initializer) ||
      (written.get(sym) ?? []).some((n) => isRebind(n, sym))) return false;
    return base === t || skip(t.expression) === base;
  };
  const isFresh = (node) => {
    const n = skip(node);
    return ts.isArrayLiteralExpression(n) || ts.isObjectLiteralExpression(n) ||
      (ts.isNewExpression(n) && fromLib(checker.getSymbolAtLocation(n.expression)));
  };

  const effectsOf = (node, at) => {
    const n = h.unwrapTypeAndParens(node);
    if (isAssign(n) || isStep(n) || ts.isDeleteExpression(n)) {
      const target = isAssign(n) ? n.left : isStep(n) ? n.operand : n.expression;
      if (isLocal(target, at)) {
        const loud = [isAssign(n) && n.right, !ts.isIdentifier(skip(target)) && target].filter((x) => x && doesSomething(x));
        return loud.map((x) => read(x, at));
      }
      const value = isAssign(n) ? read(n.right, at) : e("const", "str:step");
      const t = skip(target);
      const place = ts.isPropertyAccessExpression(t)
        ? [read(t.expression, at), e("const", `str:${t.name.text}`)]
        : ts.isElementAccessExpression(t) ? [read(t.expression, at), read(t.argumentExpression, at)]
        : [ts.isIdentifier(t) ? e("const", `str:${t.text}`) : read(t, at)];
      return [ext(`op:set ${text(n).includes("=") ? ts.tokenToString(n.operatorToken?.kind) ?? "" : ""}()`, ...place, value)];
    }
    if (isMutatorCall(n) && isLocal(n.expression.expression, at)) {
      return n.arguments.filter(doesSomething).map((a) => read(a, at));
    }
    if (ts.isBinaryExpression(n) && n.operatorToken.kind === ts.SyntaxKind.AmpersandAmpersandToken) {
      return branch(read(n.left, at), effectsOf(n.right, at), []);
    }
    return doesSomething(n) ? [read(n, at)] : [];
  };

  const statements = (nodes, at) => {
    let ret = FALL;
    const effects = [];
    const throws = [];
    const add = (part) => {
      effects.push(...guarded(ret, part.effects));
      throws.push(...guarded(ret, part.throws));
      ret = then(ret, part.ret);
    };
    for (let i = 0; i < nodes.length; i += 1) {
      const node = nodes[i];
      if (ts.isIfStatement(node)) {
        // What follows is read inside the branch that reaches it, so an early return and an `else` come out the same.
        const test = read(node.expression, at);
        const yes = statements([node.thenStatement], at);
        const no = node.elseStatement ? statements([node.elseStatement], at) : { ret: FALL, effects: [], throws: [] };
        const leaves = yes.ret !== FALL || no.ret !== FALL;
        const rest = leaves ? statements(nodes.slice(i + 1), at) : { ret: FALL, effects: [], throws: [] };
        const throwsOnly = yes.ret === THROWN || no.ret === THROWN;
        const join = (own, side, after) => (throwsOnly ? own : [...own, ...guarded(side, after)]);
        add({
          ret: leaves ? then({ test, yes: yes.ret, no: no.ret }, rest.ret) : FALL,
          effects: [...branch(test, join(yes.effects, yes.ret, rest.effects), join(no.effects, no.ret, rest.effects)),
            ...(throwsOnly ? rest.effects : [])],
          throws: [...branch(test, join(yes.throws, yes.ret, rest.throws), join(no.throws, no.ret, rest.throws)),
            ...(throwsOnly ? rest.throws : [])],
        });
        if (leaves) return { ret, effects, throws };
      } else add(statement(node, at));
    }
    return { ret, effects, throws };
  };

  const statement = (node, at) => {
    const none = { ret: FALL, effects: [], throws: [] };
    if (ts.isBlock(node)) return statements([...node.statements], at);
    if (ts.isReturnStatement(node)) return { ...none, ret: node.expression ? read(node.expression, at) : UNDEFINED };
    if (ts.isThrowStatement(node)) {
      // It is among the effects too: one before it happens, and one after it doesn't.
      const error = read(node.expression, at);
      return { ret: THROWN, effects: [ext("op:throw", error)], throws: [error] };
    }
    if (ts.isExpressionStatement(node)) return { ...none, effects: effectsOf(node.expression, at) };
    if (ts.isVariableStatement(node)) {
      const effects = [];
      for (const d of node.declarationList.declarations) {
        if (!d.initializer || !doesSomething(d.initializer)) continue;
        const names = [];
        const collect = (n) => {
          if (ts.isIdentifier(n)) names.push(checker.getSymbolAtLocation(n));
          else for (const el of n.elements) if (ts.isBindingElement(el)) collect(el.name);
        };
        collect(d.name);
        const { uses } = usageOf(at.root);
        if (!names.some((s) => (uses.get(s) ?? []).length > 1)) effects.push(read(d.initializer, at));
      }
      return { ...none, effects };
    }
    if (ts.isEmptyStatement(node) || ts.isFunctionDeclaration(node) || ts.isTypeAliasDeclaration(node) ||
      ts.isInterfaceDeclaration(node) || ts.isBreakOrContinueStatement(node)) return none;
    const what = ts.isTryStatement(node) ? "try" : ts.isIterationStatement(node, false) ? "a loop"
      : ts.isSwitchStatement(node) ? "switch" : "a statement";
    const code = opaque(node, at, `${what} can't be read`);
    // It may return or fall through: which of them is as unreadable as what it returns.
    return { ret: returns(node) ? { test: code, yes: code, no: FALL } : FALL, effects: doesSomething(node) ? [code] : [], throws: [] };
  };

  const body = (fn, at) => {
    if (!fn.body) return { ret: UNDEFINED, effects: [], throws: [] };
    if (!ts.isBlock(fn.body)) return { ret: read(fn.body, at), effects: [], throws: [] };
    const got = statements([...fn.body.statements], at);
    const ret = returned(got.ret);
    return { ...got, ret: ret === THROWN ? UNDEFINED : ret };
  };

  // `constructor(public n = 1)` also does `this.n = n`: first of all, or right after a call to super.
  const parameterFields = (fn, effects) => {
    if (!ts.isConstructorDeclaration(fn)) return effects;
    const sets = fn.parameters.filter((p) => ts.isParameterPropertyDeclaration(p, fn) && ts.isIdentifier(p.name))
      .map((p) => ext("op:set =()", e("param", "this"), e("const", `str:${p.name.text}`), e("param", paramKey(p))));
    const at = effects[0]?.[1] === "op:super()" ? 1 : 0;
    return [...effects.slice(0, at), ...sets, ...effects.slice(at)];
  };

  // --- What the worker asks for -------------------------------------------------------------------------------------

  const start = (root) => ({ root, fns: [], reading: [], depth: 0 });
  // Reading a value never fails: whatever goes wrong, the code it was in is unread.
  const within_budget = (nodes, work, fallback = work) => {
    budget = nodes;
    try {
      return work();
    } catch {
      budget = Infinity;
      return fallback();
    }
  };

  // The facts of a function, or of a constant or field given by its initializer.
  const factsForSymbol = (id, node) => {
    const at = start(node);
    const facts = (pairs) => pairs.map(([output, expr]) => ({ owner_id: id, output, expr }));
    if (!isFn(node)) {
      return within_budget(MAX_FACT_NODES, () => facts([["value", read(node, at)]]),
        () => facts([["value", opaque(node, at, "too large to read")]]));
    }
    const all = () => {
      const out = [];
      node.parameters.forEach((p) => {
        if (p.initializer) out.push([`default:${paramKey(p)}`, read(p.initializer, at)]);
      });
      if (node.asteriskToken) return [...out, ["return", opaque(node.body, at, "a generator")]];
      const { ret, effects: own, throws } = body(node, at);
      const effects = parameterFields(node, own);
      out.push(["return", isAsync(node) ? ext("op:async", ret) : ret]);
      if (effects.length) out.push(["effects", e("arr", "", effects)]);
      if (throws.length) out.push(["throws", e("arr", "", throws)]);
      return out;
    };
    return within_budget(MAX_FACT_NODES, () => facts(all()), () => {
      const code = opaque(node, at, "too large to read");
      return facts([["return", code], ["effects", ["arr", "", [code]]]]);
    });
  };

  // A module-level variable: its first value, plus every place in its file that changes it.
  const factsForVariable = (id, decl) => {
    const init = decl.initializer ?? decl;
    const at = start(init);
    const writes = usageOf(sf).written.get(checker.getSymbolAtLocation(decl.name)) ?? [];
    if (!decl.initializer) {
      const code = within_budget(MAX_FACT_NODES, () => opaque(decl, at, `${id.split("#")[1]} is set elsewhere`));
      return [{ owner_id: id, output: "value", expr: code }];
    }
    if (writes.length === 0) return factsForSymbol(id, h.unwrapTypeAndParens(init));
    const expr = within_budget(MAX_FACT_NODES, () => ext("op:state", read(init, at), ...writes.map((w) =>
      opaque(w, at, `${id.split("#")[1]} is changed here`))),
    () => opaque(decl, at, "too large to read"));
    return [{ owner_id: id, output: "value", expr }];
  };

  const enumFact = (id, member) => {
    const value = checker.getConstantValue(member);
    const expr = value === undefined
      ? within_budget(MAX_FACT_NODES, () => opaque(member, start(member), "a computed enum member"))
      : ["const", `${typeof value === "number" ? "num" : "str"}:${value}`];
    return { owner_id: id, output: "value", expr };
  };

  // What `new` runs: the class's own fields and constructor, and all of what it extends. Its methods, and fields that
  // hold a function, are symbols of their own that whoever calls them refers to.
  const factsForClass = (id, cls) => {
    const at = start(cls);
    const all = () => {
      const keys = [];
      const args = [];
      for (const m of cls.members) {
        const quiet = ts.isMethodDeclaration(m) || ts.isAccessor(m) || ts.isIndexSignatureDeclaration(m) ||
          ts.isSemicolonClassElement(m) || hasModifier(m, ts.SyntaxKind.StaticKeyword) ||
          (ts.isPropertyDeclaration(m) && (!m.initializer || isFn(skip(m.initializer)))) ||
          (ts.isConstructorDeclaration(m) && !m.body);
        if (quiet) continue;
        const info = h.declToSymbolId(m);
        keys.push(info ? info.id.split("#")[1] : "?");
        args.push(info ? e("ref", info.id) : opaque(m, at, "part of a class"));
      }
      const base = heritageOf(cls);
      const decorators = (cls.modifiers ?? []).filter((m) => ts.isDecorator(m)).map((m) => opaque(m, at, "a decorator"));
      return ext("op:class", e("obj", "", args, keys), ...(base ? [read(base, at)] : []), ...decorators);
    };
    const expr = within_budget(MAX_FACT_NODES, all, () => opaque(cls, at, "too large to read"));
    return [{ owner_id: id, output: "value", expr }];
  };

  // The module-level node around a reference, whose locals its arguments may use.
  const rootAround = (node) => {
    let root = sf;
    for (let cur = node; cur && !ts.isSourceFile(cur); cur = cur.parent) if (isFn(cur)) root = cur;
    return root;
  };
  const functionsAround = (node, root) => {
    const fns = [];
    for (let cur = node.parent; cur && cur !== root; cur = cur.parent) if (isFn(cur)) fns.unshift(cur);
    return fns;
  };

  const argsOf = (node, params) => {
    const root = rootAround(node);
    const at = { ...start(root), fns: functionsAround(node, root) };
    return within_budget(MAX_ARG_NODES, () => {
      const bound = byPosition([...(node.arguments ?? [])], params, at, passed);
      return bound && bound.keys.map((k, i) => [k, bound.values[i]]);
    }, () => {
      const bound = byPosition([...(node.arguments ?? [])], params, at,
        (a) => opaque(a, at, "too large to read"));
      return bound && bound.keys.map((k, i) => [k, bound.values[i]]);
    });
  };

  // Dotted paths read from a value, or null as soon as it goes anywhere they can't all be seen.
  const usesOf = (node) => {
    const paths = follow(node, [], 0);
    if (paths === null) return null;
    const found = [...new Set(paths)].sort();
    return found.filter((p) => !found.some((q) => p.startsWith(`${q}.`)));
  };
  const follow = (start_, path, depth) => {
    if (depth > 20) return null;
    let node = start_;
    let parent = node.parent;
    while (parent && (ts.isParenthesizedExpression(parent) || ts.isAwaitExpression(parent) || ts.isAsExpression(parent) ||
      ts.isNonNullExpression(parent) || ts.isSatisfiesExpression?.(parent))) {
      node = parent;
      parent = node.parent;
    }
    const here = path.length ? [path.join(".")] : null;
    if (!parent) return here;
    if (ts.isExpressionStatement(parent)) return here ?? [];
    if (ts.isPropertyAccessExpression(parent) && parent.expression === node) {
      const called = ts.isCallExpression(parent.parent) && parent.parent.expression === parent;
      return called || parent.name.text.includes(".") ? here : follow(parent, [...path, parent.name.text], depth + 1);
    }
    if (ts.isVariableDeclaration(parent) && parent.initializer === node) return bound(parent.name, path, depth);
    return here;
  };
  const bound = (name, path, depth) => {
    if (ts.isIdentifier(name)) {
      const sym = checker.getSymbolAtLocation(name);
      // Other files may use a name declared outside any function.
      if (!sym || h.symbolToId(sym) || rootAround(name) === sf) return path.length ? [path.join(".")] : null;
      const { uses, written } = usageOf(rootAround(name));
      if (written.has(sym)) return path.length ? [path.join(".")] : null;
      const out = [];
      for (const use of uses.get(sym) ?? []) {
        if (use === name) continue;
        const got = follow(use, path, depth + 1);
        if (got === null) return null;
        out.push(...got);
      }
      return out;
    }
    if (ts.isArrayBindingPattern(name)) {
      const out = [];
      for (const [i, el] of name.elements.entries()) {
        if (!ts.isBindingElement(el)) continue;
        if (el.dotDotDotToken) return path.length ? [path.join(".")] : null;
        const got = bound(el.name, [...path, String(i)], depth + 1);
        if (got === null) return null;
        out.push(...got);
      }
      return out;
    }
    const out = [];
    for (const el of name.elements) {
      const key = el.dotDotDotToken ? null : propertyName(el.propertyName ?? el.name);
      if (key === null || key.includes(".")) return path.length ? [path.join(".")] : null;
      const got = bound(el.name, [...path, key], depth + 1);
      if (got === null) return null;
      out.push(...got);
    }
    return out;
  };

  // Whether a name is (part of) a JSX element's, `<Box>` or `<Ui.Box>`: rendering a component reads no value.
  const isRendered = (node) => {
    let tag = node;
    while (ts.isPropertyAccessExpression(tag.parent)) tag = tag.parent;
    return tag.parent.tagName === tag;
  };

  // The in-repo constant an identifier reads by name, or null when it isn't one or another reference covers it.
  const constantRead = (node) => {
    const p = node.parent;
    if (!p || ts.isTypeNode(p) || ts.isImportSpecifier(p) || ts.isImportClause(p) || ts.isExportSpecifier(p) ||
      ts.isNamespaceImport(p) || ts.isExportAssignment(p) || ts.isQualifiedName(p) || ts.isJsxAttribute(p) ||
      ts.isExpressionWithTypeArguments(p)) return null;
    if (p.name === node && !ts.isShorthandPropertyAssignment(p)) return null; // it declares or names something
    if (p.propertyName === node) return null;
    if (isRendered(node)) return null;
    if ((ts.isPropertyAccessExpression(p) || ts.isElementAccessExpression(p)) && p.expression === node) {
      const name = ts.isPropertyAccessExpression(p) ? p.name : p.argumentExpression;
      const member = inRepoId(checker.getSymbolAtLocation(name));
      const own = inRepoId(symbolAt(node));
      if (member && own && member.id.startsWith(`${own.id}.`)) return null; // the member has its own reference
    }
    const info = inRepoId(symbolAt(node));
    if (!info || !ts.isVariableDeclaration(info.decl) || !info.decl.initializer) return null;
    const init = skip(info.decl.initializer);
    if (ts.isArrowFunction(init) || ts.isFunctionExpression(init)) return null;
    return info;
  };

  return { files, factsForSymbol, factsForVariable, factsForClass, enumFact, argsOf, usesOf, constantRead, isRendered };
}
