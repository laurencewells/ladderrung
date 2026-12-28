import crypto from "node:crypto";
import { createRequire } from "node:module";
import path from "node:path";
import readline from "node:readline";

import { createValueReader } from "./ts_values.mjs";

const require = createRequire(import.meta.url);

let ts = null;
let tsLibDir = "";
let service = null;
let registry = null;
let repoRootPosix = "";
let repoRootKey = "";
let tsconfigPosix = null;
let compilerOptions = null;
let parsedExcludeDirs = [];
let projectVersion = 1;

/** @type {Map<string, {absPath: string, relPath: string, text: string, version: number}>} */
const virtualFiles = new Map();

function toPosix(p) {
  return p.replace(/\\/g, "/");
}

function canonKey(absPath) {
  const normalized = toPosix(path.resolve(absPath)).replace(/\/+$/, "");
  if (ts && !ts.sys.useCaseSensitiveFileNames) {
    return normalized.toLowerCase();
  }
  return process.platform === "win32" ? normalized.toLowerCase() : normalized;
}

function relToAbs(relPosix) {
  const cleaned = toPosix(relPosix).replace(/^\/+/, "");
  return toPosix(path.resolve(repoRootPosix, cleaned));
}

function absToRel(absPath) {
  if (!isInsideRepoRoot(absPath)) return null;
  return toPosix(path.relative(repoRootPosix, toPosix(absPath)));
}

function isInsideRepoRoot(absPath) {
  const key = canonKey(absPath);
  return key === repoRootKey || key.startsWith(repoRootKey + "/");
}

function isNodeModulesPath(absPath) {
  const norm = toPosix(absPath).toLowerCase();
  return norm.includes("/node_modules/") || norm.endsWith("/node_modules");
}

function isRepoVirtualPath(absPath) {
  return isInsideRepoRoot(absPath) && !isNodeModulesPath(absPath);
}

function isSourceOrDeclPath(relPath) {
  return /\.(?:[cm]?[tj]sx?)$/i.test(relPath);
}

function isDeclarationPath(relPath) {
  return /\.d\.(?:[cm]?ts)$/i.test(relPath);
}

function isTestFilePath(relPath) {
  const parts = relPath.split("/");
  if (parts.some((p) => p === "__tests__" || p === "__mocks__")) return true;
  return /\.(?:test|spec)\.[cm]?[tj]sx?$/i.test(relPath);
}

function sha256Text(text) {
  return "sha256:" + crypto.createHash("sha256").update(text, "utf8").digest("hex");
}

function truncateDetail(text, maxLen = 160) {
  const single = text.replace(/\s+/g, " ").trim();
  if (single.length <= maxLen) return single;
  return single.slice(0, maxLen - 3) + "...";
}

function readVirtualOrDisk(fileName) {
  const key = canonKey(fileName);
  const entry = virtualFiles.get(key);
  if (entry !== undefined) {
    return entry.text;
  }
  if (isRepoVirtualPath(fileName)) {
    return undefined;
  }
  return ts.sys.readFile(fileName);
}

function fileExistsVirtualOrDisk(fileName) {
  const key = canonKey(fileName);
  if (virtualFiles.has(key)) {
    return true;
  }
  if (isRepoVirtualPath(fileName)) {
    return false;
  }
  return ts.sys.fileExists(fileName);
}

function directoryExistsVirtualOrDisk(dirName) {
  if (isRepoVirtualPath(dirName)) {
    const dirKey = canonKey(dirName);
    if (dirKey === repoRootKey) return true;
    const prefix = dirKey + "/";
    for (const k of virtualFiles.keys()) {
      if (k.startsWith(prefix)) return true;
    }
    return false;
  }
  return ts.sys.directoryExists(dirName);
}

function getDirectoriesVirtualOrDisk(dirName) {
  if (isRepoVirtualPath(dirName)) {
    const dirKey = canonKey(dirName);
    const prefix = dirKey + "/";
    const dirs = new Set();
    for (const entry of virtualFiles.values()) {
      const k = canonKey(entry.absPath);
      if (k.startsWith(prefix)) {
        const rest = entry.absPath.slice(dirKey.length + 1);
        const slash = rest.indexOf("/");
        if (slash > 0) {
          dirs.add(rest.slice(0, slash));
        }
      }
    }
    return Array.from(dirs).sort();
  }
  return ts.sys.getDirectories(dirName);
}

function readDirectoryVirtual(rootDir, extensions, excludes, includes, depth) {
  const allPaths = Array.from(virtualFiles.values()).map((e) => e.absPath);
  return ts.matchFiles(
    toPosix(rootDir),
    extensions,
    excludes,
    includes,
    ts.sys.useCaseSensitiveFileNames,
    repoRootPosix,
    depth,
    (dirPath) => {
      const dirKey = canonKey(dirPath);
      const prefix = dirKey + "/";
      const files = [];
      const directories = new Set();
      for (const absPath of allPaths) {
        const k = canonKey(absPath);
        if (!k.startsWith(prefix)) continue;
        const rest = absPath.slice(dirKey.length + 1);
        const slash = rest.indexOf("/");
        if (slash === -1) {
          files.push(rest);
        } else {
          directories.add(rest.slice(0, slash));
        }
      }
      return {
        files: files.sort(),
        directories: Array.from(directories).sort(),
      };
    },
    (filePath) => toPosix(filePath),
  );
}

function applySafeCompilerDefaults(opts) {
  const merged = { ...opts };
  if (merged.target === undefined) merged.target = ts.ScriptTarget.ESNext;
  if (merged.module === undefined) merged.module = ts.ModuleKind.ESNext;
  if (merged.moduleResolution === undefined) {
    merged.moduleResolution =
      ts.ModuleResolutionKind.Bundler ??
      ts.ModuleResolutionKind.NodeNext ??
      ts.ModuleResolutionKind.NodeJs;
  }
  if (merged.jsx === undefined) merged.jsx = ts.JsxEmit.Preserve;
  if (merged.allowJs === undefined) merged.allowJs = true;
  if (merged.esModuleInterop === undefined) merged.esModuleInterop = true;
  if (merged.allowSyntheticDefaultImports === undefined) {
    merged.allowSyntheticDefaultImports = true;
  }
  merged.noEmit = true;
  merged.skipLibCheck = true;
  return merged;
}

function loadCompilerOptions() {
  if (!tsconfigPosix) {
    parsedExcludeDirs = [];
    return applySafeCompilerDefaults({});
  }
  const absConfig = relToAbs(tsconfigPosix);
  const readResult = ts.readConfigFile(absConfig, readVirtualOrDisk);
  if (readResult.error || !readResult.config) {
    parsedExcludeDirs = [];
    return applySafeCompilerDefaults({});
  }
  const parseHost = {
    useCaseSensitiveFileNames: ts.sys.useCaseSensitiveFileNames,
    readDirectory: readDirectoryVirtual,
    fileExists: fileExistsVirtualOrDisk,
    readFile: readVirtualOrDisk,
  };
  const parsed = ts.parseJsonConfigFileContent(
    readResult.config,
    parseHost,
    toPosix(path.dirname(absConfig)),
    undefined,
    absConfig,
  );
  parsedExcludeDirs = Array.isArray(readResult.config.exclude)
    ? readResult.config.exclude.map((x) => String(x))
    : [];
  return applySafeCompilerDefaults(parsed.options ?? {});
}

function initWorker(req) {
  const resolvedEntry = require.resolve(req.tsLibPath);
  ts = require(resolvedEntry);
  tsLibDir = toPosix(path.dirname(resolvedEntry));
  repoRootPosix = toPosix(path.resolve(req.repoRoot)).replace(/\/+$/, "");
  repoRootKey = canonKey(repoRootPosix);
  tsconfigPosix = req.tsconfigPath ? toPosix(req.tsconfigPath) : null;

  virtualFiles.clear();
  projectVersion = 1;
  for (const [relPath, text] of Object.entries(req.files ?? {})) {
    if (typeof text !== "string") continue;
    const posixRel = toPosix(relPath);
    const absPath = relToAbs(posixRel);
    virtualFiles.set(canonKey(absPath), {
      absPath,
      relPath: posixRel,
      text,
      version: 1,
    });
  }

  compilerOptions = loadCompilerOptions();

  const host = {
    getCompilationSettings: () => compilerOptions,
    getProjectVersion: () => String(projectVersion),
    getScriptFileNames: () => {
      const out = [];
      for (const entry of virtualFiles.values()) {
        if (isSourceOrDeclPath(entry.relPath) && !isNodeModulesPath(entry.absPath)) {
          out.push(entry.absPath);
        }
      }
      return out.sort();
    },
    getScriptVersion: (fileName) => {
      const entry = virtualFiles.get(canonKey(fileName));
      return entry ? String(entry.version) : "0";
    },
    getScriptSnapshot: (fileName) => {
      const text = readVirtualOrDisk(fileName);
      if (text === undefined) return undefined;
      return ts.ScriptSnapshot.fromString(text);
    },
    getCurrentDirectory: () => repoRootPosix,
    getDefaultLibFileName: (options) =>
      toPosix(path.join(tsLibDir, ts.getDefaultLibFileName(options))),
    fileExists: fileExistsVirtualOrDisk,
    readFile: readVirtualOrDisk,
    directoryExists: directoryExistsVirtualOrDisk,
    getDirectories: getDirectoriesVirtualOrDisk,
    readDirectory: readDirectoryVirtual,
    useCaseSensitiveFileNames: () => ts.sys.useCaseSensitiveFileNames,
  };

  if (service) {
    try {
      service.dispose();
    } catch {
      // ignore dispose errors
    }
  }
  registry = ts.createDocumentRegistry(ts.sys.useCaseSensitiveFileNames, repoRootPosix);
  service = ts.createLanguageService(host, registry);

  return { id: req.id, ok: true, tsVersion: ts.version };
}

function updateVirtualFiles(filesPatch) {
  let changed = false;
  for (const [relPath, content] of Object.entries(filesPatch ?? {})) {
    const posixRel = toPosix(relPath);
    const absPath = relToAbs(posixRel);
    const key = canonKey(absPath);
    const existing = virtualFiles.get(key);
    if (content === null || content === undefined) {
      if (existing) {
        virtualFiles.delete(key);
        changed = true;
      }
    } else if (!existing) {
      virtualFiles.set(key, {
        absPath,
        relPath: posixRel,
        text: content,
        version: 1,
      });
      changed = true;
    } else if (existing.text !== content) {
      existing.text = content;
      existing.version += 1;
      changed = true;
    }
  }
  if (changed) {
    projectVersion += 1;
  }
}

function unwrapParens(node) {
  let cur = node;
  while (cur && ts.isParenthesizedExpression(cur)) {
    cur = cur.expression;
  }
  return cur;
}

function unwrapTypeAndParens(node) {
  let cur = node;
  while (
    cur &&
    (ts.isParenthesizedExpression(cur) ||
      ts.isAsExpression(cur) ||
      ts.isTypeAssertionExpression(cur) ||
      ts.isSatisfiesExpression?.(cur) ||
      ts.isNonNullExpression(cur))
  ) {
    cur = cur.expression;
  }
  return cur;
}

function isExplicitAny(t) {
  return Boolean(t && (t.flags & ts.TypeFlags.Any) !== 0 && t.intrinsicName !== "error");
}

function isAnyOrError(t) {
  return Boolean(t && (t.flags & ts.TypeFlags.Any) !== 0);
}

function resolveSymbol(sym, checker) {
  if (!sym) return undefined;
  if (sym.flags & ts.SymbolFlags.Alias) {
    try {
      const aliased = checker.getAliasedSymbol(sym);
      if (aliased && aliased.escapedName !== "unknown") {
        return aliased;
      }
      return undefined;
    } catch {
      return undefined;
    }
  }
  return sym;
}

function hasValidDecl(sym) {
  if (!sym) return false;
  if (sym.escapedName === "unknown") return false;
  return Boolean((sym.declarations && sym.declarations.length > 0) || sym.valueDeclaration);
}

// Source file -> its path in the repository, or null. Emptied for each request, when files may have come or gone.
let relPaths = new WeakMap();

function getRelPathForSourceFile(sf) {
  if (!sf) return null;
  let rel = relPaths.get(sf);
  if (rel === undefined) relPaths.set(sf, (rel = findRelPath(sf)));
  return rel;
}

function findRelPath(sf) {
  const entry = virtualFiles.get(canonKey(sf.fileName));
  if (!entry) return null;
  if (sf.isDeclarationFile || isDeclarationPath(entry.relPath) || isNodeModulesPath(entry.absPath)) {
    return null;
  }
  return entry.relPath;
}

function getPropNameText(nameNode, sf) {
  if (!nameNode) return null;
  if (ts.isIdentifier(nameNode) || ts.isPrivateIdentifier(nameNode)) return nameNode.text;
  if (ts.isStringLiteral(nameNode) || ts.isNumericLiteral(nameNode)) return nameNode.text;
  return nameNode.getText(sf).replace(/\s+/g, " ").trim();
}

function getDeclQualName(decl) {
  if (!decl) return null;
  const sf = decl.getSourceFile();
  if (!sf) return null;

  if (ts.isFunctionDeclaration(decl)) {
    if (decl.parent && !ts.isSourceFile(decl.parent) && !ts.isModuleBlock(decl.parent)) {
      return null;
    }
    return decl.name ? decl.name.text : "default";
  }
  if (ts.isClassDeclaration(decl)) {
    if (decl.parent && !ts.isSourceFile(decl.parent) && !ts.isModuleBlock(decl.parent)) {
      return null;
    }
    return decl.name ? decl.name.text : "default";
  }
  if (ts.isInterfaceDeclaration(decl) || ts.isTypeAliasDeclaration(decl) || ts.isEnumDeclaration(decl)) {
    if (decl.parent && !ts.isSourceFile(decl.parent) && !ts.isModuleBlock(decl.parent)) {
      return null;
    }
    return decl.name.text;
  }
  if (ts.isVariableDeclaration(decl)) {
    const varList = decl.parent;
    const varStmt = varList?.parent;
    if (!varStmt || !ts.isVariableStatement(varStmt)) return null;
    if (varStmt.parent && !ts.isSourceFile(varStmt.parent) && !ts.isModuleBlock(varStmt.parent)) {
      return null;
    }
    return ts.isIdentifier(decl.name) ? decl.name.text : null;
  }
  if (ts.isConstructorDeclaration(decl)) {
    const cls = decl.parent;
    if (cls && ts.isClassLike(cls)) {
      const clsName = cls.name ? cls.name.text : "default";
      return `${clsName}.constructor`;
    }
    return null;
  }
  if (
    ts.isMethodDeclaration(decl) ||
    ts.isMethodSignature(decl) ||
    ts.isGetAccessorDeclaration(decl) ||
    ts.isSetAccessorDeclaration(decl) ||
    ts.isPropertyDeclaration(decl) ||
    ts.isPropertySignature(decl) ||
    ts.isEnumMember(decl) ||
    ts.isPropertyAssignment(decl) ||
    ts.isShorthandPropertyAssignment(decl)
  ) {
    const propName = getPropNameText(decl.name, sf);
    if (!propName) return null;
    const parent = decl.parent;
    if (!parent) return null;
    if (ts.isClassLike(parent) || ts.isInterfaceDeclaration(parent) || ts.isEnumDeclaration(parent)) {
      const ownerName = parent.name ? parent.name.text : "default";
      return `${ownerName}.${propName}`;
    }
    if (ts.isTypeLiteralNode(parent)) {
      const owner = aliasOwnerOfTypeLiteral(parent);
      if (owner) return `${owner}.${propName}`;
    }
    if (ts.isObjectLiteralExpression(parent)) return objectMemberQualName(decl, sf);
    return null;
  }
  return null;
}

// Wrappers between an object literal and what holds it: `{...} as const`, `satisfies T`, `<T>{...}`, parentheses.
function isObjectWrapper(node) {
  return (
    ts.isParenthesizedExpression(node) ||
    ts.isAsExpression(node) ||
    ts.isTypeAssertionExpression(node) ||
    (typeof ts.isSatisfiesExpression === "function" && ts.isSatisfiesExpression(node))
  );
}

function unwrapObjectWrappers(node) {
  let cur = node;
  while (cur && isObjectWrapper(cur)) cur = cur.expression;
  return cur;
}

const MAX_OBJECT_MEMBER_DEPTH = 8;
const MAX_OBJECT_MEMBERS = 2000;

// Members of one root object literal, counted to MAX_OBJECT_MEMBER_DEPTH. The cap is all or nothing: an object over
// it has no member ids and no member symbols, so a call into it is an `unresolved_ref` uncertainty, never a
// reference to an id that is no symbol (which a positional budget would give). A commit crossing the cap removes (or
// adds) every member symbol at once; the merged-tree type check downgrades the resulting meetings when it compiles.
const _objectMemberCounts = new WeakMap();
function countObjectMembers(lit, depth = 1) {
  let n = 0;
  for (const prop of lit.properties) {
    n += 1;
    const inner = ts.isPropertyAssignment(prop) ? unwrapObjectWrappers(prop.initializer) : null;
    if (inner && ts.isObjectLiteralExpression(inner) && depth < MAX_OBJECT_MEMBER_DEPTH) {
      n += countObjectMembers(inner, depth + 1);
    }
    if (n > MAX_OBJECT_MEMBERS) return n;
  }
  return n;
}
function rootObjectWithinCap(varDecl) {
  if (_objectMemberCounts.has(varDecl)) return _objectMemberCounts.get(varDecl);
  const lit = varDecl.initializer ? unwrapObjectWrappers(varDecl.initializer) : null;
  const ok = Boolean(lit && ts.isObjectLiteralExpression(lit) && countObjectMembers(lit) <= MAX_OBJECT_MEMBERS);
  _objectMemberCounts.set(varDecl, ok);
  return ok;
}

// `paths.app.users.getHref` for a member (property, shorthand, method or accessor) of an object literal that sits,
// through nested property assignments, in a module-level variable's initializer; null anywhere else (an object
// literal passed to a call, returned from a function, or nested deeper than MAX_OBJECT_MEMBER_DEPTH).
function objectMemberQualName(decl, sf) {
  const names = [];
  let member = decl;
  for (let depth = 0; depth < MAX_OBJECT_MEMBER_DEPTH; depth++) {
    const name = member.name ? getPropNameText(member.name, sf) : null;
    if (!name) return null;
    names.unshift(name);
    const lit = member.parent;
    if (!lit || !ts.isObjectLiteralExpression(lit)) return null;
    let up = lit.parent;
    while (up && isObjectWrapper(up)) up = up.parent;
    if (up && ts.isPropertyAssignment(up) && up.parent && ts.isObjectLiteralExpression(up.parent)) {
      member = up;
      continue;
    }
    if (up && ts.isVariableDeclaration(up) && ts.isIdentifier(up.name)) {
      const varStmt = up.parent?.parent;
      // top-level only: `extractSymbols` walks the file's statements, so a namespace's object has no member symbols
      // (and no namespace prefix): its calls are `unresolved_ref`, not references to ids that are no symbol
      if (varStmt && ts.isVariableStatement(varStmt) && ts.isSourceFile(varStmt.parent) && rootObjectWithinCap(up)) {
        return `${up.name.text}.${names.join(".")}`;
      }
    }
    return null;
  }
  return null;
}

// A resolved callee declared in repository code but with no symbol id (a member of an object literal passed to a
// call, say). Locals are not reported: they are part of the enclosing symbol, not a fact between branches. Only
// value declarations count, so a call through a function type (a parameter's type) is not one.
function inRepoUnnamedCallee(sym, sig) {
  const d = sig?.declaration ?? sym?.valueDeclaration ?? sym?.declarations?.[0];
  if (!d) return null;
  if (
    !(
      ts.isArrowFunction(d) ||
      ts.isFunctionExpression(d) ||
      ts.isFunctionDeclaration(d) ||
      ts.isMethodDeclaration(d) ||
      ts.isGetAccessorDeclaration(d) ||
      ts.isSetAccessorDeclaration(d) ||
      ts.isPropertyAssignment(d) ||
      ts.isShorthandPropertyAssignment(d)
    )
  ) {
    return null;
  }
  const relPath = getRelPathForSourceFile(d.getSourceFile());
  if (!relPath || isDeclarationPath(relPath)) return null;
  for (let cur = d.parent; cur && !ts.isSourceFile(cur); cur = cur.parent) {
    if (ts.isFunctionLike(cur) && !ts.isFunctionTypeNode(cur)) return null;  // a local of some function
  }
  const name = d.name && ts.isIdentifier(d.name) ? d.name.text : sym?.name ?? "(anonymous)";
  return { relPath, name };
}

// A type literal "belongs" to a type alias when the alias's right-hand side reaches it through intersections,
// parentheses or type arguments (`type User = Entity<{ role: ... }>`). Unions are not descended: their members
// are alternatives, not one shape. Returns the alias name or null.
function aliasOwnerOfTypeLiteral(lit) {
  let cur = lit;
  while (cur.parent) {
    const p = cur.parent;
    if (ts.isTypeAliasDeclaration(p)) return p.type === cur ? p.name.text : null;
    if (ts.isIntersectionTypeNode(p) || ts.isParenthesizedTypeNode(p)) {
      cur = p;
      continue;
    }
    if (ts.isTypeReferenceNode(p) && p.typeArguments && p.typeArguments.includes(cur)) {
      cur = p;
      continue;
    }
    return null;
  }
  return null;
}

function collectOwnedTypeLiterals(typeNode, out = []) {
  if (!typeNode) return out;
  if (ts.isTypeLiteralNode(typeNode)) {
    out.push(typeNode);
  } else if (ts.isIntersectionTypeNode(typeNode)) {
    for (const sub of typeNode.types) collectOwnedTypeLiterals(sub, out);
  } else if (ts.isParenthesizedTypeNode(typeNode)) {
    collectOwnedTypeLiterals(typeNode.type, out);
  } else if (ts.isTypeReferenceNode(typeNode) && typeNode.typeArguments) {
    for (const arg of typeNode.typeArguments) collectOwnedTypeLiterals(arg, out);
  }
  return out;
}

function declToSymbolId(decl) {
  if (!decl) return null;
  const sf = decl.getSourceFile();
  const relPath = getRelPathForSourceFile(sf);
  if (!relPath) return null;
  const qual = getDeclQualName(decl);
  if (!qual) return null;
  return { id: `ts:${relPath}#${qual}`, relPath, qual, decl };
}

function symbolToId(sym) {
  if (!sym || !sym.declarations || sym.declarations.length === 0) return null;
  for (const decl of sym.declarations) {
    const info = declToSymbolId(decl);
    if (info) return info;
  }
  return null;
}

function makeSpan(node, sf, relPath) {
  const start = sf.getLineAndCharacterOfPosition(node.getStart(sf));
  const end = sf.getLineAndCharacterOfPosition(node.getEnd());
  return {
    file: relPath,
    line: start.line + 1,
    col: start.character + 1,
    end_line: end.line + 1,
    end_col: end.character + 1,
  };
}

function getStartLineCol(node, sf) {
  const start = sf.getLineAndCharacterOfPosition(node.getStart(sf));
  return [start.line + 1, start.character + 1];
}

function makePrinter() {
  return ts.createPrinter({
    removeComments: true,
    newLine: ts.NewLineKind.LineFeed,
  });
}

function canonicalNodeText(node, sf, printer) {
  try {
    return printer
      .printNode(ts.EmitHint.Unspecified, node, sf)
      .replace(/\r\n/g, "\n")
      .trim();
  } catch {
    return node.getText(sf).replace(/\r\n/g, "\n").trim();
  }
}

function collectExportsMap(sf, checker) {
  const byDecl = new Map();
  const addExport = (decl, name) => {
    if (!decl) return;
    let set = byDecl.get(decl);
    if (!set) {
      set = new Set();
      byDecl.set(decl, set);
    }
    set.add(name);
  };

  for (const stmt of sf.statements) {
    const modFlags = ts.getCombinedModifierFlags(stmt);
    if (modFlags & ts.ModifierFlags.Export) {
      if (modFlags & ts.ModifierFlags.Default) {
        addExport(stmt, "default");
      } else if (ts.isVariableStatement(stmt)) {
        for (const decl of stmt.declarationList.declarations) {
          if (ts.isIdentifier(decl.name)) {
            addExport(decl, decl.name.text);
          }
        }
      } else if (stmt.name && ts.isIdentifier(stmt.name)) {
        addExport(stmt, stmt.name.text);
      }
    }

    if (ts.isExportDeclaration(stmt) && !stmt.moduleSpecifier && stmt.exportClause) {
      if (ts.isNamedExports(stmt.exportClause)) {
        for (const spec of stmt.exportClause.elements) {
          const targetNode = spec.propertyName ?? spec.name;
          const sym = resolveSymbol(checker.getSymbolAtLocation(targetNode), checker);
          if (sym && sym.declarations) {
            for (const d of sym.declarations) {
              if (d.getSourceFile() === sf) {
                addExport(d, spec.name.text);
              }
            }
          }
        }
      }
    }

    if (ts.isExportAssignment(stmt) && !stmt.isExportEquals) {
      const sym = resolveSymbol(checker.getSymbolAtLocation(stmt.expression), checker);
      if (sym && sym.declarations) {
        for (const d of sym.declarations) {
          if (d.getSourceFile() === sf) {
            addExport(d, "default");
          }
        }
      }
    }
  }

  return byDecl;
}

// Parameters are keyed by name when they are identifiers and by position when they are binding patterns, so a
// destructured parameter's shape (`{ page }` vs `{ page, limit }`) never moves its key.
function paramKeyOf(param, index) {
  return ts.isIdentifier(param.name) ? param.name.text : `#${index}`;
}

// Optional and defaulted parameters can be omitted by a caller, so they are tracked by `defaults`, not by the
// signature: adding one is a default change for callers that omit it, never an interface change.
function isDefaultableParam(param) {
  return !param.dotDotDotToken && Boolean(param.initializer || param.questionToken);
}

function extractFunctionDetails(fnNode, sf, checker, printer) {
  const defaults = [];
  const sigParts = [];
  const sig = checker.getSignatureFromDeclaration(fnNode);

  fnNode.parameters.forEach((param, index) => {
    const pKey = paramKeyOf(param, index);
    const pSym = checker.getSymbolAtLocation(param.name);
    const pTypeObj = pSym
      ? checker.getTypeOfSymbolAtLocation(pSym, param)
      : checker.getTypeAtLocation(param);
    const pTypeStr = checker
      .typeToString(pTypeObj, fnNode, ts.TypeFormatFlags.NoTruncation)
      .replace(/\s+/g, " ")
      .trim();

    if (param.initializer) {
      defaults.push([pKey, canonicalNodeText(param.initializer, sf, printer)]);
    } else if (isDefaultableParam(param)) {
      defaults.push([pKey, `?${pTypeStr}`]);
    }

    if (param.dotDotDotToken) {
      sigParts.push(`...${pTypeStr}`);
    } else if (!isDefaultableParam(param)) {
      sigParts.push(pTypeStr);
    }
  });

  defaults.sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));

  let typeParamsPrefix = "";
  if (fnNode.typeParameters && fnNode.typeParameters.length > 0) {
    const tps = fnNode.typeParameters.map((tp) =>
      canonicalNodeText(tp, sf, printer).replace(/\s+/g, " "),
    );
    typeParamsPrefix = `<${tps.join(", ")}>`;
  }

  let retStr = "unknown";
  if (sig) {
    retStr = checker
      .typeToString(sig.getReturnType(), fnNode, ts.TypeFormatFlags.NoTruncation)
      .replace(/\s+/g, " ")
      .trim();
  } else if (fnNode.type) {
    retStr = canonicalNodeText(fnNode.type, sf, printer).replace(/\s+/g, " ");
  }

  const signature = `${typeParamsPrefix}(${sigParts.join(", ")}) => ${retStr}`;
  const bodyText = fnNode.body ? canonicalNodeText(fnNode.body, sf, printer) : "";
  const bodyHash = sha256Text(bodyText);
  const positional = fnNode.parameters
    .map((param, index) => (param.dotDotDotToken ? null : paramKeyOf(param, index)))
    .filter((key) => key !== null);

  return { signature, defaults, body_hash: bodyHash, positional };
}

function typeParamsText(node, sf, printer) {
  if (!node.typeParameters || node.typeParameters.length === 0) return "";
  const tps = node.typeParameters.map((tp) => canonicalNodeText(tp, sf, printer).replace(/\s+/g, " "));
  return `<${tps.join(", ")}>`;
}

// Parent signature of an object type: kind, type parameters, heritage, the sorted set of *required* member names
// and any index or call signatures. Member types are not included (they are member symbols of their own), so
// retyping one member leaves the parent alone, and adding an optional member does too. Adding or removing a
// required member changes the required set, which breaks object literals of the type.
function memberShapeSignature(keyword, tps, heritage, declared, structural, checker) {
  const required = checker
    .getPropertiesOfType(declared)
    .filter((p) => (p.flags & ts.SymbolFlags.Optional) === 0)
    .map((p) => p.name)
    .sort();
  const parts = [`${keyword}${tps}`, heritage, `requires{${required.join(",")}}`];
  if (structural.length > 0) parts.push(`structural{${structural.join("; ")}}`);
  return parts.filter(Boolean).join(" ");
}

// An alias gets a member-shaped parent signature only when it is an object type with members. Unions, primitives,
// arrays, tuples and functions keep their full canonical text, because their shape is not a member list.
function isObjectShapeType(t, checker) {
  if (!t || t.isUnion()) return false;
  if (!((t.flags & ts.TypeFlags.Object) !== 0 || t.isIntersection())) return false;
  if (checker.isArrayType(t) || checker.isTupleType(t)) return false;
  if (t.getCallSignatures().length > 0 || t.getConstructSignatures().length > 0) return false;
  return checker.getPropertiesOfType(t).length > 0;
}

function structuralMemberTexts(members, sf, printer) {
  return members
    .filter(
      (m) =>
        ts.isIndexSignatureDeclaration(m) ||
        ts.isCallSignatureDeclaration(m) ||
        ts.isConstructSignatureDeclaration(m),
    )
    .map((m) => canonicalNodeText(m, sf, printer).replace(/\s+/g, " "));
}

function extractSymbols(sf, relPath, checker, printer, exportsByDecl) {
  const symbols = [];
  const seenIds = new Set();

  const pushSym = (sym) => {
    if (seenIds.has(sym.id)) return;
    seenIds.add(sym.id);
    symbols.push(sym);
  };

  const exportsFor = (decl) => {
    const set = exportsByDecl.get(decl);
    return set ? Array.from(set).sort() : [];
  };

  const extractClassMembers = (clsNode, clsName) => {
    for (const member of clsNode.members) {
      if (ts.isConstructorDeclaration(member)) {
        if (!member.body) continue;
        const details = extractFunctionDetails(member, sf, checker, printer);
        pushSym({
          id: `ts:${relPath}#${clsName}.constructor`,
          kind: "method",
          name: "constructor",
          span: makeSpan(member, sf, relPath),
          signature: details.signature,
          defaults: details.defaults,
          positional: details.positional,
          body_hash: details.body_hash,
          exports: [],
        });
      } else if (
        ts.isMethodDeclaration(member) ||
        ts.isGetAccessorDeclaration(member) ||
        ts.isSetAccessorDeclaration(member)
      ) {
        if (!member.body) continue;
        const propName = getPropNameText(member.name, sf);
        if (!propName) continue;
        const details = extractFunctionDetails(member, sf, checker, printer);
        pushSym({
          id: `ts:${relPath}#${clsName}.${propName}`,
          kind: "method",
          name: propName,
          span: makeSpan(member, sf, relPath),
          signature: details.signature,
          defaults: details.defaults,
          positional: details.positional,
          body_hash: details.body_hash,
          exports: [],
        });
      } else if (ts.isPropertyDeclaration(member)) {
        const propName = getPropNameText(member.name, sf);
        if (!propName) continue;
        const init = member.initializer ? unwrapParens(member.initializer) : null;
        if (init && (ts.isArrowFunction(init) || ts.isFunctionExpression(init))) {
          const details = extractFunctionDetails(init, sf, checker, printer);
          pushSym({
            id: `ts:${relPath}#${clsName}.${propName}`,
            kind: "method",
            name: propName,
            span: makeSpan(member, sf, relPath),
            signature: details.signature,
            defaults: details.defaults,
            positional: details.positional,
            body_hash: details.body_hash,
            exports: [],
          });
        } else {
          const t = checker.getTypeAtLocation(member);
          const typeStr = checker
            .typeToString(t, member, ts.TypeFormatFlags.NoTruncation)
            .replace(/\s+/g, " ")
            .trim();
          const opt = member.questionToken ? "?" : "";
          pushSym({
            id: `ts:${relPath}#${clsName}.${propName}`,
            kind: "field",
            name: propName,
            span: makeSpan(member, sf, relPath),
            signature: `${propName}${opt}: ${typeStr}`,
            defaults: [],
            body_hash: sha256Text(canonicalNodeText(member, sf, printer)),
            exports: [],
          });
        }
      }
    }
  };

  const extractTypeMembers = (members, ownerName) => {
    for (const member of members) {
      if (ts.isPropertySignature(member)) {
        const propName = getPropNameText(member.name, sf);
        if (!propName) continue;
        const t = checker.getTypeAtLocation(member);
        const typeStr = checker
          .typeToString(t, member, ts.TypeFormatFlags.NoTruncation)
          .replace(/\s+/g, " ")
          .trim();
        const opt = member.questionToken ? "?" : "";
        const ro = member.modifiers?.some((m) => m.kind === ts.SyntaxKind.ReadonlyKeyword) ? "readonly " : "";
        pushSym({
          id: `ts:${relPath}#${ownerName}.${propName}`,
          kind: "field",
          name: propName,
          span: makeSpan(member, sf, relPath),
          signature: `${ro}${propName}${opt}: ${typeStr}`,
          defaults: [],
          body_hash: sha256Text(canonicalNodeText(member, sf, printer)),
          exports: [],
        });
      } else if (ts.isMethodSignature(member)) {
        const propName = getPropNameText(member.name, sf);
        if (!propName) continue;
        const details = extractFunctionDetails(member, sf, checker, printer);
        pushSym({
          id: `ts:${relPath}#${ownerName}.${propName}`,
          kind: "method",
          name: propName,
          span: makeSpan(member, sf, relPath),
          signature: details.signature,
          defaults: details.defaults,
          positional: details.positional,
          body_hash: sha256Text(canonicalNodeText(member, sf, printer)),
          exports: [],
        });
      }
    }
  };

  // Members of a module-level object literal, named as `getDeclQualName` names them (`paths.app.users.getHref`).
  // A nested object's own signature is a fixed `{…}`: adding a member under it changes that member, not the parent's
  // interface, so a branch reading another member is not met. By design, removing a member is then silent for code
  // that uses the container as a whole value (a silent miss over a false hold). A getter/setter pair shares one id;
  // the first declared wins.
  const extractObjectMembers = (lit, prefix, depth) => {
    if (depth > MAX_OBJECT_MEMBER_DEPTH) return;
    for (const prop of lit.properties) {
      const name = prop.name ? getPropNameText(prop.name, sf) : null;
      if (!name) continue;
      const id = `ts:${relPath}#${prefix}.${name}`;
      const span = makeSpan(prop, sf, relPath);
      const fnNode =
        ts.isMethodDeclaration(prop) || ts.isGetAccessorDeclaration(prop) || ts.isSetAccessorDeclaration(prop)
          ? prop
          : ts.isPropertyAssignment(prop) &&
              (ts.isArrowFunction(unwrapObjectWrappers(prop.initializer)) ||
                ts.isFunctionExpression(unwrapObjectWrappers(prop.initializer)))
            ? unwrapObjectWrappers(prop.initializer)
            : null;
      if (fnNode) {
        if (!fnNode.body) continue;
        const details = extractFunctionDetails(fnNode, sf, checker, printer);
        pushSym({ id, kind: "method", name, span, signature: details.signature, defaults: details.defaults,
                  positional: details.positional, body_hash: details.body_hash, exports: [] });
        continue;
      }
      const body_hash = sha256Text(canonicalNodeText(prop, sf, printer));
      const inner = ts.isPropertyAssignment(prop) ? unwrapObjectWrappers(prop.initializer) : null;
      if (inner && ts.isObjectLiteralExpression(inner)) {
        pushSym({ id, kind: "field", name, span, signature: `${name}: {…}`, defaults: [], body_hash, exports: [] });
        extractObjectMembers(inner, `${prefix}.${name}`, depth + 1);
        continue;
      }
      if (ts.isPropertyAssignment(prop) || ts.isShorthandPropertyAssignment(prop)) {
        const typeStr = checker
          .typeToString(checker.getTypeAtLocation(prop.name), prop, ts.TypeFormatFlags.NoTruncation)
          .replace(/\s+/g, " ")
          .trim();
        pushSym({ id, kind: "field", name, span, signature: `${name}: ${typeStr}`, defaults: [], body_hash, exports: [] });
      }
    }
  };

  for (const stmt of sf.statements) {
    if (ts.isFunctionDeclaration(stmt)) {
      if (!stmt.body) continue;
      const fnName = stmt.name ? stmt.name.text : "default";
      const details = extractFunctionDetails(stmt, sf, checker, printer);
      pushSym({
        id: `ts:${relPath}#${fnName}`,
        kind: "fn",
        name: fnName,
        span: makeSpan(stmt, sf, relPath),
        signature: details.signature,
        defaults: details.defaults,
        positional: details.positional,
        body_hash: details.body_hash,
        exports: exportsFor(stmt),
      });
    } else if (ts.isVariableStatement(stmt)) {
      const isExportedStmt =
        (ts.getCombinedModifierFlags(stmt) & ts.ModifierFlags.Export) !== 0;
      for (const decl of stmt.declarationList.declarations) {
        if (!ts.isIdentifier(decl.name)) continue;
        const varName = decl.name.text;
        const init = decl.initializer ? unwrapParens(decl.initializer) : null;
        const expNames = exportsFor(decl);
        if (init && (ts.isArrowFunction(init) || ts.isFunctionExpression(init))) {
          const details = extractFunctionDetails(init, sf, checker, printer);
          pushSym({
            id: `ts:${relPath}#${varName}`,
            kind: "fn",
            name: varName,
            span: makeSpan(decl, sf, relPath),
            signature: details.signature,
            defaults: details.defaults,
            positional: details.positional,
            body_hash: details.body_hash,
            exports: expNames,
          });
        } else if (isExportedStmt || expNames.length > 0) {
          const t = checker.getTypeAtLocation(decl);
          const typeStr = checker
            .typeToString(t, decl, ts.TypeFormatFlags.NoTruncation)
            .replace(/\s+/g, " ")
            .trim();
          const bodyText = init ? canonicalNodeText(init, sf, printer) : "";
          pushSym({
            id: `ts:${relPath}#${varName}`,
            kind: "const",
            name: varName,
            span: makeSpan(decl, sf, relPath),
            signature: typeStr,
            defaults: [],
            body_hash: sha256Text(bodyText),
            exports: expNames,
          });
        }
        // Members of any top-level object literal, exported or not (`api = { endpoints }` reaches a private one),
        // exactly when `getDeclQualName` names them.
        const lit = init ? unwrapObjectWrappers(init) : null;
        if (lit && ts.isObjectLiteralExpression(lit) && rootObjectWithinCap(decl)) {
          extractObjectMembers(lit, varName, 1);
        }
      }
    } else if (ts.isClassDeclaration(stmt)) {
      const clsName = stmt.name ? stmt.name.text : "default";
      const heritage = stmt.heritageClauses
        ? stmt.heritageClauses.map((h) => canonicalNodeText(h, sf, printer)).join(" ")
        : "";
      pushSym({
        id: `ts:${relPath}#${clsName}`,
        kind: "class",
        name: clsName,
        span: makeSpan(stmt, sf, relPath),
        signature: `class ${clsName}${heritage ? " " + heritage : ""}`,
        defaults: [],
        body_hash: sha256Text(canonicalNodeText(stmt, sf, printer)),
        exports: exportsFor(stmt),
      });
      extractClassMembers(stmt, clsName);
    } else if (ts.isInterfaceDeclaration(stmt)) {
      const ifaceName = stmt.name.text;
      const canonical = canonicalNodeText(stmt, sf, printer).replace(/\s+/g, " ");
      const heritage = stmt.heritageClauses
        ? stmt.heritageClauses.map((h) => canonicalNodeText(h, sf, printer).replace(/\s+/g, " ")).join(" ")
        : "";
      const declared = checker.getDeclaredTypeOfSymbol(checker.getSymbolAtLocation(stmt.name));
      pushSym({
        id: `ts:${relPath}#${ifaceName}`,
        kind: "type",
        name: ifaceName,
        span: makeSpan(stmt, sf, relPath),
        signature: memberShapeSignature(
          "interface",
          typeParamsText(stmt, sf, printer),
          heritage,
          declared,
          structuralMemberTexts(stmt.members, sf, printer),
          checker,
        ),
        defaults: [],
        body_hash: sha256Text(canonical),
        exports: exportsFor(stmt),
      });
      extractTypeMembers(stmt.members, ifaceName);
    } else if (ts.isTypeAliasDeclaration(stmt)) {
      const typeName = stmt.name.text;
      const canonical = canonicalNodeText(stmt, sf, printer).replace(/\s+/g, " ");
      const aliasSym = checker.getSymbolAtLocation(stmt.name);
      const declared = aliasSym ? checker.getDeclaredTypeOfSymbol(aliasSym) : null;
      const literals = collectOwnedTypeLiterals(stmt.type);
      const signature =
        declared && isObjectShapeType(declared, checker)
          ? memberShapeSignature(
              "type",
              typeParamsText(stmt, sf, printer),
              "",
              declared,
              literals.flatMap((lit) => structuralMemberTexts(lit.members, sf, printer)),
              checker,
            )
          : canonical;
      pushSym({
        id: `ts:${relPath}#${typeName}`,
        kind: "type",
        name: typeName,
        span: makeSpan(stmt, sf, relPath),
        signature,
        defaults: [],
        body_hash: sha256Text(canonical),
        exports: exportsFor(stmt),
      });
      for (const lit of literals) {
        extractTypeMembers(lit.members, typeName);
      }
    } else if (ts.isEnumDeclaration(stmt)) {
      const enumName = stmt.name.text;
      const canonical = canonicalNodeText(stmt, sf, printer).replace(/\s+/g, " ");
      pushSym({
        id: `ts:${relPath}#${enumName}`,
        kind: "type",
        name: enumName,
        span: makeSpan(stmt, sf, relPath),
        signature: canonical,
        defaults: [],
        body_hash: sha256Text(canonical),
        exports: exportsFor(stmt),
      });
      for (const member of stmt.members) {
        const mName = getPropNameText(member.name, sf);
        if (!mName) continue;
        pushSym({
          id: `ts:${relPath}#${enumName}.${mName}`,
          kind: "field",
          name: mName,
          span: makeSpan(member, sf, relPath),
          signature: canonicalNodeText(member, sf, printer),
          defaults: [],
          body_hash: sha256Text(canonicalNodeText(member, sf, printer)),
          exports: [],
        });
      }
    }
  }

  return symbols;
}

function isProvablyUndefinedExpr(expr) {
  const inner = unwrapParens(expr);
  if (!inner) return false;
  if (ts.isIdentifier(inner) && inner.text === "undefined") return true;
  if (ts.isVoidExpression(inner)) return true;
  return false;
}

function computeBoundCallArgs(callArgs, params, sf, printer) {
  const explicitArgs = [];
  const defaultedArgs = [];
  let sawSpread = false;

  for (let i = 0; i < params.length; i += 1) {
    const param = params[i];
    if (param.dotDotDotToken) {
      break;
    }
    const pName = paramKeyOf(param, i);

    if (!sawSpread && i < callArgs.length) {
      const arg = callArgs[i];
      if (ts.isSpreadElement(arg)) {
        sawSpread = true;
        if (isDefaultableParam(param)) {
          defaultedArgs.push(pName);
        }
      } else if (isProvablyUndefinedExpr(arg)) {
        if (isDefaultableParam(param)) {
          defaultedArgs.push(pName);
        }
      } else {
        explicitArgs.push(pName);
      }
    } else if (isDefaultableParam(param)) {
      defaultedArgs.push(pName);
    }
  }

  return { explicit_args: explicitArgs, defaulted_args: defaultedArgs };
}

function isWriteTarget(node) {
  const parent = node.parent;
  if (!parent) return false;
  if (ts.isBinaryExpression(parent) && parent.left === node) {
    const op = parent.operatorToken.kind;
    return (
      op === ts.SyntaxKind.EqualsToken ||
      op === ts.SyntaxKind.PlusEqualsToken ||
      op === ts.SyntaxKind.MinusEqualsToken ||
      op === ts.SyntaxKind.AsteriskEqualsToken ||
      op === ts.SyntaxKind.SlashEqualsToken ||
      op === ts.SyntaxKind.PercentEqualsToken ||
      op === ts.SyntaxKind.AmpersandEqualsToken ||
      op === ts.SyntaxKind.BarEqualsToken ||
      op === ts.SyntaxKind.CaretEqualsToken ||
      op === ts.SyntaxKind.QuestionQuestionEqualsToken ||
      op === ts.SyntaxKind.BarBarEqualsToken ||
      op === ts.SyntaxKind.AmpersandAmpersandEqualsToken
    );
  }
  if (
    (ts.isPrefixUnaryExpression(parent) || ts.isPostfixUnaryExpression(parent)) &&
    parent.operand === node &&
    (parent.operator === ts.SyntaxKind.PlusPlusToken ||
      parent.operator === ts.SyntaxKind.MinusMinusToken)
  ) {
    return true;
  }
  return false;
}

function resolveFileScopeOfExpr(expr, currentRelPath, checker) {
  const sym = resolveSymbol(checker.getSymbolAtLocation(expr), checker);
  if (sym && sym.declarations) {
    for (const d of sym.declarations) {
      const targetSf = d.getSourceFile();
      const targetRel = getRelPathForSourceFile(targetSf);
      if (targetRel) {
        return {
          relPath: targetRel,
          isProject: true,
          symbolId: ts.isSourceFile(d) ? null : declToSymbolId(d)?.id ?? null,
        };
      }
    }
  }
  const exprType = checker.getTypeAtLocation(expr);
  const typeSym = exprType?.symbol ?? exprType?.aliasSymbol;
  if (typeSym && typeSym.declarations) {
    for (const d of typeSym.declarations) {
      const targetSf = d.getSourceFile();
      const targetRel = getRelPathForSourceFile(targetSf);
      if (targetRel) {
        return {
          relPath: targetRel,
          isProject: true,
          symbolId: ts.isSourceFile(d) ? null : declToSymbolId(d)?.id ?? null,
        };
      }
    }
  }
  return { relPath: currentRelPath, isProject: false, symbolId: null };
}

function isDynamicElementAccess(node) {
  if (!node || !ts.isElementAccessExpression(node)) return false;
  const arg = unwrapParens(node.argumentExpression);
  if (!arg) return true;
  if (ts.isStringLiteral(arg) || ts.isNoSubstitutionTemplateLiteral(arg)) return false;
  return true;
}

function extractKeyArrays(expr, sf, outArrays) {
  const inner = unwrapTypeAndParens(expr);
  if (!inner) return;
  if (ts.isArrayLiteralExpression(inner)) {
    const parts = inner.elements.map((elem) => {
      const el = unwrapTypeAndParens(elem);
      if (!el) return "*";
      if (ts.isStringLiteral(el) || ts.isNoSubstitutionTemplateLiteral(el)) {
        return el.text;
      }
      if (ts.isNumericLiteral(el)) {
        return el.text;
      }
      if (el.kind === ts.SyntaxKind.TrueKeyword) return "true";
      if (el.kind === ts.SyntaxKind.FalseKeyword) return "false";
      if (el.kind === ts.SyntaxKind.NullKeyword) return "null";
      return "*";
    });
    outArrays.push(parts);
    return;
  }
  if (ts.isConditionalExpression(inner)) {
    extractKeyArrays(inner.whenTrue, sf, outArrays);
    extractKeyArrays(inner.whenFalse, sf, outArrays);
    return;
  }
  if (
    ts.isBinaryExpression(inner) &&
    (inner.operatorToken.kind === ts.SyntaxKind.QuestionQuestionToken ||
      inner.operatorToken.kind === ts.SyntaxKind.BarBarToken)
  ) {
    extractKeyArrays(inner.left, sf, outArrays);
    extractKeyArrays(inner.right, sf, outArrays);
  }
}

// Positional argument count of a call or construction, or null when unknown (a spread argument, or not a call).
// Props type of a JSX element: the first parameter of the component's resolved signature.
function jsxPropsTypeOf(element, checker) {
  const sig = checker.getResolvedSignature(element);
  const first = sig?.getParameters()[0];
  return first ? checker.getTypeOfSymbolAtLocation(first, element) : undefined;
}

function arityOfCall(node) {
  const args = node.arguments;
  if (!args || args.some((a) => ts.isSpreadElement(a))) return null;
  return args.length;
}

function getObjectProp(objLiteral, propName) {
  for (const prop of objLiteral.properties) {
    if (ts.isPropertyAssignment(prop)) {
      const name = ts.isIdentifier(prop.name) || ts.isStringLiteral(prop.name) ? prop.name.text : null;
      if (name === propName) return prop.initializer;
    }
  }
  return null;
}

function hasFallbackParent(callNode) {
  let cur = callNode;
  while (cur.parent) {
    const p = cur.parent;
    if (
      ts.isParenthesizedExpression(p) ||
      ts.isAwaitExpression(p) ||
      ts.isAsExpression(p) ||
      ts.isTypeAssertionExpression(p) ||
      ts.isSatisfiesExpression?.(p) ||
      ts.isNonNullExpression(p)
    ) {
      cur = p;
      continue;
    }
    if (
      (ts.isPropertyAccessExpression(p) || ts.isElementAccessExpression(p)) &&
      p.expression === cur &&
      p.questionDotToken
    ) {
      cur = p;
      continue;
    }
    if (
      ts.isBinaryExpression(p) &&
      p.left === cur &&
      (p.operatorToken.kind === ts.SyntaxKind.QuestionQuestionToken ||
        p.operatorToken.kind === ts.SyntaxKind.BarBarToken)
    ) {
      return true;
    }
    break;
  }
  return false;
}

function resolveQueryClientOwner(recvExpr, checker) {
  const sym = resolveSymbol(checker.getSymbolAtLocation(recvExpr), checker);
  const info = symbolToId(sym);
  if (info) return info.id;
  // Handle single-hop local variable initialized from module singleton
  if (sym && sym.valueDeclaration && ts.isVariableDeclaration(sym.valueDeclaration)) {
    const init = sym.valueDeclaration.initializer
      ? unwrapTypeAndParens(sym.valueDeclaration.initializer)
      : null;
    if (init) {
      const initSym = resolveSymbol(checker.getSymbolAtLocation(init), checker);
      const initInfo = symbolToId(initSym);
      if (initInfo) return initInfo.id;
    }
  }
  return "*";
}

function extractTanStackContracts(callNode, sf, relPath, checker, contracts) {
  const expr = unwrapParens(callNode.expression);
  if (!expr) return;
  let calleeName = null;
  let recvExpr = null;

  if (ts.isIdentifier(expr)) {
    calleeName = expr.text;
  } else if (ts.isPropertyAccessExpression(expr)) {
    calleeName = expr.name.text;
    recvExpr = expr.expression;
  }
  if (!calleeName) return;

  const span = makeSpan(callNode, sf, relPath);

  const pushContract = (mode, ownerId, keyParts, hasFallback) => {
    const keyDigest = sha256Text(
      `${relPath}|${span.line}:${span.col}|${mode}|${ownerId}|${keyParts.join("\u0000")}|${hasFallback}`,
    );
    contracts.push({
      id: `ctr:${keyDigest.slice(7, 23)}`,
      kind: "query_key",
      owner_id: ownerId,
      key_parts: keyParts,
      mode,
      span,
      has_fallback: hasFallback,
    });
  };

  if (
    calleeName === "queryOptions" ||
    calleeName === "useQuery" ||
    calleeName === "useSuspenseQuery" ||
    calleeName === "infiniteQueryOptions" ||
    calleeName === "useInfiniteQuery"
  ) {
    const arg0 = callNode.arguments[0] ? unwrapTypeAndParens(callNode.arguments[0]) : null;
    if (!arg0 || !ts.isObjectLiteralExpression(arg0)) return;
    const keyInit = getObjectProp(arg0, "queryKey");
    if (!keyInit) return;
    const keys = [];
    extractKeyArrays(keyInit, sf, keys);
    for (const kp of keys) {
      pushContract("define", "*", kp, false);
    }
    return;
  }

  if (calleeName === "invalidateQueries" && recvExpr) {
    const arg0 = callNode.arguments[0] ? unwrapTypeAndParens(callNode.arguments[0]) : null;
    if (!arg0) return;
    const ownerId = resolveQueryClientOwner(recvExpr, checker);
    const keys = [];
    let isExact = false;
    if (ts.isObjectLiteralExpression(arg0)) {
      const keyInit = getObjectProp(arg0, "queryKey");
      if (keyInit) extractKeyArrays(keyInit, sf, keys);
      const exactInit = getObjectProp(arg0, "exact");
      if (exactInit && unwrapTypeAndParens(exactInit)?.kind === ts.SyntaxKind.TrueKeyword) {
        isExact = true;
      }
    } else if (ts.isArrayLiteralExpression(arg0)) {
      extractKeyArrays(arg0, sf, keys);
    }
    const mode = isExact ? "invalidate_exact" : "invalidate_prefix";
    for (const kp of keys) {
      pushContract(mode, ownerId, kp, false);
    }
    return;
  }

  if (calleeName === "getQueryData" && recvExpr) {
    const arg0 = callNode.arguments[0] ? unwrapTypeAndParens(callNode.arguments[0]) : null;
    if (!arg0) return;
    const ownerId = resolveQueryClientOwner(recvExpr, checker);
    const keys = [];
    extractKeyArrays(arg0, sf, keys);
    const hasFb = hasFallbackParent(callNode);
    for (const kp of keys) {
      pushContract("read", ownerId, kp, hasFb);
    }
    return;
  }

  if (calleeName === "setQueryData" && recvExpr) {
    const arg0 = callNode.arguments[0] ? unwrapTypeAndParens(callNode.arguments[0]) : null;
    if (!arg0) return;
    const ownerId = resolveQueryClientOwner(recvExpr, checker);
    const keys = [];
    extractKeyArrays(arg0, sf, keys);
    for (const kp of keys) {
      pushContract("write", ownerId, kp, false);
    }
  }
}

function getCalleeCallableDecl(sym, sig) {
  if (sig?.declaration) return sig.declaration;
  if (!sym || !sym.declarations) return null;
  for (const d of sym.declarations) {
    if (
      ts.isFunctionDeclaration(d) ||
      ts.isMethodDeclaration(d) ||
      ts.isMethodSignature(d) ||
      ts.isConstructorDeclaration(d) ||
      ts.isArrowFunction(d) ||
      ts.isFunctionExpression(d)
    ) {
      return d;
    }
    if (ts.isVariableDeclaration(d) && d.initializer) {
      const init = unwrapParens(d.initializer);
      if (init && (ts.isArrowFunction(init) || ts.isFunctionExpression(init))) {
        return init;
      }
    }
  }
  return null;
}

function resolveTargetInfoFromCall(sym, sig) {
  const info = symbolToId(sym);
  if (info) return info;
  const sigDecl = sig?.declaration;
  if (sigDecl) {
    const direct = declToSymbolId(sigDecl);
    if (direct) return direct;
    if (
      (ts.isArrowFunction(sigDecl) || ts.isFunctionExpression(sigDecl)) &&
      sigDecl.parent &&
      ts.isVariableDeclaration(sigDecl.parent)
    ) {
      return declToSymbolId(sigDecl.parent);
    }
  }
  return null;
}

// --- Route contracts (language-neutral `route` kind; same key format as the Python adapter) ---------
//
// `Contract(kind="route", owner_id="http:app", key_parts=(METHOD, *segments))`. A path parameter
// (`${id}` template field, `{id}`, `:id`, `"+"` concatenated field) normalises to `"*"`.
//
// Base URL choice: an env/config base (`env.API_URL`, `import.meta.env.*`, `process.env.*`, or a
// constant that is one of those) is treated as the application root, so `${env.API_URL}/items` and
// `api.get("/items")` (with `axios.create({ baseURL: env.API_URL })`) both key as `/items`. Reads and
// MSW defines normalise the same way, so a route move is visible even though the env value is not
// read statically. A literal `baseURL` path prefix is applied; an absolute external base or URL emits
// nothing; an unreadable base or URL emits a scoped `dynamic_route_read` uncertainty.

const HTTP_OWNER = "http:app";
const ROUTE_VERBS = new Set(["get", "post", "put", "patch", "delete", "head", "options"]);
const INTERNAL_HOSTS = new Set(["localhost", "127.0.0.1", "testserver"]);
const CONFIG_BASE_RE = /^(import\.meta\.env|process\.env|env|config)\.[A-Za-z_$][\w$]*$/;
const ROOT_BASE = { origin: "relative", path: "" };

function nodeText(node) {
  return node.getText(node.getSourceFile());
}

function importedModuleOf(identNode, checker) {
  if (!identNode || !ts.isIdentifier(identNode)) return null;
  const sym = checker.getSymbolAtLocation(identNode);
  if (!sym || !sym.declarations) return null;
  for (const decl of sym.declarations) {
    let cur = decl;
    while (cur && !ts.isImportDeclaration(cur)) cur = cur.parent;
    if (cur && ts.isStringLiteral(cur.moduleSpecifier)) return cur.moduleSpecifier.text;
  }
  return null;
}

function isConfigBaseExpr(expr, checker, depth = 0) {
  const e = unwrapTypeAndParens(expr);
  if (!e) return false;
  if (CONFIG_BASE_RE.test(nodeText(e))) return true;
  if (depth < 2 && ts.isIdentifier(e)) {
    let sym = checker.getSymbolAtLocation(e);
    if (sym && sym.flags & ts.SymbolFlags.Alias) sym = checker.getAliasedSymbol(sym);
    const decl = sym ? sym.valueDeclaration : undefined;
    if (decl && ts.isVariableDeclaration(decl) && decl.initializer) {
      return isConfigBaseExpr(decl.initializer, checker, depth + 1);
    }
  }
  return false;
}

// Splits a URL expression into literal text and dynamic fields. Never returns an empty list for a
// non-empty expression; anything not recognised is one dynamic field.
function urlParts(expr, checker) {
  const e = unwrapTypeAndParens(expr);
  if (!e) return [{ dyn: true, expr }];
  if (ts.isStringLiteral(e) || ts.isNoSubstitutionTemplateLiteral(e)) return [{ lit: e.text }];
  if (ts.isTemplateExpression(e)) {
    const parts = [];
    if (e.head.text) parts.push({ lit: e.head.text });
    for (const span of e.templateSpans) {
      parts.push({ dyn: true, expr: span.expression });
      if (span.literal.text) parts.push({ lit: span.literal.text });
    }
    return parts;
  }
  if (ts.isBinaryExpression(e) && e.operatorToken.kind === ts.SyntaxKind.PlusToken) {
    return [...urlParts(e.left, checker), ...urlParts(e.right, checker)];
  }
  return [{ dyn: true, expr: e }];
}

function cutQuery(text) {
  return text.split(/[?#]/)[0];
}

// Classifies URL parts into `{origin, path}` where origin is relative | internal | external | unknown.
// A leading config base is dropped (root-relative). Dynamic fields become `{}` for route keying.
function classifyUrlParts(parts, checker) {
  let list = parts;
  if (list.length > 0 && list[0].dyn && isConfigBaseExpr(list[0].expr, checker)) {
    list = list.slice(1);
  }
  if (list.length === 0) return { origin: "relative", path: "" };
  if (list[0].dyn) return { origin: "unknown", path: "" };
  let text = "";
  for (const part of list) text += part.dyn ? "{}" : part.lit;
  const abs = /^https?:\/\/([^/?#]*)([\s\S]*)$/.exec(text);
  if (abs) {
    const host = abs[1].split("@").pop().split(":")[0];
    if (host.includes("{")) return { origin: "unknown", path: "" };
    if (INTERNAL_HOSTS.has(host)) return { origin: "internal", path: cutQuery(abs[2]) || "/" };
    return { origin: "external", path: "" };
  }
  return { origin: "relative", path: cutQuery(text) };
}

function normalizeUrlPath(raw) {
  if (!raw) return "/";
  let collapsed = raw.replace(/\/+/g, "/");
  if (!collapsed.startsWith("/")) collapsed = "/" + collapsed;
  return collapsed;
}

function joinUrlPaths(prefix, path) {
  const p1 = prefix.replace(/\/+$/, "");
  let p2 = path;
  if (!p2) return normalizeUrlPath(p1 || "/");
  if (!p2.startsWith("/")) p2 = "/" + p2;
  return normalizeUrlPath(p1 + p2);
}

function routeKeyParts(method, urlPath) {
  const segments = [];
  for (const seg of urlPath.split("/")) {
    if (!seg) continue;
    if (seg.includes("{") || (seg.startsWith(":") && seg.length > 1)) segments.push("*");
    else segments.push(seg);
  }
  return [method.toUpperCase(), ...segments];
}

// The method of a `fetch(url, init)` call: GET by default, the literal `method` otherwise, or null
// (unknown) when the method is not a literal.
function fetchMethodOf(initArg) {
  if (!initArg) return "GET";
  const init = unwrapTypeAndParens(initArg);
  if (!init || !ts.isObjectLiteralExpression(init)) return null;
  const literal = getObjectProp(init, "method");
  if (literal) {
    const m = unwrapTypeAndParens(literal);
    if (m && (ts.isStringLiteral(m) || ts.isNoSubstitutionTemplateLiteral(m))) return m.text.toUpperCase();
    return null;
  }
  const opaque = init.properties.some(
    (p) => ts.isSpreadAssignment(p) || (ts.isShorthandPropertyAssignment(p) && p.name.text === "method"),
  );
  return opaque ? null : "GET";
}

// A fetch helper: a function whose body (outside nested functions) makes exactly one call of the platform `fetch`
// (declared in a lib .d.ts, not a local function of that name), `fetch(P, init?)`, where P is one of its own
// parameters and the init's method is absent (GET), a literal, or another of its parameters (`{ method }` or
// `{ method: m }`) that no later spread in the init can override. The path and method parameters must reach fetch
// unchanged: a parameter that is assigned, incremented or re-declared anywhere in the body (nested functions too) is
// not passed straight through. The helper is a function declaration or a `const`-bound arrow or function expression.
// Returns `{ pathIndex, method }` (argument positions, a leading `this` parameter skipped) with `method` a verb or
// `{ param: index }`, or null, so a call of it with a literal path reads that route like a direct fetch.
const fetchHelperCache = new WeakMap();

function callParams(fn) {
  const ps = fn.parameters;
  return ps.length > 0 && ts.isIdentifier(ps[0].name) && ps[0].name.text === "this" ? ps.slice(1) : [...ps];
}

function isPlatformFetch(ident, checker) {
  const sym = checker.getSymbolAtLocation(ident);
  const decls = sym && sym.declarations ? sym.declarations : [];
  return decls.length > 0 && decls.every((d) => d.getSourceFile().isDeclarationFile);
}

// The symbols assigned anywhere under `node`: `x = ..`, `x += ..`, `x++`, `--x`, destructuring targets, and a bare
// `for (x of ..)` / `for (x in ..)` loop variable.
function writtenSymbols(node, checker) {
  const out = new Set();
  const target = (t) => {
    const e = unwrapParens(t);
    if (!e) return;
    if (ts.isIdentifier(e)) { const s = checker.getSymbolAtLocation(e); if (s) out.add(s); return; }
    if (ts.isArrayLiteralExpression(e)) e.elements.forEach((x) => target(ts.isSpreadElement(x) ? x.expression : x));
    if (ts.isObjectLiteralExpression(e)) {
      for (const p of e.properties) {
        if (ts.isShorthandPropertyAssignment(p)) { const s = checker.getShorthandAssignmentValueSymbol(p); if (s) out.add(s); }
        else if (ts.isPropertyAssignment(p)) target(p.initializer);
        else if (ts.isSpreadAssignment(p)) target(p.expression);
      }
    }
    if (ts.isBinaryExpression(e) && e.operatorToken.kind === ts.SyntaxKind.EqualsToken) target(e.left);
  };
  const visit = (n) => {
    if (ts.isBinaryExpression(n) && n.operatorToken.kind >= ts.SyntaxKind.FirstAssignment &&
        n.operatorToken.kind <= ts.SyntaxKind.LastAssignment) target(n.left);
    if ((ts.isPrefixUnaryExpression(n) || ts.isPostfixUnaryExpression(n)) &&
        (n.operator === ts.SyntaxKind.PlusPlusToken || n.operator === ts.SyntaxKind.MinusMinusToken)) target(n.operand);
    if ((ts.isForOfStatement(n) || ts.isForInStatement(n)) && !ts.isVariableDeclarationList(n.initializer)) {
      target(n.initializer);
    }
    ts.forEachChild(n, visit);
  };
  visit(node);
  return out;
}

function fetchHelperShape(fn, checker) {
  if (!fn.body) return null;
  const params = callParams(fn);
  const fetches = [];
  const visit = (node) => {
    if (ts.isFunctionLike(node)) return;
    if (ts.isCallExpression(node)) {
      const c = unwrapParens(node.expression);
      if (c && ts.isIdentifier(c) && c.text === "fetch") fetches.push(node);
    }
    ts.forEachChild(node, visit);
  };
  visit(fn.body);
  if (fetches.length !== 1 || !isPlatformFetch(unwrapParens(fetches[0].expression), checker)) return null;
  const written = writtenSymbols(fn.body, checker);
  // The parameter an identifier at the fetch call is, passed straight through, or -1.
  const straight = (ident) => {
    const sym = ts.isShorthandPropertyAssignment(ident.parent) && ident.parent.name === ident
      ? checker.getShorthandAssignmentValueSymbol(ident.parent)
      : checker.getSymbolAtLocation(ident);
    if (!sym || written.has(sym) || (sym.declarations || []).length !== 1) return -1;
    const i = params.indexOf(sym.valueDeclaration);
    return i >= 0 && ts.isIdentifier(params[i].name) && !params[i].dotDotDotToken ? i : -1;
  };
  const [urlArg, initArg] = fetches[0].arguments;
  const url = urlArg ? unwrapTypeAndParens(urlArg) : null;
  const pathIndex = url && ts.isIdentifier(url) ? straight(url) : -1;
  if (pathIndex < 0) return null;
  if (!initArg) return { pathIndex, method: "GET" };
  const init = unwrapTypeAndParens(initArg);
  if (!init || !ts.isObjectLiteralExpression(init)) return null;
  const at = init.properties.findIndex((p) => (ts.isShorthandPropertyAssignment(p) || ts.isPropertyAssignment(p)) &&
    p.name && (ts.isIdentifier(p.name) || ts.isStringLiteral(p.name)) && p.name.text === "method");
  if (at >= 0 && init.properties.slice(at + 1).some((p) => ts.isSpreadAssignment(p))) return null;
  const prop = at >= 0 ? init.properties[at] : null;
  const m = prop ? unwrapTypeAndParens(ts.isShorthandPropertyAssignment(prop) ? prop.name : prop.initializer) : null;
  if (m && ts.isIdentifier(m)) {
    const i = straight(m);
    return i >= 0 && i !== pathIndex ? { pathIndex, method: { param: i } } : null;
  }
  const literal = fetchMethodOf(init);
  return literal ? { pathIndex, method: literal } : null;
}

function fetchHelperOf(calleeIdent, checker) {
  let sym = checker.getSymbolAtLocation(calleeIdent);
  if (sym && sym.flags & ts.SymbolFlags.Alias) sym = checker.getAliasedSymbol(sym);
  const decl = sym ? sym.valueDeclaration : undefined;
  let fn = null;
  if (decl && ts.isFunctionDeclaration(decl)) fn = decl;
  else if (decl && ts.isVariableDeclaration(decl) && decl.initializer &&
           ts.isVariableDeclarationList(decl.parent) && decl.parent.flags & ts.NodeFlags.Const) {
    const init = unwrapTypeAndParens(decl.initializer);
    if (init && (ts.isArrowFunction(init) || ts.isFunctionExpression(init))) fn = init;
  }
  if (!fn) return null;
  if (!fetchHelperCache.has(fn)) fetchHelperCache.set(fn, fetchHelperShape(fn, checker));
  return { fn, shape: fetchHelperCache.get(fn) };
}

// The verb a helper call passes as the method parameter: the literal argument, the parameter's literal default when
// the argument is absent (GET without one), or null when it is not a literal.
function helperMethodOf(fn, index, args) {
  const param = callParams(fn)[index];
  const arg = args[index];
  if (!arg) {
    const dflt = param.initializer ? unwrapTypeAndParens(param.initializer) : null;
    if (!dflt) return "GET";
    return ts.isStringLiteral(dflt) || ts.isNoSubstitutionTemplateLiteral(dflt) ? dflt.text.toUpperCase() : null;
  }
  const m = unwrapTypeAndParens(arg);
  return m && (ts.isStringLiteral(m) || ts.isNoSubstitutionTemplateLiteral(m)) ? m.text.toUpperCase() : null;
}

// An axios instance (or the axios default export), its base URL, and whether a response interceptor unwraps `.data`.
function axiosClientOf(recv, checker) {
  if (importedModuleOf(recv, checker) === "axios") return { base: ROOT_BASE, unwrapsData: false };
  let sym = checker.getSymbolAtLocation(recv);
  if (sym && sym.flags & ts.SymbolFlags.Alias) sym = checker.getAliasedSymbol(sym);
  const decl = sym ? sym.valueDeclaration : undefined;
  if (!decl || !ts.isVariableDeclaration(decl) || !decl.initializer) return null;
  const init = unwrapTypeAndParens(decl.initializer);
  if (!init || !ts.isCallExpression(init)) return null;
  const callee = unwrapTypeAndParens(init.expression);
  if (!callee || !ts.isPropertyAccessExpression(callee) || callee.name.text !== "create") return null;
  const owner = unwrapTypeAndParens(callee.expression);
  if (!owner || importedModuleOf(owner, checker) !== "axios") return null;
  const declSf = decl.getSourceFile();
  const unwrapsData = Boolean(declSf && declSf.text.includes(".interceptors.response.use"));
  const cfgArg = init.arguments[0] ? unwrapTypeAndParens(init.arguments[0]) : null;
  if (!cfgArg) return { base: ROOT_BASE, unwrapsData };
  if (!ts.isObjectLiteralExpression(cfgArg)) return { base: { origin: "unknown", path: "" }, unwrapsData };
  const baseInit = getObjectProp(cfgArg, "baseURL");
  if (!baseInit) return { base: ROOT_BASE, unwrapsData };
  return { base: classifyUrlParts(urlParts(baseInit, checker), checker), unwrapsData };
}

function pushRouteContract(contracts, relPath, span, mode, keyParts, handlers = [], bodyHash = "") {
  const digest = sha256Text(
    `${relPath}|${span.line}:${span.col}|route|${mode}|${HTTP_OWNER}|${keyParts.join("\u0000")}`,
  );
  contracts.push({
    id: `ctr:${digest.slice(7, 23)}`,
    kind: "route",
    owner_id: HTTP_OWNER,
    key_parts: keyParts,
    mode,
    span,
    has_fallback: false,
    handlers,
    body_hash: bodyHash,
  });
}

let routePrinter = null;

// A registration's own code: its handler arguments (inline handlers included), printed without comments and hashed
// like a symbol body (`Contract.body_hash`).
function registrationHash(exprs, sf) {
  if (!routePrinter) routePrinter = makePrinter();
  return sha256Text(exprs.filter(Boolean).map((e) => canonicalNodeText(e, sf, routePrinter)).join("\u0000"));
}

// The declared symbol whose code a node is (the node itself, or the declaration holding it), as references name
// their source (`getEnclosingSourceId`); null for code at module level, which no symbol holds.
function enclosingDeclIdOf(node) {
  let cur = node;
  while (cur && !ts.isSourceFile(cur)) {
    if ((ts.isArrowFunction(cur) || ts.isFunctionExpression(cur)) && cur.parent && ts.isVariableDeclaration(cur.parent)) {
      const info = declToSymbolId(cur.parent);
      if (info) return info.id;
    }
    const info = declToSymbolId(cur);
    if (info) return info.id;
    cur = cur.parent;
  }
  return null;
}

// The symbols whose code answers a route: each registered handler (and middleware) that resolves to a function in the
// repository, in registration order, without repeats (`Contract.handlers`).
function handlerIdsOf(exprs, checker) {
  const out = [];
  for (const expr of exprs) {
    const fn = expr ? resolveExpressHandlerFn(expr, checker) : null;
    const id = fn ? enclosingDeclIdOf(fn) : null;
    if (id && !out.includes(id)) out.push(id);
  }
  return out;
}

// --- HTTP JSON wire_field contracts (scoped by route owner `http:app:<METHOD>/<segments>`) ---------------

const WIRE_BUILTIN_PROPS = new Set([
  "length",
  "size",
  "prototype",
  "constructor",
  "__proto__",
  "toString",
  "valueOf",
  "hasOwnProperty",
  "then",
  "catch",
  "finally",
]);
const SUPERTEST_CHAIN_METHODS = new Set([
  "expect",
  "set",
  "send",
  "query",
  "auth",
  "accept",
  "type",
  "timeout",
  "attach",
  "field",
  "redirects",
  "retry",
  "withCredentials",
]);
const EXPRESS_RES_CHAIN_METHODS = new Set([
  "status",
  "type",
  "contentType",
  "set",
  "header",
  "setHeader",
  "append",
  "vary",
  "location",
  "links",
  "cookie",
  "clearCookie",
]);

function wireOwnerForRoute(keyParts) {
  return `${HTTP_OWNER}:${keyParts.join("/")}`;
}

function pushWireFieldContract(contracts, relPath, span, ownerId, keyParts, mode, hasFallback = false) {
  const digest = sha256Text(
    `${relPath}|${span.line}:${span.col}|wire_field|${mode}|${ownerId}|${keyParts.join("\u0000")}|${hasFallback}`,
  );
  contracts.push({
    id: `ctr:${digest.slice(7, 23)}`,
    kind: "wire_field",
    owner_id: ownerId,
    key_parts: keyParts,
    mode,
    span,
    has_fallback: hasFallback,
  });
}

function isNonDataBuiltInType(t, checker) {
  if (!t) return true;
  if (isAnyOrError(t)) return true;
  const nonObjFlags =
    ts.TypeFlags.Unknown |
    ts.TypeFlags.Never |
    ts.TypeFlags.Void |
    ts.TypeFlags.Undefined |
    ts.TypeFlags.Null |
    ts.TypeFlags.BooleanLike |
    ts.TypeFlags.NumberLike |
    ts.TypeFlags.StringLike |
    ts.TypeFlags.BigIntLike |
    ts.TypeFlags.ESSymbolLike |
    ts.TypeFlags.EnumLike;
  if ((t.flags & nonObjFlags) !== 0) return true;
  if (checker.isArrayType(t) || checker.isTupleType(t)) return true;
  if (t.getCallSignatures().length > 0 || t.getConstructSignatures().length > 0) return true;
  const sym = t.symbol ?? t.aliasSymbol;
  if (sym && sym.declarations && sym.declarations.length > 0) {
    const allExternalLib = sym.declarations.every((d) => {
      const sf = d.getSourceFile();
      return sf && (sf.isDeclarationFile || isNodeModulesPath(sf.fileName));
    });
    if (allExternalLib) return true;
  }
  return false;
}

function extractWireKeysFromType(t, checker, prefix, out, seenTypes, depth, maxDepth) {
  if (!t || depth > maxDepth) return;
  if (t.isUnion()) {
    const nonNullish = t.types.filter(
      (part) => (part.flags & (ts.TypeFlags.Null | ts.TypeFlags.Undefined)) === 0,
    );
    if (nonNullish.length === 1) {
      extractWireKeysFromType(nonNullish[0], checker, prefix, out, seenTypes, depth, maxDepth);
    }
    return;
  }
  if (isNonDataBuiltInType(t, checker)) return;
  if ((t.flags & ts.TypeFlags.Object) === 0 && !t.isIntersection()) return;
  if (seenTypes.has(t)) return;
  seenTypes.add(t);
  try {
    for (const prop of checker.getPropertiesOfType(t)) {
      if ((prop.flags & ts.SymbolFlags.Method) !== 0) continue;
      if (prop.name.startsWith("#") || WIRE_BUILTIN_PROPS.has(prop.name)) continue;
      const decl = prop.valueDeclaration ?? (prop.declarations ? prop.declarations[0] : undefined);
      if (decl) {
        const mods = ts.getCombinedModifierFlags(decl);
        if (mods & (ts.ModifierFlags.Private | ts.ModifierFlags.Protected)) continue;
      }
      const propType = decl ? checker.getTypeOfSymbolAtLocation(prop, decl) : checker.getTypeOfSymbol(prop);
      if (propType && propType.getCallSignatures().length > 0) continue;
      const next = [...prefix, prop.name];
      out.set(next.join("\u0000"), next);
      if (propType && depth < maxDepth) {
        extractWireKeysFromType(propType, checker, next, out, seenTypes, depth + 1, maxDepth);
      }
    }
  } finally {
    seenTypes.delete(t);
  }
}

function literalPropKey(nameNode) {
  if (!nameNode) return null;
  if (
    ts.isIdentifier(nameNode) ||
    ts.isStringLiteral(nameNode) ||
    ts.isNoSubstitutionTemplateLiteral(nameNode) ||
    ts.isNumericLiteral(nameNode)
  ) {
    return nameNode.text;
  }
  return null;
}

function extractWireKeysFromExpr(expr, checker, prefix, out, depth, maxDepth) {
  if (!expr || depth > maxDepth) return;
  const e = unwrapTypeAndParens(expr);
  if (!e) return;
  if (ts.isObjectLiteralExpression(e)) {
    for (const prop of e.properties) {
      if (ts.isPropertyAssignment(prop)) {
        const key = literalPropKey(prop.name);
        if (key === null) continue;
        const next = [...prefix, key];
        out.set(next.join("\u0000"), next);
        extractWireKeysFromExpr(prop.initializer, checker, next, out, depth + 1, maxDepth);
      } else if (ts.isShorthandPropertyAssignment(prop)) {
        const key = prop.name.text;
        const next = [...prefix, key];
        out.set(next.join("\u0000"), next);
        const propType = checker.getTypeAtLocation(prop.name);
        extractWireKeysFromType(propType, checker, next, out, new Set(), depth + 1, maxDepth);
      } else if (ts.isSpreadAssignment(prop)) {
        extractWireKeysFromExpr(prop.expression, checker, prefix, out, depth, maxDepth);
      }
    }
    return;
  }
  if (ts.isConditionalExpression(e)) {
    extractWireKeysFromExpr(e.whenTrue, checker, prefix, out, depth, maxDepth);
    extractWireKeysFromExpr(e.whenFalse, checker, prefix, out, depth, maxDepth);
    return;
  }
  if (
    ts.isStringLiteral(e) ||
    ts.isNoSubstitutionTemplateLiteral(e) ||
    ts.isNumericLiteral(e) ||
    ts.isArrayLiteralExpression(e)
  ) {
    return;
  }
  const t = checker.getTypeAtLocation(e);
  extractWireKeysFromType(t, checker, prefix, out, new Set(), depth, maxDepth);
}

function extractWirePayloadKeys(expr, checker, maxDepth = 4) {
  const out = new Map();
  extractWireKeysFromExpr(expr, checker, [], out, 0, maxDepth);
  return Array.from(out.values()).sort((a, b) => {
    const ka = a.join("\u0000");
    const kb = b.join("\u0000");
    return ka < kb ? -1 : ka > kb ? 1 : 0;
  });
}

function numericStatusOf(expr, checker) {
  const e = unwrapTypeAndParens(expr);
  if (!e) return null;
  if (ts.isNumericLiteral(e)) return Number(e.text);
  const t = checker.getTypeAtLocation(e);
  if (t && t.isNumberLiteral()) return t.value;
  return null;
}

function isErrorStatusInit(initArg, checker) {
  const init = initArg ? unwrapTypeAndParens(initArg) : null;
  if (!init || !ts.isObjectLiteralExpression(init)) return false;
  const statusProp = getObjectProp(init, "status");
  if (!statusProp) return false;
  const code = numericStatusOf(statusProp, checker);
  return code !== null && code >= 400;
}

function extractMswWireDefines(handlerNode, wireOwner, ctx) {
  if (!handlerNode) return;
  const seen = new Set();
  const walk = (node) => {
    if (ts.isCallExpression(node)) {
      const callee = unwrapTypeAndParens(node.expression);
      if (callee && ts.isPropertyAccessExpression(callee)) {
        const recv = unwrapTypeAndParens(callee.expression);
        if (recv && ts.isIdentifier(recv) && importedModuleOf(recv, ctx.checker) === "msw") {
          if (callee.name.text === "json" && node.arguments[0]) {
            if (!isErrorStatusInit(node.arguments[1], ctx.checker)) {
              const span = makeSpan(node, ctx.sf, ctx.relPath);
              for (const kp of extractWirePayloadKeys(node.arguments[0], ctx.checker)) {
                const dk = kp.join("\u0000");
                if (seen.has(dk)) continue;
                seen.add(dk);
                pushWireFieldContract(ctx.contracts, ctx.relPath, span, wireOwner, kp, "define", false);
              }
            }
          } else if (ROUTE_VERBS.has(callee.name.text)) {
            return;
          }
        }
      }
    }
    ts.forEachChild(node, walk);
  };
  walk(handlerNode);
}

function resolveExpressHandlerFn(expr, checker) {
  const e = unwrapTypeAndParens(expr);
  if (!e) return null;
  if (ts.isArrowFunction(e) || ts.isFunctionExpression(e)) return e;
  let sym = resolveSymbol(checker.getSymbolAtLocation(e), checker);
  if (!sym && ts.isPropertyAccessExpression(e)) {
    sym = resolveSymbol(checker.getSymbolAtLocation(e.name), checker);
  }
  if (!sym) return null;
  const decls = sym.declarations ?? (sym.valueDeclaration ? [sym.valueDeclaration] : []);
  for (const decl of decls) {
    const sf = decl.getSourceFile();
    if (!getRelPathForSourceFile(sf)) continue;
    if ((ts.isFunctionDeclaration(decl) || ts.isMethodDeclaration(decl)) && decl.body) {
      return decl;
    }
    if ((ts.isPropertyDeclaration(decl) || ts.isVariableDeclaration(decl)) && decl.initializer) {
      const init = unwrapTypeAndParens(decl.initializer);
      if (init && (ts.isArrowFunction(init) || ts.isFunctionExpression(init))) {
        return init;
      }
    }
  }
  return null;
}

function expressResponseChainInfo(recvExpr, resSym, checker) {
  let cur = unwrapTypeAndParens(recvExpr);
  let isErrorStatus = false;
  let hops = 0;
  while (cur && hops < 8) {
    hops += 1;
    if (ts.isIdentifier(cur)) {
      const sym = resolveSymbol(checker.getSymbolAtLocation(cur), checker);
      return sym === resSym ? { matched: true, isErrorStatus } : { matched: false, isErrorStatus: false };
    }
    if (ts.isCallExpression(cur)) {
      const callee = unwrapTypeAndParens(cur.expression);
      if (!callee || !ts.isPropertyAccessExpression(callee)) break;
      const mName = callee.name.text;
      if (!EXPRESS_RES_CHAIN_METHODS.has(mName)) break;
      if (mName === "status" && cur.arguments[0]) {
        const code = numericStatusOf(cur.arguments[0], checker);
        if (code !== null && code >= 400) isErrorStatus = true;
      }
      cur = unwrapTypeAndParens(callee.expression);
      continue;
    }
    break;
  }
  return { matched: false, isErrorStatus: false };
}

function extractExpressHandlerWireDefines(fnNode, wireOwner, checker) {
  if (!fnNode || !fnNode.body || !fnNode.parameters) return [];
  if (fnNode.parameters.length < 2 || fnNode.parameters.length > 3) return [];
  const resParam = fnNode.parameters[1];
  if (!ts.isIdentifier(resParam.name)) return [];
  const resSym = checker.getSymbolAtLocation(resParam.name);
  if (!resSym) return [];
  const sf = fnNode.getSourceFile();
  const rel = getRelPathForSourceFile(sf);
  if (!rel) return [];

  const entries = [];
  const seen = new Set();
  const walk = (node) => {
    if (ts.isCallExpression(node)) {
      const callee = unwrapTypeAndParens(node.expression);
      if (callee && ts.isPropertyAccessExpression(callee)) {
        const mName = callee.name.text;
        if ((mName === "json" || mName === "send") && node.arguments[0]) {
          const info = expressResponseChainInfo(callee.expression, resSym, checker);
          if (info.matched && !info.isErrorStatus) {
            const span = makeSpan(node, sf, rel);
            for (const kp of extractWirePayloadKeys(node.arguments[0], checker)) {
              const dk = `${wireOwner}|${kp.join("\u0000")}`;
              if (seen.has(dk)) continue;
              seen.add(dk);
              entries.push({ file: rel, ownerId: wireOwner, keyParts: kp, span });
            }
          }
        }
      }
    }
    ts.forEachChild(node, walk);
  };
  walk(fnNode.body);
  return entries;
}

function resolveRouteReadInfo(callNode, checker) {
  const expr = unwrapParens(callNode.expression);
  if (!expr) return null;
  const args = callNode.arguments;

  const resolvePath = (method, urlArg, base) => {
    if (method === null || !urlArg) return null;
    const url = classifyUrlParts(urlParts(urlArg, checker), checker);
    if (url.origin === "external" || url.origin === "unknown") return null;
    let p = url.path;
    if (url.origin === "relative") {
      if (base.origin === "external" || base.origin === "unknown") return null;
      p = joinUrlPaths(base.path, p);
    }
    return routeKeyParts(method, p);
  };

  if (ts.isIdentifier(expr) && expr.text === "fetch") {
    if (!args[0]) return null;
    const method = args.length > 1 ? fetchMethodOf(args[1]) : "GET";
    const rk = resolvePath(method, args[0], ROOT_BASE);
    return rk ? { ownerId: wireOwnerForRoute(rk), stage: "fetch_resp", prefix: [] } : null;
  }

  if (!ts.isPropertyAccessExpression(expr)) return null;
  const verb = expr.name.text;
  const recv = unwrapTypeAndParens(expr.expression);
  if (recv && ts.isCallExpression(recv) && ROUTE_VERBS.has(verb) && args[0] && isSupertestCall(recv, checker)) {
    const rk = resolvePath(verb.toUpperCase(), args[0], ROOT_BASE);
    return rk ? { ownerId: wireOwnerForRoute(rk), stage: "supertest_resp", prefix: [] } : null;
  }
  if (!recv || !ts.isIdentifier(recv) || !ROUTE_VERBS.has(verb)) return null;
  const client = axiosClientOf(recv, checker);
  if (!client || !args[0]) return null;
  const rk = resolvePath(verb.toUpperCase(), args[0], client.base);
  if (!rk) return null;
  return {
    ownerId: wireOwnerForRoute(rk),
    stage: client.unwrapsData ? "payload" : "axios_resp",
    prefix: [],
  };
}

function unwrapAwaitAndTypes(node) {
  let cur = node;
  while (cur) {
    const unwrapped = unwrapTypeAndParens(cur);
    if (unwrapped !== cur) {
      cur = unwrapped;
      continue;
    }
    if (ts.isAwaitExpression(cur)) {
      cur = cur.expression;
      continue;
    }
    break;
  }
  return cur;
}

function returnExprsOfFn(fnNode) {
  if (!fnNode || !fnNode.body) return [];
  if (!ts.isBlock(fnNode.body)) return [fnNode.body];
  const out = [];
  const walk = (node) => {
    if (ts.isReturnStatement(node)) {
      if (node.expression) out.push(node.expression);
      return;
    }
    if (
      ts.isFunctionDeclaration(node) ||
      ts.isFunctionExpression(node) ||
      ts.isArrowFunction(node) ||
      ts.isMethodDeclaration(node)
    ) {
      return;
    }
    ts.forEachChild(node, walk);
  };
  for (const stmt of fnNode.body.statements) walk(stmt);
  return out;
}

function extractWireReadContracts(sf, relPath, checker, contracts) {
  const fnBindings = new Map();
  const varBindings = new Map();
  const emitted = new Set();

  const emitRead = (node, ownerId, keyParts, hasFallback) => {
    if (keyParts.length === 0) return;
    const span = makeSpan(node, sf, relPath);
    const dk = `${span.line}:${span.col}|${ownerId}|${keyParts.join("\u0000")}|${hasFallback}`;
    if (emitted.has(dk)) return;
    emitted.add(dk);
    pushWireFieldContract(contracts, relPath, span, ownerId, keyParts, "read", hasFallback);
  };

  const stepProp = (base, propName) => {
    if (!base || !propName) return null;
    if (base.stage === "supertest_resp") {
      return propName === "body" ? { ownerId: base.ownerId, stage: "payload", prefix: [] } : null;
    }
    if (base.stage === "axios_resp") {
      return propName === "data" ? { ownerId: base.ownerId, stage: "payload", prefix: [] } : null;
    }
    if (base.stage === "payload") {
      if (WIRE_BUILTIN_PROPS.has(propName)) return null;
      return { ownerId: base.ownerId, stage: "payload", prefix: [...base.prefix, propName] };
    }
    return null;
  };

  const resolveExprBinding = (expr, depth = 0) => {
    if (!expr || depth > 8) return null;
    const e = unwrapAwaitAndTypes(expr);
    if (!e) return null;

    if (ts.isCallExpression(e)) {
      const direct = resolveRouteReadInfo(e, checker);
      if (direct) return direct;

      const callee = unwrapTypeAndParens(e.expression);
      if (callee && ts.isPropertyAccessExpression(callee)) {
        const mName = callee.name.text;
        if (mName === "json" && e.arguments.length === 0) {
          const recv = resolveExprBinding(callee.expression, depth + 1);
          if (recv && recv.stage === "fetch_resp") {
            return { ownerId: recv.ownerId, stage: "payload", prefix: [] };
          }
        }
        if (SUPERTEST_CHAIN_METHODS.has(mName)) {
          const recv = resolveExprBinding(callee.expression, depth + 1);
          if (recv && recv.stage === "supertest_resp") return recv;
        }
      }

      if (callee) {
        const sym = resolveSymbol(checker.getSymbolAtLocation(callee), checker);
        if (sym && fnBindings.has(sym)) {
          return fnBindings.get(sym);
        }
      }
      return null;
    }

    if (ts.isIdentifier(e)) {
      const sym = resolveSymbol(checker.getSymbolAtLocation(e), checker);
      return sym ? varBindings.get(sym) ?? null : null;
    }

    if (ts.isPropertyAccessExpression(e)) {
      const base = resolveExprBinding(e.expression, depth + 1);
      return stepProp(base, e.name.text);
    }

    if (ts.isElementAccessExpression(e)) {
      const arg = unwrapTypeAndParens(e.argumentExpression);
      if (arg && (ts.isStringLiteral(arg) || ts.isNoSubstitutionTemplateLiteral(arg))) {
        const base = resolveExprBinding(e.expression, depth + 1);
        return stepProp(base, arg.text);
      }
      return null;
    }

    return null;
  };

  // Pass 1: identify 1-hop wrapper functions in this file that directly return a route-read call.
  const collectFnWrappers = (node) => {
    let fnSym = null;
    let fnNode = null;
    if (ts.isFunctionDeclaration(node) && node.name && node.body) {
      fnSym = checker.getSymbolAtLocation(node.name);
      fnNode = node;
    } else if (ts.isVariableDeclaration(node) && ts.isIdentifier(node.name) && node.initializer) {
      const init = unwrapTypeAndParens(node.initializer);
      if (init && (ts.isArrowFunction(init) || ts.isFunctionExpression(init))) {
        fnSym = checker.getSymbolAtLocation(node.name);
        fnNode = init;
      }
    } else if (ts.isMethodDeclaration(node) && node.body) {
      fnSym = checker.getSymbolAtLocation(node.name);
      fnNode = node;
    }
    if (fnSym && fnNode) {
      const returns = returnExprsOfFn(fnNode);
      if (returns.length === 1) {
        const ret = unwrapAwaitAndTypes(returns[0]);
        if (ret && ts.isCallExpression(ret)) {
          const info = resolveRouteReadInfo(ret, checker);
          if (info) fnBindings.set(fnSym, info);
        }
      }
    }
    ts.forEachChild(node, collectFnWrappers);
  };
  collectFnWrappers(sf);

  const bindPattern = (pat, binding) => {
    if (!pat || !binding) return;
    if (ts.isIdentifier(pat)) {
      const sym = checker.getSymbolAtLocation(pat);
      if (sym) varBindings.set(sym, binding);
      return;
    }
    if (ts.isObjectBindingPattern(pat)) {
      for (const el of pat.elements) {
        if (el.dotDotDotToken) continue;
        const propName = literalPropKey(el.propertyName ?? el.name);
        if (propName === null) continue;
        const next = stepProp(binding, propName);
        if (!next) continue;
        if (next.stage === "payload" && next.prefix.length > 0) {
          const hasFb = Boolean(el.initializer);
          emitRead(el, next.ownerId, next.prefix, hasFb);
        }
        bindPattern(el.name, next);
      }
    }
  };

  // Pass 2: track local aliases/destructuring and emit wire_field reads on tracked payloads.
  const walk = (node) => {
    if (ts.isVariableDeclaration(node) && node.initializer) {
      const b = resolveExprBinding(node.initializer);
      if (b) bindPattern(node.name, b);
    }

    if (ts.isPropertyAccessExpression(node)) {
      const isDirectCallee =
        node.parent &&
        ts.isCallExpression(node.parent) &&
        unwrapParens(node.parent.expression) === node;
      if (!isDirectCallee) {
        const b = resolveExprBinding(node);
        if (b && b.stage === "payload" && b.prefix.length > 0) {
          emitRead(node, b.ownerId, b.prefix, hasFallbackParent(node));
        }
      }
    } else if (ts.isElementAccessExpression(node)) {
      const arg = unwrapTypeAndParens(node.argumentExpression);
      if (arg && (ts.isStringLiteral(arg) || ts.isNoSubstitutionTemplateLiteral(arg))) {
        const b = resolveExprBinding(node);
        if (b && b.stage === "payload" && b.prefix.length > 0) {
          emitRead(node, b.ownerId, b.prefix, hasFallbackParent(node));
        }
      }
    }

    ts.forEachChild(node, walk);
  };
  walk(sf);
}

function emitRouteRead(ctx, callNode, method, urlArg, base) {
  const uncertain = () =>
    ctx.addUncertainty(ctx.relPath, null, "dynamic_route_read", truncateDetail(callNode.getText(ctx.sf)), callNode);
  if (method === null || !urlArg) {
    uncertain();
    return;
  }
  const url = classifyUrlParts(urlParts(urlArg, ctx.checker), ctx.checker);
  if (url.origin === "external") return;
  if (url.origin === "unknown") {
    uncertain();
    return;
  }
  let path = url.path;
  if (url.origin === "relative") {
    if (base.origin === "external") return;
    if (base.origin === "unknown") {
      uncertain();
      return;
    }
    path = joinUrlPaths(base.path, path);
  }
  pushRouteContract(
    ctx.contracts,
    ctx.relPath,
    makeSpan(callNode, ctx.sf, ctx.relPath),
    "read",
    routeKeyParts(method, path),
  );
}

// `request` bound to the supertest module: an ES import or `const request = require('supertest')`.
function isSupertestIdent(ident, checker) {
  if (!ident || !ts.isIdentifier(ident)) return false;
  if (importedModuleOf(ident, checker) === "supertest") return true;
  const sym = checker.getSymbolAtLocation(ident);
  const decl = sym && sym.declarations ? sym.declarations[0] : undefined;
  return Boolean(decl && ts.isVariableDeclaration(decl) && decl.initializer && isRequireOf(decl.initializer, "supertest"));
}

// `request(app)` or `request.agent(app)` with `request` from supertest, where `app` resolves to an `express()` app
// (or `app.listen()` / `http.createServer(app)` of one) that is the program's only root app. A route key carries no
// app, so with several root apps (or a URL target, or an unresolved one) the target's routes are not certain: no read.
// The Express app a supertest target is: the app itself, `app.listen(...)`, `http.createServer(app)`, or a const
// bound to one of those. Null when it is anything else (a URL, an unresolved value).
function supertestTargetApp(expr, checker, depth) {
  const e = unwrapTypeAndParens(expr);
  if (!e || depth > 4) return null;
  if (ts.isCallExpression(e) && !expressFactoryOf(e, checker)) {
    const c = unwrapTypeAndParens(e.expression);
    if (c && ts.isPropertyAccessExpression(c) && c.name.text === "listen") {
      return supertestTargetApp(c.expression, checker, depth + 1);
    }
    const isCreate = c && ((ts.isIdentifier(c) && c.text === "createServer") ||
      (ts.isPropertyAccessExpression(c) && c.name.text === "createServer"));
    return isCreate && e.arguments[0] ? supertestTargetApp(e.arguments[0], checker, depth + 1) : null;
  }
  if (ts.isIdentifier(e)) {
    let sym = checker.getSymbolAtLocation(e);
    if (sym && sym.flags & ts.SymbolFlags.Alias) sym = checker.getAliasedSymbol(sym);
    const decl = sym && sym.declarations ? sym.declarations[0] : undefined;
    const init = decl && ts.isVariableDeclaration(decl) && decl.initializer ? unwrapTypeAndParens(decl.initializer) : null;
    if (init && ts.isCallExpression(init) && !expressFactoryOf(init, checker)) {
      return supertestTargetApp(init, checker, depth + 1);
    }
  }
  const r = expressRouterOf(e, checker);
  return r && r.kind === "app" ? r : null;
}

function isSupertestCall(call, checker) {
  const callee = unwrapTypeAndParens(call.expression);
  if (!callee) return false;
  const isRequest = ts.isIdentifier(callee)
    ? isSupertestIdent(callee, checker)
    : ts.isPropertyAccessExpression(callee) && callee.name.text === "agent" &&
      isSupertestIdent(unwrapTypeAndParens(callee.expression), checker);
  if (!isRequest || !expressIndex || expressIndex.rootApps.size !== 1) return false;
  const app = call.arguments[0] ? supertestTargetApp(call.arguments[0], checker, 0) : null;
  return Boolean(app && app.kind === "app" && expressIndex.rootApps.has(app.key));
}

function extractRouteFacts(callNode, ctx) {
  const expr = unwrapParens(callNode.expression);
  if (!expr) return;
  const args = callNode.arguments;

  if (ts.isIdentifier(expr) && expr.text === "fetch") {
    if (!args[0]) return;
    ctx.addResolvedSite(callNode);
    const method = args.length > 1 ? fetchMethodOf(args[1]) : "GET";
    emitRouteRead(ctx, callNode, method, args[0], ROOT_BASE);
    return;
  }

  // A call of a fetch helper (`api("POST", "/orders")`) reads the route its path argument names.
  if (ts.isIdentifier(expr)) {
    const helper = fetchHelperOf(expr, ctx.checker);
    if (!helper || !helper.shape || !args[helper.shape.pathIndex]) return;
    const { fn, shape } = helper;
    // A spread argument at or before the positions used hides which argument is which: not readable.
    const used = Math.max(shape.pathIndex, typeof shape.method === "string" ? -1 : shape.method.param);
    const spread = args.slice(0, used + 1).some((a) => ts.isSpreadElement(a));
    const method = spread ? null
      : typeof shape.method === "string" ? shape.method : helperMethodOf(fn, shape.method.param, args);
    ctx.addResolvedSite(callNode);
    emitRouteRead(ctx, callNode, method, args[shape.pathIndex], ROOT_BASE);
    return;
  }

  if (!ts.isPropertyAccessExpression(expr)) return;
  const verb = expr.name.text;
  const recv = unwrapTypeAndParens(expr.expression);
  // supertest: `request(app).get(path)` / `request.agent(app).get(path)` reads the app's route (from its root).
  if (recv && ts.isCallExpression(recv) && ROUTE_VERBS.has(verb) && args[0] && isSupertestCall(recv, ctx.checker)) {
    ctx.addResolvedSite(callNode);
    emitRouteRead(ctx, callNode, verb.toUpperCase(), args[0], ROOT_BASE);
    return;
  }
  if (!recv || !ts.isIdentifier(recv)) return;

  if (importedModuleOf(recv, ctx.checker) === "msw") {
    if (!ROUTE_VERBS.has(verb) || !args[0]) return;
    ctx.addResolvedSite(callNode);
    const url = classifyUrlParts(urlParts(args[0], ctx.checker), ctx.checker);
    // External or unreadable handler paths and MSW wildcards are not exact routes: no define.
    if (url.origin === "external" || url.origin === "unknown" || url.path.includes("*")) return;
    const rk = routeKeyParts(verb, url.path);
    pushRouteContract(
      ctx.contracts,
      ctx.relPath,
      makeSpan(callNode, ctx.sf, ctx.relPath),
      "define",
      rk,
      handlerIdsOf([args[1]], ctx.checker),
      registrationHash(args.slice(1), ctx.sf),
    );
    if (args[1]) {
      extractMswWireDefines(args[1], wireOwnerForRoute(rk), ctx);
    }
    return;
  }

  if (!ROUTE_VERBS.has(verb)) return;
  const client = axiosClientOf(recv, ctx.checker);
  if (!client || !args[0]) return;
  ctx.addResolvedSite(callNode);
  emitRouteRead(ctx, callNode, verb.toUpperCase(), args[0], client.base);
}

// --- Express route defines (language-neutral `route` kind, owner `http:app`) -----------------------------
//
// Routers are found by import, so no node_modules is needed: `express()` (the default import called) is an app,
// the root of every prefix; `Router()` / `express.Router()` is a router. `R.get/post/.../all(path, ...)` and
// `R.route(path).get(...)` register routes; `R.use([path,] ...routers)` mounts routers under a prefix, across files
// through imports and `export default`. Every file on the mount chain carries the define, so a prefix edit in a
// mounting file is a contract change there. A router no app mounts gets the `**` prefix; a non-constant path is a
// scoped `unresolved_route_path` uncertainty. Express `*` matches any run of segments (`**`).

const EXPRESS_VERBS = new Set([...ROUTE_VERBS, "all"]);
let expressIndexProgram = null;
let expressIndex = null;

function isRequireOf(expr, mod) {
  const e = unwrapTypeAndParens(expr);
  return Boolean(
    e &&
      ts.isCallExpression(e) &&
      ts.isIdentifier(e.expression) &&
      e.expression.text === "require" &&
      e.arguments.length === 1 &&
      ts.isStringLiteralLike(e.arguments[0]) &&
      e.arguments[0].text === mod,
  );
}

// How an identifier binds the `express` module: "default" (the callable module, by ES import, `import x =
// require()` or CommonJS `require()`), "Router" (the named export, imported or destructured), or null.
function expressBindingOf(ident, checker) {
  if (!ident || !ts.isIdentifier(ident)) return null;
  const sym = checker.getSymbolAtLocation(ident);
  const decl = sym && sym.declarations ? sym.declarations[0] : undefined;
  if (!decl) return null;
  if (ts.isImportSpecifier(decl)) {
    if (importedModuleOf(ident, checker) !== "express") return null;
    return (decl.propertyName ?? decl.name).text === "Router" ? "Router" : null;
  }
  if (ts.isImportClause(decl) || ts.isNamespaceImport(decl)) {
    return importedModuleOf(ident, checker) === "express" ? "default" : null;
  }
  if (ts.isImportEqualsDeclaration(decl)) {
    const ref = decl.moduleReference;
    return ts.isExternalModuleReference(ref) && ts.isStringLiteralLike(ref.expression) && ref.expression.text === "express"
      ? "default"
      : null;
  }
  if (ts.isVariableDeclaration(decl) && decl.initializer && isRequireOf(decl.initializer, "express")) return "default";
  if (ts.isBindingElement(decl)) {
    const vd = decl.parent && decl.parent.parent;
    if (vd && ts.isVariableDeclaration(vd) && vd.initializer && isRequireOf(vd.initializer, "express")) {
      const name = decl.propertyName ?? decl.name;
      return ts.isIdentifier(name) && name.text === "Router" ? "Router" : null;
    }
  }
  return null;
}

function expressFactoryOf(call, checker) {
  const callee = unwrapTypeAndParens(call.expression);
  if (!callee) return null;
  if (ts.isIdentifier(callee)) {
    const binding = expressBindingOf(callee, checker);
    if (binding === "Router") return "router";
    if (binding === "default") return "app";
    return null;
  }
  if (isRequireOf(callee, "express")) return "app"; // require('express')()
  if (ts.isPropertyAccessExpression(callee) && callee.name.text === "Router") {
    const owner = unwrapTypeAndParens(callee.expression);
    if (owner && (expressBindingOf(owner, checker) === "default" || isRequireOf(owner, "express"))) return "router";
  }
  return null;
}

function expressRouterOf(expr, checker, depth = 0) {
  const e = unwrapTypeAndParens(expr);
  if (!e || depth > 12) return null;
  if (ts.isCallExpression(e)) {
    const kind = expressFactoryOf(e, checker);
    if (kind) return { key: `${e.getSourceFile().fileName}:${e.getStart()}`, kind };
    const callee = unwrapTypeAndParens(e.expression);
    if (callee && ts.isPropertyAccessExpression(callee) && callee.name.text === "use") {
      return expressRouterOf(callee.expression, checker, depth + 1); // R.use(...) returns R
    }
    return null;
  }
  if (ts.isIdentifier(e)) {
    let sym = checker.getSymbolAtLocation(e);
    if (sym && sym.flags & ts.SymbolFlags.Alias) sym = checker.getAliasedSymbol(sym);
    const decl = sym ? sym.valueDeclaration ?? (sym.declarations ? sym.declarations[0] : undefined) : undefined;
    if (!decl) return null;
    if (ts.isVariableDeclaration(decl) && decl.initializer) return expressRouterOf(decl.initializer, checker, depth + 1);
    if (ts.isExportAssignment(decl)) return expressRouterOf(decl.expression, checker, depth + 1);
  }
  return null;
}

// The routers a `use` argument mounts: one router, or each router of an array literal.
function expressRoutersIn(arg, checker) {
  const a = unwrapTypeAndParens(arg);
  if (a && ts.isArrayLiteralExpression(a)) return a.elements.flatMap((el) => expressRoutersIn(el, checker));
  const r = a ? expressRouterOf(a, checker) : null;
  return r ? [r] : [];
}

function literalPath(arg) {
  const a = unwrapTypeAndParens(arg);
  if (a && (ts.isStringLiteral(a) || ts.isNoSubstitutionTemplateLiteral(a))) return a.text;
  return null;
}

// The constant path strings of an expression: a literal, a constant (by its string literal type, so imported
// and `as const` values resolve), a union of them, or an array of those. Null when not a constant path.
function constantPaths(arg, checker) {
  const a = unwrapTypeAndParens(arg);
  if (!a) return null;
  const lit = literalPath(a);
  if (lit !== null) return [lit];
  if (ts.isArrayLiteralExpression(a)) {
    const out = [];
    for (const el of a.elements) {
      const v = constantPaths(el, checker);
      if (!v) return null;
      out.push(...v);
    }
    return out.length > 0 ? out : null;
  }
  const t = checker.getTypeAtLocation(a);
  const parts = t.isUnion() ? t.types : [t];
  if (parts.length > 0 && parts.every((p) => p.isStringLiteral())) return parts.map((p) => p.value);
  return null;
}

// The prefixes of a `use` call's first argument: its constant paths, `DARK_MOUNT` for a path Rung can't read (a
// template, a regex, a string, or an untyped value), or null when the argument is not a path (a router or a
// typed middleware function, or a call such as `cors()`).
const DARK_MOUNT = "dark";

function mountPrefixesOf(arg, checker) {
  const a = unwrapTypeAndParens(arg);
  if (!a || expressRoutersIn(a, checker).length > 0) return null;
  const paths = constantPaths(a, checker);
  if (paths) return paths;
  if (ts.isArrowFunction(a) || ts.isFunctionExpression(a)) return null;
  if (ts.isCallExpression(a)) {
    // `cors()`, `express.static('x')`: middleware (untyped without node_modules); a call returning a string is a path.
    return checker.getTypeAtLocation(a).flags & ts.TypeFlags.StringLike ? DARK_MOUNT : null;
  }
  if (ts.isArrayLiteralExpression(a)) {
    // An array of middleware is not a path; an array with an unreadable path element is.
    return a.elements.every((el) => mountPrefixesOf(el, checker) === null) ? null : DARK_MOUNT;
  }
  const t = checker.getTypeAtLocation(a);
  if (t.getCallSignatures().length > 0) return null;
  return DARK_MOUNT;
}

// Express path syntax to the language-neutral route form: a `*` or Express 5 `*name` segment matches any run of
// segments (a partial `*.json` stays literal, never wider),
// and an Express 5 optional group `{/...}` may add segments, so it is `/**` too.
function expressRouteTail(path) {
  return path
    .replace(/\{\/[^}]*\}/g, "/**")
    .split("/")
    .map((seg) => (/^\*[A-Za-z_$]*$/.test(seg) ? "**" : seg))
    .join("/");
}

function buildExpressIndex(program, checker) {
  const routes = [];
  const mounts = [];
  const unresolved = [];
  const routers = new Map();
  for (const sf of program.getSourceFiles()) {
    if (sf.isDeclarationFile || sf.fileName.split("/").includes("node_modules")) continue;
    const rel = absToRel(sf.fileName);
    if (rel === null || isTestFilePath(rel)) continue;
    if (!sf.text.includes("express") && !sf.text.includes(".use(")) continue;
    const visit = (node) => {
      if (ts.isCallExpression(node)) {
        const callee = unwrapTypeAndParens(node.expression);
        if (callee && ts.isPropertyAccessExpression(callee)) {
          const name = callee.name.text;
          if (name === "use") {
            const parent = expressRouterOf(callee.expression, checker);
            if (parent) {
              routers.set(parent.key, parent.kind);
              const args = node.arguments;
              const prefixes = args[0] ? mountPrefixesOf(args[0], checker) : null;
              const rest = prefixes !== null ? args.slice(1) : args;
              const children = rest.flatMap((arg) => expressRoutersIn(arg, checker));
              for (const child of children) {
                routers.set(child.key, child.kind);
                if (prefixes === DARK_MOUNT) {
                  mounts.push({ parent: parent.key, child: child.key, prefix: null, file: rel });
                } else {
                  for (const prefix of prefixes ?? [""]) {
                    mounts.push({ parent: parent.key, child: child.key, prefix, file: rel });
                  }
                }
              }
              if (prefixes === DARK_MOUNT && children.length > 0) {
                unresolved.push({
                  file: rel,
                  span: makeSpan(node, sf, rel),
                  kind: "unresolved_mount_path",
                  detail: truncateDetail(node.getText(sf)),
                });
              }
            }
          } else if (EXPRESS_VERBS.has(name)) {
            let recv = unwrapTypeAndParens(callee.expression);
            let router = null;
            let pathArg = node.arguments[0];
            let viaRoute = false;
            // R.route(path).get(...).post(...): walk the verb chain down to the route() call.
            let cur = recv;
            while (cur && ts.isCallExpression(cur)) {
              const c = unwrapTypeAndParens(cur.expression);
              if (!c || !ts.isPropertyAccessExpression(c)) break;
              if (c.name.text === "route") {
                router = expressRouterOf(c.expression, checker);
                pathArg = cur.arguments[0];
                viaRoute = true;
                break;
              }
              if (!EXPRESS_VERBS.has(c.name.text)) break;
              cur = unwrapTypeAndParens(c.expression);
            }
            if (!router && !viaRoute) router = expressRouterOf(recv, checker);
            // A route takes a handler; a one-argument `app.get('env')` reads a setting.
            if (router && (viaRoute || node.arguments.length >= 2)) {
              routers.set(router.key, router.kind);
              const paths = pathArg ? constantPaths(pathArg, checker) : null;
              const span = makeSpan(node, sf, rel);
              if (paths === null) {
                unresolved.push({ file: rel, span, kind: "unresolved_route_path", detail: truncateDetail(node.getText(sf)) });
              } else {
                const method = name === "all" ? "*" : name.toUpperCase();
                const handlers = viaRoute ? Array.from(node.arguments) : Array.from(node.arguments).slice(1);
                const bodyHash = registrationHash(handlers, sf);
                for (const path of paths) routes.push({ router: router.key, method, path, file: rel, span, handlers, bodyHash });
              }
            }
          }
        }
      }
      ts.forEachChild(node, visit);
    };
    visit(sf);
  }
  const memo = new Map();
  // A router's prefixes from the app down. An app nothing mounts is a root; a router nothing mounts gets `**`; a
  // router reached only through unreadable (dark) mounts gets none, so it defines nothing rather than guess.
  const prefixesOf = (key, seen) => {
    if (memo.has(key)) return memo.get(key);
    const incoming = mounts.filter((m) => m.child === key);
    if (incoming.length === 0 && routers.get(key) === "app") return [{ prefix: "", contrib: new Set() }];
    if (seen.has(key)) return [];
    seen.add(key);
    const out = [];
    for (const m of incoming) {
      if (m.prefix === null) continue;
      for (const pp of prefixesOf(m.parent, seen)) {
        out.push({ prefix: joinUrlPaths(pp.prefix, m.prefix), contrib: new Set([...pp.contrib, m.file]) });
      }
    }
    seen.delete(key);
    const result = out.length > 0 || incoming.length > 0 ? out : [{ prefix: "**", contrib: new Set() }];
    memo.set(key, result);
    return result;
  };
  const byFile = new Map();
  const wireByFile = new Map();
  const add = (file, entry) => {
    if (!byFile.has(file)) byFile.set(file, []);
    byFile.get(file).push(entry);
  };
  const addWire = (file, entry) => {
    if (!wireByFile.has(file)) wireByFile.set(file, []);
    wireByFile.get(file).push(entry);
  };
  for (const r of routes) {
    const tail = expressRouteTail(r.path);
    const handlers = handlerIdsOf(r.handlers ?? [], checker);
    for (const pp of prefixesOf(r.router, new Set())) {
      const keyParts = routeKeyParts(r.method, joinUrlPaths(pp.prefix, tail));
      for (const file of new Set([r.file, ...pp.contrib])) add(file, { keyParts, span: r.span, handlers, bodyHash: r.bodyHash });
      if (pp.prefix !== "**") {
        const wireOwner = wireOwnerForRoute(keyParts);
        for (const hExpr of r.handlers ?? []) {
          const fnNode = resolveExpressHandlerFn(hExpr, checker);
          if (!fnNode) continue;
          for (const wEntry of extractExpressHandlerWireDefines(fnNode, wireOwner, checker)) {
            addWire(wEntry.file, wEntry);
          }
        }
      }
    }
  }
  const rootApps = new Set(
    [...routers].filter(([key, kind]) => kind === "app" && !mounts.some((m) => m.child === key)).map(([key]) => key),
  );
  return { byFile, wireByFile, unresolved, rootApps };
}

function expressFactsFor(relPath, contracts, uncertainties) {
  if (!expressIndex) return;
  const seen = new Set();
  for (const entry of expressIndex.byFile.get(relPath) ?? []) {
    const k = `${entry.keyParts.join("\u0000")}|${entry.span.file}:${entry.span.line}:${entry.span.col}`;
    if (seen.has(k)) continue;
    seen.add(k);
    pushRouteContract(contracts, relPath, entry.span, "define", entry.keyParts, entry.handlers, entry.bodyHash);
  }
  const seenWire = new Set();
  for (const entry of expressIndex.wireByFile?.get(relPath) ?? []) {
    const k = `${entry.ownerId}|${entry.keyParts.join("\u0000")}|${entry.span.file}:${entry.span.line}:${entry.span.col}`;
    if (seenWire.has(k)) continue;
    seenWire.add(k);
    pushWireFieldContract(contracts, relPath, entry.span, entry.ownerId, entry.keyParts, "define", false);
  }
  for (const u of expressIndex.unresolved) {
    if (u.file !== relPath) continue;
    const idHash = sha256Text(`${relPath}|${u.span.line}:${u.span.col}|${u.kind}|${u.detail}`);
    uncertainties.push({
      id: `unc:${idHash.slice(7, 23)}`,
      scope_file: relPath,
      scope_symbol: `ts:${relPath}#*`,
      kind: u.kind,
      detail: u.detail,
      span: u.span,
    });
  }
}

// A declaration with nothing to read: a type, or a function no code in the repository implements.
function isTypeOnlyDecl(d) {
  if (ts.isFunctionDeclaration(d) || ts.isMethodDeclaration(d)) {
    return !(d.symbol?.declarations ?? [d]).some((other) => other.body);
  }
  return (
    ts.isInterfaceDeclaration(d) || ts.isTypeAliasDeclaration(d) || ts.isPropertySignature(d) || ts.isMethodSignature(d)
  );
}

function valueReaderFor(sf, relPath, checker, printer) {
  const program = service.getProgram();
  return createValueReader(ts, {
    sf, relPath, checker, printer, canonicalNodeText, sha256Text, paramKeyOf, symbolToId, declToSymbolId, resolveSymbol,
    resolveTargetInfoFromCall, getCalleeCallableDecl, getRelPathForSourceFile, unwrapTypeAndParens,
    isTypeOnly: isTypeOnlyDecl,
    isDefaultLibrary: (file) => program.isSourceFileDefaultLibrary(file),
  });
}

// Value facts of every module-level function, constant, class member, object member and enum member of a file.
function extractValues(sf, reader) {
  const out = [];
  const isFn = (n) => ts.isArrowFunction(n) || ts.isFunctionExpression(n);
  const add = (decl, node) => {
    const info = declToSymbolId(decl);
    if (info) out.push(...reader.factsForSymbol(info.id, node));
  };
  const addObjectMembers = (lit) => {
    for (const prop of lit.properties) {
      if (!declToSymbolId(prop)) continue;
      if (ts.isMethodDeclaration(prop) || ts.isGetAccessorDeclaration(prop)) add(prop, prop);
      else if (ts.isShorthandPropertyAssignment(prop)) add(prop, prop.name);
      else if (ts.isPropertyAssignment(prop)) {
        const init = unwrapTypeAndParens(prop.initializer);
        add(prop, init);
        if (ts.isObjectLiteralExpression(init)) addObjectMembers(init);
      }
    }
  };
  for (const stmt of sf.statements) {
    if (ts.isFunctionDeclaration(stmt) && stmt.body) add(stmt, stmt);
    else if (ts.isVariableStatement(stmt)) {
      for (const decl of stmt.declarationList.declarations) {
        const info = declToSymbolId(decl);
        if (!info) continue;
        if (!decl.initializer) {
          out.push(...reader.factsForVariable(info.id, decl));
          continue;
        }
        const init = unwrapTypeAndParens(decl.initializer);
        if (isFn(init)) add(decl, init);
        else {
          const line = getStartLineCol(decl, sf)[0];
          out.push(...reader.factsForVariable(info.id, decl).map((fact) => ({ ...fact, line })));
        }
        if (ts.isObjectLiteralExpression(init)) addObjectMembers(init);
      }
    } else if (ts.isClassDeclaration(stmt)) {
      const cls = declToSymbolId(stmt);
      if (cls) out.push(...reader.factsForClass(cls.id, stmt));
      for (const member of stmt.members) {
        if ((ts.isMethodDeclaration(member) || ts.isGetAccessorDeclaration(member) ||
          ts.isConstructorDeclaration(member)) && member.body) add(member, member);
        else if (ts.isPropertyDeclaration(member) && member.initializer) add(member, unwrapTypeAndParens(member.initializer));
      }
    } else if (ts.isEnumDeclaration(stmt)) {
      for (const member of stmt.members) {
        const info = declToSymbolId(member);
        if (info) out.push(reader.enumFact(info.id, member));
      }
    }
  }
  return out;
}

function extractFileFacts(sf, relPath, checker, printer) {
  const reader = valueReaderFor(sf, relPath, checker, printer);
  const exportsByDecl = collectExportsMap(sf, checker);
  const symbols = extractSymbols(sf, relPath, checker, printer, exportsByDecl);
  const references = [];
  const contracts = [];
  const uncertainties = [];
  const resolvedSiteKeys = new Set();
  const resolvedSites = [];
  const uncSiteKeys = new Set();

  const moduleSourceId = `ts:${relPath}#<module>`;

  const addResolvedSite = (node) => {
    const [line, col] = getStartLineCol(node, sf);
    const k = `${line}:${col}`;
    if (!resolvedSiteKeys.has(k)) {
      resolvedSiteKeys.add(k);
      resolvedSites.push([line, col]);
    }
  };

  const addUncertainty = (scopeFile, scopeSymbol, kind, detail, node) => {
    const span = makeSpan(node, sf, relPath);
    // a chain `a.make().run()` starts both calls at one place: an unresolved_ref keeps each declaring file
    const uKey = kind === "unresolved_ref" ? `${span.line}:${span.col}:${kind}:${scopeFile}` : `${span.line}:${span.col}:${kind}`;
    if (uncSiteKeys.has(uKey)) return;
    uncSiteKeys.add(uKey);
    const idHash = sha256Text(`${relPath}|${span.line}:${span.col}|${kind}|${detail}`);
    uncertainties.push({
      id: `unc:${idHash.slice(7, 23)}`,
      scope_file: scopeFile,
      scope_symbol: scopeSymbol,
      kind,
      detail,
      span,
    });
  };

  const getEnclosingSourceId = (node) => {
    let cur = node.parent;
    while (cur && !ts.isSourceFile(cur)) {
      if (
        (ts.isArrowFunction(cur) || ts.isFunctionExpression(cur)) &&
        cur.parent &&
        ts.isVariableDeclaration(cur.parent)
      ) {
        const info = declToSymbolId(cur.parent);
        if (info) return info.id;
      }
      const info = declToSymbolId(cur);
      if (info) return info.id;
      cur = cur.parent;
    }
    return moduleSourceId;
  };

  const visit = (node) => {
    if (ts.isCallExpression(node)) {
      extractTanStackContracts(node, sf, relPath, checker, contracts);
      extractRouteFacts(node, {
        sf,
        relPath,
        checker,
        contracts,
        addUncertainty,
        addResolvedSite,
      });

      const expr = unwrapParens(node.expression);
      const sourceId = getEnclosingSourceId(node);

      if (expr && ts.isElementAccessExpression(expr)) {
        // ElementAccessExpression visitor below will record resolved site or computed_access.
        // If parenthesized around expr shifted start col, mark call site covered only when static.
        const arg = unwrapParens(expr.argumentExpression);
        if (!isDynamicElementAccess(expr) && arg) {
          addResolvedSite(node);
        } else if (expr.getStart(sf) !== node.getStart(sf)) {
          const scopeInfo = resolveFileScopeOfExpr(expr.expression, relPath, checker);
          addUncertainty(
            scopeInfo.relPath,
            `ts:${scopeInfo.relPath}#*`,
            "computed_access",
            truncateDetail(node.getText(sf)),
            node,
          );
        }
        ts.forEachChild(node, visit);
        return;
      }

      if (
        expr &&
        (expr.kind === ts.SyntaxKind.SuperKeyword || expr.kind === ts.SyntaxKind.ImportKeyword)
      ) {
        addResolvedSite(node);
        if (expr.kind === ts.SyntaxKind.SuperKeyword) {
          const sig = checker.getResolvedSignature(node);
          const targetInfo = resolveTargetInfoFromCall(null, sig);
          if (targetInfo) {
            const callableDecl = getCalleeCallableDecl(null, sig);
            const argsInfo = callableDecl
              ? computeBoundCallArgs(node.arguments, callableDecl.parameters, sf, printer)
              : { explicit_args: [], defaulted_args: [] };
            references.push({
              source_id: sourceId,
              target_id: targetInfo.id,
              kind: "call",
              arity: arityOfCall(node),
              span: makeSpan(node, sf, relPath),
              explicit_args: argsInfo.explicit_args,
              defaulted_args: argsInfo.defaulted_args,
              confidence: "exact",
              scope: targetInfo.relPath,
              detail: truncateDetail(node.getText(sf)),
              args: reader.argsOf(node, callableDecl?.parameters),
            });
          }
        }
        ts.forEachChild(node, visit);
        return;
      }

      // Check local variable initialized from a dynamic element access (e.g. const f = ns[name]; f();)
      const directSym = expr ? checker.getSymbolAtLocation(expr) : undefined;
      if (
        directSym &&
        directSym.valueDeclaration &&
        ts.isVariableDeclaration(directSym.valueDeclaration) &&
        directSym.valueDeclaration.initializer
      ) {
        const varInit = unwrapParens(directSym.valueDeclaration.initializer);
        if (varInit && isDynamicElementAccess(varInit)) {
          const scopeInfo = resolveFileScopeOfExpr(varInit.expression, relPath, checker);
          addUncertainty(
            scopeInfo.relPath,
            `ts:${scopeInfo.relPath}#*`,
            "computed_access",
            truncateDetail(varInit.getText(sf)),
            node,
          );
          ts.forEachChild(node, visit);
          return;
        }
      }

      const sym = resolveSymbol(directSym, checker);
      const exprType = expr ? checker.getTypeAtLocation(expr) : undefined;
      const recvType =
        expr && ts.isPropertyAccessExpression(expr)
          ? checker.getTypeAtLocation(expr.expression)
          : undefined;
      const sig = checker.getResolvedSignature(node);

      if (isExplicitAny(exprType) || (recvType && isExplicitAny(recvType))) {
        const scopeInfo =
          expr && ts.isPropertyAccessExpression(expr)
            ? resolveFileScopeOfExpr(expr.expression, relPath, checker)
            : { relPath };
        const calleeDetail = expr ? `${truncateDetail(expr.getText(sf))}()` : truncateDetail(node.getText(sf));
        addUncertainty(
          scopeInfo.relPath,
          `ts:${scopeInfo.relPath}#*`,
          "any_access",
          calleeDetail,
          node,
        );
      } else {
        const hasCallSigs = Boolean(exprType && exprType.getCallSignatures().length > 0);
        const valid =
          !isAnyOrError(exprType) &&
          (hasValidDecl(sym) || Boolean(sig?.declaration) || hasCallSigs);
        if (valid) {
          addResolvedSite(node);
          const targetInfo = resolveTargetInfoFromCall(sym, sig);
          if (targetInfo) {
            const callableDecl = getCalleeCallableDecl(sym, sig);
            const argsInfo = callableDecl
              ? computeBoundCallArgs(node.arguments, callableDecl.parameters, sf, printer)
              : { explicit_args: [], defaulted_args: [] };
            references.push({
              source_id: sourceId,
              target_id: targetInfo.id,
              kind: "call",
              arity: arityOfCall(node),
              span: makeSpan(node, sf, relPath),
              explicit_args: argsInfo.explicit_args,
              defaulted_args: argsInfo.defaulted_args,
              confidence: "exact",
              scope: targetInfo.relPath,
              detail: truncateDetail(node.getText(sf)),
              args: reader.argsOf(node, callableDecl?.parameters),
              uses: reader.usesOf(node),
            });
          } else {
            const unnamed = inRepoUnnamedCallee(sym, sig);
            if (unnamed) {
              addUncertainty(
                unnamed.relPath,
                `ts:${unnamed.relPath}#*`,
                "unresolved_ref",
                truncateDetail(`call to ${unnamed.name} in ${unnamed.relPath} has no symbol id: ${node.getText(sf)}`),
                node,
              );
            }
          }
        } else {
          const scopeInfo =
            expr && ts.isPropertyAccessExpression(expr)
              ? resolveFileScopeOfExpr(expr.expression, relPath, checker)
              : { relPath };
          const calleeDetail = expr ? `${truncateDetail(expr.getText(sf))}()` : truncateDetail(node.getText(sf));
          addUncertainty(
            scopeInfo.relPath,
            `ts:${scopeInfo.relPath}#*`,
            "unresolved_call",
            calleeDetail,
            node,
          );
        }
      }
      ts.forEachChild(node, visit);
      return;
    }

    if (ts.isTaggedTemplateExpression(node)) {
      const sym = resolveSymbol(checker.getSymbolAtLocation(node.tag), checker);
      const tagType = checker.getTypeAtLocation(node.tag);
      const sig = checker.getResolvedSignature(node);
      if (isExplicitAny(tagType)) {
        addUncertainty(relPath, `ts:${relPath}#*`, "any_access", truncateDetail(node.getText(sf)), node);
      } else if (!isAnyOrError(tagType) && (hasValidDecl(sym) || Boolean(sig?.declaration) || tagType.getCallSignatures().length > 0)) {
        addResolvedSite(node);
        const targetInfo = resolveTargetInfoFromCall(sym, sig);
        if (targetInfo) {
          references.push({
            source_id: getEnclosingSourceId(node),
            target_id: targetInfo.id,
            kind: "call",
            arity: arityOfCall(node),
            span: makeSpan(node, sf, relPath),
            explicit_args: [],
            defaulted_args: [],
            confidence: "exact",
            scope: targetInfo.relPath,
            detail: truncateDetail(node.getText(sf)),
          });
        } else {
          const unnamed = inRepoUnnamedCallee(sym, sig);
          if (unnamed) {
            addUncertainty(
              unnamed.relPath,
              `ts:${unnamed.relPath}#*`,
              "unresolved_ref",
              truncateDetail(`call to ${unnamed.name} in ${unnamed.relPath} has no symbol id: ${node.getText(sf)}`),
              node,
            );
          }
        }
      } else {
        addUncertainty(relPath, `ts:${relPath}#*`, "unresolved_call", truncateDetail(node.getText(sf)), node);
      }
      ts.forEachChild(node, visit);
      return;
    }

    if (ts.isNewExpression(node)) {
      const sym = resolveSymbol(checker.getSymbolAtLocation(node.expression), checker);
      const sig = checker.getResolvedSignature(node);
      const targetInfo = resolveTargetInfoFromCall(sym, sig);
      if (targetInfo) {
        const sourceId = getEnclosingSourceId(node);
        if (sig?.declaration && ts.isConstructorDeclaration(sig.declaration)) {
          const ctorInfo = declToSymbolId(sig.declaration);
          if (ctorInfo) {
            const argsInfo = computeBoundCallArgs(
              node.arguments ?? [],
              sig.declaration.parameters,
              sf,
              printer,
            );
            references.push({
              source_id: sourceId,
              target_id: ctorInfo.id,
              kind: "call",
              arity: arityOfCall(node),
              span: makeSpan(node, sf, relPath),
              explicit_args: argsInfo.explicit_args,
              defaulted_args: argsInfo.defaulted_args,
              confidence: "exact",
              scope: ctorInfo.relPath,
              detail: truncateDetail(node.getText(sf)),
              args: reader.argsOf(node, sig.declaration.parameters),
            });
          }
        }
        references.push({
          source_id: sourceId,
          target_id: targetInfo.id,
          kind: "type_ref",
          span: makeSpan(node, sf, relPath),
          explicit_args: [],
          defaulted_args: [],
          confidence: "exact",
          scope: targetInfo.relPath,
          detail: truncateDetail(node.getText(sf)),
        });
      }
      ts.forEachChild(node, visit);
      return;
    }

    if (ts.isPropertyAccessExpression(node)) {
      const isDirectCallee =
        node.parent &&
        ts.isCallExpression(node.parent) &&
        unwrapParens(node.parent.expression) === node;
      if (!isDirectCallee) {
        const recvType = checker.getTypeAtLocation(node.expression);
        const propSym = resolveSymbol(checker.getSymbolAtLocation(node.name), checker);
        if (isExplicitAny(recvType)) {
          addUncertainty(
            relPath,
            `ts:${relPath}#*`,
            "any_access",
            truncateDetail(node.getText(sf)),
            node,
          );
        } else if (hasValidDecl(propSym)) {
          addResolvedSite(node);
          const targetInfo = symbolToId(propSym);
          if (targetInfo) {
            references.push({
              source_id: getEnclosingSourceId(node),
              target_id: targetInfo.id,
              kind: isWriteTarget(node) ? "write" : "read",
              span: makeSpan(node, sf, relPath),
              explicit_args: [],
              defaulted_args: [],
              confidence: "exact",
              scope: targetInfo.relPath,
              detail: truncateDetail(node.getText(sf)),
              uses: reader.usesOf(node),
              ...(reader.isRendered(node) ? { rendered: true } : {}),
            });
          }
        }
      }
      ts.forEachChild(node, visit);
      return;
    }

    if (ts.isElementAccessExpression(node)) {
      const recvType = checker.getTypeAtLocation(node.expression);
      const arg = unwrapParens(node.argumentExpression);
      const scopeInfo = resolveFileScopeOfExpr(node.expression, relPath, checker);

      if (isExplicitAny(recvType)) {
        addUncertainty(
          scopeInfo.relPath,
          `ts:${scopeInfo.relPath}#*`,
          "any_access",
          truncateDetail(node.getText(sf)),
          node,
        );
        ts.forEachChild(node, visit);
        return;
      }

      if (arg && (ts.isStringLiteral(arg) || ts.isNoSubstitutionTemplateLiteral(arg))) {
        const propSym =
          checker.getPropertyOfType(recvType, arg.text) ??
          resolveSymbol(checker.getSymbolAtLocation(node), checker);
        if (hasValidDecl(propSym) && !isAnyOrError(recvType)) {
          addResolvedSite(node);
          const targetInfo = symbolToId(propSym);
          if (targetInfo) {
            references.push({
              source_id: getEnclosingSourceId(node),
              target_id: targetInfo.id,
              kind: isWriteTarget(node) ? "write" : "read",
              span: makeSpan(node, sf, relPath),
              explicit_args: [],
              defaulted_args: [],
              confidence: "exact",
              scope: targetInfo.relPath,
              detail: truncateDetail(node.getText(sf)),
              uses: reader.usesOf(node),
            });
          }
          ts.forEachChild(node, visit);
          return;
        }
      }

      const isSequenceType = (t) => {
        if (!t) return false;
        if (t.isUnion?.()) {
          const nonNullish = t.types.filter(
            (part) => (part.flags & (ts.TypeFlags.Null | ts.TypeFlags.Undefined)) === 0,
          );
          return nonNullish.length > 0 && nonNullish.every(isSequenceType);
        }
        return (
          checker.isArrayType(t) ||
          checker.isTupleType(t) ||
          (t.flags & ts.TypeFlags.StringLike) !== 0
        );
      };

      const argType = arg ? checker.getTypeAtLocation(arg) : undefined;
      const isIndexedSequence =
        isSequenceType(recvType) &&
        Boolean(
          (arg && ts.isNumericLiteral(arg)) ||
            (argType && (argType.flags & ts.TypeFlags.NumberLike) !== 0),
        );

      if (isIndexedSequence && !isAnyOrError(recvType)) {
        addResolvedSite(node);
      } else {
        addUncertainty(
          scopeInfo.relPath,
          `ts:${scopeInfo.relPath}#*`,
          "computed_access",
          truncateDetail(node.getText(sf)),
          node,
        );
      }
      ts.forEachChild(node, visit);
      return;
    }

    // Member references that are not property accesses: destructuring, object literals contextually typed by an
    // object type, and JSX attributes (props). Each resolves to the member symbol at that location via the checker.
    const addMemberRef = (propSym, node, kind) => {
      if (!propSym || !hasValidDecl(propSym)) return;
      const targetInfo = symbolToId(propSym);
      if (!targetInfo) return;
      references.push({
        source_id: getEnclosingSourceId(node),
        target_id: targetInfo.id,
        kind,
        span: makeSpan(node, sf, relPath),
        explicit_args: [],
        defaulted_args: [],
        confidence: "exact",
        scope: targetInfo.relPath,
        detail: truncateDetail(node.getText(sf)),
      });
    };
    const literalKeyText = (nameNode) =>
      nameNode && (ts.isIdentifier(nameNode) || ts.isStringLiteral(nameNode) || ts.isNumericLiteral(nameNode))
        ? nameNode.text
        : null;

    if (ts.isBindingElement(node) && ts.isObjectBindingPattern(node.parent) && !node.dotDotDotToken) {
      const key = literalKeyText(node.propertyName ?? node.name);
      if (key !== null) {
        const patType = checker.getTypeAtLocation(node.parent);
        if (!isAnyOrError(patType)) {
          addMemberRef(checker.getPropertyOfType(patType, key), node, "read");
        }
      }
    }

    if (
      (ts.isPropertyAssignment(node) || ts.isShorthandPropertyAssignment(node)) &&
      ts.isObjectLiteralExpression(node.parent)
    ) {
      const key = literalKeyText(node.name);
      const ctx = key !== null ? checker.getContextualType(node.parent) : undefined;
      if (ctx && !isAnyOrError(ctx)) {
        addMemberRef(checker.getPropertyOfType(checker.getNonNullableType(ctx), key), node, "write");
      }
    }

    if (ts.isJsxAttribute(node)) {
      const key = literalKeyText(node.name);
      if (key !== null) {
        // The attribute's own symbol is synthesized for the element and has no declaration, so the member is
        // read from the props type of the element's resolved component signature.
        const element = node.parent?.parent;
        const propsType =
          element && (ts.isJsxSelfClosingElement(element) || ts.isJsxOpeningElement(element))
            ? jsxPropsTypeOf(element, checker)
            : undefined;
        let propSym =
          propsType && !isAnyOrError(propsType)
            ? checker.getPropertyOfType(checker.getNonNullableType(propsType), key)
            : undefined;
        if (!hasValidDecl(propSym)) {
          propSym = resolveSymbol(checker.getSymbolAtLocation(node.name), checker);
        }
        addMemberRef(propSym, node, "write");
      }
    }

    if (ts.isTypeReferenceNode(node) || ts.isTypeQueryNode(node)) {
      const nameNode = ts.isTypeReferenceNode(node) ? node.typeName : node.exprName;
      const sym = resolveSymbol(checker.getSymbolAtLocation(nameNode), checker);
      const targetInfo = symbolToId(sym);
      if (targetInfo) {
        references.push({
          source_id: getEnclosingSourceId(node),
          target_id: targetInfo.id,
          kind: "type_ref",
          span: makeSpan(node, sf, relPath),
          explicit_args: [],
          defaulted_args: [],
          confidence: "exact",
          scope: targetInfo.relPath,
          detail: truncateDetail(node.getText(sf)),
        });
      }
    }

    if (ts.isIdentifier(node)) {
      const constant = reader.constantRead(node);
      if (constant) {
        references.push({
          source_id: getEnclosingSourceId(node),
          target_id: constant.id,
          kind: "read",
          span: makeSpan(node, sf, relPath),
          explicit_args: [],
          defaulted_args: [],
          confidence: "exact",
          scope: constant.relPath,
          detail: truncateDetail(node.parent.getText(sf)),
          uses: reader.usesOf(node),
          value_only: true,
        });
      }
    }

    ts.forEachChild(node, visit);
  };

  visit(sf);
  expressFactsFor(relPath, contracts, uncertainties);
  extractWireReadContracts(sf, relPath, checker, contracts);

  return {
    symbols,
    references,
    contracts,
    uncertainties,
    values: extractValues(sf, reader),
    value_files: [...reader.files],
    resolved_sites: resolvedSites,
  };
}

function extractWorker(req) {
  if (!service || !ts) {
    throw new Error("worker not initialized");
  }
  updateVirtualFiles(req.files ?? {});
  const program = service.getProgram();
  if (!program) {
    throw new Error("TypeScript LanguageService failed to create program");
  }
  const checker = program.getTypeChecker();
  const printer = makePrinter();
  if (program !== expressIndexProgram) {
    expressIndex = buildExpressIndex(program, checker);
    expressIndexProgram = program;
  }

  const filesOut = {};
  for (const targetRel of req.targetPaths ?? []) {
    const posixRel = toPosix(targetRel);
    const absPath = relToAbs(posixRel);
    const sf = program.getSourceFile(absPath);
    if (!sf) {
      filesOut[posixRel] = {
        symbols: [],
        references: [],
        contracts: [],
        uncertainties: [],
        resolved_sites: [],
      };
      continue;
    }
    filesOut[posixRel] = extractFileFacts(sf, posixRel, checker, printer);
  }

  return { id: req.id, ok: true, files: filesOut };
}

// Syntactic and semantic diagnostics of target files, on the same warm LanguageService as extract. Used by the
// planner to confirm an `interface` collision: an error new in the merged commit is a real compile break.
function diagnosticsWorker(req) {
  if (!service || !ts) {
    throw new Error("worker not initialized");
  }
  updateVirtualFiles(req.files ?? {});
  const filesOut = {};
  let targets = req.targetPaths ?? [];
  if (req.allFiles) {
    // Every project source file in the program (no declaration files, nothing under node_modules), so a break
    // anywhere in the merge is seen, not only in the files of the interaction.
    const program = service.getProgram();
    targets = (program ? program.getSourceFiles() : [])
      .filter((sf) => !sf.isDeclarationFile && !sf.fileName.split("/").includes("node_modules"))
      .map((sf) => absToRel(sf.fileName))
      .filter((rel) => rel !== null);
  }
  for (const targetRel of targets) {
    const posixRel = toPosix(targetRel);
    const absPath = relToAbs(posixRel);
    const program = service.getProgram();
    if (!program || !program.getSourceFile(absPath)) {
      filesOut[posixRel] = null;
      continue;
    }
    const diags = [...service.getSyntacticDiagnostics(absPath), ...service.getSemanticDiagnostics(absPath)];
    filesOut[posixRel] = diags.map((d) => {
      let line = 0;
      let col = 0;
      if (d.file && typeof d.start === "number") {
        const lc = d.file.getLineAndCharacterOfPosition(d.start);
        line = lc.line + 1;
        col = lc.character + 1;
      }
      return {
        code: d.code,
        line,
        col,
        category: ts.DiagnosticCategory[d.category] ?? String(d.category),
        message: ts.flattenDiagnosticMessageText(d.messageText, "\n"),
      };
    });
  }
  return { id: req.id, ok: true, files: filesOut };
}

function sendResponse(obj) {
  process.stdout.write(JSON.stringify(obj) + "\n");
}

const rl = readline.createInterface({
  input: process.stdin,
  crlfDelay: Infinity,
});

rl.on("line", (line) => {
  const trimmed = line.trim();
  if (!trimmed) return;
  let req;
  try {
    req = JSON.parse(trimmed);
  } catch (err) {
    sendResponse({ id: null, ok: false, error: `invalid JSON request: ${err.message}` });
    return;
  }

  const reqId = req.id ?? null;
  try {
    relPaths = new WeakMap();
    if (req.cmd === "init") {
      sendResponse(initWorker(req));
    } else if (req.cmd === "extract") {
      sendResponse(extractWorker(req));
    } else if (req.cmd === "diagnostics") {
      sendResponse(diagnosticsWorker(req));
    } else if (req.cmd === "shutdown") {
      if (service) {
        try {
          service.dispose();
        } catch {
          // ignore
        }
        service = null;
      }
      process.stdout.write(JSON.stringify({ id: reqId, ok: true }) + "\n", () => {
        rl.close();
        process.exit(0);
      });
    } else {
      sendResponse({ id: reqId, ok: false, error: `unknown cmd: ${String(req.cmd)}` });
    }
  } catch (err) {
    const msg = err && err.stack ? String(err.message || err) : String(err);
    sendResponse({ id: reqId, ok: false, error: msg });
  }
});

rl.on("close", () => {
  if (service) {
    try {
      service.dispose();
    } catch {
      // ignore
    }
    service = null;
  }
  process.exit(0);
});
