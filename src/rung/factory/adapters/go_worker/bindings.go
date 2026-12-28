package main

// Request URLs read through values bound once and through helper parameters (2026-12-22).
//
// Test files wrap the request: `do := func(method, url string) { http.NewRequest(method, url, nil) }`, then
// `do("GET", "/api/users/bob")`, or bind the URL to a local first (`url := base + "/bob"`). The read is taken
// where every piece is known:
//
//   - a local variable bound exactly once (`:=` or `var x = v`), never assigned again, never address-taken and
//     never a range target, stands for its value;
//   - a parameter of a helper stands for the argument at each of the helper's calls, up to maxHelperHops helpers
//     deep. The read is recorded at that call, in the caller's file. A helper is a func literal bound once to a
//     local, or an unexported function without receiver or type parameters (no other package can call it), whose
//     every use is a plain call (no `f(xs...)`, never a value, never reassigned), and whose parameter is never
//     assigned or address-taken. A function in a package directory holding a .go file the loader skipped (a
//     build-constrained file) is no helper: that file's calls are never seen.
//
// Anything else keeps the scoped `dynamic_route_read` at the request, as before: a value that may carry another
// path is never guessed. A helper with no seen call keeps it too (its callers may be in a file never loaded).

import (
	"go/ast"
	"go/token"
	"go/types"
	"os"
	"path"
	"path/filepath"
	"strings"
)

const maxHelperHops = 4

type bindParam struct {
	fn       types.Object // the *types.Func, or the *types.Var a func literal is bound to
	idx      int
	variadic bool
}

type bindUse struct {
	lf   *loadedFile
	call *ast.CallExpr // nil unless the use is the function position of this call
}

type bindIndex struct {
	writes map[types.Object]int
	value  map[types.Object]ast.Expr
	litOf  map[*ast.FuncLit]types.Object
	params map[types.Object]bindParam
	uses   map[types.Object][]bindUse
	// per client call: its reads (possibly at other calls, in other files), and whether they resolved
	memo map[*ast.CallExpr]reqResult
	// reads recorded at a helper's calls, per file of the call
	siteReads map[string][]sitePair
	// package directories holding a .go file the loader skipped
	unloadedDir map[string]bool
}

type reqResult struct {
	pairs []sitePair
	ok    bool
}

type sitePair struct {
	lf     *loadedFile
	site   ast.Node // the span of the read
	snip   ast.Expr // the URL expression an uncertainty shows
	method string
	tmpl   string
}

type locExpr struct {
	e  ast.Expr
	lf *loadedFile
}

func newBindIndex() *bindIndex {
	return &bindIndex{
		writes:      map[types.Object]int{},
		value:       map[types.Object]ast.Expr{},
		litOf:       map[*ast.FuncLit]types.Object{},
		params:      map[types.Object]bindParam{},
		uses:        map[types.Object][]bindUse{},
		memo:        map[*ast.CallExpr]reqResult{},
		siteReads:   map[string][]sitePair{},
		unloadedDir: map[string]bool{},
	}
}

func (b *bindIndex) addParams(info *types.Info, fn types.Object, ft *ast.FuncType) {
	if ft.Params == nil {
		return
	}
	idx := 0
	for _, field := range ft.Params.List {
		_, variadic := field.Type.(*ast.Ellipsis)
		if len(field.Names) == 0 {
			idx++
			continue
		}
		for _, name := range field.Names {
			if obj := info.Defs[name]; obj != nil {
				b.params[obj] = bindParam{fn: fn, idx: idx, variadic: variadic}
			}
			idx++
		}
	}
}

// indexBindings records, for one file, every write of a variable, the one value of a variable bound once, the
// parameters of functions that can be helpers, and every use of a function (or function-valued variable).
func (a *analyzer) indexBindings(lf *loadedFile) {
	b := a.binds
	info := lf.pkg.TypesInfo
	callOf := map[*ast.Ident]*ast.CallExpr{}
	write := func(e ast.Expr, n int) {
		if id, ok := ast.Unparen(e).(*ast.Ident); ok {
			obj := info.Defs[id]
			if obj == nil {
				obj = info.Uses[id]
			}
			if obj != nil {
				b.writes[obj] += n
			}
		}
	}
	ast.Inspect(lf.file, func(n ast.Node) bool {
		switch x := n.(type) {
		case *ast.FuncDecl:
			if x.Recv == nil && x.Type.TypeParams == nil {
				if fn := info.Defs[x.Name]; fn != nil {
					b.addParams(info, fn, x.Type)
				}
			}
		case *ast.FuncLit:
			if fn, ok := b.litOf[x]; ok {
				b.addParams(info, fn, x.Type)
			}
		case *ast.AssignStmt:
			for i, lhs := range x.Lhs {
				write(lhs, 1)
				id, ok := ast.Unparen(lhs).(*ast.Ident)
				if !ok || x.Tok != token.DEFINE || len(x.Lhs) != len(x.Rhs) {
					continue
				}
				if obj := info.Defs[id]; obj != nil {
					b.value[obj] = x.Rhs[i]
					if lit, isLit := ast.Unparen(x.Rhs[i]).(*ast.FuncLit); isLit {
						b.litOf[lit] = obj
					}
				}
			}
		case *ast.ValueSpec:
			for i, id := range x.Names {
				obj := info.Defs[id]
				if obj == nil {
					continue
				}
				b.writes[obj]++
				if len(x.Values) == len(x.Names) {
					b.value[obj] = x.Values[i]
					if lit, isLit := ast.Unparen(x.Values[i]).(*ast.FuncLit); isLit {
						b.litOf[lit] = obj
					}
				}
			}
		case *ast.IncDecStmt:
			write(x.X, 1)
		case *ast.RangeStmt:
			if x.Key != nil {
				write(x.Key, 1)
			}
			if x.Value != nil {
				write(x.Value, 1)
			}
		case *ast.UnaryExpr:
			if x.Op == token.AND {
				write(x.X, 2) // address taken: any write may follow
			}
		case *ast.CallExpr:
			if id, ok := ast.Unparen(x.Fun).(*ast.Ident); ok {
				callOf[id] = x
			}
		case *ast.Ident:
			obj := info.Uses[x]
			if obj == nil {
				break
			}
			if _, isSig := obj.Type().Underlying().(*types.Signature); !isSig {
				break
			}
			b.uses[obj] = append(b.uses[obj], bindUse{lf: lf, call: callOf[x]})
		}
		return true
	})
}

// boundValue follows a local variable bound exactly once to its value, a few steps deep; else it returns e.
func (a *analyzer) boundValue(info *types.Info, e ast.Expr) ast.Expr {
	b := a.binds
	for i := 0; i < 8 && e != nil; i++ {
		id, ok := ast.Unparen(e).(*ast.Ident)
		if !ok {
			return e
		}
		v, ok := info.Uses[id].(*types.Var)
		if !ok || v.Pkg() == nil || v.Parent() == nil || v.Parent() == v.Pkg().Scope() {
			return e // not a local variable (a package variable may be written from anywhere)
		}
		if _, isParam := b.params[v]; isParam {
			return e
		}
		val, has := b.value[v]
		if !has || b.writes[v] != 1 {
			return e
		}
		e = val
	}
	return e
}

// helperParam reports the helper parameter an expression names, when it is one that is never written.
func (a *analyzer) helperParam(info *types.Info, e ast.Expr) (bindParam, bool) {
	if e == nil {
		return bindParam{}, false
	}
	id, ok := ast.Unparen(e).(*ast.Ident)
	if !ok {
		return bindParam{}, false
	}
	obj := info.Uses[id]
	p, ok := a.binds.params[obj]
	if !ok || a.binds.writes[obj] != 0 {
		return bindParam{}, false
	}
	return p, true
}

// helperCalls returns a helper's calls, or ok=false when it is not a helper (see the file comment).
func (a *analyzer) helperCalls(fn types.Object) ([]bindUse, bool) {
	b := a.binds
	switch f := fn.(type) {
	case *types.Func:
		if f.Exported() {
			return nil, false
		}
		rel, ok := a.relPath(a.fset.Position(f.Pos()).Filename)
		if !ok || a.dirHasUnloaded(path.Dir(rel)) {
			return nil, false
		}
	case *types.Var:
		if b.writes[f] != 1 {
			return nil, false
		}
		if _, isLit := ast.Unparen(b.value[f]).(*ast.FuncLit); !isLit {
			return nil, false
		}
	default:
		return nil, false
	}
	uses := b.uses[fn]
	if len(uses) == 0 {
		return nil, false
	}
	for _, u := range uses {
		if u.call == nil || u.call.Ellipsis.IsValid() {
			return nil, false
		}
	}
	return uses, true
}

// dirHasUnloaded reports whether a module directory holds a .go file that no loaded package type-checked.
func (a *analyzer) dirHasUnloaded(dir string) bool {
	if v, ok := a.binds.unloadedDir[dir]; ok {
		return v
	}
	found := false
	entries, err := os.ReadDir(filepath.Join(a.root, filepath.FromSlash(dir)))
	if err != nil {
		found = true // unreadable: assume the worst
	}
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".go") {
			continue
		}
		if _, loaded := a.files[path.Join(dir, e.Name())]; !loaded {
			found = true
			break
		}
	}
	a.binds.unloadedDir[dir] = found
	return found
}

// requestPairs resolves one request's method and URL to (method, template) reads, each at the call where it is
// known. ok=false means some value could carry another path: the request stays a scoped uncertainty.
func (a *analyzer) requestPairs(site *ast.CallExpr, siteLF *loadedFile, method *locExpr, fixed string, url locExpr, hops int) ([]sitePair, bool) {
	uInfo := url.lf.pkg.TypesInfo
	direct := url.e
	url.e = a.boundValue(uInfo, url.e)
	if method != nil && method.e != nil {
		m := *method
		m.e = a.boundValue(m.lf.pkg.TypesInfo, m.e)
		method = &m
	}
	up, uIsParam := a.helperParam(uInfo, url.e)
	var mp bindParam
	mIsParam := false
	if fixed == "" && method != nil && method.e != nil {
		mp, mIsParam = a.helperParam(method.lf.pkg.TypesInfo, method.e)
	}
	if !uIsParam && !mIsParam {
		resolveMethod := func(e ast.Expr) string {
			if fixed != "" {
				return fixed
			}
			if method == nil || e == nil {
				return "*"
			}
			return methodOf(method.lf.pkg.TypesInfo, e)
		}
		var mExpr ast.Expr
		if method != nil {
			mExpr = method.e
		}
		// Table rows only for a request's own `tc.url`, as before: tableRows takes every literal of the struct type
		// in the file, so through a helper or a bound local it could read another table's rows (2026-12-22 review).
		if hops == 0 && url.e == direct {
			if rows, ok := a.tableRows(url.lf, url.e, mExpr); ok {
				out := make([]sitePair, 0, len(rows))
				for _, r := range rows {
					m := fixed
					if m == "" {
						m = r.method
					}
					out = append(out, sitePair{lf: siteLF, site: site, snip: url.e, method: m, tmpl: r.url})
				}
				return out, true
			}
		}
		return []sitePair{{lf: siteLF, site: site, snip: url.e, method: resolveMethod(mExpr), tmpl: a.urlTemplate(uInfo, url.e)}}, true
	}
	if uIsParam && mIsParam && up.fn != mp.fn {
		return nil, false
	}
	fn := up.fn
	if !uIsParam {
		fn = mp.fn
	}
	if hops >= maxHelperHops {
		return nil, false
	}
	calls, ok := a.helperCalls(fn)
	if !ok {
		return nil, false
	}
	var out []sitePair
	for _, use := range calls {
		nu := url
		if uIsParam {
			if up.variadic || up.idx >= len(use.call.Args) {
				return nil, false
			}
			nu = locExpr{e: use.call.Args[up.idx], lf: use.lf}
		}
		nm := method
		if mIsParam {
			if mp.variadic || mp.idx >= len(use.call.Args) {
				return nil, false
			}
			nm = &locExpr{e: use.call.Args[mp.idx], lf: use.lf}
		}
		sub, ok := a.requestPairs(use.call, use.lf, nm, fixed, nu, hops+1)
		if !ok {
			return nil, false
		}
		out = append(out, sub...)
	}
	return out, true
}

// resolveRequests resolves every client request of the module before the walk: a read through a helper lands in
// the file of the helper's call, which the walk may already have passed.
func (a *analyzer) resolveRequests() {
	for _, rel := range a.fileOrder {
		lf := a.files[rel]
		info := lf.pkg.TypesInfo
		ast.Inspect(lf.file, func(n ast.Node) bool {
			call, ok := n.(*ast.CallExpr)
			if !ok {
				return true
			}
			m, fixed, url, _, ok := clientCall(info, call)
			if !ok {
				return true
			}
			var method *locExpr
			if m != nil {
				method = &locExpr{e: m, lf: lf}
			}
			pairs, ok := a.requestPairs(call, lf, method, fixed, locExpr{e: url, lf: lf}, 0)
			a.binds.memo[call] = reqResult{pairs: pairs, ok: ok}
			if ok {
				for _, p := range pairs {
					if p.site != call {
						a.binds.siteReads[p.lf.rel] = append(a.binds.siteReads[p.lf.rel], p)
					}
				}
			}
			return true
		})
	}
}

// emitPair records one read, or the scoped uncertainty when its URL has no static path.
func (a *analyzer) emitPair(w *fileWalk, p sitePair) {
	segs, ok, external := readSegments(p.tmpl)
	if external {
		return
	}
	sp := a.spanOf(w.lf.rel, p.site)
	if !ok {
		w.addUncertainty(strPtr(symID(w.lf.rel, "*")), "dynamic_route_read", "request URL has no static path: "+a.snippet(p.snip), sp)
		return
	}
	w.addContract("route", httpOwner, append([]string{p.method}, segs...), "read", sp, false)
}
