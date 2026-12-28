package main

// Framework route contracts in the language-neutral format shared with the TypeScript and Python
// adapters: Contract(kind="route", owner_id="http:app", key_parts=(METHOD, *segments)).
//
//   - gin, echo: `GET/POST/...`, `Any`, `Handle`/`Add`, and `Group(prefix)` chains.
//   - chi: `Get/Post/...`, `Handle(Func)`, `Method(Func)`, `Route(prefix, func(r))`, `Group`, `With`, `Mount`.
//   - net/http: `ServeMux.Handle(Func)` and `http.Handle(Func)` with Go 1.22 "METHOD /path/{id}" patterns.
//
// A router passed into a function as a parameter takes its prefixes from every module call site, so
// `users.Register(v1.Group("/users"))` in main.go prefixes the routes declared in users/routers.go. Every
// file on that chain is a contributor and carries the define, so editing the prefix in main.go changes
// main.go's contracts. A prefix that cannot be resolved becomes "**" (any run of segments).
//
// Client reads: http.NewRequest(WithContext), httptest.NewRequest(WithContext), http.Get/Head/Post/
// PostForm, and the same http.Client methods. A URL with no static path emits a scoped
// Uncertainty(kind="dynamic_route_read").

import (
	"go/ast"
	"go/constant"
	"go/token"
	"go/types"
	"sort"
	"strings"
)

const httpOwner = "http:app"

type prefixResult struct {
	segs    []string
	contrib map[string]bool
}

func routerKindOf(t types.Type) string {
	if t == nil {
		return ""
	}
	if p, ok := t.(*types.Pointer); ok {
		t = p.Elem()
	}
	named, ok := t.(*types.Named)
	if !ok || named.Obj().Pkg() == nil {
		return ""
	}
	return routerKindNamed(named.Obj().Pkg().Path(), named.Obj().Name())
}

func routerKindNamed(pkg, name string) string {
	switch pkg {
	case "github.com/gin-gonic/gin":
		switch name {
		case "Engine", "RouterGroup", "IRoutes", "IRouter":
			return "gin"
		}
	case "github.com/labstack/echo/v4", "github.com/labstack/echo":
		switch name {
		case "Echo", "Group":
			return "echo"
		}
	case "github.com/go-chi/chi/v5", "github.com/go-chi/chi":
		switch name {
		case "Router", "Mux", "Routes":
			return "chi"
		}
	case "net/http":
		if name == "ServeMux" {
			return "mux"
		}
	}
	return ""
}

func funcRecvKind(fn *types.Func) string {
	sig, ok := fn.Type().(*types.Signature)
	if !ok || sig.Recv() == nil {
		return ""
	}
	return routerKindOf(sig.Recv().Type())
}

func calleeFunc(info *types.Info, call *ast.CallExpr) (*types.Func, *ast.SelectorExpr) {
	switch f := ast.Unparen(call.Fun).(type) {
	case *ast.Ident:
		fn, _ := info.Uses[f].(*types.Func)
		return fn, nil
	case *ast.SelectorExpr:
		fn, _ := info.Uses[f.Sel].(*types.Func)
		return fn, f
	case *ast.IndexExpr: // generic instantiation f[T](...)
		if id, ok := ast.Unparen(f.X).(*ast.Ident); ok {
			fn, _ := info.Uses[id].(*types.Func)
			return fn, nil
		}
	}
	return nil, nil
}

func constString(info *types.Info, e ast.Expr) (string, bool) {
	if e == nil {
		return "", false
	}
	tv, ok := info.Types[e]
	if !ok || tv.Value == nil || tv.Value.Kind() != constant.String {
		return "", false
	}
	return constant.StringVal(tv.Value), true
}

func unionContrib(m map[string]bool, rel string) map[string]bool {
	out := map[string]bool{rel: true}
	for k := range m {
		out[k] = true
	}
	return out
}

func rootPrefix(rel string) []prefixResult {
	return []prefixResult{{segs: []string{}, contrib: map[string]bool{rel: true}}}
}

func unresolvedPrefix(rel string) []prefixResult {
	return []prefixResult{{segs: []string{"**"}, contrib: map[string]bool{rel: true}}}
}

var rootConstructors = map[string]bool{
	"github.com/gin-gonic/gin.Default":   true,
	"github.com/gin-gonic/gin.New":       true,
	"github.com/labstack/echo/v4.New":    true,
	"github.com/labstack/echo.New":       true,
	"github.com/go-chi/chi/v5.NewRouter": true,
	"github.com/go-chi/chi/v5.NewMux":    true,
	"github.com/go-chi/chi.NewRouter":    true,
	"github.com/go-chi/chi.NewMux":       true,
	"net/http.NewServeMux":               true,
}

// prefixOf resolves the route prefixes a router expression stands for. It never fails: an unresolved
// router yields the "**" prefix.
func (a *analyzer) prefixOf(lf *loadedFile, e ast.Expr, depth int) []prefixResult {
	if depth > 16 || e == nil {
		return unresolvedPrefix(lf.rel)
	}
	info := lf.pkg.TypesInfo
	switch x := ast.Unparen(e).(type) {
	case *ast.UnaryExpr:
		if x.Op == token.AND {
			return a.prefixOf(lf, x.X, depth+1)
		}
	case *ast.CompositeLit:
		if routerKindOf(info.TypeOf(x)) != "" {
			return rootPrefix(lf.rel)
		}
	case *ast.CallExpr:
		fn, sel := calleeFunc(info, x)
		if fn == nil || fn.Pkg() == nil {
			break
		}
		if rootConstructors[fn.Pkg().Path()+"."+fn.Name()] {
			return rootPrefix(lf.rel)
		}
		kind := funcRecvKind(fn)
		if kind == "" || sel == nil {
			break
		}
		switch {
		case (kind == "gin" || kind == "echo") && fn.Name() == "Group" && len(x.Args) > 0:
			seg, ok := constString(info, x.Args[0])
			base := a.prefixOf(lf, sel.X, depth+1)
			return extendPrefixes(base, lf.rel, kind, seg, ok)
		case kind == "chi" && fn.Name() == "With":
			return withContrib(a.prefixOf(lf, sel.X, depth+1), lf.rel)
		}
	case *ast.Ident:
		return a.prefixOfObj(lf, info.Uses[x], depth)
	case *ast.SelectorExpr:
		if sel := info.Selections[x]; sel == nil {
			return a.prefixOfObj(lf, info.Uses[x.Sel], depth) // qualified identifier pkg.Var
		}
	}
	return unresolvedPrefix(lf.rel)
}

func withContrib(in []prefixResult, rel string) []prefixResult {
	out := make([]prefixResult, 0, len(in))
	for _, r := range in {
		out = append(out, prefixResult{segs: r.segs, contrib: unionContrib(r.contrib, rel)})
	}
	return out
}

func extendPrefixes(base []prefixResult, rel, kind, seg string, ok bool) []prefixResult {
	out := make([]prefixResult, 0, len(base))
	for _, b := range base {
		segs := append([]string{}, b.segs...)
		if ok {
			segs = append(segs, routeSegments(kind, seg)...)
		} else {
			segs = append(segs, "**")
		}
		out = append(out, prefixResult{segs: segs, contrib: unionContrib(b.contrib, rel)})
	}
	return out
}

func (a *analyzer) prefixOfObj(lf *loadedFile, obj types.Object, depth int) []prefixResult {
	v, ok := obj.(*types.Var)
	if !ok {
		return unresolvedPrefix(lf.rel)
	}
	if v.Pkg() != nil && v.Pkg().Path() == "net/http" && v.Name() == "DefaultServeMux" {
		return rootPrefix(lf.rel)
	}
	if bind, ok := a.litBind[v]; ok {
		return a.litPrefixes(bind, depth)
	}
	if slot, ok := a.paramOf[v]; ok {
		return a.paramPrefixes(slot, depth)
	}
	if a.reassigned[v] {
		return unresolvedPrefix(lf.rel)
	}
	if def, ok := a.defExpr[v]; ok {
		defLF := a.defLF[v]
		return withContrib(a.prefixOf(defLF, def, depth+1), lf.rel)
	}
	return unresolvedPrefix(lf.rel)
}

// litBinding is the router parameter of a func literal passed to chi Route/Group.
type litBinding struct {
	lf   *loadedFile
	call *ast.CallExpr
	sel  *ast.SelectorExpr
	name string
}

func (a *analyzer) litPrefixes(b litBinding, depth int) []prefixResult {
	info := b.lf.pkg.TypesInfo
	base := a.prefixOf(b.lf, b.sel.X, depth+1)
	if b.name == "Route" && len(b.call.Args) > 0 {
		seg, ok := constString(info, b.call.Args[0])
		return extendPrefixes(base, b.lf.rel, "chi", seg, ok)
	}
	return withContrib(base, b.lf.rel)
}

func (a *analyzer) paramPrefixes(slot paramSlot, depth int) []prefixResult {
	if memo, ok := a.paramPrefMemo[slot]; ok {
		return memo
	}
	sites := a.callSites[slot.fnID]
	fnFile := fileOfID(slot.fnID)
	if a.paramPrefBusy[slot] || len(sites) == 0 {
		return unresolvedPrefix(fnFile)
	}
	a.paramPrefBusy[slot] = true
	var out []prefixResult
	seen := map[string]bool{}
	for _, site := range sites {
		if slot.idx >= len(site.call.Args) || site.call.Ellipsis.IsValid() {
			out = append(out, unresolvedPrefix(site.lf.rel)...)
			continue
		}
		for _, r := range a.prefixOf(site.lf, site.call.Args[slot.idx], depth+1) {
			r.contrib = unionContrib(r.contrib, fnFile)
			key := strings.Join(r.segs, "/") + "|" + strings.Join(sortedKeys(r.contrib), ",")
			if seen[key] {
				continue
			}
			seen[key] = true
			out = append(out, r)
		}
	}
	delete(a.paramPrefBusy, slot)
	a.paramPrefMemo[slot] = out
	return out
}

func sortedKeys(m map[string]bool) []string {
	out := make([]string, 0, len(m))
	for k := range m {
		out = append(out, k)
	}
	sort.Strings(out)
	return out
}

// routeSegments normalises a framework path into segments: parameters become "*", catch-alls "**".
func routeSegments(kind, path string) []string {
	segs := []string{}
	trailingSlash := strings.HasSuffix(path, "/")
	for _, s := range strings.Split(path, "/") {
		if s == "" {
			continue
		}
		switch kind {
		case "gin", "echo":
			switch {
			case strings.HasPrefix(s, ":"):
				s = "*"
			case strings.HasPrefix(s, "*"):
				s = "**"
			}
		case "chi":
			switch {
			case s == "*":
				s = "**"
			case strings.Contains(s, "{"):
				s = "*"
			}
		case "mux":
			switch {
			case s == "{$}":
				trailingSlash = false
				continue
			case strings.HasPrefix(s, "{") && strings.HasSuffix(s, "...}"):
				s = "**"
			case strings.Contains(s, "{"):
				s = "*"
			}
		}
		segs = append(segs, s)
	}
	if kind == "mux" && trailingSlash {
		segs = append(segs, "**") // a ServeMux pattern ending in "/" serves the whole subtree
	}
	return segs
}

// splitMuxPattern splits "[METHOD ][HOST]/path" into an upper-case method ("*" when absent) and path.
func splitMuxPattern(p string) (string, string) {
	method := "*"
	p = strings.TrimSpace(p)
	if i := strings.IndexAny(p, " \t"); i >= 0 {
		method = strings.ToUpper(p[:i])
		p = strings.TrimSpace(p[i+1:])
	}
	if !strings.HasPrefix(p, "/") {
		if i := strings.Index(p, "/"); i >= 0 {
			p = p[i:] // drop host
		}
	}
	return method, p
}

var httpVerbs = map[string]bool{
	"GET": true, "POST": true, "PUT": true, "DELETE": true, "PATCH": true,
	"HEAD": true, "OPTIONS": true, "CONNECT": true, "TRACE": true,
}

// routeRegistration describes one framework route registration call, or ok=false.
type routeRegistration struct {
	kind       string
	method     string // "" when the method argument is dynamic
	path       string
	pathOK     bool
	subtree    bool // Mount / Static: everything under path
	routerExpr ast.Expr
	handlerAt  int // the first handler argument (0: none, as for Mount and Static)
}

func (a *analyzer) matchRegistration(lf *loadedFile, call *ast.CallExpr) (routeRegistration, bool) {
	info := lf.pkg.TypesInfo
	fn, sel := calleeFunc(info, call)
	if fn == nil || fn.Pkg() == nil {
		return routeRegistration{}, false
	}
	arg := func(i int) ast.Expr {
		if i < len(call.Args) {
			return call.Args[i]
		}
		return nil
	}
	name := fn.Name()
	sig := fn.Type().(*types.Signature)
	if sig.Recv() == nil {
		if fn.Pkg().Path() == "net/http" && (name == "Handle" || name == "HandleFunc") {
			pat, ok := constString(info, arg(0))
			m, p := splitMuxPattern(pat)
			return routeRegistration{kind: "mux", method: m, path: p, pathOK: ok, handlerAt: 1}, true
		}
		return routeRegistration{}, false
	}
	kind := funcRecvKind(fn)
	if kind == "" || sel == nil {
		return routeRegistration{}, false
	}
	reg := routeRegistration{kind: kind, routerExpr: sel.X}
	upper := strings.ToUpper(name)
	switch kind {
	case "gin", "echo":
		switch {
		case httpVerbs[name]:
			reg.method = name
			reg.path, reg.pathOK = constString(info, arg(0))
			reg.handlerAt = 1
		case name == "Any" || name == "Match":
			reg.method = "*"
			idx := 0
			if name == "Match" {
				idx = 1
			}
			reg.path, reg.pathOK = constString(info, arg(idx))
			reg.handlerAt = idx + 1
		case name == "Handle" || name == "Add":
			m, ok := constString(info, arg(0))
			if ok {
				reg.method = strings.ToUpper(m)
			}
			reg.path, reg.pathOK = constString(info, arg(1))
			reg.handlerAt = 2
		case name == "Static" || name == "StaticFS":
			reg.method = "GET"
			reg.path, reg.pathOK = constString(info, arg(0))
			reg.subtree = true
		default:
			return routeRegistration{}, false
		}
	case "chi":
		switch {
		case httpVerbs[upper] && name == strings.ToUpper(name[:1])+strings.ToLower(name[1:]):
			reg.method = upper
			reg.path, reg.pathOK = constString(info, arg(0))
			reg.handlerAt = 1
		case name == "Handle" || name == "HandleFunc":
			pat, ok := constString(info, arg(0))
			reg.method, reg.path = splitMuxPattern(pat)
			reg.pathOK = ok
			reg.handlerAt = 1
		case name == "Method" || name == "MethodFunc":
			m, ok := constString(info, arg(0))
			if ok {
				reg.method = strings.ToUpper(m)
			}
			reg.path, reg.pathOK = constString(info, arg(1))
			reg.handlerAt = 2
		case name == "Mount":
			reg.method = "*"
			reg.path, reg.pathOK = constString(info, arg(0))
			reg.subtree = true
		default:
			return routeRegistration{}, false
		}
	case "mux":
		if name != "Handle" && name != "HandleFunc" {
			return routeRegistration{}, false
		}
		pat, ok := constString(info, arg(0))
		reg.method, reg.path = splitMuxPattern(pat)
		reg.pathOK = ok
		reg.handlerAt = 1
	}
	return reg, true
}

// registrationHash hashes a registration's own code, its handler arguments (inline function literals included), so a
// function registering many routes changes only those whose code changed (`Contract.body_hash`).
func (a *analyzer) registrationHash(call *ast.CallExpr, reg routeRegistration) string {
	if reg.handlerAt <= 0 || reg.handlerAt >= len(call.Args) {
		return ""
	}
	parts := make([]string, 0, len(call.Args)-reg.handlerAt)
	for _, e := range call.Args[reg.handlerAt:] {
		parts = append(parts, a.printNode(e))
	}
	return bodyHash(parts...)
}

// handlerIDs returns the symbols whose code answers a registration: each handler argument naming a function or method
// of the repository, and the registering function itself for an inline function literal. Other expressions (a call
// that returns a handler, a field holding one) name no symbol.
func (w *fileWalk) handlerIDs(call *ast.CallExpr, reg routeRegistration) []string {
	out := []string{}
	if reg.handlerAt <= 0 || reg.handlerAt >= len(call.Args) {
		return out
	}
	for _, e := range call.Args[reg.handlerAt:] {
		id := ""
		switch x := ast.Unparen(e).(type) {
		case *ast.FuncLit:
			if w.source != "" && !strings.HasSuffix(w.source, "#<package>") {
				id = w.source
			}
		case *ast.Ident:
			if fn, ok := w.info.Uses[x].(*types.Func); ok {
				id = w.a.objectID(fn)
			}
		case *ast.SelectorExpr:
			if fn, ok := w.info.Uses[x.Sel].(*types.Func); ok {
				id = w.a.objectID(fn)
			}
		}
		if id != "" && !containsStr(out, id) {
			out = append(out, id)
		}
	}
	return out
}

// emitRegistration records route defines for a registration in this file and in every contributor.
func (a *analyzer) emitRegistration(w *fileWalk, call *ast.CallExpr, reg routeRegistration) {
	lf := w.lf
	sp := a.spanOf(lf.rel, call)
	if !reg.pathOK {
		w.addUncertainty(nil, "unresolved_route_path", "route path is not a constant: "+a.snippet(call), sp)
		return
	}
	var bases []prefixResult
	if reg.routerExpr == nil {
		bases = rootPrefix(lf.rel)
	} else {
		bases = a.prefixOf(lf, reg.routerExpr, 0)
	}
	method := reg.method
	if method == "" {
		method = "*"
	}
	tail := routeSegments(reg.kind, reg.path)
	if reg.subtree && (len(tail) == 0 || tail[len(tail)-1] != "**") {
		tail = append(tail, "**")
	}
	handlers := w.handlerIDs(call, reg)
	code := a.registrationHash(call, reg)
	for _, b := range bases {
		key := append([]string{method}, b.segs...)
		key = append(key, tail...)
		own := a.makeContract(lf.rel, "route", httpOwner, key, "define", sp, false)
		own.Handlers = handlers
		own.BodyHash = code
		w.out.Contracts = append(w.out.Contracts, own)
		for file := range b.contrib {
			if file != lf.rel {
				remote := a.makeContract(file, "route", httpOwner, key, "define", sp, false)
				remote.Handlers = handlers
				remote.BodyHash = code
				a.remoteContracts[file] = append(a.remoteContracts[file], remote)
			}
		}
	}
}

// --- Client reads --------------------------------------------------------------------------------

// clientCall returns the method, URL and body arguments of an HTTP client request call.
func clientCall(info *types.Info, call *ast.CallExpr) (method ast.Expr, fixed string, url, body ast.Expr, ok bool) {
	fn, _ := calleeFunc(info, call)
	if fn == nil || fn.Pkg() == nil {
		return nil, "", nil, nil, false
	}
	arg := func(i int) ast.Expr {
		if i < len(call.Args) {
			return call.Args[i]
		}
		return nil
	}
	pkg := fn.Pkg().Path()
	sig := fn.Type().(*types.Signature)
	isClient := false
	if sig.Recv() != nil {
		n := derefNamed(sig.Recv().Type())
		if n == nil || n.Obj().Pkg() == nil || n.Obj().Pkg().Path() != "net/http" || n.Obj().Name() != "Client" {
			return nil, "", nil, nil, false
		}
		isClient = true
	}
	switch {
	case (pkg == "net/http" || pkg == "net/http/httptest") && sig.Recv() == nil && fn.Name() == "NewRequest":
		return arg(0), "", arg(1), arg(2), true
	case (pkg == "net/http" || pkg == "net/http/httptest") && sig.Recv() == nil && fn.Name() == "NewRequestWithContext":
		return arg(1), "", arg(2), arg(3), true
	case pkg == "net/http" && (sig.Recv() == nil || isClient):
		switch fn.Name() {
		case "Get":
			return nil, "GET", arg(0), nil, true
		case "Head":
			return nil, "HEAD", arg(0), nil, true
		case "Post":
			return nil, "POST", arg(0), arg(2), true
		case "PostForm":
			return nil, "POST", arg(0), nil, true
		}
	}
	return nil, "", nil, nil, false
}

const dynMark = "\x00"

// urlTemplate renders a URL expression with dynMark for every part that is not a constant. A local variable
// bound once stands for its value (bindings.go).
func (a *analyzer) urlTemplate(info *types.Info, e ast.Expr) string {
	return a.urlTemplateDepth(info, e, 0)
}

func (a *analyzer) urlTemplateDepth(info *types.Info, e ast.Expr, depth int) string {
	if e == nil || depth > 16 {
		return dynMark
	}
	if s, ok := constString(info, e); ok {
		return s
	}
	switch x := ast.Unparen(e).(type) {
	case *ast.Ident:
		if v := a.boundValue(info, x); v != ast.Expr(x) {
			return a.urlTemplateDepth(info, v, depth+1)
		}
	case *ast.BinaryExpr:
		if x.Op == token.ADD {
			return a.urlTemplateDepth(info, x.X, depth+1) + a.urlTemplateDepth(info, x.Y, depth+1)
		}
	case *ast.SelectorExpr:
		// httptest.Server.URL is the in-process app's own base URL.
		if sel := info.Selections[x]; sel != nil && sel.Kind() == types.FieldVal && x.Sel.Name == "URL" {
			if n := derefNamed(sel.Recv()); n != nil && n.Obj().Pkg() != nil &&
				n.Obj().Pkg().Path() == "net/http/httptest" && n.Obj().Name() == "Server" {
				return "http://localhost"
			}
		}
	case *ast.CallExpr:
		if fn, _ := calleeFunc(info, x); fn != nil && fn.Pkg() != nil && fn.Pkg().Path() == "fmt" && fn.Name() == "Sprintf" && len(x.Args) > 0 {
			if format, ok := constString(info, x.Args[0]); ok {
				return sprintfTemplate(format)
			}
		}
	}
	return dynMark
}

func derefNamed(t types.Type) *types.Named {
	if p, ok := t.(*types.Pointer); ok {
		t = p.Elem()
	}
	n, _ := t.(*types.Named)
	return n
}

func sprintfTemplate(format string) string {
	var b strings.Builder
	for i := 0; i < len(format); i++ {
		c := format[i]
		if c != '%' {
			b.WriteByte(c)
			continue
		}
		if i+1 < len(format) && format[i+1] == '%' {
			b.WriteByte('%')
			i++
			continue
		}
		j := i + 1
		for j < len(format) && strings.IndexByte("+-# 0123456789.*[]", format[j]) >= 0 {
			j++
		}
		b.WriteString(dynMark)
		i = j
	}
	return b.String()
}

var localHosts = map[string]bool{"localhost": true, "127.0.0.1": true, "testserver": true, "example.com": true, "": true}

// readSegments turns a URL template into route segments. ok=false means the URL has no static path
// (scoped uncertainty); external=true means an absolute URL to another host (not an in-app route).
func readSegments(tmpl string) (segs []string, ok bool, external bool) {
	s := tmpl
	if i := strings.IndexAny(s, "?#"); i >= 0 {
		s = s[:i]
	}
	lower := strings.ToLower(s)
	for _, scheme := range []string{"http://", "https://"} {
		if strings.HasPrefix(lower, scheme) {
			rest := s[len(scheme):]
			host := rest
			path := ""
			if i := strings.Index(rest, "/"); i >= 0 {
				host, path = rest[:i], rest[i:]
			}
			if strings.Contains(host, dynMark) {
				s = dynMark + path
			} else {
				if i := strings.LastIndex(host, ":"); i >= 0 {
					host = host[:i]
				}
				if !localHosts[strings.ToLower(host)] {
					return nil, true, true
				}
				s = path
			}
			break
		}
	}
	if s == "" {
		return []string{}, true, false
	}
	if !strings.Contains(s, "/") {
		return nil, false, false // a bare dynamic value: no static path at all
	}
	segs = []string{}
	parts := strings.Split(s, "/")
	for idx, p := range parts {
		if p == "" {
			continue
		}
		if p == dynMark && idx == 0 {
			segs = append(segs, "**") // unresolved base URL before the first "/"
			continue
		}
		if strings.Contains(p, dynMark) {
			p = "*"
		}
		segs = append(segs, p)
	}
	return segs, true, false
}

func methodOf(info *types.Info, e ast.Expr) string {
	if s, ok := constString(info, e); ok {
		return strings.ToUpper(s)
	}
	return "*"
}

// emitClientRead records route reads for one HTTP client call. Its method and URL were resolved before the walk
// (bindings.go): reads at this call are emitted here; reads through a helper are emitted at the helper's calls.
func (a *analyzer) emitClientRead(w *fileWalk, call *ast.CallExpr, methodExpr ast.Expr, fixed string, urlExpr ast.Expr) {
	if res, ok := a.binds.memo[call]; ok && res.ok {
		for _, p := range res.pairs {
			if p.site == call {
				a.emitPair(w, p)
			}
		}
		return
	}
	// Some value could carry another path: a scoped uncertainty, at the request.
	sp := a.spanOf(w.lf.rel, call)
	w.addUncertainty(strPtr(symID(w.lf.rel, "*")), "dynamic_route_read", "request URL has no static path: "+a.snippet(urlExpr), sp)
}

type tableRow struct{ method, url string }

// tableRows resolves `req(tc.method, tc.url)` in a table-driven test: the URL is a field of a struct
// whose composite literals in this file give every value. ok=false when the URL is not such a field.
func (a *analyzer) tableRows(lf *loadedFile, urlExpr, methodExpr ast.Expr) ([]tableRow, bool) {
	info := lf.pkg.TypesInfo
	urlSel, ok := ast.Unparen(urlExpr).(*ast.SelectorExpr)
	if !ok {
		return nil, false
	}
	sel := info.Selections[urlSel]
	if sel == nil || sel.Kind() != types.FieldVal || len(sel.Index()) != 1 {
		return nil, false
	}
	st, ok := sel.Recv().Underlying().(*types.Struct)
	if !ok {
		if p, isPtr := sel.Recv().(*types.Pointer); isPtr {
			st, ok = p.Elem().Underlying().(*types.Struct)
		}
		if !ok {
			return nil, false
		}
	}
	urlIdx := sel.Index()[0]
	methodIdx := -1
	if ms, isSel := ast.Unparen(methodExpr).(*ast.SelectorExpr); methodExpr != nil && isSel {
		if msel := info.Selections[ms]; msel != nil && msel.Kind() == types.FieldVal && len(msel.Index()) == 1 &&
			types.Identical(msel.Recv(), sel.Recv()) {
			methodIdx = msel.Index()[0]
		}
	}
	var rows []tableRow
	ast.Inspect(lf.file, func(n ast.Node) bool {
		lit, ok := n.(*ast.CompositeLit)
		if !ok {
			return true
		}
		t := info.TypeOf(lit)
		if t == nil || !types.Identical(t.Underlying(), st) {
			return true
		}
		urlVal, methodVal := fieldValue(lit, st, urlIdx), fieldValue(lit, st, methodIdx)
		row := tableRow{url: a.urlTemplate(info, urlVal), method: "*"}
		if methodIdx < 0 {
			row.method = methodOf(info, methodExpr)
		} else if methodVal != nil {
			row.method = methodOf(info, methodVal)
		}
		rows = append(rows, row)
		return true
	})
	if len(rows) == 0 {
		return nil, false
	}
	return rows, true
}

func fieldValue(lit *ast.CompositeLit, st *types.Struct, idx int) ast.Expr {
	if idx < 0 {
		return nil
	}
	for i, elt := range lit.Elts {
		if kv, ok := elt.(*ast.KeyValueExpr); ok {
			if k, ok := kv.Key.(*ast.Ident); ok && k.Name == st.Field(idx).Name() {
				return kv.Value
			}
			continue
		}
		if i == idx {
			return elt
		}
	}
	return nil
}

// routeLiterals returns the constant path literals of route registrations and router groups in a body.
// Their effect is modelled exactly by route contracts (in every contributor file), so a path-only edit
// is a contract change and not a behaviour change of the registering function.
func (a *analyzer) routeLiterals(lf *loadedFile, body *ast.BlockStmt) []*ast.BasicLit {
	if body == nil {
		return nil
	}
	info := lf.pkg.TypesInfo
	var out []*ast.BasicLit
	take := func(e ast.Expr) {
		if lit, ok := ast.Unparen(e).(*ast.BasicLit); ok && lit.Kind == token.STRING {
			out = append(out, lit)
		}
	}
	ast.Inspect(body, func(n ast.Node) bool {
		call, ok := n.(*ast.CallExpr)
		if !ok {
			return true
		}
		fn, sel := calleeFunc(info, call)
		if fn == nil || fn.Pkg() == nil {
			return true
		}
		kind := funcRecvKind(fn)
		if sel != nil && len(call.Args) > 0 && ((kind == "gin" || kind == "echo") && fn.Name() == "Group" ||
			kind == "chi" && fn.Name() == "Route") {
			take(call.Args[0])
			return true
		}
		if reg, ok := a.matchRegistration(lf, call); ok && reg.pathOK {
			for _, arg := range call.Args {
				if s, ok := constString(info, arg); ok && (s == reg.path || strings.HasSuffix(s, reg.path)) {
					take(arg)
					break
				}
			}
		}
		return true
	})
	return out
}
