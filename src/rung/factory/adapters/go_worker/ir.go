package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"go/ast"
	"go/printer"
	"go/token"
	"go/types"
	"strings"
)

type span struct {
	File    string `json:"file"`
	Line    int    `json:"line"`
	Col     int    `json:"col"`
	EndLine int    `json:"end_line"`
	EndCol  int    `json:"end_col"`
}

type symbol struct {
	ID         string      `json:"id"`
	Kind       string      `json:"kind"`
	Name       string      `json:"name"`
	Span       span        `json:"span"`
	Signature  string      `json:"signature"`
	Defaults   [][2]string `json:"defaults"`
	BodyHash   string      `json:"body_hash"`
	Exports    []string    `json:"exports"`
	Positional []string    `json:"positional"`
}

type reference struct {
	SourceID      string   `json:"source_id"`
	TargetID      *string  `json:"target_id"`
	Kind          string   `json:"kind"`
	Span          span     `json:"span"`
	ExplicitArgs  []string `json:"explicit_args"`
	DefaultedArgs []string `json:"defaulted_args"`
	Confidence    string   `json:"confidence"`
	Scope         string   `json:"scope"`
	Detail        string   `json:"detail"`
	Arity         *int     `json:"arity"`
}

type contract struct {
	ID          string   `json:"id"`
	Kind        string   `json:"kind"`
	OwnerID     string   `json:"owner_id"`
	KeyParts    []string `json:"key_parts"`
	Mode        string   `json:"mode"`
	Span        span     `json:"span"`
	HasFallback bool     `json:"has_fallback"`
	// A route define's handlers: the symbols whose code answers it, in registration order.
	Handlers []string `json:"handlers,omitempty"`
	// A route define's own code: its handler arguments (inline literals included), hashed like a body.
	BodyHash string `json:"body_hash,omitempty"`
}

type uncertainty struct {
	ID          string  `json:"id"`
	ScopeFile   string  `json:"scope_file"`
	ScopeSymbol *string `json:"scope_symbol"`
	Kind        string  `json:"kind"`
	Detail      string  `json:"detail"`
	Span        span    `json:"span"`
}

type fileOut struct {
	Loaded        bool          `json:"loaded"`
	LoadError     string        `json:"load_error,omitempty"`
	Symbols       []symbol      `json:"symbols"`
	References    []reference   `json:"references"`
	Contracts     []contract    `json:"contracts"`
	Uncertainties []uncertainty `json:"uncertainties"`
	ResolvedSites [][2]int      `json:"resolved_sites"`
}

type relCacheEntry struct {
	rel string
	ok  bool
}

// analyzer holds whole-program state for one extract: every module file, the id tables, and the
// cross-file facts (router prefixes, address-taken functions, named types) that per-file passes use.
type analyzer struct {
	root       string
	fset       *token.FileSet
	relCache   map[string]relCacheEntry
	files      map[string]*loadedFile
	fileOrder  []string
	loadErrors map[string]string
	typeErrors map[string][]typeErr

	// posIDs maps "rel:line:col" of a declaring identifier to its symbol id (fields, interface methods).
	posIDs map[string]string
	// lineIDs maps "rel:line:name" to a symbol id: objects imported from another module come from export
	// data, which keeps the line but not the column of the declaring identifier.
	lineIDs map[string]string
	// symbols per file, in declaration order.
	symbols map[string][]symbol
	symByID map[string]bool
	// contracts emitted while declaring (struct-tag wire fields), per file.
	declContracts map[string][]contract

	// namedTypes lists every module-declared non-interface named type (one per id).
	namedTypes map[string]*types.TypeName
	// valueFuncs maps a function signature string to the ids of module functions used as values.
	valueFuncs map[string][]string

	// router prefix resolution.
	paramOf       map[types.Object]paramSlot
	callSites     map[string][]callSite
	defExpr       map[types.Object]ast.Expr
	reassigned    map[types.Object]bool
	litBind       map[types.Object]litBinding
	defLF         map[types.Object]*loadedFile
	paramPrefMemo map[paramSlot][]prefixResult
	paramPrefBusy map[paramSlot]bool
	fileOfObj     map[types.Object]*loadedFile

	// route defines emitted into contributor files other than the registering file.
	remoteContracts map[string][]contract
	// callFuns caches, per file, the identifiers in the function position of a call.
	callFuns map[*ast.File]map[*ast.Ident]bool
	// per-file results computed by run().
	outs map[string]*fileOut
	// request URLs through values bound once and helper parameters (bindings.go).
	binds *bindIndex
}

type paramSlot struct {
	fnID string
	idx  int
}

type callSite struct {
	call *ast.CallExpr
	lf   *loadedFile
}

func newAnalyzer(root string, fset *token.FileSet) *analyzer {
	return &analyzer{
		root:            root,
		fset:            fset,
		relCache:        map[string]relCacheEntry{},
		files:           map[string]*loadedFile{},
		loadErrors:      map[string]string{},
		typeErrors:      map[string][]typeErr{},
		posIDs:          map[string]string{},
		lineIDs:         map[string]string{},
		symbols:         map[string][]symbol{},
		symByID:         map[string]bool{},
		declContracts:   map[string][]contract{},
		namedTypes:      map[string]*types.TypeName{},
		valueFuncs:      map[string][]string{},
		paramOf:         map[types.Object]paramSlot{},
		callSites:       map[string][]callSite{},
		defExpr:         map[types.Object]ast.Expr{},
		reassigned:      map[types.Object]bool{},
		litBind:         map[types.Object]litBinding{},
		defLF:           map[types.Object]*loadedFile{},
		paramPrefMemo:   map[paramSlot][]prefixResult{},
		paramPrefBusy:   map[paramSlot]bool{},
		fileOfObj:       map[types.Object]*loadedFile{},
		remoteContracts: map[string][]contract{},
		outs:            map[string]*fileOut{},
		callFuns:        map[*ast.File]map[*ast.Ident]bool{},
		binds:           newBindIndex(),
	}
}

func hashHex(parts ...string) string {
	h := sha256.New()
	for _, p := range parts {
		h.Write([]byte(p))
		h.Write([]byte{0})
	}
	return hex.EncodeToString(h.Sum(nil))
}

func bodyHash(parts ...string) string { return "sha256:" + hashHex(parts...) }

func shortID(prefix string, parts ...string) string { return prefix + hashHex(parts...)[:16] }

// printNode renders a node without comments, so comment-only edits never change a body hash.
func (a *analyzer) printNode(n ast.Node) string {
	if n == nil {
		return ""
	}
	var buf bytes.Buffer
	cfg := printer.Config{Mode: printer.RawFormat, Tabwidth: 1}
	if err := cfg.Fprint(&buf, a.fset, n); err != nil {
		return ""
	}
	// Normalise whitespace: layout-only edits are not behaviour changes.
	return strings.Join(strings.Fields(buf.String()), " ")
}

func (a *analyzer) spanOf(rel string, n ast.Node) span {
	return a.spanRange(rel, n.Pos(), n.End())
}

func (a *analyzer) spanRange(rel string, pos, end token.Pos) span {
	p := a.fset.Position(pos)
	e := a.fset.Position(end)
	return span{File: rel, Line: p.Line, Col: p.Column, EndLine: e.Line, EndCol: e.Column}
}

func (a *analyzer) posKey(pos token.Pos) string {
	p := a.fset.Position(pos)
	rel, ok := a.relPath(p.Filename)
	if !ok {
		return ""
	}
	return posKeyOf(rel, p.Line, p.Column)
}

func posKeyOf(rel string, line, col int) string {
	return rel + ":" + itoa(line) + ":" + itoa(col)
}

func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	neg := n < 0
	if neg {
		n = -n
	}
	var b [20]byte
	i := len(b)
	for n > 0 {
		i--
		b[i] = byte('0' + n%10)
		n /= 10
	}
	if neg {
		i--
		b[i] = '-'
	}
	return string(b[i:])
}

func qualifier(p *types.Package) string { return p.Path() }

func typeString(t types.Type) string { return types.TypeString(t, qualifier) }

func exportsOf(name string) []string {
	if ast.IsExported(name) {
		return []string{name}
	}
	return []string{}
}

func strPtr(s string) *string { return &s }

func intPtr(n int) *int { return &n }

// objectID returns the symbol id of a module-declared object, or "" for locals and external objects.
func (a *analyzer) objectID(obj types.Object) string {
	if obj == nil || obj.Pkg() == nil || !obj.Pos().IsValid() {
		return ""
	}
	key := a.posKey(obj.Pos())
	if key == "" {
		return ""
	}
	if id, ok := a.posIDs[key]; ok {
		return id
	}
	p := a.fset.Position(obj.Pos())
	if rel, ok := a.relPath(p.Filename); ok {
		if id, ok := a.lineIDs[rel+":"+itoa(p.Line)+":"+obj.Name()]; ok {
			return id
		}
	}
	// Generic instances and method values keep the declaration's position; fall back to the origin.
	switch o := obj.(type) {
	case *types.Func:
		if orig := o.Origin(); orig != o {
			return a.objectID(orig)
		}
	case *types.Var:
		if orig := o.Origin(); orig != o {
			return a.objectID(orig)
		}
	}
	return ""
}

// fileOfID returns the repository path encoded in a "go:<path>#<name>" id.
func fileOfID(id string) string {
	rest := strings.TrimPrefix(id, "go:")
	if i := strings.Index(rest, "#"); i >= 0 {
		return rest[:i]
	}
	return rest
}

func symID(rel, name string) string { return "go:" + rel + "#" + name }

func (a *analyzer) makeContract(rel, kind, owner string, key []string, mode string, sp span, fallback bool) contract {
	parts := append([]string{kind, owner, mode, rel, itoa(sp.Line), itoa(sp.Col)}, key...)
	return contract{
		ID:          shortID("ctr:", parts...),
		Kind:        kind,
		OwnerID:     owner,
		KeyParts:    append([]string{}, key...),
		Mode:        mode,
		Span:        sp,
		HasFallback: fallback,
	}
}

func (a *analyzer) addDeclContract(rel, kind, owner string, key []string, mode string, sp span, fallback bool) {
	a.declContracts[rel] = append(a.declContracts[rel], a.makeContract(rel, kind, owner, key, mode, sp, fallback))
}

// sigKey renders a signature without parameter names: renaming a parameter is not an interface change
// in Go (there are no keyword arguments), and func values match by type only.
func sigKey(sig *types.Signature) string {
	var b strings.Builder
	if tps := sig.TypeParams(); tps != nil && tps.Len() > 0 {
		b.WriteString("[")
		for i := 0; i < tps.Len(); i++ {
			if i > 0 {
				b.WriteString(", ")
			}
			b.WriteString(typeString(tps.At(i).Constraint()))
		}
		b.WriteString("]")
	}
	b.WriteString("func(")
	for i := 0; i < sig.Params().Len(); i++ {
		if i > 0 {
			b.WriteString(", ")
		}
		t := sig.Params().At(i).Type()
		if sig.Variadic() && i == sig.Params().Len()-1 {
			if sl, ok := t.(*types.Slice); ok {
				b.WriteString("..." + typeString(sl.Elem()))
				continue
			}
		}
		b.WriteString(typeString(t))
	}
	b.WriteString(")")
	if sig.Results().Len() > 0 {
		b.WriteString(" (")
		for i := 0; i < sig.Results().Len(); i++ {
			if i > 0 {
				b.WriteString(", ")
			}
			b.WriteString(typeString(sig.Results().At(i).Type()))
		}
		b.WriteString(")")
	}
	return b.String()
}

// inRepoUnresolved reports a module-file object that has no symbol id: a package-level object or a
// method declared in a repository file whose id could not be found. Locals and fields are never reported.
func (a *analyzer) inRepoUnresolved(obj types.Object) (string, bool) {
	if obj == nil || obj.Pkg() == nil || !obj.Pos().IsValid() || a.objectID(obj) != "" {
		return "", false
	}
	switch o := obj.(type) {
	case *types.Var:
		// Fields of named types always resolve (by position, or by file, line and name); a field that
		// does not belongs to an anonymous struct, which has no symbol by design.
		if o.IsField() || o.Parent() != o.Pkg().Scope() {
			return "", false
		}
	case *types.Func:
		if sig, ok := o.Type().(*types.Signature); ok && sig.Recv() != nil {
			n := derefNamedType(sig.Recv().Type())
			if n == nil || n.Obj().Parent() != n.Obj().Pkg().Scope() {
				return "", false // a method of an inline interface literal or of a function-local type
			}
		}
	case *types.TypeName, *types.Const:
		if obj.Parent() != obj.Pkg().Scope() {
			return "", false // local types, constants and type parameters
		}
	default:
		return "", false
	}
	p := a.fset.Position(obj.Pos())
	rel, ok := a.relPath(p.Filename)
	if !ok || !strings.HasSuffix(rel, ".go") {
		return "", false
	}
	return rel, true
}

func derefNamedType(t types.Type) *types.Named {
	if p, ok := t.(*types.Pointer); ok {
		t = p.Elem()
	}
	n, _ := t.(*types.Named)
	return n
}
