package main

import (
	"go/ast"
	"go/token"
	"go/types"
	"sort"
	"strings"
)

// run executes the three whole-program passes: declare, index, walk.
func (a *analyzer) run() {
	for _, rel := range a.fileOrder {
		a.declareFile(a.files[rel])
	}
	for _, rel := range a.fileOrder {
		a.indexFile(a.files[rel])
		a.indexBindings(a.files[rel])
	}
	a.resolveRequests()
	for _, rel := range a.fileOrder {
		a.outs[rel] = a.walkFile(a.files[rel])
	}
}

// indexFile records single definitions of variables, call sites that pass routers, chi sub-router
// literals, and functions used as values.
func (a *analyzer) indexFile(lf *loadedFile) {
	info := lf.pkg.TypesInfo
	ast.Inspect(lf.file, func(n ast.Node) bool {
		switch x := n.(type) {
		case *ast.AssignStmt:
			for i, lhs := range x.Lhs {
				id, ok := ast.Unparen(lhs).(*ast.Ident)
				if !ok {
					continue
				}
				var obj types.Object
				if x.Tok == token.DEFINE {
					obj = info.Defs[id]
					if obj == nil {
						obj = info.Uses[id] // redeclared in a multi-assign
						if obj != nil {
							a.reassigned[obj] = true
						}
						continue
					}
				} else {
					obj = info.Uses[id]
				}
				if obj == nil {
					continue
				}
				if len(x.Lhs) != len(x.Rhs) {
					a.reassigned[obj] = true
					continue
				}
				if _, had := a.defExpr[obj]; had || x.Tok != token.DEFINE && x.Tok != token.ASSIGN {
					a.reassigned[obj] = true
					continue
				}
				a.defExpr[obj] = x.Rhs[i]
				a.defLF[obj] = lf
			}
		case *ast.ValueSpec:
			for i, id := range x.Names {
				obj := info.Defs[id]
				if obj == nil || i >= len(x.Values) || len(x.Values) != len(x.Names) {
					continue
				}
				a.defExpr[obj] = x.Values[i]
				a.defLF[obj] = lf
			}
		case *ast.IncDecStmt:
			if id, ok := ast.Unparen(x.X).(*ast.Ident); ok {
				if obj := info.Uses[id]; obj != nil {
					a.reassigned[obj] = true
				}
			}
		case *ast.CallExpr:
			a.indexCall(lf, x)
		case *ast.Ident:
			if fn, ok := info.Uses[x].(*types.Func); ok {
				if id := a.objectID(fn); id != "" && !a.isCallFun(lf.file, x) {
					key := sigKey(fn.Type().(*types.Signature))
					if !containsStr(a.valueFuncs[key], id) {
						a.valueFuncs[key] = append(a.valueFuncs[key], id)
					}
				}
			}
		}
		return true
	})
}

func (a *analyzer) isCallFun(f *ast.File, id *ast.Ident) bool {
	m, ok := a.callFuns[f]
	if !ok {
		m = map[*ast.Ident]bool{}
		ast.Inspect(f, func(n ast.Node) bool {
			if call, ok := n.(*ast.CallExpr); ok {
				switch fun := ast.Unparen(call.Fun).(type) {
				case *ast.Ident:
					m[fun] = true
				case *ast.SelectorExpr:
					m[fun.Sel] = true
				case *ast.IndexExpr:
					if id, ok := ast.Unparen(fun.X).(*ast.Ident); ok {
						m[id] = true
					}
					if sel, ok := ast.Unparen(fun.X).(*ast.SelectorExpr); ok {
						m[sel.Sel] = true
					}
				}
			}
			return true
		})
		a.callFuns[f] = m
	}
	return m[id]
}

func containsStr(xs []string, s string) bool {
	for _, x := range xs {
		if x == s {
			return true
		}
	}
	return false
}

func (a *analyzer) indexCall(lf *loadedFile, call *ast.CallExpr) {
	info := lf.pkg.TypesInfo
	fn, sel := calleeFunc(info, call)
	if fn == nil {
		return
	}
	// chi Route(prefix, func(r chi.Router)) / Group(func(r chi.Router)): bind the literal's parameter.
	if funcRecvKind(fn) == "chi" && sel != nil && (fn.Name() == "Route" || fn.Name() == "Group") {
		for _, arg := range call.Args {
			lit, ok := ast.Unparen(arg).(*ast.FuncLit)
			if !ok || lit.Type.Params == nil || len(lit.Type.Params.List) == 0 {
				continue
			}
			for _, name := range lit.Type.Params.List[0].Names {
				if obj := info.Defs[name]; obj != nil {
					a.litBind[obj] = litBinding{lf: lf, call: call, sel: sel, name: fn.Name()}
				}
			}
		}
	}
	id := a.objectID(fn)
	if id == "" {
		return
	}
	sig := fn.Type().(*types.Signature)
	for i := 0; i < sig.Params().Len(); i++ {
		if routerKindOf(sig.Params().At(i).Type()) != "" {
			a.callSites[id] = append(a.callSites[id], callSite{call: call, lf: lf})
			return
		}
	}
}

// --- Walk ---------------------------------------------------------------------------------------

type fileWalk struct {
	a        *analyzer
	lf       *loadedFile
	info     *types.Info
	out      *fileOut
	source   string
	stack    []ast.Node
	handled  map[*ast.Ident]bool
	jsonVars map[types.Object]bool
	uncSeen  map[string]bool
}

func (a *analyzer) walkFile(lf *loadedFile) *fileOut {
	w := &fileWalk{
		a:        a,
		lf:       lf,
		info:     lf.pkg.TypesInfo,
		out:      newFileOut(),
		handled:  map[*ast.Ident]bool{},
		jsonVars: map[types.Object]bool{},
		uncSeen:  map[string]bool{},
	}
	w.out.Symbols = append(w.out.Symbols, a.symbols[lf.rel]...)
	for _, decl := range lf.file.Decls {
		switch d := decl.(type) {
		case *ast.FuncDecl:
			w.source = a.posIDs[a.posKey(d.Name.Pos())]
			if w.source == "" {
				continue
			}
			w.walk(d)
		case *ast.GenDecl:
			if d.Tok == token.IMPORT {
				continue
			}
			for _, spec := range d.Specs {
				switch sp := spec.(type) {
				case *ast.TypeSpec:
					w.source = a.posIDs[a.posKey(sp.Name.Pos())]
					if w.source != "" {
						w.walk(sp.Type)
						if sp.TypeParams != nil {
							w.walk(sp.TypeParams)
						}
					}
				case *ast.ValueSpec:
					w.source = ""
					for _, name := range sp.Names {
						if id := a.posIDs[a.posKey(name.Pos())]; id != "" {
							w.source = id
							break
						}
					}
					if w.source == "" {
						w.source = symID(lf.rel, "<package>")
					}
					if len(sp.Names) > 1 && len(sp.Values) == len(sp.Names) {
						// `var a, b = f(), g()`: each value is its own name's symbol (hashed per name), so its
						// references belong to that name, not to the first.
						first := w.source
						if sp.Type != nil {
							w.walk(sp.Type)
						}
						for i, name := range sp.Names {
							w.source = first
							if id := a.posIDs[a.posKey(name.Pos())]; id != "" {
								w.source = id
							}
							w.walk(sp.Values[i])
						}
					} else {
						w.walk(sp)
					}
				}
			}
		}
	}
	for _, p := range a.binds.siteReads[lf.rel] {
		a.emitPair(w, p) // reads through a helper, taken at its calls in this file
	}
	return w.out
}

func (w *fileWalk) walk(root ast.Node) {
	ast.Inspect(root, func(n ast.Node) bool {
		if n == nil {
			w.stack = w.stack[:len(w.stack)-1]
			return false
		}
		w.visit(n)
		w.stack = append(w.stack, n)
		return true
	})
}

func (w *fileWalk) parent(depth int) ast.Node {
	i := len(w.stack) - 1 - depth
	if i < 0 {
		return nil
	}
	return w.stack[i]
}

func (w *fileWalk) addRef(target, kind string, at ast.Node, confidence, detail string, explicit, defaulted []string, arity *int) {
	if target == "" {
		return
	}
	if explicit == nil {
		explicit = []string{}
	}
	if defaulted == nil {
		defaulted = []string{}
	}
	t := target
	w.out.References = append(w.out.References, reference{
		SourceID:      w.source,
		TargetID:      &t,
		Kind:          kind,
		Span:          w.a.spanOf(w.lf.rel, at),
		ExplicitArgs:  explicit,
		DefaultedArgs: defaulted,
		Confidence:    confidence,
		Scope:         fileOfID(target),
		Detail:        detail,
		Arity:         arity,
	})
}

func (w *fileWalk) addContract(kind, owner string, key []string, mode string, sp span, fallback bool) {
	w.out.Contracts = append(w.out.Contracts, w.a.makeContract(w.lf.rel, kind, owner, key, mode, sp, fallback))
}

func (w *fileWalk) addUncertainty(scope *string, kind, detail string, sp span) {
	if len(detail) > 160 {
		detail = detail[:157] + "..."
	}
	id := shortID("unc:", "go", w.lf.rel, itoa(sp.Line), itoa(sp.Col), kind)
	if w.uncSeen[id] {
		return
	}
	w.uncSeen[id] = true
	if scope == nil {
		scope = strPtr(w.source)
	}
	w.out.Uncertainties = append(w.out.Uncertainties, uncertainty{
		ID: id, ScopeFile: w.lf.rel, ScopeSymbol: scope, Kind: kind, Detail: detail, Span: sp,
	})
}

func (a *analyzer) snippet(n ast.Node) string {
	s := a.printNode(n)
	if len(s) > 120 {
		s = s[:117] + "..."
	}
	return s
}

func (w *fileWalk) visit(n ast.Node) {
	switch x := n.(type) {
	case *ast.CallExpr:
		w.visitCall(x)
	case *ast.Ident:
		w.visitIdent(x)
	case *ast.SelectorExpr:
		w.visitSelector(x)
	case *ast.CompositeLit:
		w.visitCompositeLit(x)
	case *ast.ReturnStmt:
		w.visitReturn(x)
	case *ast.AssignStmt:
		w.visitAssign(x)
	case *ast.ValueSpec:
		if x.Type != nil {
			dst := w.info.TypeOf(x.Type)
			for _, v := range x.Values {
				w.noteConversion(w.info.TypeOf(v), dst, v)
			}
		}
		for i, v := range x.Values {
			if i < len(x.Names) && w.isJSONDerived(v) {
				if obj := w.info.Defs[x.Names[i]]; obj != nil {
					w.jsonVars[obj] = true
				}
			}
		}
	case *ast.IndexExpr:
		w.visitIndex(x)
	case *ast.SendStmt:
		if ch, ok := w.info.TypeOf(x.Chan).Underlying().(*types.Chan); ok {
			w.noteConversion(w.info.TypeOf(x.Value), ch.Elem(), x.Value)
		}
	}
}

// --- identifiers ---------------------------------------------------------------------------------

func (w *fileWalk) visitIdent(id *ast.Ident) {
	if w.handled[id] {
		return
	}
	obj := w.info.Uses[id]
	if obj == nil {
		return
	}
	target := w.a.objectID(obj)
	if target == "" {
		if rel, ok := w.a.inRepoUnresolved(obj); ok {
			w.addUncertainty(strPtr(symID(rel, "*")), "go_unresolved_ref",
				"reference to "+obj.Name()+" in "+rel+" has no symbol id", w.a.spanOf(w.lf.rel, id))
		}
		return
	}
	switch o := obj.(type) {
	case *types.Func:
		w.addRef(target, "read", id, "exact", "", nil, nil, nil)
	case *types.TypeName:
		w.addRef(target, "type_ref", id, "exact", "", nil, nil, nil)
	case *types.Const:
		w.addRef(target, "read", id, "exact", "", nil, nil, nil)
	case *types.Var:
		kind := "read"
		if w.isWriteTarget(id) {
			kind = "write"
		}
		_ = o
		w.addRef(target, kind, id, "exact", "", nil, nil, nil)
	}
}

// isWriteTarget reports whether id (or the selector it ends) is assigned, incremented, or is a
// composite-literal key.
func (w *fileWalk) isWriteTarget(id *ast.Ident) bool {
	var node ast.Node = id
	depth := 0
	if sel, ok := w.parent(0).(*ast.SelectorExpr); ok && sel.Sel == id {
		node = sel
		depth = 1
	}
	switch p := w.parent(depth).(type) {
	case *ast.AssignStmt:
		if p.Tok == token.DEFINE {
			return false
		}
		for _, lhs := range p.Lhs {
			if lhs == node {
				return true
			}
		}
	case *ast.IncDecStmt:
		return p.X == node
	case *ast.KeyValueExpr:
		if p.Key == node {
			_, inLit := w.parent(depth + 1).(*ast.CompositeLit)
			return inLit
		}
	}
	return false
}

// visitSelector records the embedded fields a promoted selection walks through implicitly.
func (w *fileWalk) visitSelector(sel *ast.SelectorExpr) {
	s := w.info.Selections[sel]
	if s == nil || len(s.Index()) < 2 {
		return
	}
	t := s.Recv()
	for _, idx := range s.Index()[:len(s.Index())-1] {
		st := structOf(t)
		if st == nil || idx >= st.NumFields() {
			return
		}
		f := st.Field(idx)
		w.addRef(w.a.objectID(f), "read", sel.Sel, "exact", "embedded", nil, nil, nil)
		t = f.Type()
	}
}

func structOf(t types.Type) *types.Struct {
	if p, ok := t.(*types.Pointer); ok {
		t = p.Elem()
	}
	st, _ := t.Underlying().(*types.Struct)
	return st
}

// --- composite literals --------------------------------------------------------------------------

func (w *fileWalk) visitCompositeLit(lit *ast.CompositeLit) {
	t := w.info.TypeOf(lit)
	if t == nil {
		return
	}
	w.noteElementConversions(lit, t)
	named := derefNamed(t)
	if named == nil {
		return
	}
	if _, ok := named.Underlying().(*types.Struct); !ok {
		return
	}
	id := w.a.objectID(named.Obj())
	if id == "" || len(lit.Elts) == 0 {
		return
	}
	if _, keyed := lit.Elts[0].(*ast.KeyValueExpr); keyed {
		return
	}
	// Unkeyed literal: depends on the exact field layout.
	w.addRef(id+layoutSuffix, "call", lit, "exact", "unkeyed literal", nil, nil, intPtr(len(lit.Elts)))
}

// noteElementConversions records interface conversions of composite-literal elements: struct field
// values, slice/array elements, and map keys and values.
func (w *fileWalk) noteElementConversions(lit *ast.CompositeLit, t types.Type) {
	switch u := t.Underlying().(type) {
	case *types.Struct:
		for i, elt := range lit.Elts {
			if kv, ok := elt.(*ast.KeyValueExpr); ok {
				if k, ok := kv.Key.(*ast.Ident); ok {
					for f := 0; f < u.NumFields(); f++ {
						if u.Field(f).Name() == k.Name {
							w.noteConversion(w.info.TypeOf(kv.Value), u.Field(f).Type(), kv.Value)
						}
					}
				}
			} else if i < u.NumFields() {
				w.noteConversion(w.info.TypeOf(elt), u.Field(i).Type(), elt)
			}
		}
	case *types.Slice:
		w.noteSeqElements(lit, u.Elem())
	case *types.Array:
		w.noteSeqElements(lit, u.Elem())
	case *types.Map:
		for _, elt := range lit.Elts {
			if kv, ok := elt.(*ast.KeyValueExpr); ok {
				w.noteConversion(w.info.TypeOf(kv.Key), u.Key(), kv.Key)
				w.noteConversion(w.info.TypeOf(kv.Value), u.Elem(), kv.Value)
			}
		}
	}
}

func (w *fileWalk) noteSeqElements(lit *ast.CompositeLit, elem types.Type) {
	for _, elt := range lit.Elts {
		if kv, ok := elt.(*ast.KeyValueExpr); ok {
			elt = kv.Value
		}
		w.noteConversion(w.info.TypeOf(elt), elem, elt)
	}
}

// --- calls ---------------------------------------------------------------------------------------

func (w *fileWalk) visitCall(call *ast.CallExpr) {
	a := w.a
	p := a.fset.Position(call.Pos())
	w.out.ResolvedSites = append(w.out.ResolvedSites, [2]int{p.Line, p.Column})

	if tv, ok := w.info.Types[call.Fun]; ok && tv.IsType() {
		if len(call.Args) == 1 {
			w.noteConversion(w.info.TypeOf(call.Args[0]), tv.Type, call.Args[0])
		}
		return // conversion T(x); the type identifier is a type_ref
	}

	fn, sel := calleeFunc(w.info, call)
	var funIdent *ast.Ident
	switch f := ast.Unparen(call.Fun).(type) {
	case *ast.Ident:
		funIdent = f
	case *ast.SelectorExpr:
		funIdent = f.Sel
	case *ast.IndexExpr:
		if id, ok := ast.Unparen(f.X).(*ast.Ident); ok {
			funIdent = id
		} else if s, ok := ast.Unparen(f.X).(*ast.SelectorExpr); ok {
			funIdent = s.Sel
		}
	}

	var sig *types.Signature
	if fn != nil {
		sig, _ = fn.Type().(*types.Signature)
	} else if t := w.info.TypeOf(call.Fun); t != nil {
		sig, _ = t.Underlying().(*types.Signature)
	}

	if fn != nil && sig != nil {
		if funIdent != nil {
			w.handled[funIdent] = true
		}
		explicit, defaulted, arity := w.argShape(call, sig)
		target := a.objectID(fn)
		if target == "" {
			if rel, ok := a.inRepoUnresolved(fn); ok {
				w.addUncertainty(strPtr(symID(rel, "*")), "go_unresolved_ref",
					"call to "+fn.Name()+" in "+rel+" has no symbol id", a.spanOf(w.lf.rel, call))
			}
		}
		w.addRef(target, "call", call, "exact", "", explicit, defaulted, arity)
		if recv := sig.Recv(); recv != nil {
			if iface, ok := recv.Type().Underlying().(*types.Interface); ok {
				for _, impl := range a.implementers(iface, fn.Name()) {
					w.addRef(impl, "call", call, "candidate_set", "dispatch "+fn.Name(), explicit, defaulted, arity)
				}
			}
		}
		_ = sel
	} else if sig != nil && !w.isLocalFuncLit(call.Fun) {
		// A call through a func value: every module function used as a value with this type.
		for _, cand := range a.valueFuncs[sigKey(sig)] {
			w.addRef(cand, "call", call, "candidate_set", "func value", nil, nil, nil)
		}
	}

	if sig != nil {
		w.noteArgConversions(call, sig)
	}
	if fn == nil {
		return
	}
	if reg, ok := a.matchRegistration(w.lf, call); ok {
		a.emitRegistration(w, call, reg)
	}
	if m, fixed, url, body, ok := clientCall(w.info, call); ok {
		a.emitClientRead(w, call, m, fixed, url)
		w.requestBodyWrites(body)
	}
	w.visitJSONCall(call, fn)
}

func (w *fileWalk) isLocalFuncLit(fun ast.Expr) bool {
	id, ok := ast.Unparen(fun).(*ast.Ident)
	if !ok {
		_, isLit := ast.Unparen(fun).(*ast.FuncLit)
		return isLit
	}
	obj := w.info.Uses[id]
	if obj == nil || w.a.reassigned[obj] {
		return false
	}
	_, isLit := ast.Unparen(w.a.defExpr[obj]).(*ast.FuncLit)
	return isLit
}

// argShape lists which parameters a call passes explicitly and which it leaves to a zero-value
// default: a zero literal argument, or a struct literal that omits a field ("p.Field").
func (w *fileWalk) argShape(call *ast.CallExpr, sig *types.Signature) ([]string, []string, *int) {
	explicit, defaulted := []string{}, []string{}
	params := sig.Params()
	var arity *int
	if !call.Ellipsis.IsValid() {
		arity = intPtr(len(call.Args))
	}
	for i := 0; i < params.Len() && i < len(call.Args); i++ {
		if sig.Variadic() && i == params.Len()-1 {
			break
		}
		pv := params.At(i)
		name := pv.Name()
		if name == "" || name == "_" {
			name = "_" + itoa(i)
		}
		arg := call.Args[i]
		if isZeroConst(w.info, arg) {
			defaulted = append(defaulted, name)
		} else {
			explicit = append(explicit, name)
		}
		st := structOf(pv.Type())
		if st == nil {
			continue
		}
		lit := w.structLiteral(arg)
		for f := 0; f < st.NumFields(); f++ {
			key := name + "." + st.Field(f).Name()
			switch {
			case lit == nil:
				defaulted = append(defaulted, key) // nil, or a value built elsewhere: fail closed
			case literalSetsField(lit, st, f):
				explicit = append(explicit, key)
			default:
				defaulted = append(defaulted, key)
			}
		}
	}
	sort.Strings(explicit)
	sort.Strings(defaulted)
	return explicit, defaulted, arity
}

func (w *fileWalk) structLiteral(e ast.Expr) *ast.CompositeLit {
	for depth := 0; depth < 4; depth++ {
		switch x := ast.Unparen(e).(type) {
		case *ast.CompositeLit:
			return x
		case *ast.UnaryExpr:
			if x.Op != token.AND {
				return nil
			}
			e = x.X
		case *ast.Ident:
			obj := w.info.Uses[x]
			if obj == nil || w.a.reassigned[obj] {
				return nil
			}
			def, ok := w.a.defExpr[obj]
			if !ok {
				return nil
			}
			e = def
		default:
			return nil
		}
	}
	return nil
}

func literalSetsField(lit *ast.CompositeLit, st *types.Struct, idx int) bool {
	if len(lit.Elts) == 0 {
		return false
	}
	if _, keyed := lit.Elts[0].(*ast.KeyValueExpr); !keyed {
		return idx < len(lit.Elts)
	}
	for _, elt := range lit.Elts {
		if kv, ok := elt.(*ast.KeyValueExpr); ok {
			if k, ok := kv.Key.(*ast.Ident); ok && k.Name == st.Field(idx).Name() {
				return true
			}
		}
	}
	return false
}

// implementers returns the ids of method `name` on every module type whose pointer method set
// satisfies iface, compared by name and parameter-free signature (stable across package variants).
func (a *analyzer) implementers(iface *types.Interface, name string) []string {
	want := map[string]string{}
	for i := 0; i < iface.NumMethods(); i++ {
		m := iface.Method(i)
		want[m.Name()] = sigKey(m.Type().(*types.Signature))
	}
	if len(want) == 0 {
		return nil
	}
	var out []string
	ids := make([]string, 0, len(a.namedTypes))
	for id := range a.namedTypes {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	for _, id := range ids {
		tn := a.namedTypes[id]
		named, ok := tn.Type().(*types.Named)
		if !ok {
			continue
		}
		generic := named.TypeParams() != nil && named.TypeParams().Len() > 0
		ms := types.NewMethodSet(types.NewPointer(named))
		have := map[string]*types.Func{}
		for i := 0; i < ms.Len(); i++ {
			if f, ok := ms.At(i).Obj().(*types.Func); ok {
				have[f.Name()] = f
			}
		}
		ok = true
		for mname, msig := range want {
			f := have[mname]
			// A generic type's method signatures mention its type parameters, so it is matched by
			// method names only (an over-approximation, since any instance may implement iface).
			if f == nil || !generic && sigKey(f.Type().(*types.Signature)) != msig {
				ok = false
				break
			}
		}
		if !ok {
			continue
		}
		if mid := a.objectID(have[name]); mid != "" {
			out = append(out, mid)
		}
	}
	return out
}

// --- implicit interface conversions --------------------------------------------------------------

// noteConversion records that a module type is used as an interface: it depends on every method that
// satisfies the interface, and on the interface's method set when the interface is a module type.
func (w *fileWalk) noteConversion(src, dst types.Type, at ast.Node) {
	if src == nil || dst == nil {
		return
	}
	iface, ok := dst.Underlying().(*types.Interface)
	if !ok || iface.NumMethods() == 0 || types.IsInterface(src) {
		return
	}
	named := derefNamed(src)
	if named == nil || w.a.objectID(named.Obj()) == "" {
		return
	}
	dstName := typeString(dst)
	for i := 0; i < iface.NumMethods(); i++ {
		m := iface.Method(i)
		obj, _, _ := types.LookupFieldOrMethod(src, true, m.Pkg(), m.Name())
		if f, ok := obj.(*types.Func); ok {
			w.addRef(w.a.objectID(f), "read", at, "exact", "implements "+dstName, nil, nil, nil)
		}
	}
	if dn := derefNamed(dst); dn != nil {
		if id := w.a.objectID(dn.Obj()); id != "" {
			w.addRef(id+methodSetSuffix, "read", at, "exact", "implemented by "+typeString(src), nil, nil, nil)
		}
	}
}

func (w *fileWalk) noteArgConversions(call *ast.CallExpr, sig *types.Signature) {
	params := sig.Params()
	for i, arg := range call.Args {
		var pt types.Type
		switch {
		case sig.Variadic() && i >= params.Len()-1:
			last := params.At(params.Len() - 1).Type()
			if call.Ellipsis.IsValid() {
				pt = last
			} else if sl, ok := last.(*types.Slice); ok {
				pt = sl.Elem()
			}
		case i < params.Len():
			pt = params.At(i).Type()
		}
		w.noteConversion(w.info.TypeOf(arg), pt, arg)
	}
}

func (w *fileWalk) enclosingResults() *types.Tuple {
	for i := len(w.stack) - 1; i >= 0; i-- {
		switch f := w.stack[i].(type) {
		case *ast.FuncLit:
			if sig, ok := w.info.TypeOf(f).(*types.Signature); ok {
				return sig.Results()
			}
			return nil
		case *ast.FuncDecl:
			if obj, ok := w.info.Defs[f.Name].(*types.Func); ok {
				return obj.Type().(*types.Signature).Results()
			}
			return nil
		}
	}
	return nil
}

func (w *fileWalk) visitReturn(ret *ast.ReturnStmt) {
	res := w.enclosingResults()
	if res == nil || len(ret.Results) != res.Len() {
		return
	}
	for i, r := range ret.Results {
		w.noteConversion(w.info.TypeOf(r), res.At(i).Type(), r)
	}
}

func (w *fileWalk) visitAssign(as *ast.AssignStmt) {
	if len(as.Lhs) == len(as.Rhs) {
		for i := range as.Lhs {
			if as.Tok == token.ASSIGN {
				w.noteConversion(w.info.TypeOf(as.Rhs[i]), w.info.TypeOf(as.Lhs[i]), as.Rhs[i])
			}
			if w.isJSONDerived(as.Rhs[i]) {
				w.markJSON(as.Lhs[i])
			}
		}
	} else if len(as.Rhs) == 1 && w.isJSONDerived(as.Rhs[0]) {
		w.markJSON(as.Lhs[0])
	}
}

func (w *fileWalk) markJSON(lhs ast.Expr) {
	id, ok := ast.Unparen(lhs).(*ast.Ident)
	if !ok {
		return
	}
	obj := w.info.Defs[id]
	if obj == nil {
		obj = w.info.Uses[id]
	}
	if obj != nil {
		w.jsonVars[obj] = true
	}
}

// --- JSON wire fields ----------------------------------------------------------------------------

var jsonResponders = map[string]bool{
	"JSON": true, "IndentedJSON": true, "PureJSON": true, "AsciiJSON": true, "SecureJSON": true,
	"JSONP": true, "AbortWithStatusJSON": true, "JSONPretty": true,
}

func (w *fileWalk) visitJSONCall(call *ast.CallExpr, fn *types.Func) {
	if fn.Pkg() == nil {
		return
	}
	sig := fn.Type().(*types.Signature)
	pkg := fn.Pkg().Path()
	switch {
	case pkg == "encoding/json" && sig.Recv() == nil && fn.Name() == "Unmarshal" && len(call.Args) == 2:
		w.decodeTarget(call, call.Args[1])
	case pkg == "encoding/json" && sig.Recv() != nil && fn.Name() == "Decode" && len(call.Args) == 1:
		w.decodeTarget(call, call.Args[0])
	case jsonResponders[fn.Name()] && sig.Recv() != nil && !w.lf.test:
		n := derefNamed(sig.Recv().Type())
		if n == nil || n.Obj().Pkg() == nil || n.Obj().Name() != "Context" {
			return
		}
		switch n.Obj().Pkg().Path() {
		case "github.com/gin-gonic/gin", "github.com/labstack/echo/v4", "github.com/labstack/echo":
		default:
			return
		}
		for _, arg := range call.Args {
			if lit, ok := ast.Unparen(arg).(*ast.CompositeLit); ok {
				w.mapLiteralDefines(lit)
			}
		}
	}
}

func (w *fileWalk) mapLiteralDefines(lit *ast.CompositeLit) {
	if _, ok := w.info.TypeOf(lit).Underlying().(*types.Map); !ok {
		return
	}
	for _, elt := range lit.Elts {
		kv, ok := elt.(*ast.KeyValueExpr)
		if !ok {
			continue
		}
		if key, ok := constString(w.info, kv.Key); ok {
			w.addContract("wire_field", jsonOwner, []string{strings.ToLower(key)}, "define", w.a.spanOf(w.lf.rel, kv), false)
		}
		if nested, ok := ast.Unparen(kv.Value).(*ast.CompositeLit); ok {
			w.mapLiteralDefines(nested)
		}
	}
}

func (w *fileWalk) decodeTarget(call *ast.CallExpr, target ast.Expr) {
	t := w.info.TypeOf(target)
	if t == nil {
		return
	}
	if p, ok := t.(*types.Pointer); ok {
		t = p.Elem()
	}
	switch t.Underlying().(type) {
	case *types.Map, *types.Interface:
		inner := target
		if u, ok := ast.Unparen(target).(*ast.UnaryExpr); ok && u.Op == token.AND {
			inner = u.X
		}
		if id, ok := ast.Unparen(inner).(*ast.Ident); ok {
			if obj := w.info.Uses[id]; obj != nil {
				w.jsonVars[obj] = true
			}
		}
		return
	}
	keys := map[string]bool{}
	w.collectDecodeKeys(t, keys, 0)
	sp := w.a.spanOf(w.lf.rel, call)
	for _, k := range sortedKeys(keys) {
		w.addContract("wire_field", jsonOwner, []string{k}, "read", sp, false)
	}
}

// collectDecodeKeys gathers the JSON keys a decode target reads. A named type declared at package
// level in a non-test module file is shared with the server side, so its keys are skipped: renaming
// its tag changes both ends at once.
func (w *fileWalk) collectDecodeKeys(t types.Type, keys map[string]bool, depth int) {
	if depth > 8 || t == nil {
		return
	}
	switch x := t.(type) {
	case *types.Pointer:
		w.collectDecodeKeys(x.Elem(), keys, depth+1)
		return
	case *types.Slice:
		w.collectDecodeKeys(x.Elem(), keys, depth+1)
		return
	case *types.Array:
		w.collectDecodeKeys(x.Elem(), keys, depth+1)
		return
	case *types.Map:
		w.collectDecodeKeys(x.Elem(), keys, depth+1)
		return
	case *types.Named:
		obj := x.Obj()
		if obj.Pkg() == nil {
			return
		}
		if id := w.a.objectID(obj); id != "" && obj.Parent() == obj.Pkg().Scope() && !strings.HasSuffix(fileOfID(id), "_test.go") {
			return
		}
		if w.a.objectID(obj) == "" && obj.Parent() == obj.Pkg().Scope() {
			return // external library type
		}
	}
	st, ok := t.Underlying().(*types.Struct)
	if !ok {
		return
	}
	for i := 0; i < st.NumFields(); i++ {
		f := st.Field(i)
		key, tagged, ok := jsonKey(f.Name(), st.Tag(i))
		if !ok {
			continue
		}
		if f.Embedded() && !tagged {
			w.collectDecodeKeys(f.Type(), keys, depth+1)
			continue
		}
		keys[key] = true
		w.collectDecodeKeys(f.Type(), keys, depth+1)
	}
}

func (w *fileWalk) isJSONDerived(e ast.Expr) bool {
	switch x := ast.Unparen(e).(type) {
	case *ast.Ident:
		return w.jsonVars[w.info.Uses[x]]
	case *ast.IndexExpr:
		return w.isJSONDerived(x.X)
	case *ast.TypeAssertExpr:
		return w.isJSONDerived(x.X)
	}
	return false
}

func (w *fileWalk) visitIndex(ix *ast.IndexExpr) {
	if !w.isJSONDerived(ix.X) {
		return
	}
	key, ok := constString(w.info, ix.Index)
	if !ok {
		return
	}
	fallback := false
	if as, ok := w.parent(0).(*ast.AssignStmt); ok && len(as.Lhs) == 2 && len(as.Rhs) == 1 && as.Rhs[0] == ix {
		fallback = true
	}
	w.addContract("wire_field", jsonOwner, []string{strings.ToLower(key)}, "read", w.a.spanOf(w.lf.rel, ix), fallback)
}

// --- output --------------------------------------------------------------------------------------

func (a *analyzer) output(lf *loadedFile) *fileOut {
	out := a.outs[lf.rel]
	if out == nil {
		out = newFileOut()
	}
	out.Contracts = append(out.Contracts, a.declContracts[lf.rel]...)
	out.Contracts = append(out.Contracts, a.remoteContracts[lf.rel]...)
	sort.SliceStable(out.Contracts, func(i, j int) bool {
		ci, cj := out.Contracts[i], out.Contracts[j]
		ki := ci.Kind + "\x00" + ci.OwnerID + "\x00" + ci.Mode + "\x00" + strings.Join(ci.KeyParts, "/")
		kj := cj.Kind + "\x00" + cj.OwnerID + "\x00" + cj.Mode + "\x00" + strings.Join(cj.KeyParts, "/")
		if ki != kj {
			return ki < kj
		}
		if ci.Span.File != cj.Span.File {
			return ci.Span.File < cj.Span.File
		}
		if ci.Span.Line != cj.Span.Line {
			return ci.Span.Line < cj.Span.Line
		}
		return ci.Span.Col < cj.Span.Col
	})
	for _, te := range a.typeErrors[lf.rel] {
		id := shortID("unc:", "go-type", lf.rel, te.msg)
		out.Uncertainties = append(out.Uncertainties, uncertainty{
			ID:          id,
			ScopeFile:   lf.rel,
			ScopeSymbol: strPtr(symID(lf.rel, "*")),
			Kind:        "go_type_error",
			Detail:      te.msg,
			Span:        span{File: lf.rel, Line: max(te.line, 1), Col: max(te.col, 1), EndLine: max(te.line, 1), EndCol: max(te.col, 1)},
		})
	}
	return out
}
