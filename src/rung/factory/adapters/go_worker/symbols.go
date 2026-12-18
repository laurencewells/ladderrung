package main

import (
	"go/ast"
	"go/constant"
	"go/token"
	"go/types"
	"reflect"
	"sort"
	"strconv"
	"strings"
)

// Pseudo-member suffixes. A struct's positional layout and an interface's method set are separate
// symbols, so adding a field only meets unkeyed literals and adding a method only meets implementers,
// instead of every use of the type.
const (
	layoutSuffix    = ".<fields>"
	methodSetSuffix = ".<methods>"
)

func (a *analyzer) addSymbol(rel string, s symbol, declPos token.Pos) string {
	base := s.ID
	if _, dup := a.symByID[s.ID]; dup {
		s.ID = base + "@" + itoa(s.Span.Line)
	}
	if s.Defaults == nil {
		s.Defaults = [][2]string{}
	}
	if s.Exports == nil {
		s.Exports = []string{}
	}
	if s.Positional == nil {
		s.Positional = []string{}
	}
	a.symbols[rel] = append(a.symbols[rel], s)
	a.symByID[s.ID] = true
	if declPos.IsValid() {
		a.posIDs[a.posKey(declPos)] = s.ID
		short := s.Name
		if i := strings.LastIndex(short, "."); i >= 0 {
			short = short[i+1:]
		}
		if i := strings.Index(short, "@"); i >= 0 {
			short = short[:i]
		}
		lineKey := rel + ":" + itoa(a.fset.Position(declPos).Line) + ":" + short
		if _, taken := a.lineIDs[lineKey]; !taken {
			a.lineIDs[lineKey] = s.ID
		}
	}
	return s.ID
}

func recvTypeName(expr ast.Expr) string {
	for {
		switch e := expr.(type) {
		case *ast.StarExpr:
			expr = e.X
		case *ast.ParenExpr:
			expr = e.X
		case *ast.IndexExpr:
			expr = e.X
		case *ast.IndexListExpr:
			expr = e.X
		case *ast.Ident:
			return e.Name
		default:
			return "?"
		}
	}
}

// declareFile emits the symbols of one file and registers ids for every declaring identifier.
func (a *analyzer) declareFile(lf *loadedFile) {
	info := lf.pkg.TypesInfo
	rel := lf.rel
	for _, decl := range lf.file.Decls {
		switch d := decl.(type) {
		case *ast.FuncDecl:
			a.declareFunc(lf, d)
		case *ast.GenDecl:
			for _, spec := range d.Specs {
				switch sp := spec.(type) {
				case *ast.TypeSpec:
					a.declareType(lf, sp)
				case *ast.ValueSpec:
					for i, name := range sp.Names {
						if name.Name == "_" {
							continue
						}
						obj := info.Defs[name]
						if obj == nil {
							continue
						}
						sig := typeString(obj.Type())
						if d.Tok == token.CONST {
							sig = "const " + sig
						}
						val := ""
						if c, ok := obj.(*types.Const); ok {
							// A constant's value is its contract: readers compile it in, so a value change
							// (an iota shift included) is an interface change for every reader.
							val = c.Val().ExactString()
							sig += " = " + val
						} else if i < len(sp.Values) {
							val = a.printNode(sp.Values[i])
						}
						a.addSymbol(rel, symbol{
							ID:        symID(rel, name.Name),
							Kind:      "const",
							Name:      name.Name,
							Span:      a.spanOf(rel, name),
							Signature: sig,
							BodyHash:  bodyHash(val),
							Exports:   exportsOf(name.Name),
						}, name.Pos())
						a.fileOfObj[obj] = lf
					}
				}
			}
		}
	}
}

func (a *analyzer) declareFunc(lf *loadedFile, d *ast.FuncDecl) {
	info := lf.pkg.TypesInfo
	rel := lf.rel
	obj, _ := info.Defs[d.Name].(*types.Func)
	if obj == nil {
		return
	}
	sig := obj.Type().(*types.Signature)
	name := d.Name.Name
	kind := "fn"
	sigStr := sigKey(sig)
	if d.Recv != nil && len(d.Recv.List) > 0 {
		kind = "method"
		recvName := recvTypeName(d.Recv.List[0].Type)
		name = recvName + "." + d.Name.Name
		if _, ptr := d.Recv.List[0].Type.(*ast.StarExpr); ptr {
			sigStr = "(*" + recvName + ") " + sigStr
		} else {
			sigStr = "(" + recvName + ") " + sigStr
		}
	}
	id := symID(rel, name)
	if name == "init" || name == "_" {
		id = symID(rel, name+"@"+itoa(a.fset.Position(d.Pos()).Line))
	}
	positional := make([]string, 0, sig.Params().Len())
	for i := 0; i < sig.Params().Len(); i++ {
		pn := sig.Params().At(i).Name()
		if pn == "" || pn == "_" {
			pn = "_" + itoa(i)
		}
		positional = append(positional, pn)
	}
	defaults, defaultLits := a.detectDefaults(lf, d, sig)
	id = a.addSymbol(rel, symbol{
		ID:         id,
		Kind:       kind,
		Name:       name,
		Span:       a.spanOf(rel, d),
		Signature:  sigStr,
		Defaults:   defaults,
		BodyHash:   bodyHash(a.printFuncBody(lf, d.Body, defaultLits)),
		Exports:    exportsOf(d.Name.Name),
		Positional: positional,
	}, d.Name.Pos())
	a.fileOfObj[obj] = lf
	for i := 0; i < sig.Params().Len(); i++ {
		a.paramOf[sig.Params().At(i)] = paramSlot{fnID: id, idx: i}
	}
}

func typeParamsString(tps *ast.FieldList) string {
	if tps == nil || len(tps.List) == 0 {
		return ""
	}
	n := 0
	for _, f := range tps.List {
		n += len(f.Names)
	}
	return "[" + itoa(n) + "]"
}

func (a *analyzer) declareType(lf *loadedFile, sp *ast.TypeSpec) {
	info := lf.pkg.TypesInfo
	rel := lf.rel
	tn, _ := info.Defs[sp.Name].(*types.TypeName)
	if tn == nil {
		return
	}
	name := sp.Name.Name
	var sig string
	switch {
	case sp.Assign.IsValid():
		sig = "= " + typeString(tn.Type())
	default:
		switch tn.Type().Underlying().(type) {
		case *types.Struct:
			sig = "struct" + typeParamsString(sp.TypeParams)
		case *types.Interface:
			sig = "interface" + typeParamsString(sp.TypeParams)
		default:
			sig = typeString(tn.Type().Underlying()) + typeParamsString(sp.TypeParams)
		}
	}
	id := a.addSymbol(rel, symbol{
		ID:        symID(rel, name),
		Kind:      "type",
		Name:      name,
		Span:      a.spanOf(rel, sp),
		Signature: sig,
		BodyHash:  bodyHash(a.printNode(sp.Type)),
		Exports:   exportsOf(name),
	}, sp.Name.Pos())
	a.fileOfObj[tn] = lf
	if sp.Assign.IsValid() {
		return
	}
	switch t := sp.Type.(type) {
	case *ast.StructType:
		a.namedTypes[id] = tn
		a.declareStructMembers(lf, name, t)
	case *ast.InterfaceType:
		a.declareInterfaceMembers(lf, name, t, tn)
	default:
		a.namedTypes[id] = tn
	}
}

func fieldNames(f *ast.Field) []*ast.Ident {
	if len(f.Names) > 0 {
		return f.Names
	}
	// Embedded field: its name is the type name.
	expr := f.Type
	for {
		switch e := expr.(type) {
		case *ast.StarExpr:
			expr = e.X
			continue
		case *ast.SelectorExpr:
			return []*ast.Ident{e.Sel}
		case *ast.IndexExpr:
			expr = e.X
			continue
		case *ast.IndexListExpr:
			expr = e.X
			continue
		case *ast.Ident:
			return []*ast.Ident{e}
		}
		return nil
	}
}

func (a *analyzer) declareStructMembers(lf *loadedFile, owner string, st *ast.StructType) {
	rel := lf.rel
	info := lf.pkg.TypesInfo
	var layout []string
	wire := !lf.test && structHasJSONTag(st)
	for _, f := range st.Fields.List {
		tag := ""
		if f.Tag != nil {
			if unq, err := strconv.Unquote(f.Tag.Value); err == nil {
				tag = unq
			}
		}
		embedded := len(f.Names) == 0
		for _, nameIdent := range fieldNames(f) {
			fname := nameIdent.Name
			var nested *ast.StructType
			nestedPtr := false
			switch ft := f.Type.(type) {
			case *ast.StructType:
				nested = ft
			case *ast.StarExpr:
				if stNode, ok := ft.X.(*ast.StructType); ok {
					nested = stNode
					nestedPtr = true
				}
			}
			ftype := ""
			if nested != nil {
				// Inline anonymous struct fields emit their own member symbols and `.<fields>` layout,
				// matching named structs: adding a field inside an anonymous struct should not mutate
				// the outer field's signature and false-hold readers of untouched inner fields.
				if nestedPtr {
					ftype = "*struct"
				} else {
					ftype = "struct"
				}
			} else if tv, ok := info.Types[f.Type]; ok && tv.Type != nil {
				ftype = typeString(tv.Type)
			}
			fsig := ftype
			if embedded {
				fsig += " embedded"
			}
			layout = append(layout, fname+" "+fsig)
			// For an embedded field, go/types defines the field at the type name identifier.
			declPos := nameIdent.Pos()
			a.addSymbol(rel, symbol{
				ID:        symID(rel, owner+"."+fname),
				Kind:      "field",
				Name:      owner + "." + fname,
				Span:      a.spanOf(rel, f),
				Signature: fsig,
				BodyHash:  bodyHash(fsig, tag),
				Exports:   exportsOf(fname),
			}, declPos)
			if wire && !embedded {
				if key, _, ok := jsonKey(fname, tag); ok {
					a.addDeclContract(rel, "wire_field", jsonOwner, []string{key}, "define", a.spanOf(rel, f), false)
				}
			}
			if nested != nil {
				a.declareStructMembers(lf, owner+"."+fname, nested)
			}
		}
	}
	a.addSymbol(rel, symbol{
		ID:        symID(rel, owner+layoutSuffix),
		Kind:      "type",
		Name:      owner + layoutSuffix,
		Span:      a.spanOf(rel, st),
		Signature: "{" + strings.Join(layout, "; ") + "}",
		BodyHash:  bodyHash(layout...),
		Exports:   exportsOf(owner),
	}, token.NoPos)
}

func (a *analyzer) declareInterfaceMembers(lf *loadedFile, owner string, it *ast.InterfaceType, tn *types.TypeName) {
	rel := lf.rel
	info := lf.pkg.TypesInfo
	for _, m := range it.Methods.List {
		if len(m.Names) == 0 {
			continue // embedded interface or type union
		}
		for _, nameIdent := range m.Names {
			fobj, _ := info.Defs[nameIdent].(*types.Func)
			msig := ""
			if fobj != nil {
				msig = sigKey(fobj.Type().(*types.Signature))
			}
			a.addSymbol(rel, symbol{
				ID:        symID(rel, owner+"."+nameIdent.Name),
				Kind:      "method",
				Name:      owner + "." + nameIdent.Name,
				Span:      a.spanOf(rel, m),
				Signature: msig,
				BodyHash:  bodyHash(msig),
				Exports:   exportsOf(nameIdent.Name),
			}, nameIdent.Pos())
		}
	}
	iface, _ := tn.Type().Underlying().(*types.Interface)
	var methods []string
	if iface != nil {
		for i := 0; i < iface.NumMethods(); i++ {
			m := iface.Method(i)
			methods = append(methods, m.Name()+" "+sigKey(m.Type().(*types.Signature)))
		}
	}
	sort.Strings(methods)
	a.addSymbol(rel, symbol{
		ID:        symID(rel, owner+methodSetSuffix),
		Kind:      "type",
		Name:      owner + methodSetSuffix,
		Span:      a.spanOf(rel, it),
		Signature: "{" + strings.Join(methods, "; ") + "}",
		BodyHash:  bodyHash(methods...),
		Exports:   exportsOf(owner),
	}, token.NoPos)
}

// --- Zero-value defaults -------------------------------------------------------------------------
//
// Go has no default arguments. The idioms that play the same role are recognised on the callee:
//
//	if limit == 0 { limit = 20 }              // zero parameter replaced     -> ("limit", "20")
//	if opts.Limit <= 0 { opts.Limit = 20 }    // options-struct zero field   -> ("opts.Limit", "20")
//	n, err := strconv.Atoi(limit)             // parse fallback              -> ("limit", "20")
//	if err != nil { n = 20 }
//
// A caller relies on the default when it passes a zero literal for the parameter, or a struct literal
// that leaves the field out.

var parseFuncs = map[string]bool{
	"strconv.Atoi": true, "strconv.ParseInt": true, "strconv.ParseUint": true,
	"strconv.ParseFloat": true, "strconv.ParseBool": true, "time.ParseDuration": true,
}

func isZeroConst(info *types.Info, e ast.Expr) bool {
	if id, ok := ast.Unparen(e).(*ast.Ident); ok && id.Name == "nil" {
		if _, isNil := info.Uses[id].(*types.Nil); isNil {
			return true
		}
	}
	tv, ok := info.Types[e]
	if !ok || tv.Value == nil {
		return false
	}
	switch tv.Value.Kind() {
	case constant.String:
		return constant.StringVal(tv.Value) == ""
	case constant.Int, constant.Float:
		return constant.Sign(tv.Value) == 0
	case constant.Bool:
		return !constant.BoolVal(tv.Value)
	}
	return false
}

func constText(info *types.Info, e ast.Expr) (string, bool) {
	tv, ok := info.Types[e]
	if !ok || tv.Value == nil {
		return "", false
	}
	return tv.Value.ExactString(), true
}

// paramKey names a parameter (`p`) or a field of a struct parameter (`p.Field`), or "".
func paramKey(info *types.Info, params map[types.Object]string, e ast.Expr) string {
	switch x := ast.Unparen(e).(type) {
	case *ast.Ident:
		if name, ok := params[info.Uses[x]]; ok {
			return name
		}
	case *ast.SelectorExpr:
		if base, ok := ast.Unparen(x.X).(*ast.Ident); ok {
			if name, ok := params[info.Uses[base]]; ok {
				if sel := info.Selections[x]; sel != nil && sel.Kind() == types.FieldVal {
					return name + "." + x.Sel.Name
				}
			}
		}
	}
	return ""
}

func calleeName(info *types.Info, call *ast.CallExpr) string {
	var id *ast.Ident
	switch f := ast.Unparen(call.Fun).(type) {
	case *ast.Ident:
		id = f
	case *ast.SelectorExpr:
		id = f.Sel
	default:
		return ""
	}
	fn, ok := info.Uses[id].(*types.Func)
	if !ok || fn.Pkg() == nil {
		return ""
	}
	return fn.Pkg().Path() + "." + fn.Name()
}

func firstConstAssign(info *types.Info, body *ast.BlockStmt) (ast.Expr, string, bool) {
	if body == nil {
		return nil, "", false
	}
	for _, st := range body.List {
		as, ok := st.(*ast.AssignStmt)
		if !ok || len(as.Lhs) != 1 || len(as.Rhs) != 1 || as.Tok != token.ASSIGN {
			continue
		}
		if text, ok := constText(info, as.Rhs[0]); ok {
			return as.Rhs[0], text, true
		}
	}
	return nil, "", false
}

// defaultLiteral returns the literal node of a default value (`20`, `-1`, `"x"`), or nil for a named
// constant (whose value lives in its own declaration).
func defaultLiteral(e ast.Expr) *ast.BasicLit {
	switch x := ast.Unparen(e).(type) {
	case *ast.BasicLit:
		return x
	case *ast.UnaryExpr:
		return defaultLiteral(x.X)
	}
	return nil
}

// printFuncBody prints a function body for behaviour hashing with default literals and route
// group/path literals blanked, and pure static route-registration statements omitted (their effect
// is modelled exactly by `route` contracts, so adding a sibling route does not false-hold callers
// of a route registration function).
func (a *analyzer) printFuncBody(lf *loadedFile, body *ast.BlockStmt, defaultLits []*ast.BasicLit) string {
	if body == nil {
		return ""
	}
	lits := append([]*ast.BasicLit{}, defaultLits...)
	lits = append(lits, a.routeLiterals(lf, body)...)

	type savedBlock struct {
		blk  *ast.BlockStmt
		list []ast.Stmt
	}
	var savedBlocks []savedBlock
	ast.Inspect(body, func(n ast.Node) bool {
		blk, ok := n.(*ast.BlockStmt)
		if !ok {
			return true
		}
		var filtered []ast.Stmt
		changed := false
		for _, stmt := range blk.List {
			if a.isStaticRouteRegStmt(lf, stmt) {
				if !changed {
					filtered = make([]ast.Stmt, 0, len(blk.List))
					filtered = append(filtered, blk.List[:0]...)
					for _, prev := range blk.List {
						if prev == stmt {
							break
						}
						filtered = append(filtered, prev)
					}
					changed = true
				}
				continue
			}
			if changed {
				filtered = append(filtered, stmt)
			}
		}
		if changed {
			savedBlocks = append(savedBlocks, savedBlock{blk: blk, list: blk.List})
			blk.List = filtered
		}
		return true
	})
	defer func() {
		for i := len(savedBlocks) - 1; i >= 0; i-- {
			savedBlocks[i].blk.List = savedBlocks[i].list
		}
	}()
	return a.printMasked(body, lits)
}

func (a *analyzer) isStaticRouteRegStmt(lf *loadedFile, stmt ast.Stmt) bool {
	es, ok := stmt.(*ast.ExprStmt)
	if !ok {
		return false
	}
	call, ok := ast.Unparen(es.X).(*ast.CallExpr)
	if !ok {
		return false
	}
	reg, ok := a.matchRegistration(lf, call)
	return ok && reg.pathOK
}

// printMasked prints a body with its default literals blanked: a default value is modelled by the
// symbol's `defaults`, so changing only that value is a default change, not a behaviour change.
func (a *analyzer) printMasked(body *ast.BlockStmt, lits []*ast.BasicLit) string {
	saved := make([]string, len(lits))
	for i, lit := range lits {
		saved[i] = lit.Value
		lit.Value = "_"
	}
	out := a.printNode(body)
	for i, lit := range lits {
		lit.Value = saved[i]
	}
	return out
}

func (a *analyzer) detectDefaults(lf *loadedFile, d *ast.FuncDecl, sig *types.Signature) ([][2]string, []*ast.BasicLit) {
	out := [][2]string{}
	var lits []*ast.BasicLit
	if d.Body == nil {
		return out, nil
	}
	info := lf.pkg.TypesInfo
	params := map[types.Object]string{}
	for i := 0; i < sig.Params().Len(); i++ {
		p := sig.Params().At(i)
		if p.Name() != "" && p.Name() != "_" {
			params[p] = p.Name()
		}
	}
	if len(params) == 0 {
		return out, nil
	}
	seen := map[string]bool{}
	add := func(key, val string, rhs ast.Expr) {
		if key == "" || seen[key] {
			return
		}
		seen[key] = true
		out = append(out, [2]string{key, val})
		if lit := defaultLiteral(rhs); lit != nil {
			lits = append(lits, lit)
		}
	}
	// err variable of a parse call -> the parameter it parses.
	parseErr := map[types.Object]string{}
	ast.Inspect(d.Body, func(n ast.Node) bool {
		switch x := n.(type) {
		case *ast.FuncLit:
			return false
		case *ast.AssignStmt:
			if len(x.Rhs) == 1 && len(x.Lhs) == 2 {
				if call, ok := x.Rhs[0].(*ast.CallExpr); ok && parseFuncs[calleeName(info, call)] && len(call.Args) > 0 {
					if key := paramKey(info, params, call.Args[0]); key != "" {
						if errID, ok := x.Lhs[1].(*ast.Ident); ok {
							obj := info.Defs[errID]
							if obj == nil {
								obj = info.Uses[errID]
							}
							if obj != nil {
								parseErr[obj] = key
							}
						}
					}
				}
			}
		case *ast.IfStmt:
			cond, ok := ast.Unparen(x.Cond).(*ast.BinaryExpr)
			if !ok {
				return true
			}
			rhs, text, ok := firstConstAssign(info, x.Body)
			if !ok {
				return true
			}
			switch cond.Op {
			case token.EQL, token.LEQ, token.LSS:
				if isZeroConst(info, cond.Y) {
					add(paramKey(info, params, cond.X), text, rhs)
				}
			case token.NEQ:
				if id, ok := ast.Unparen(cond.X).(*ast.Ident); ok && isZeroConst(info, cond.Y) {
					if key, ok := parseErr[info.Uses[id]]; ok {
						add(key, text, rhs)
					}
				}
			}
		}
		return true
	})
	sort.Slice(out, func(i, j int) bool { return out[i][0] < out[j][0] })
	return out, lits
}

// jsonKey returns the encoding/json key of a struct field, lower-cased because encoding/json matches
// keys case-insensitively. ok is false for unexported or `json:"-"` fields.
func jsonKey(fieldName string, rawTag string) (key string, tagged bool, ok bool) {
	tag, has := reflect.StructTag(rawTag).Lookup("json")
	if has {
		name := tag
		if i := strings.Index(tag, ","); i >= 0 {
			name = tag[:i]
		}
		if name == "-" && !strings.HasPrefix(tag, "-,") {
			return "", true, false
		}
		if name != "" {
			return strings.ToLower(name), true, true
		}
	}
	if !ast.IsExported(fieldName) {
		return "", has, false
	}
	return strings.ToLower(fieldName), has, true
}

// jsonOwner is the owner of Go encoding/json wire keys (one namespace: keys are matched by name).
const jsonOwner = "go:json"

func structHasJSONTag(st *ast.StructType) bool {
	for _, f := range st.Fields.List {
		if f.Tag == nil {
			continue
		}
		if unq, err := strconv.Unquote(f.Tag.Value); err == nil {
			if _, ok := reflect.StructTag(unq).Lookup("json"); ok {
				return true
			}
		}
	}
	return false
}
