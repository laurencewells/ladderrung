package main

import (
	"encoding/json"
	"go/ast"
	"go/types"
	"regexp"
	"sort"
	"strings"
)

// Request bodies written as JSON text (a constant, or a fmt.Sprintf format) are wire writes: every
// object key becomes Contract(kind="wire_field", owner="go:json", mode="write"). A server-side rename
// of a bound struct's json tag then meets the client that still sends the old key.

var sprintfVerb = regexp.MustCompile(`%[-+# 0-9.*\[\]]*[a-zA-Z]`)

// bodyText returns the JSON text a request body expression sends, if it is statically known.
func (w *fileWalk) bodyText(e ast.Expr, depth int) (string, bool) {
	if e == nil || depth > 4 {
		return "", false
	}
	if s, ok := constString(w.info, e); ok {
		return s, true
	}
	switch x := ast.Unparen(e).(type) {
	case *ast.CallExpr:
		fn, _ := calleeFunc(w.info, x)
		if fn != nil && fn.Pkg() != nil {
			full := fn.Pkg().Path() + "." + fn.Name()
			switch full {
			case "bytes.NewBufferString", "strings.NewReader", "bytes.NewReader", "bytes.NewBuffer":
				if len(x.Args) == 1 {
					return w.bodyText(x.Args[0], depth+1)
				}
			case "fmt.Sprintf":
				if len(x.Args) > 0 {
					if format, ok := constString(w.info, x.Args[0]); ok {
						return sprintfVerb.ReplaceAllString(strings.ReplaceAll(format, "%%", "%"), "0"), true
					}
				}
			}
		}
		// []byte("...") conversion
		if tv, ok := w.info.Types[x.Fun]; ok && tv.IsType() && len(x.Args) == 1 {
			return w.bodyText(x.Args[0], depth+1)
		}
	case *ast.Ident:
		obj := w.info.Uses[x]
		if obj != nil && !w.a.reassigned[obj] {
			if def, ok := w.a.defExpr[obj]; ok {
				return w.bodyText(def, depth+1)
			}
		}
	}
	return "", false
}

func (w *fileWalk) requestBodyWrites(body ast.Expr) {
	text, ok := w.bodyText(body, 0)
	if !ok {
		return
	}
	var v any
	if err := json.Unmarshal([]byte(text), &v); err != nil {
		return
	}
	keys := map[string]bool{}
	collectJSONKeys(v, keys, 0)
	sp := w.a.spanOf(w.lf.rel, body)
	ks := make([]string, 0, len(keys))
	for k := range keys {
		ks = append(ks, k)
	}
	sort.Strings(ks)
	for _, k := range ks {
		w.addContract("wire_field", jsonOwner, []string{k}, "write", sp, false)
	}
}

func collectJSONKeys(v any, keys map[string]bool, depth int) {
	if depth > 16 {
		return
	}
	switch x := v.(type) {
	case map[string]any:
		for k, val := range x {
			keys[strings.ToLower(k)] = true
			collectJSONKeys(val, keys, depth+1)
		}
	case []any:
		for _, val := range x {
			collectJSONKeys(val, keys, depth+1)
		}
	}
}

var _ types.Object
