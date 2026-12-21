package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeModule(t *testing.T, files map[string]string) string {
	t.Helper()
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	for rel, src := range files {
		p := filepath.Join(root, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return root
}

// A fast (anchor) load re-parses the module but reuses stdlib and dependency *types.Package values from
// the full load. Their positions must still resolve to their own files. Parsing into a fresh FileSet
// instead resolved them to arbitrary module files (or nowhere), which made a stdlib call such as
// sort.Strings look like an unresolved in-repo call and raised a spurious go_unresolved_ref uncertainty,
// at random from one run to the next.
func TestFastLoadKeepsExternalDeclarationPositions(t *testing.T) {
	files := map[string]string{
		"go.mod": "module example.com/m\n\ngo 1.21\n",
		"a/a.go": "package a\n\nimport \"sort\"\n\nfunc A(xs []string) { sort.Strings(xs) }\n",
	}
	// Enough module source that a stale stdlib position can fall inside the module's own files.
	for _, dir := range []string{"b", "c", "d", "e", "f", "g", "h"} {
		var body strings.Builder
		body.WriteString("package " + dir + "\n\nimport \"strings\"\n\n")
		for i := 0; i < 400; i++ {
			body.WriteString("func F" + itoa(i) + "(s string) string { return strings.ToLower(s) }\n")
		}
		files[dir+"/"+dir+".go"] = body.String()
	}
	root := writeModule(t, files)
	cachedAnchor = nil
	t.Cleanup(func() { cachedAnchor = nil })

	if _, _, fast, err := loadPackages(root, []string{"."}); err != nil || fast {
		t.Fatalf("first load: fast=%v err=%v, want a full go/packages load", fast, err)
	}
	for run := 0; run < 5; run++ {
		fset, all, fast, err := loadPackages(root, []string{"."})
		if err != nil || !fast {
			t.Fatalf("run %d: fast=%v err=%v, want the anchor fast path", run, fast, err)
		}
		checked := 0
		for _, p := range all {
			if p.TypesInfo == nil {
				continue
			}
			for id, obj := range p.TypesInfo.Uses {
				if obj == nil || obj.Pkg() == nil || obj.Parent() != obj.Pkg().Scope() {
					continue
				}
				if obj.Pkg().Path() == p.PkgPath || strings.HasPrefix(obj.Pkg().Path(), "example.com/m") {
					continue
				}
				use := fset.Position(id.Pos())
				decl := fset.Position(obj.Pos())
				if _, inRepo := relUnderRoot(root, decl.Filename); inRepo || decl.Filename == "" || decl.Line == 0 {
					t.Fatalf("run %d: %s.%s used at %s resolves to %q line %d, want its own stdlib file",
						run, obj.Pkg().Path(), obj.Name(), use, decl.Filename, decl.Line)
				}
				checked++
			}
		}
		if checked == 0 {
			t.Fatalf("run %d: no external uses checked", run)
		}
	}
}

// A full reload builds fresh stdlib *types.Package values. Keeping an earlier load's copy of a package
// the reload did not reach (here httptest, after its only importer was deleted) mixes the two: that copy
// points at the earlier `net/http`, so once the import comes back the fast path sees two distinct
// `*http.Request` types and reports a type error that cold extraction never sees.
func TestFastLoadAfterReloadUsesOneCopyOfEachPackage(t *testing.T) {
	routers := "package users\n\nimport \"net/http\"\n\nfunc Router(w http.ResponseWriter, r *http.Request) {}\n"
	routersTest := "package users\n\nimport (\n\t\"net/http/httptest\"\n\t\"testing\"\n)\n\n" +
		"func TestRouter(t *testing.T) { Router(httptest.NewRecorder(), httptest.NewRequest(\"GET\", \"/\", nil)) }\n"
	root := writeModule(t, map[string]string{
		"go.mod":                "module example.com/m\n\ngo 1.21\n",
		"users/routers.go":      routers,
		"users/routers_test.go": routersTest,
	})
	cachedAnchor = nil
	t.Cleanup(func() { cachedAnchor = nil })

	path := func(rel string) string { return filepath.Join(root, filepath.FromSlash(rel)) }
	write := func(rel, src string) {
		if err := os.WriteFile(path(rel), []byte(src), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	load := func(step string, wantFast bool) {
		t.Helper()
		_, all, fast, err := loadPackages(root, []string{"."})
		if err != nil {
			t.Fatalf("%s: %v", step, err)
		}
		for _, p := range all {
			for _, e := range p.Errors {
				t.Fatalf("%s: %s: %s", step, p.ID, e)
			}
		}
		if fast != wantFast {
			t.Fatalf("%s: fast=%v, want fast=%v", step, fast, wantFast)
		}
	}

	load("cold", false)
	if err := os.Remove(path("users/routers_test.go")); err != nil {
		t.Fatal(err)
	}
	write("users/routers.go", strings.Replace(routers, "import \"net/http\"", "import (\n\t\"net/http\"\n\t\"net/url\"\n)", 1)+
		"\nvar _ = url.Values{}\n")
	load("httptest dropped, new net/url import", false)
	write("users/routers_test.go", routersTest)
	load("httptest back", false)
	write("users/routers.go", routers+"\nfunc Other() {}\n")
	load("edit after reload", true)
}

// Fast loads keep parsing into the anchor's FileSet; past _maxFastLoadGrowth the anchor is dropped and
// rebuilt by one full load, after which the fast path resumes.
func TestFastLoadGrowthPastTheBoundRebuildsTheAnchor(t *testing.T) {
	root := writeModule(t, map[string]string{
		"go.mod": "module example.com/m\n\ngo 1.21\n",
		"a/a.go": "package a\n\nimport \"sort\"\n\nfunc A(xs []string) { sort.Strings(xs) }\n",
	})
	cachedAnchor = nil
	t.Cleanup(func() { cachedAnchor = nil })
	for i, wantFast := range []bool{false, true, true} {
		if _, _, fast, err := loadPackages(root, []string{"."}); err != nil || fast != wantFast {
			t.Fatalf("load %d: fast=%v err=%v, want fast=%v", i, fast, err, wantFast)
		}
	}
	cachedAnchor.fsetBase -= _maxFastLoadGrowth // as if fast loads had already grown it to the bound
	for i, wantFast := range []bool{false, true} {
		if _, _, fast, err := loadPackages(root, []string{"."}); err != nil || fast != wantFast {
			t.Fatalf("after growth, load %d: fast=%v err=%v, want fast=%v", i, fast, err, wantFast)
		}
	}
}
