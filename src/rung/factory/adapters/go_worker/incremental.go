package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"go/types"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"

	"golang.org/x/tools/go/packages"
)

// moduleAnchor caches the external/stdlib *types.Package set and module package layout from an
// initial packages.Load so subsequent commits on the same module graph (unchanged go.mod/go.sum,
// no new directories, no new external imports, no new build-constrained/CGO files) can re-parse
// and re-type-check in-module packages directly with go/types in milliseconds instead of spawning
// `go list -compiled -export -deps` on every branch.
type moduleAnchor struct {
	fset         *token.FileSet // every position in extTypes belongs to this FileSet
	fsetBase     int            // fset.Base() when the anchor was built; fast loads grow it from here
	root         string
	modulesKey   string
	configHash   string
	goVersion    string
	extTypes     map[string]*types.Package
	dirToPkg     map[string]anchorPkg
	pkgPathToDir map[string]string
	ignoredFiles map[string]string // relPath -> sha256 hex of ignored (build-excluded) file
}

type anchorPkg struct {
	pkgPath string
	name    string
	dirRel  string
}

var cachedAnchor *moduleAnchor

// _maxFastLoadGrowth bounds how much fast loads may grow the anchor's FileSet (about one byte per byte of
// module source parsed, so its line tables stay in the tens of MB) before the anchor is dropped and the next
// load rebuilds it. The size the full load left behind does not count: go/packages reserves 64 KiB of
// position space per dependency source file, which says nothing about later growth.
const _maxFastLoadGrowth = 128 << 20

type importerFunc func(path string) (*types.Package, error)

func (f importerFunc) Import(path string) (*types.Package, error) { return f(path) }

func isSkippedGoDir(name string) bool {
	return name == "vendor" || name == "testdata" || name == "node_modules" ||
		strings.HasPrefix(name, ".") || strings.HasPrefix(name, "_")
}

func sha256Bytes(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

func hashModuleConfigs(root string) string {
	var paths []string
	_ = filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			if p != root && (d.Name() == ".git" || d.Name() == "node_modules") {
				return filepath.SkipDir
			}
			return nil
		}
		name := d.Name()
		if name == "go.mod" || name == "go.sum" || name == "go.work" || name == "go.work.sum" {
			paths = append(paths, p)
			return nil
		}
		if name == "modules.txt" && filepath.Base(filepath.Dir(p)) == "vendor" {
			paths = append(paths, p)
		}
		return nil
	})
	sort.Strings(paths)
	h := sha256.New()
	for _, p := range paths {
		rel, _ := filepath.Rel(root, p)
		h.Write([]byte(filepath.ToSlash(rel)))
		h.Write([]byte{0})
		if b, err := os.ReadFile(p); err == nil {
			h.Write(b)
		}
		h.Write([]byte{0})
	}
	return hex.EncodeToString(h.Sum(nil))
}

func hasBuildDirective(src []byte) bool {
	// Only scan lines before the package clause (Go build constraints live in header comments).
	for _, line := range bytes.Split(src, []byte("\n")) {
		t := bytes.TrimSpace(line)
		if bytes.HasPrefix(t, []byte("package ")) {
			return false
		}
		if bytes.HasPrefix(t, []byte("//go:build")) || bytes.HasPrefix(t, []byte("// +build")) {
			return true
		}
	}
	return false
}

func hasCgoImport(f *ast.File) bool {
	for _, imp := range f.Imports {
		if s, err := strconv.Unquote(imp.Path.Value); err == nil && s == "C" {
			return true
		}
	}
	return false
}

func relUnderRoot(root, filename string) (string, bool) {
	if filename == "" {
		return "", false
	}
	abs := filename
	if resolved, err := filepath.EvalSymlinks(filename); err == nil {
		abs = resolved
	}
	rel, err := filepath.Rel(root, abs)
	if err != nil || rel == "." || strings.HasPrefix(rel, "..") {
		return "", false
	}
	return filepath.ToSlash(rel), true
}

// buildAnchor records only the types of this load: an earlier load's copy of a package refers to that
// load's copies of its imports, which go/types treats as distinct from this load's (a type error that cold
// extraction never reports).
func buildAnchor(root string, modules []string, cfgHash string, all []*packages.Package, fset *token.FileSet) *moduleAnchor {
	modKey := strings.Join(modules, "\x00")
	ext := map[string]*types.Package{}
	inMod := map[string]bool{}
	dirToPkg := map[string]anchorPkg{}
	pkgPathToDir := map[string]string{}
	loadedRel := map[string]bool{}
	goVer := ""

	for _, p := range all {
		if p.Name == "main" && strings.HasSuffix(p.ID, ".test") {
			continue
		}
		if p.Module != nil && p.Module.GoVersion != "" && goVer == "" {
			goVer = "go" + p.Module.GoVersion
		}
		isTestVariant := strings.Contains(p.ID, "[")
		var pkgDir string
		for _, gf := range p.CompiledGoFiles {
			if rel, ok := relUnderRoot(root, gf); ok && !strings.HasPrefix(rel, "vendor/") {
				loadedRel[rel] = true
				if pkgDir == "" && !strings.HasSuffix(rel, "_test.go") {
					d := filepath.ToSlash(filepath.Dir(filepath.FromSlash(rel)))
					pkgDir = d
				}
			}
		}
		if pkgDir != "" && !isTestVariant {
			inMod[p.PkgPath] = true
			dirToPkg[pkgDir] = anchorPkg{pkgPath: p.PkgPath, name: p.Name, dirRel: pkgDir}
			pkgPathToDir[p.PkgPath] = pkgDir
		}
	}

	visited := map[*types.Package]bool{}
	var collectTypes func(tp *types.Package)
	collectTypes = func(tp *types.Package) {
		if tp == nil || visited[tp] {
			return
		}
		visited[tp] = true
		path := tp.Path()
		if !inMod[path] && tp.Complete() {
			if _, seen := ext[path]; !seen {
				ext[path] = tp
			}
		}
		for _, imp := range tp.Imports() {
			collectTypes(imp)
		}
	}
	for _, p := range all {
		if p.Types != nil {
			collectTypes(p.Types)
		}
	}
	packages.Visit(all, func(p *packages.Package) bool {
		if p.Types != nil && p.Types.Complete() && !inMod[p.PkgPath] && !strings.Contains(p.ID, "[") && !strings.HasSuffix(p.ID, ".test") {
			ext[p.PkgPath] = p.Types
		}
		for impPath, impPkg := range p.Imports {
			if impPkg != nil && impPkg.Types != nil && impPkg.Types.Complete() && !inMod[impPath] {
				ext[impPath] = impPkg.Types
			}
		}
		return true
	}, nil)

	ignored := map[string]string{}
	_ = filepath.WalkDir(root, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			if p != root && isSkippedGoDir(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(d.Name(), ".go") {
			return nil
		}
		if rel, ok := relUnderRoot(root, p); ok && !loadedRel[rel] {
			if b, rerr := os.ReadFile(p); rerr == nil {
				ignored[rel] = sha256Bytes(b)
			}
		}
		return nil
	})

	return &moduleAnchor{
		fset:         fset,
		fsetBase:     fset.Base(),
		root:         root,
		modulesKey:   modKey,
		configHash:   cfgHash,
		goVersion:    goVer,
		extTypes:     ext,
		dirToPkg:     dirToPkg,
		pkgPathToDir: pkgPathToDir,
		ignoredFiles: ignored,
	}
}

// loadPackages type-checks every module package, through the anchor's fast path when the module graph is
// unchanged and through go/packages otherwise. It returns the FileSet every returned position belongs to.
//
// The anchor's external *types.Package values carry positions in the FileSet of the load that produced
// them, so a fast load parses into that same FileSet; a fresh one would resolve those positions to
// arbitrary module files. A full load builds new types and a new anchor, so it starts a fresh FileSet.
func loadPackages(root string, modules []string) (*token.FileSet, []*packages.Package, bool, error) {
	cfgHash := hashModuleConfigs(root)
	if cachedAnchor != nil && cachedAnchor.fset.Base()-cachedAnchor.fsetBase > _maxFastLoadGrowth {
		cachedAnchor = nil
	}
	if cachedAnchor != nil && cachedAnchor.matches(root, modules, cfgHash) {
		if all, ok := cachedAnchor.tryFastLoad(cachedAnchor.fset); ok {
			return cachedAnchor.fset, all, true, nil
		}
	}
	fset := token.NewFileSet()
	mode := packages.NeedName | packages.NeedFiles | packages.NeedCompiledGoFiles | packages.NeedSyntax |
		packages.NeedTypes | packages.NeedTypesInfo | packages.NeedImports | packages.NeedModule
	var all []*packages.Package
	for _, mod := range modules {
		cfg := &packages.Config{
			Mode:  mode,
			Dir:   filepath.Join(root, filepath.FromSlash(mod)),
			Tests: true,
			Fset:  fset,
			Env:   loadEnv(),
		}
		pkgs, lerr := packages.Load(cfg, "./...")
		if lerr != nil {
			return nil, nil, false, fmt.Errorf("go/packages load failed for module %q: %v", mod, lerr)
		}
		all = append(all, pkgs...)
	}
	cachedAnchor = buildAnchor(root, modules, cfgHash, all, fset)
	return fset, all, false, nil
}

func (m *moduleAnchor) matches(root string, modules []string, cfgHash string) bool {
	return m != nil && m.root == root && m.modulesKey == strings.Join(modules, "\x00") && m.configHash == cfgHash
}

type parsedPkgFiles struct {
	info      anchorPkg
	nonTest   []*ast.File
	nonTestFn []string
	inTest    []*ast.File
	inTestFn  []string
	xTest     []*ast.File
	xTestFn   []string
	deps      map[string]bool
}

func (m *moduleAnchor) tryFastLoad(fset *token.FileSet) ([]*packages.Package, bool) {
	if len(m.dirToPkg) == 0 {
		return nil, false
	}
	dirFiles := map[string][]string{}
	errWalk := filepath.WalkDir(m.root, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if d.IsDir() {
			if p != m.root && isSkippedGoDir(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		if !strings.HasSuffix(d.Name(), ".go") || strings.HasPrefix(d.Name(), ".") || strings.HasPrefix(d.Name(), "_") {
			return nil
		}
		rel, ok := relUnderRoot(m.root, p)
		if !ok {
			return nil
		}
		dirRel := filepath.ToSlash(filepath.Dir(filepath.FromSlash(rel)))
		dirFiles[dirRel] = append(dirFiles[dirRel], p)
		return nil
	})
	if errWalk != nil {
		return nil, false
	}

	parsed := map[string]*parsedPkgFiles{}
	for dirRel, files := range dirFiles {
		pkgInfo, ok := m.dirToPkg[dirRel]
		if !ok {
			return nil, false
		}
		sort.Strings(files)
		pf := &parsedPkgFiles{info: pkgInfo, deps: map[string]bool{}}
		for _, absPath := range files {
			src, rerr := os.ReadFile(absPath)
			if rerr != nil {
				return nil, false
			}
			rel, ok := relUnderRoot(m.root, absPath)
			if !ok {
				return nil, false
			}
			if hasBuildDirective(src) {
				if prevHash, wasIgnored := m.ignoredFiles[rel]; wasIgnored && prevHash == sha256Bytes(src) {
					continue
				}
				return nil, false
			}
			af, perr := parser.ParseFile(fset, absPath, src, parser.ParseComments)
			if perr != nil || hasCgoImport(af) {
				return nil, false
			}
			isTest := strings.HasSuffix(absPath, "_test.go")
			switch {
			case !isTest:
				if af.Name.Name != pkgInfo.name {
					return nil, false
				}
				pf.nonTest = append(pf.nonTest, af)
				pf.nonTestFn = append(pf.nonTestFn, absPath)
			case af.Name.Name == pkgInfo.name:
				pf.inTest = append(pf.inTest, af)
				pf.inTestFn = append(pf.inTestFn, absPath)
			case af.Name.Name == pkgInfo.name+"_test":
				pf.xTest = append(pf.xTest, af)
				pf.xTestFn = append(pf.xTestFn, absPath)
			default:
				return nil, false
			}
			for _, imp := range af.Imports {
				impPath, uerr := strconv.Unquote(imp.Path.Value)
				if uerr != nil {
					return nil, false
				}
				if impPath == "unsafe" {
					continue
				}
				if _, isLocal := m.pkgPathToDir[impPath]; isLocal {
					if !isTest {
						pf.deps[impPath] = true
					}
					continue
				}
				if _, isExt := m.extTypes[impPath]; !isExt {
					return nil, false
				}
			}
		}
		parsed[pkgInfo.pkgPath] = pf
	}

	// Topological sort of in-module packages by non-test dependencies.
	order := make([]string, 0, len(parsed))
	state := map[string]int{} // 0=unvisited, 1=visiting, 2=done
	allPaths := make([]string, 0, len(parsed))
	for p := range parsed {
		allPaths = append(allPaths, p)
	}
	sort.Strings(allPaths)
	var visit func(p string) bool
	visit = func(p string) bool {
		if state[p] == 2 {
			return true
		}
		if state[p] == 1 {
			return false
		}
		state[p] = 1
		pf := parsed[p]
		if pf != nil {
			deps := make([]string, 0, len(pf.deps))
			for d := range pf.deps {
				deps = append(deps, d)
			}
			sort.Strings(deps)
			for _, d := range deps {
				if _, ok := parsed[d]; !ok {
					return false
				}
				if !visit(d) {
					return false
				}
			}
		}
		state[p] = 2
		order = append(order, p)
		return true
	}
	for _, p := range allPaths {
		if !visit(p) {
			return nil, false
		}
	}

	checked := map[string]*types.Package{}
	impFn := importerFunc(func(path string) (*types.Package, error) {
		if path == "unsafe" {
			return types.Unsafe, nil
		}
		if p, ok := checked[path]; ok {
			return p, nil
		}
		if p, ok := m.extTypes[path]; ok {
			return p, nil
		}
		return nil, fmt.Errorf("package %q not in anchor cache", path)
	})
	sizes := types.SizesFor("gc", runtime.GOARCH)

	checkSet := func(pkgPath string, files []*ast.File) (*types.Package, *types.Info, []packages.Error) {
		var errs []packages.Error
		cfg := types.Config{
			Importer:  impFn,
			Sizes:     sizes,
			GoVersion: m.goVersion,
			Error: func(err error) {
				if te, ok := err.(types.Error); ok {
					pos := te.Fset.Position(te.Pos)
					errs = append(errs, packages.Error{
						Pos:  fmt.Sprintf("%s:%d:%d", pos.Filename, pos.Line, pos.Column),
						Msg:  te.Msg,
						Kind: packages.TypeError,
					})
				} else {
					errs = append(errs, packages.Error{Msg: err.Error(), Kind: packages.TypeError})
				}
			},
		}
		info := &types.Info{
			Types:      map[ast.Expr]types.TypeAndValue{},
			Defs:       map[*ast.Ident]types.Object{},
			Uses:       map[*ast.Ident]types.Object{},
			Implicits:  map[ast.Node]types.Object{},
			Selections: map[*ast.SelectorExpr]*types.Selection{},
			Scopes:     map[ast.Node]*types.Scope{},
			Instances:  map[*ast.Ident]types.Instance{},
		}
		pkg, _ := cfg.Check(pkgPath, fset, files, info)
		return pkg, info, errs
	}

	var out []*packages.Package
	for _, pkgPath := range order {
		pf := parsed[pkgPath]
		if len(pf.nonTest) > 0 {
			tpkg, tinfo, terrs := checkSet(pkgPath, pf.nonTest)
			checked[pkgPath] = tpkg
			out = append(out, &packages.Package{
				ID:              pkgPath,
				Name:            pf.info.name,
				PkgPath:         pkgPath,
				GoFiles:         pf.nonTestFn,
				CompiledGoFiles: pf.nonTestFn,
				Syntax:          pf.nonTest,
				Types:           tpkg,
				TypesInfo:       tinfo,
				Errors:          terrs,
			})
		}
		if len(pf.inTest) > 0 {
			combSyntax := append(append([]*ast.File{}, pf.nonTest...), pf.inTest...)
			combFn := append(append([]string{}, pf.nonTestFn...), pf.inTestFn...)
			tpkg, tinfo, terrs := checkSet(pkgPath, combSyntax)
			out = append(out, &packages.Package{
				ID:              pkgPath + " [" + pkgPath + ".test]",
				Name:            pf.info.name,
				PkgPath:         pkgPath,
				GoFiles:         combFn,
				CompiledGoFiles: combFn,
				Syntax:          combSyntax,
				Types:           tpkg,
				TypesInfo:       tinfo,
				Errors:          terrs,
			})
		}
		if len(pf.xTest) > 0 {
			xPath := pkgPath + "_test"
			tpkg, tinfo, terrs := checkSet(xPath, pf.xTest)
			out = append(out, &packages.Package{
				ID:              xPath + " [" + pkgPath + ".test]",
				Name:            pf.info.name + "_test",
				PkgPath:         xPath,
				GoFiles:         pf.xTestFn,
				CompiledGoFiles: pf.xTestFn,
				Syntax:          pf.xTest,
				Types:           tpkg,
				TypesInfo:       tinfo,
				Errors:          terrs,
			})
		}
	}
	return out, true
}
