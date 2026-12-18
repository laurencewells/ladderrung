// Command rung-go-worker is the warm Go semantic worker behind Rung's v2 Go adapter.
//
// It reads one JSON request per line on stdin and writes one JSON response per line on stdout.
// Requests:
//
//	{"id": 1, "cmd": "version"}
//	{"id": 2, "cmd": "extract", "dir": "/scratch/root", "modules": [".", "tools"], "targets": ["a/b.go"]}
//	{"id": 3, "cmd": "shutdown"}
//
// An extract loads every package of every module with go/packages (tests included) and resolves
// symbols, references, contracts and scoped uncertainties with go/types. Paths in the response are
// relative to `dir` with forward slashes. The worker never writes inside `dir`.
package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"go/ast"
	"go/types"
	"os"
	"path/filepath"
	"runtime"
	"sort"
	"strings"

	"golang.org/x/tools/go/packages"
)

// factsRev changes whenever emitted facts change, so warm external caches never serve stale graphs.
const factsRev = "go-facts-2"

type request struct {
	ID      int      `json:"id"`
	Cmd     string   `json:"cmd"`
	Dir     string   `json:"dir"`
	Modules []string `json:"modules"`
	Targets []string `json:"targets"`
}

type response struct {
	ID        int                 `json:"id"`
	OK        bool                `json:"ok"`
	Error     string              `json:"error,omitempty"`
	GoVersion string              `json:"goVersion,omitempty"`
	FactsRev  string              `json:"factsRev,omitempty"`
	Files     map[string]*fileOut `json:"files,omitempty"`
}

func main() {
	in := bufio.NewReaderSize(os.Stdin, 1<<20)
	out := bufio.NewWriterSize(os.Stdout, 1<<20)
	enc := json.NewEncoder(out)
	enc.SetEscapeHTML(false)
	for {
		line, err := in.ReadBytes('\n')
		if len(line) == 0 && err != nil {
			return
		}
		var req request
		if jerr := json.Unmarshal(line, &req); jerr != nil {
			_ = enc.Encode(response{OK: false, Error: "malformed request: " + jerr.Error()})
			_ = out.Flush()
			continue
		}
		resp := handle(req)
		_ = enc.Encode(resp)
		_ = out.Flush()
		if req.Cmd == "shutdown" {
			return
		}
	}
}

func handle(req request) (resp response) {
	resp.ID = req.ID
	defer func() {
		if r := recover(); r != nil {
			resp = response{ID: req.ID, OK: false, Error: fmt.Sprintf("worker panic: %v", r)}
		}
	}()
	switch req.Cmd {
	case "version":
		return response{ID: req.ID, OK: true, GoVersion: runtime.Version(), FactsRev: factsRev}
	case "shutdown":
		return response{ID: req.ID, OK: true}
	case "extract":
		files, err := extract(req.Dir, req.Modules, req.Targets)
		if err != nil {
			return response{ID: req.ID, OK: false, Error: err.Error()}
		}
		return response{ID: req.ID, OK: true, Files: files}
	default:
		return response{ID: req.ID, OK: false, Error: "unknown cmd " + req.Cmd}
	}
}

// loadedFile is one source file of the module, analysed in exactly one package variant.
type loadedFile struct {
	rel  string
	pkg  *packages.Package
	file *ast.File
	test bool
}

func loadEnv() []string {
	env := os.Environ()
	return append(env, "GOWORK=off", "GOTOOLCHAIN=local")
}

func extract(dir string, modules []string, targets []string) (map[string]*fileOut, error) {
	root, err := filepath.EvalSymlinks(dir)
	if err != nil {
		return nil, fmt.Errorf("scratch dir: %w", err)
	}
	fset, all, _, err := loadPackages(root, modules)
	if err != nil {
		return nil, err
	}
	a := newAnalyzer(root, fset)
	a.selectFiles(all)
	a.run()

	result := make(map[string]*fileOut, len(targets))
	for _, t := range targets {
		lf, ok := a.files[t]
		if !ok {
			fo := newFileOut()
			fo.Loaded = false
			fo.LoadError = a.loadErrors[t]
			result[t] = fo
			continue
		}
		result[t] = a.output(lf)
	}
	return result, nil
}

func (a *analyzer) relPath(filename string) (string, bool) {
	if filename == "" {
		return "", false
	}
	if cached, hit := a.relCache[filename]; hit {
		return cached.rel, cached.ok
	}
	abs := filename
	if resolved, err := filepath.EvalSymlinks(filename); err == nil {
		abs = resolved
	}
	rel, err := filepath.Rel(a.root, abs)
	if err != nil || rel == "." || strings.HasPrefix(rel, "..") {
		a.relCache[filename] = relCacheEntry{}
		return "", false
	}
	res := filepath.ToSlash(rel)
	a.relCache[filename] = relCacheEntry{rel: res, ok: true}
	return res, true
}

// selectFiles picks, for every module source file, the package variant that type-checked it.
// The test variant ("p [p.test]") holds the package's own files plus its _test.go files, so it wins.
func (a *analyzer) selectFiles(pkgs []*packages.Package) {
	sort.SliceStable(pkgs, func(i, j int) bool { return pkgs[i].ID < pkgs[j].ID })
	for _, p := range pkgs {
		if p.Name == "main" && strings.HasSuffix(p.ID, ".test") {
			continue // synthesized test main
		}
		isTestVariant := strings.Contains(p.ID, "[")
		for _, perr := range p.Errors {
			a.notePackageError(p, perr)
		}
		if p.Types == nil || p.TypesInfo == nil {
			for _, gf := range p.GoFiles {
				if rel, ok := a.relPath(gf); ok {
					if _, seen := a.loadErrors[rel]; !seen {
						a.loadErrors[rel] = "package " + p.PkgPath + " did not type-check"
					}
				}
			}
			continue
		}
		for _, f := range p.Syntax {
			tf := a.fset.File(f.Pos())
			if tf == nil {
				continue
			}
			rel, ok := a.relPath(tf.Name())
			if !ok {
				continue
			}
			prev, exists := a.files[rel]
			if exists && !(isTestVariant && !strings.Contains(prev.pkg.ID, "[")) {
				continue
			}
			a.files[rel] = &loadedFile{rel: rel, pkg: p, file: f, test: strings.HasSuffix(rel, "_test.go")}
		}
	}
	a.fileOrder = a.fileOrder[:0]
	for rel := range a.files {
		a.fileOrder = append(a.fileOrder, rel)
	}
	sort.Strings(a.fileOrder)
}

func (a *analyzer) notePackageError(p *packages.Package, perr packages.Error) {
	pos := perr.Pos
	file, line, col := pos, 0, 0
	// packages.Error.Pos is "file:line:col" or "file:line" or "".
	parts := strings.Split(pos, ":")
	if len(parts) >= 2 {
		file = parts[0]
		fmt.Sscanf(parts[1], "%d", &line)
		if len(parts) >= 3 {
			fmt.Sscanf(parts[2], "%d", &col)
		}
	}
	rel, ok := a.relPath(file)
	if !ok {
		return
	}
	msg := perr.Msg
	if len(msg) > 200 {
		msg = msg[:197] + "..."
	}
	a.typeErrors[rel] = append(a.typeErrors[rel], typeErr{line: line, col: col, msg: msg})
}

type typeErr struct {
	line, col int
	msg       string
}

func newFileOut() *fileOut {
	return &fileOut{
		Loaded:        true,
		Symbols:       []symbol{},
		References:    []reference{},
		Contracts:     []contract{},
		Uncertainties: []uncertainty{},
		ResolvedSites: [][2]int{},
	}
}

// keep the types import used even if a refactor drops other uses.
var _ types.Object
