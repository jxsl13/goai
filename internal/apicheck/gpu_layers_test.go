package apicheck

import (
	"go/parser"
	"go/token"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
)

// Inspect imports from every build variant. A host-only go list would miss most
// CUDA code and could let a dependency from a driver back into NLP go unnoticed.
func TestGPUInferenceLayerDependencies(t *testing.T) {
	const module = "github.com/jxsl13/goai"
	root := moduleRoot(t)
	deps := make(map[string]map[string]bool)
	fs := token.NewFileSet()
	err := walkSourceFiles(root, func(path string) error {
		if strings.HasSuffix(path, "_test.go") {
			return nil
		}
		f, err := parser.ParseFile(fs, path, nil, parser.ImportsOnly)
		if err != nil {
			return err
		}
		rel, err := filepath.Rel(root, filepath.Dir(path))
		if err != nil {
			return err
		}
		pkg := filepath.ToSlash(rel)
		if deps[pkg] == nil {
			deps[pkg] = make(map[string]bool)
		}
		for _, spec := range f.Imports {
			p, err := strconv.Unquote(spec.Path.Value)
			if err != nil {
				return err
			}
			if p == module {
				deps[pkg]["."] = true
			} else if target, ok := strings.CutPrefix(p, module+"/"); ok {
				deps[pkg][target] = true
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, exists := deps["llamagpu"]; exists {
		t.Fatal("GPU model inference belongs in nlp/gpu; remove the top-level llamagpu package")
	}
	drivers := []string{"backend/cpu", "backend/ref", "backend/blas", "backend/cpuq8k", "backend/cuda", "backend/metal", "backend/vulkan", "backend/npu"}
	higherLayers := []string{"autograd", "nn", "ops", "linalg", "nlp", "vision", "audio", "classic", "rl", "."}
	for _, tc := range []struct {
		start  string
		forbid []string
	}{
		{"nlp/gpu", append([]string{"."}, drivers...)},
		{"nlp", append([]string{"nlp/gpu", "."}, drivers...)},
		{"backend/gpudecode", slices.Concat(higherLayers, drivers)},
		{"backend/metal", higherLayers},
		{"backend/cuda", higherLayers},
		{"backend/vulkan", higherLayers},
	} {
		t.Run(tc.start, func(t *testing.T) {
			if _, ok := deps[tc.start]; !ok {
				t.Fatalf("missing production package %s", tc.start)
			}
			seen := map[string]bool{tc.start: true}
			var visit func(string, string)
			visit = func(pkg, chain string) {
				for p := range deps[pkg] {
					for _, rule := range tc.forbid {
						if p == rule || strings.HasPrefix(p, rule+"/") {
							t.Errorf("forbidden layer dependency: %s -> %s", chain, p)
							break
						}
					}
					if !seen[p] {
						seen[p] = true
						visit(p, chain+" -> "+p)
					}
				}
			}
			visit(tc.start, tc.start)
		})
	}
}
