package main

import (
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestCoveragePaginationAndDenominator(t *testing.T) {
	host := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Query().Get("cursor") == "next" {
			fmt.Fprint(w, `[{"id":"owner/unknown","downloads":20}]`)
			return
		}
		if r.URL.Query().Get("filter") != "gguf" || r.URL.Query().Get("sort") != "downloads" {
			t.Error("query did not request ranked GGUF repositories")
		}
		w.Header().Set("Link", `</api/models?cursor=next>; rel="next"`)
		fmt.Fprint(w, `[{"id":"owner/llama","downloads":50,"gguf":{"architecture":"llama"}},{"id":"owner/bert","downloads":30,"gguf":{"architecture":"bert"}}]`)
	}))
	defer host.Close()
	sample, err := fetchSnapshot(t.Context(), host.Client(), host.URL+"/api/models", 3)
	if err != nil {
		t.Fatal(err)
	}
	if err := sample.validate(); err != nil {
		t.Fatal(err)
	}
	got := score(sample, dispatch{
		metal: map[string]bool{"llama": true}, batch: map[string]bool{"llama": true}, encoder: map[string]bool{"bert": true},
		any: map[string]bool{"bert": true, "llama": true},
	}, map[string]bool{"bert": true, "llama": true}, "")
	if got.Downloads != 100 || got.MetalDecoder.Percent != 50 || got.MetalBatch.Percent != 50 || got.MetalAny.Percent != 80 ||
		got.AnyGoAI.Percent != 80 || got.LlamaCPPNames.Percent != 80 {
		t.Fatalf("unexpected coverage: %+v", got)
	}
}

func TestDispatchIncludesRangeRegistrations(t *testing.T) {
	source := `package fixture
var dense = map[string]int{"qwen3": 3, "granite": 4}
var textDecoders = func() map[string]int {
    result := map[string]int{"llama": 1}
    for arch := range dense { result[arch] = 2 }
    return result
}()`
	file, err := parser.ParseFile(token.NewFileSet(), "fixture.go", source, parser.SkipObjectResolution)
	if err != nil {
		t.Fatal(err)
	}
	tables := make(map[string]ast.Expr)
	for _, decl := range file.Decls {
		value := decl.(*ast.GenDecl).Specs[0].(*ast.ValueSpec)
		tables[value.Names[0].Name] = value.Values[0]
	}
	got := tableKeys(tables, "textDecoders")
	if len(got) != 3 || !got["qwen3"] || !got["granite"] || !got["llama"] {
		t.Fatalf("incorrect Metal dispatch discovery: %v", got)
	}
}
