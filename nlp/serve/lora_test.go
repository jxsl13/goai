package serve

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// TestLoRAScales checks llama-server's adapter semantics: requests use the
// server-wide scales unless they send their own "lora" list, a list sets the
// adapters it names and zeroes the rest, and POST /lora-adapters replaces the
// server-wide scales the same way.
func TestLoRAScales(t *testing.T) {
	var seen []float32
	engine := testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
		seen = req.LoRA
		return &testStream{ids: []int{97}}, nil
	})
	tpl, err := nlp.NewChatTemplate("qwen35")
	if err != nil {
		t.Fatal(err)
	}
	cfg := Config{Model: "qwen", Context: 2048, Vocabulary: 256, EOS: []int{0}, Tokenizer: bytesTokenizer{}, Template: tpl, Engine: engine,
		LoRA: []LoRAAdapter{{Path: "a.gguf", Scale: 1}, {Path: "b.gguf", Scale: 0.5}}}
	h, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	complete := func(body string) int {
		seen = nil
		return post(h, "/v1/completions", `{"model":"qwen","prompt":"abc"`+body+`}`).Code
	}
	expect := func(what string, want ...float32) {
		t.Helper()
		if !slices.Equal(seen, want) {
			t.Errorf("%s: engine got scales %v, want %v", what, seen, want)
		}
	}
	complete("")
	expect("server-wide", 1, 0.5)
	complete(`,"lora":[{"id":1,"scale":2}]`)
	expect("request list", 0, 2)
	complete(`,"lora":[]`)
	expect("empty request list", 0, 0)
	for _, bad := range []string{`,"lora":[{"id":2,"scale":1}]`, `,"lora":[{"id":-1,"scale":1}]`, `,"lora":[{"id":0,"scale":1,"x":1}]`, `,"lora":[{"id":0,"scale":101}]`} {
		if code := complete(bad); code != http.StatusBadRequest || seen != nil {
			t.Errorf("request %s: status %d, engine saw %v", bad, code, seen)
		}
	}

	if w := post(h, "/lora-adapters", `[{"id":1,"scale":0.25}]`); w.Code != http.StatusOK {
		t.Fatalf("POST /lora-adapters: %d %s", w.Code, w.Body)
	}
	complete("")
	expect("after POST", 0, 0.25)
	if w := post(h, "/lora-adapters", `[{"id":5,"scale":1}]`); w.Code != http.StatusBadRequest {
		t.Errorf("POST with a bad id: %d", w.Code)
	}
	if w := post(h, "/lora-adapters", `[{"id":1,"scale":-101}]`); w.Code != http.StatusBadRequest {
		t.Errorf("POST with an out-of-range scale: %d", w.Code)
	}
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/lora-adapters", nil))
	if got := strings.TrimSpace(w.Body.String()); got != `[{"id":0,"path":"a.gguf","scale":0},{"id":1,"path":"b.gguf","scale":0.25}]` {
		t.Errorf("GET /lora-adapters = %s", got)
	}

	cfg.LoRA = nil
	plain, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	seen = []float32{9}
	if w := post(plain, "/v1/completions", `{"model":"qwen","prompt":"abc"}`); w.Code != http.StatusOK || seen != nil {
		t.Errorf("no adapters: status %d, scales %v", w.Code, seen)
	}
	if w := post(plain, "/v1/completions", `{"model":"qwen","prompt":"abc","lora":[{"id":0,"scale":1}]}`); w.Code != http.StatusBadRequest {
		t.Errorf("lora without adapters: status %d", w.Code)
	}
}

// ExampleLoRAAdapter serves two adapters. A request without a "lora" list
// uses the server-wide scales; a list sets the adapters it names and zeroes
// the rest.
func ExampleLoRAAdapter() {
	var scales []float32
	handler, err := New(Config{
		Model: "local", Context: 1024, Vocabulary: 256, Tokenizer: bytesTokenizer{},
		LoRA: []LoRAAdapter{{Path: "style.gguf", Scale: 1}, {Path: "domain.gguf", Scale: 0}},
		Engine: testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
			scales = req.LoRA // the engine applies these per request
			return &testStream{ids: []int{65}}, nil
		}),
	})
	if err != nil {
		panic(err)
	}
	post(handler, "/v1/completions", `{"model":"local","prompt":"hi"}`)
	fmt.Println(scales)
	post(handler, "/v1/completions", `{"model":"local","prompt":"hi","lora":[{"id":1,"scale":0.5}]}`)
	fmt.Println(scales)
	// Output:
	// [1 0]
	// [0 0.5]
}

func TestNamedLoRAModels(t *testing.T) {
	var seen []float32
	tpl, err := nlp.NewChatTemplate("qwen35")
	if err != nil {
		t.Fatal(err)
	}
	cfg := Config{Model: "base", Aliases: []string{"alias"}, AllowAnyModelName: true, Context: 2048, Vocabulary: 256, Template: tpl, Tokenizer: bytesTokenizer{},
		LoRA: []LoRAAdapter{{Name: "one"}, {Name: "two"}, {Name: "three"}},
		Engine: testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
			seen = req.LoRA
			return &testStream{ids: []int{97}}, nil
		}), Embedder: testEmbedder(func(context.Context, [][]int) ([][]float32, error) {
			t.Fatal("adapter reached embedder")
			return nil, nil
		})}
	h, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"base", "alias", "one", " "} {
		cfg.LoRA[2].Name = name
		if _, err := New(cfg); err == nil {
			t.Errorf("accepted name %q", name)
		}
	}
	for path, key := range map[string]string{"/v1/models": "id", "/lora-adapters": "name"} {
		w := httptest.NewRecorder()
		h.ServeHTTP(w, httptest.NewRequest(http.MethodGet, path, nil))
		body := w.Body.String()
		names := []string{"one", "two", "three"}
		if key == "id" {
			names = append([]string{"base", "alias"}, names...)
		}
		for _, name := range names {
			var ok bool
			_, body, ok = strings.Cut(body, fmt.Sprintf(`"%s":"%s"`, key, name))
			if !ok {
				t.Fatalf("%s: %s", path, w.Body)
			}
		}
	}
	if w := post(h, "/lora-adapters", `[{"id":1,"scale":0.25}]`); w.Code != 200 {
		t.Fatal(w.Body)
	}
	for _, tc := range []struct {
		name, model string
		want        []float32
	}{
		{"one", "one", []float32{1, 0, 0}}, {"two", "two", []float32{0, 1, 0}}, {"three", "three", []float32{0, 0, 1}},
		{"alias", "base", []float32{0, .25, 0}}, {"base", "base", []float32{0, .25, 0}},
	} {
		for path, body := range map[string]string{
			"/v1/completions":      `{"model":"%s","prompt":"abc"}`,
			"/v1/chat/completions": `{"model":"%s","messages":[{"role":"user","content":"abc"}],"stream":true}`,
		} {
			seen = nil
			w := post(h, path, fmt.Sprintf(body, tc.name))
			if w.Code != 200 || !slices.Equal(seen, tc.want) || !strings.Contains(w.Body.String(), `"model":"`+tc.model+`"`) {
				t.Errorf("%s %s: %v %d %s", path, tc.name, seen, w.Code, w.Body)
			}
		}
	}
	seen = nil
	if w := post(h, "/v1/completions", `{"model":"one","prompt":"abc","lora":[]}`); w.Code != 400 || seen != nil {
		t.Errorf("ambiguous request: %d %v", w.Code, seen)
	}
	if w := post(h, "/v1/embeddings", `{"model":"one","input":"abc"}`); w.Code != 404 {
		t.Errorf("embedding: %d", w.Code)
	}
}

func BenchmarkLoRAModelSelection(b *testing.B) {
	h, err := New(Config{Model: "base", Context: 2048, Vocabulary: 256, Tokenizer: bytesTokenizer{},
		LoRA: []LoRAAdapter{{Name: "one"}, {Name: "two"}, {Name: "three"}},
		Engine: testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
			if !slices.Equal(req.LoRA, []float32{0, 1, 0}) {
				b.Fatalf("scales %v", req.LoRA)
			}
			return &testStream{ids: []int{97}}, nil
		})})
	if err != nil {
		b.Fatal(err)
	}
	for name, body := range map[string]string{
		"numeric": `{"model":"base","prompt":"abc","lora":[{"id":1,"scale":1}]}`,
		"named":   `{"model":"two","prompt":"abc"}`,
	} {
		b.Run(name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				if w := post(h, "/v1/completions", body); w.Code != 200 {
					b.Fatal(w.Body)
				}
			}
		})
	}
}
