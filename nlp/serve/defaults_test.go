package serve

import (
	"context"
	"fmt"
	"math"
	"net/http"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

func newDefaultsHandler(t *testing.T, g GenerationDefaults, e Engine) (http.Handler, error) {
	t.Helper()
	tpl, err := nlp.NewChatTemplate("qwen35")
	if err != nil {
		t.Fatal(err)
	}
	return New(Config{
		Model: "qwen", Context: 2048, Vocabulary: 256, EOS: []int{0},
		Tokenizer: bytesTokenizer{}, Template: tpl, Engine: e, Generation: g,
	})
}

// TestDefaultLogitBias checks that the server-wide bias applies when a
// request sends none and that a request's own logit_bias replaces it.
func TestDefaultLogitBias(t *testing.T) {
	var seen map[int]float32
	h, err := newDefaultsHandler(t, GenerationDefaults{LogitBias: map[int]float32{7: -100, 9: float32(math.Inf(-1))}},
		testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
			seen = req.LogitBias
			return &testStream{ids: []int{97}}, nil
		}))
	if err != nil {
		t.Fatal(err)
	}
	post(h, "/v1/completions", `{"model":"qwen","prompt":"abc"}`)
	if len(seen) != 2 || seen[7] != -100 || !math.IsInf(float64(seen[9]), -1) {
		t.Errorf("default bias %v", seen)
	}
	post(h, "/v1/completions", `{"model":"qwen","prompt":"abc","logit_bias":{"12":0.5}}`)
	if len(seen) != 1 || seen[12] != 0.5 {
		t.Errorf("request bias %v", seen)
	}
	post(h, "/v1/completions", `{"model":"qwen","prompt":"abc","ignore_eos":true}`)
	if len(seen) != 3 || seen[7] != -100 || !math.IsInf(float64(seen[0]), -1) {
		t.Errorf("ignore_eos bias %v", seen)
	}
	for _, bad := range []map[int]float32{{256: 1}, {-1: 1}, {3: 101}, {3: float32(math.NaN())}, {3: float32(math.Inf(1))}} {
		if _, err := newDefaultsHandler(t, GenerationDefaults{LogitBias: bad}, testEngine(nil)); err == nil {
			t.Errorf("bias %v accepted", bad)
		}
	}
}

// TestDefaultGrammar checks that the default grammar forces its language on
// plain requests and steps aside for response_format.
func TestDefaultGrammar(t *testing.T) {
	// The model prefers "x" everywhere; the grammar allows only "yes" or "no".
	run := func(req gpu.BatchRequest) []int {
		var ids []int
		for range 8 {
			logits := make([]float64, 256)
			logits['x'], logits['n'], logits['o'], logits[0] = 100, 50, 50, 10
			id := req.Sampler.Sample(logits)
			ids = append(ids, id)
			if id == 0 {
				break
			}
		}
		return ids
	}
	var got []int
	h, err := newDefaultsHandler(t, GenerationDefaults{Grammar: `root ::= "yes" | "no"`},
		testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
			got = run(req)
			return &testStream{ids: got}, nil
		}))
	if err != nil {
		t.Fatal(err)
	}
	post(h, "/v1/completions", `{"model":"qwen","prompt":"abc","temperature":0}`)
	if !slices.Equal(got, []int{'n', 'o', 0}) {
		t.Errorf("grammar output %v", got)
	}
	post(h, "/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"hi"}],"temperature":0,"response_format":{"type":"text"}}`)
	if !slices.Equal(got, []int{'n', 'o', 0}) {
		t.Errorf("response_format text dropped the default grammar: %v", got)
	}
	got = nil
	if w := post(h, "/v1/chat/completions", `{"model":"qwen","messages":[{"role":"user","content":"JSON"}],"temperature":0,"response_format":{"type":"json_object"}}`); w.Code != http.StatusOK {
		t.Fatalf("json_object: %d %s", w.Code, w.Body.String())
	}
	if len(got) == 0 || got[0] == 'n' || got[0] == 'x' {
		t.Errorf("json_object did not replace the default grammar: %v", got)
	}
	for _, g := range []string{`root ::= yes`, `nonsense`} {
		if _, err := newDefaultsHandler(t, GenerationDefaults{Grammar: g}, testEngine(nil)); err == nil || !strings.Contains(err.Error(), "default grammar") {
			t.Errorf("grammar %q: %v", g, err)
		}
	}
}

// TestDefaultDRYBreakers checks that breaker strings become the ids of every
// token containing them.
func TestDefaultDRYBreakers(t *testing.T) {
	var breakers []int
	h, err := newDefaultsHandler(t, GenerationDefaults{SamplerOptions: []nlp.SamplerOption{nlp.WithDRY(1)}, DRYBreakers: []string{"\n", ":"}},
		testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
			s, ok := req.Sampler.(*nlp.Sampler)
			if !ok {
				return nil, fmt.Errorf("sampler %T", req.Sampler)
			}
			breakers = s.DRYBreakers
			return &testStream{ids: []int{97}}, nil
		}))
	if err != nil {
		t.Fatal(err)
	}
	post(h, "/v1/completions", `{"model":"qwen","prompt":"abc"}`)
	if !slices.Equal(breakers, []int{'\n', ':'}) {
		t.Errorf("breakers %v", breakers)
	}
	if _, err := newDefaultsHandler(t, GenerationDefaults{DRYBreakers: []string{""}}, testEngine(nil)); err == nil {
		t.Error("empty breaker accepted")
	}
}

func TestMirostatRequestOverrides(t *testing.T) {
	var seen nlp.TokenSampler
	h, err := newDefaultsHandler(t, GenerationDefaults{Mirostat: 1, MirostatTau: new(4.0)},
		testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
			seen = req.Sampler
			return &testStream{ids: []int{97}}, nil
		}))
	if err != nil {
		t.Fatal(err)
	}
	const text = `{"model":"qwen","prompt":"abc"`
	const chat = `{"model":"qwen","messages":[{"role":"user","content":"abc"}]`
	w := post(h, "/v1/completions", text+"}")
	m, ok := seen.(*nlp.Mirostat)
	if w.Code != 200 || !ok || m.Tau != 4 || m.Eta != 0.1 {
		t.Fatalf("unexpected default sampler %T (%d): %s", seen, w.Code, w.Body)
	}
	w = post(h, "/v1/chat/completions", chat+`,"mirostat":2,"mirostat_eta":0,"mirostat_tau":3,"temperature":0}`)
	next, ok := seen.(*nlp.Mirostat)
	if w.Code != 200 || !ok || next == m || next.Tau != 3 || next.Eta != 0 ||
		next.Sample([]float64{0, 2, 1}) != 1 {
		t.Fatalf("unexpected overridden sampler %T (%d): %s", seen, w.Code, w.Body)
	}
	w = post(h, "/v1/completions", text+`,"mirostat":0}`)
	if _, ok := seen.(*nlp.Sampler); w.Code != 200 || !ok {
		t.Fatalf("unexpected disabled sampler %T (%d): %s", seen, w.Code, w.Body)
	}
	for _, field := range []string{`"mirostat":3`, `"mirostat_eta":-1`, `"mirostat_tau":-1`} {
		if w := post(h, "/v1/completions", text+","+field+"}"); w.Code != 400 {
			t.Fatalf("accepted %s (%d): %s", field, w.Code, w.Body)
		}
	}
}
