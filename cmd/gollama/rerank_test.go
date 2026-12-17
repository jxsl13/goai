package main

import (
	"io"
	"math"
	"testing"

	"github.com/jxsl13/goai/nlp/serve"
)

func TestRerankSettings(t *testing.T) {
	parse := func(env map[string]string, args ...string) (settings, error) {
		return parseSettings(append([]string{"-m", "fixture.gguf"}, args...), io.Discard, func(k string) (string, bool) {
			v, ok := env[k]
			return v, ok
		})
	}
	for _, tc := range []struct {
		env  map[string]string
		args []string
	}{
		{nil, []string{"--rerank"}},
		{nil, []string{"--reranking", "--pooling", "rank"}},
		{map[string]string{"LLAMA_ARG_RERANKING": "1"}, nil},
	} {
		cfg, err := parse(tc.env, tc.args...)
		if err != nil || !cfg.embedding || cfg.pooling != "rank" {
			t.Errorf("%v %v: embedding %v, pooling %q, %v", tc.env, tc.args, cfg.embedding, cfg.pooling, err)
		}
	}
	if _, err := parse(nil, "--rerank", "--pooling", "mean"); err == nil {
		t.Error("--rerank accepted mean pooling")
	}
}

func TestRankHead(t *testing.T) {
	head := &rankHead{weight: []float32{1, 0, 0, 1}, labels: 2, softmax: true}
	got := head.score([]float32{2, 0})
	if want := 1 / (1 + math.Exp(-2)); math.Abs(float64(got[0])-want) > 1e-6 || math.Abs(float64(got[0]+got[1])-1) > 1e-6 {
		t.Fatalf("softmax scores %v, want yes %v", got, want)
	}
	head = &rankHead{weight: []float32{1, 2}, bias: []float32{0.5}, labels: 1}
	if got := head.score([]float32{3, 4}); got[0] != 11.5 {
		t.Fatalf("linear score %v", got)
	}

	vocab := []any{"[PAD]", "[CLS]", "[SEP]", "a"}
	var r serve.Reranking
	if err := rerankTokens(map[string]any{"tokenizer.ggml.model": "bert", "tokenizer.ggml.seperator_token_id": uint32(2)}, vocab, &r); err != nil || r.SEP == nil || *r.SEP != 2 || r.AddEOS || r.EOS != 2 {
		t.Fatalf("bert separators %+v, %v", r, err)
	}
	r = serve.Reranking{}
	if err := rerankTokens(map[string]any{"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.eos_token_id": uint32(3), "tokenizer.ggml.add_eos_token": true}, vocab, &r); err != nil || r.SEP != nil || !r.AddEOS || r.EOS != 3 {
		t.Fatalf("gpt2 separators %+v, %v", r, err)
	}
	if err := rerankTokens(map[string]any{"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.add_sep_token": true}, []any{"a"}, &r); err == nil {
		t.Fatal("accepted a prompt that needs a missing SEP")
	}
}
