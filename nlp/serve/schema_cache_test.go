package serve

import (
	"context"
	"fmt"
	"net/http"
	"os"
	"slices"
	"sync"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

func TestConcurrentSchemaRequestsReuseMasks(t *testing.T) {
	const schema = `{"type":"object","properties":{"answer":{"enum":["a","b"]}},"required":["answer"]}`
	const body = `{"model":"qwen","messages":[{"role":"user","content":"Answer"}],"temperature":0,"response_format":{"type":"json_schema","json_schema":{"name":"answer","schema":` + schema + `}}}`
	fixture := server{cfg: Config{Tokenizer: bytesTokenizer{}, Vocabulary: 256, EOS: []int{0}}}
	grammar, err := nlp.JSONSchemaToGrammar([]byte(schema))
	if err != nil {
		t.Fatal(err)
	}
	vocab := fixture.vocabulary()
	var firstMask []uint32
	h := newTestHandler(t, testEngine(func(_ context.Context, req gpu.BatchRequest) (Stream, error) {
		oracle, err := nlp.NewGrammarGuide(grammar, vocab)
		if err != nil {
			return nil, err
		}
		ref := oracle.Sampler(nlp.Greedy(), 0)
		mask := req.Sampler.(interface{ GuidedMask() []uint32 }).GuidedMask()
		// The first synchronous request publishes the mask before the workers start.
		if firstMask == nil {
			firstMask = mask
		} else if &mask[0] != &firstMask[0] {
			return nil, fmt.Errorf("rebuilt the initial schema mask")
		}
		answer := append([]byte(`{"answer":"b"}`), 0)
		ids := make([]int, 0, len(answer))
		for _, id := range answer {
			logits := make([]float64, 256)
			logits['!'] = 100
			logits[id] = 50
			got := req.Sampler.Sample(slices.Clone(logits))
			want := ref.Sample(logits)
			if got != want || got != int(id) {
				return nil, fmt.Errorf("guided draw %d, reference %d, expected %d", got, want, id)
			}
			ids = append(ids, got)
		}
		return &testStream{ids: ids}, nil
	}))
	send := func() {
		if w := post(h, "/v1/chat/completions", body); w.Code != http.StatusOK {
			t.Errorf("status %d: %s", w.Code, w.Body.String())
		}
	}
	send()
	if firstMask == nil {
		t.Fatal("warm-up did not reach sampler")
	}
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(send)
	}
	wg.Wait()
}

// BenchmarkRepeatedSchemaMasks prepares every device mask for a fixed,
// valid response with the GGUF's real tokenizer and vocabulary.
func BenchmarkRepeatedSchemaMasks(b *testing.B) {
	path := os.Getenv("GOAI_BENCH_SCHEMA_GGUF")
	if path == "" {
		b.Skip("set GOAI_BENCH_SCHEMA_GGUF")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		b.Fatal(err)
	}
	defer raw.Close()
	var tok Tokenizer
	switch raw.Metadata["tokenizer.ggml.model"] {
	case "llama":
		tok, err = nlp.SPMFromGGUF(raw.Metadata)
	case "t5":
		tok, err = nlp.UnigramFromGGUF(raw.Metadata)
	case "bert":
		tok, err = nlp.WordPieceFromGGUF(raw.Metadata)
	default:
		tok, err = nlp.BPEFromGGUF(raw.Metadata)
	}
	if err != nil {
		b.Fatal(err)
	}
	tokens, ok := raw.Metadata["tokenizer.ggml.tokens"].([]any)
	if !ok {
		b.Fatal("missing vocabulary")
	}
	eos, ok := raw.Metadata["tokenizer.ggml.eos_token_id"].(uint32)
	if !ok {
		b.Fatal("missing EOS")
	}
	cfg := Config{Tokenizer: tok, Vocabulary: len(tokens), EOS: []int{int(eos)}}
	spec := &schemaSpec{Schema: []byte(`{"type":"object","properties":{"city":{"type":"string"},"count":{"type":"integer"},"ready":{"type":"boolean"}},"required":["city","count","ready"]}`)}
	ids := append(tok.Encode(`{"city":"Berlin","count":7,"ready":true}`), int(eos))
	for _, budget := range []int{1, guideCacheBytes} {
		b.Run(fmt.Sprintf("reuse=%t", budget == guideCacheBytes), func(b *testing.B) {
			s := server{cfg: cfg, schemaGuides: guideCache{limit: budget}}
			masks := func() {
				sampler, err := s.jsonSampler(nlp.Greedy(), spec, "")
				if err != nil {
					b.Fatal(err)
				}
				guide := sampler.(interface {
					GuidedMask() []uint32
					AcceptGuidedToken(int)
				})
				for _, id := range ids {
					mask := guide.GuidedMask()
					if mask[id/32]&(1<<uint(id%32)) == 0 {
						b.Fatalf("token %d disallowed", id)
					}
					guide.AcceptGuidedToken(id)
				}
			}
			masks()
			b.ReportAllocs()
			for b.Loop() {
				masks()
			}
			b.ReportMetric(float64(len(ids)), "tokens/op")
		})
	}
}
