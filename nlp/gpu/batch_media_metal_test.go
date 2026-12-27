//go:build darwin && cgo

package gpu

import (
	"context"
	"errors"
	"image"
	"io"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/tensor"
)

// scoreRecorder keeps the logits of every sampled row.
type scoreRecorder struct {
	scores    [][]float64
	histories [][]int
}

func (s *scoreRecorder) Sample(logits []float64) int { return s.SampleWithHistory(logits, nil) }
func (s *scoreRecorder) SampleWithHistory(logits []float64, history []int) int {
	s.scores = append(s.scores, slices.Clone(logits))
	s.histories = append(s.histories, slices.Clone(history))
	return nlp.Greedy().SampleWithHistory(logits, history)
}

func collectBatch(t *testing.T, stream *BatchStream) []int {
	t.Helper()
	var out []int
	for {
		token, err := stream.Next(context.Background())
		if errors.Is(err, io.EOF) {
			return out
		}
		if err != nil {
			t.Fatal(err)
		}
		out = append(out, token)
	}
}

func openMediaModel(t *testing.T) *gguf.RawFileHandle {
	t.Helper()
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = raw.Close() })
	probe, err := NewQuantQwen35MetalFromGGUF(raw, 16)
	if err != nil {
		t.Fatal(err)
	}
	half := probe.half
	probe.Release()
	raw.Metadata["qwen35.rope.dimension_sections"] = []any{uint32((half + 2) / 3), uint32((half + 1) / 3), uint32(half / 3), uint32(0)}
	return raw
}

func randomRows(rows, width int, seed uint64) *tensor.Tensor {
	out := tensor.New(tensor.F32, tensor.Shape{rows, width})
	random := rand.New(rand.NewPCG(seed, 1))
	for i := range out.Storage().F32() {
		out.Storage().F32()[i] = float32(random.NormFloat64())
	}
	return out
}

func TestBatchMediaMatchesImageGeneration(t *testing.T) {
	raw := openMediaModel(t)
	const limit = 64
	single, err := NewQuantQwen35MetalFromGGUF(raw, limit)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(single.Release)
	if single.qwen35.visionSections == [4]int{} {
		t.Fatal("the test model has no image positions")
	}
	type request struct {
		prefix, suffix []int
		rows           *tensor.Tensor
		grid           image.Point
	}
	requests := []request{
		{[]int{1, 2, 3}, []int{4, 5}, randomRows(40, single.d, 1), image.Pt(8, 5)},
		{[]int{9}, []int{8, 7, 6, 5}, randomRows(12, single.d, 2), image.Pt(3, 4)},
		{[]int{4, 5, 6, 7, 8, 9}, nil, nil, image.Point{}},
	}
	const replies = 12
	want := make([]*scoreRecorder, len(requests))
	texts := make([][]int, len(requests))
	for i, r := range requests {
		want[i] = new(scoreRecorder)
		if r.rows == nil {
			var out []int
			out, err = single.Generate(r.prefix, replies, want[i])
			texts[i] = out[len(r.prefix):]
		} else {
			texts[i], err = GenerateQwen35Image(single, r.prefix, r.suffix, r.rows, r.grid, replies, want[i])
		}
		if err != nil {
			t.Fatal(err)
		}
	}
	dec, err := NewBatchedMetalFromGGUF(raw, 4, limit, WithMetalKVPoolTokens(4*limit))
	if err != nil {
		t.Fatal(err)
	}
	s, err := NewBatchScheduler(dec, BatchSchedulerConfig{ReusePrompt: true})
	if err != nil {
		dec.Close()
		t.Fatal(err)
	}
	t.Cleanup(s.Close)
	submit := func(r request, sampler nlp.TokenSampler) *BatchStream {
		t.Helper()
		req := BatchRequest{Prompt: slices.Concat(r.prefix, r.suffix), MaxNew: replies, Sampler: sampler}
		if r.rows != nil {
			req.Media = []PromptMedia{{At: len(r.prefix), Rows: r.rows, Grid: r.grid}}
		}
		stream, err := s.Submit(context.Background(), req)
		if err != nil {
			t.Fatal(err)
		}
		return stream
	}
	compare := func(i int, got *scoreRecorder, tokens []int) {
		t.Helper()
		if !slices.Equal(tokens, texts[i]) {
			t.Fatalf("request %d generated %v, want %v", i, tokens, texts[i])
		}
		for step := range got.scores {
			for id, v := range got.scores[step] {
				if math.Abs(v-want[i].scores[step][id]) > 1e-3 {
					t.Fatalf("request %d step %d token %d scored %v, want %v", i, step, id, v, want[i].scores[step][id])
				}
			}
			if !slices.Equal(got.histories[step], want[i].histories[step]) {
				t.Fatalf("request %d step %d sampled with history %v, want %v", i, step, got.histories[step], want[i].histories[step])
			}
		}
	}
	// All three requests run side by side, twice: the second round reuses KV.
	for round := range 2 {
		streams := make([]*BatchStream, len(requests))
		scores := make([]*scoreRecorder, len(requests))
		for i, r := range requests {
			scores[i] = new(scoreRecorder)
			streams[i] = submit(r, scores[i])
		}
		for i := range streams {
			compare(i, scores[i], collectBatch(t, streams[i]))
		}
		if cached := streams[0].CachedPromptTokens(); round == 1 && cached < 32 {
			t.Fatalf("a repeated image reused %d tokens", cached)
		}
		if got := streams[0].PromptTokens(); got != 45 {
			t.Fatalf("the prompt has %d tokens, want 45", got)
		}
	}
	// A follow-up with other text behind the image keeps the image.
	followUp := requests[0]
	followUp.suffix = []int{4, 9, 9, 3}
	expected, err := GenerateQwen35Image(single, followUp.prefix, followUp.suffix, followUp.rows, followUp.grid, replies, nil)
	if err != nil {
		t.Fatal(err)
	}
	stream := submit(followUp, nil)
	if got := collectBatch(t, stream); !slices.Equal(got, expected) || stream.CachedPromptTokens() < 32 {
		t.Fatalf("follow-up generated %v with %d cached tokens, want %v", got, stream.CachedPromptTokens(), expected)
	}
	// Other content or another grid with the same text must not match.
	for _, change := range []func(*request){
		func(r *request) { r.rows = randomRows(40, single.d, 3) },
		func(r *request) { r.grid = image.Pt(5, 8) },
	} {
		r := requests[0]
		change(&r)
		expected, err := GenerateQwen35Image(single, r.prefix, r.suffix, r.rows, r.grid, replies, nil)
		if err != nil {
			t.Fatal(err)
		}
		stream := submit(r, nil)
		if got := collectBatch(t, stream); !slices.Equal(got, expected) || stream.CachedPromptTokens() > len(r.prefix) {
			t.Fatalf("changed image generated %v with %d cached tokens, want %v", got, stream.CachedPromptTokens(), expected)
		}
	}
}

// Other text right behind an image keeps the recurrent state within it, even
// if the first prompt is the only one that prefilled the image.
func TestBatchMediaKeepsImageCheckpoint(t *testing.T) {
	raw := openMediaModel(t)
	dec, err := NewBatchedMetalFromGGUF(raw, 1, 64, WithMetalKVPoolTokens(256))
	if err != nil {
		t.Fatal(err)
	}
	media := PromptMedia{At: 1, Rows: randomRows(35, dec.(*batchedMetalDecoder).model.d, 1), Grid: image.Pt(7, 5)}
	s, err := NewBatchScheduler(dec, BatchSchedulerConfig{ReusePrompt: true})
	if err != nil {
		dec.Close()
		t.Fatal(err)
	}
	defer s.Close()
	for i, cached := range []int{0, 32} {
		stream, err := s.Submit(context.Background(), BatchRequest{Prompt: []int{1, 2 + i, 5, 6}, MaxNew: 1, Media: []PromptMedia{media}})
		if err != nil {
			t.Fatal(err)
		}
		if collectBatch(t, stream); stream.CachedPromptTokens() != cached {
			t.Fatalf("request %d reused %d tokens, want %d", i, stream.CachedPromptTokens(), cached)
		}
	}
}

func TestBatchMediaRejectsInvalidRequests(t *testing.T) {
	raw := openMediaModel(t)
	dec, err := NewBatchedMetalFromGGUF(raw, 2, 64, WithMetalKVPoolTokens(128))
	if err != nil {
		t.Fatal(err)
	}
	width := dec.(*batchedMetalDecoder).model.d
	s, err := NewBatchScheduler(dec, BatchSchedulerConfig{})
	if err != nil {
		dec.Close()
		t.Fatal(err)
	}
	defer s.Close()
	rows := randomRows(4, width, 1)
	good := PromptMedia{At: 1, Rows: rows, Grid: image.Pt(2, 2)}
	for name, req := range map[string]BatchRequest{
		"no rows":       {Prompt: []int{1, 2}, Media: []PromptMedia{{At: 1, Grid: image.Pt(2, 2)}}},
		"width":         {Prompt: []int{1, 2}, Media: []PromptMedia{{At: 1, Rows: randomRows(4, width+1, 1), Grid: image.Pt(2, 2)}}},
		"grid":          {Prompt: []int{1, 2}, Media: []PromptMedia{{At: 1, Rows: rows, Grid: image.Pt(3, 2)}}},
		"no grid":       {Prompt: []int{1, 2}, Media: []PromptMedia{{At: 1, Rows: rows}}},
		"no text after": {Prompt: []int{1, 2}, Media: []PromptMedia{{At: 2, Rows: rows, Grid: image.Pt(2, 2)}}},
		"negative":      {Prompt: []int{1, 2}, Media: []PromptMedia{{At: -1, Rows: rows, Grid: image.Pt(2, 2)}}},
		"order":         {Prompt: []int{1, 2, 3}, Media: []PromptMedia{{At: 2, Rows: rows, Grid: image.Pt(2, 2)}, good}},
		"too long":      {Prompt: []int{1, 2}, Media: []PromptMedia{{At: 1, Rows: randomRows(63, width, 1), Grid: image.Pt(9, 7)}}},
		"token":         {Prompt: []int{1, math.MaxInt32}, Media: []PromptMedia{good}},
		"shift":         {Prompt: []int{1, 2}, Media: []PromptMedia{good}, ContextShift: &ContextShift{}},
	} {
		req.MaxNew = 1
		if _, err := s.Submit(context.Background(), req); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	// The scheduler still serves after the refusals, also two images in a row.
	stream, err := s.Submit(context.Background(), BatchRequest{Prompt: []int{1, 2}, MaxNew: 2, Media: []PromptMedia{good, good}})
	if err != nil {
		t.Fatal(err)
	}
	if got := collectBatch(t, stream); len(got) != 2 || stream.PromptTokens() != 10 {
		t.Fatalf("two images generated %v for %d prompt tokens", got, stream.PromptTokens())
	}
}
