//go:build darwin && cgo

package gpu

import (
	"crypto/sha256"
	"encoding/binary"
	"image"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/tensor"
)

// Compare the full vocabulary at every sampled step. Token agreement alone
// can hide a failure to restore convolution history or an image rotary shift.
type imageLogits struct {
	t       *testing.T
	digests [][sha256.Size]byte
}

func (s *imageLogits) Sample(scores []float64) int { return s.SampleWithHistory(scores, nil) }
func (s *imageLogits) SampleWithHistory(scores []float64, _ []int) int {
	data := make([]byte, 4*len(scores))
	for i, v := range scores {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			s.t.Fatalf("nonfinite image logit at token %d", i)
		}
		binary.LittleEndian.PutUint32(data[i*4:], math.Float32bits(float32(v)))
	}
	s.digests = append(s.digests, sha256.Sum256(data))
	return sampling.Argmax(scores)
}

func checkImageSession(t *testing.T, d *Decoder, rows *tensor.Tensor, grid image.Point, prefix, suffix []int) {
	t.Helper()
	type request struct {
		prefix, suffix []int
		image          *tensor.Tensor
		grid           image.Point
	}
	changed := slices.Clone(prefix)
	changed[0] = (changed[0] + 1) % d.v
	other := tensor.New(tensor.F32, rows.Shape())
	requests := []request{
		{prefix, suffix, rows, grid},
		{prefix, []int{1, 2, 3}, rows, grid},
		{changed, suffix, rows, grid},
		{changed, suffix, other, grid},
		{prefix, nil, rows, grid},
		{nil, suffix, rows, grid},
		{nil, suffix, rows, grid},
	}
	if grid.X > 1 {
		requests = append(requests, request{nil, suffix, rows, image.Pt(1, grid.X*grid.Y)})
	}
	type result struct {
		tokens []int
		logits [][sha256.Size]byte
	}
	run := func(session *ImageSession, r request) result {
		t.Helper()
		var got []int
		var err error
		scores := &imageLogits{t: t}
		if session != nil {
			got, err = session.Generate(r.prefix, r.suffix, r.image, r.grid, 3, scores)
		} else if d.qwen35 != nil {
			got, err = GenerateQwen35Image(d, r.prefix, r.suffix, r.image, r.grid, 3, scores)
		} else {
			got, err = GenerateGemma3Image(d, r.prefix, r.suffix, r.image, 3, scores)
		}
		if err != nil {
			t.Fatal(err)
		}
		return result{got, scores.digests}
	}
	want := make([]result, len(requests))
	for i, r := range requests {
		want[i] = run(nil, r)
	}
	session := NewImageSession(d)
	for i, r := range requests {
		before := session.checkpoint
		got := run(session, r)
		if !slices.Equal(got.tokens, want[i].tokens) || !slices.Equal(got.logits, want[i].logits) {
			t.Fatalf("request %d tokens %v, want %v, full logit parity %v", i, got.tokens, want[i].tokens, slices.Equal(got.logits, want[i].logits))
		}
		if i == 1 && d.qwen35 != nil && (before == nil || before != session.checkpoint) {
			t.Fatal("follow-up rebuilt its hybrid checkpoint")
		}
	}
	r := requests[0]
	if _, err := session.Generate(r.prefix, r.suffix, r.image, r.grid, 3, fixedSampler(d.v)); err == nil {
		t.Fatal("invalid sampler accepted")
	}
	if session.rows.Value() != nil || session.checkpoint != nil {
		t.Fatal("failed generation retained an image boundary")
	}
	if got := run(session, r); !slices.Equal(got.logits, want[0].logits) {
		t.Fatal("retry after failed generation diverged")
	}
	t.Logf("matched %d complete logit rows for image-boundary reuse and invalidation", 3*(len(requests)+1))
}
