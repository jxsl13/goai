package nlp

import (
	"math"
	"math/rand/v2"
	"os"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/format/gguf"
)

// naiveSymmetricAttention is the definition symmetricWindowAttention splits
// into backend calls: softmax over the keys within half of each query.
func naiveSymmetricAttention(q, k, v []float32, rows, heads, kvHeads, width, half int) []float32 {
	out := make([]float32, rows*heads*width)
	scale := 1 / math.Sqrt(float64(width))
	for i := range rows {
		for h := range heads {
			kh := h / (heads / kvHeads)
			qi := q[(i*heads+h)*width:][:width]
			var scores []float64
			var keys []int
			for j := range rows {
				if half > 0 && (j < i-half || j > i+half) {
					continue
				}
				kj := k[(j*kvHeads+kh)*width:][:width]
				var dot float64
				for d := range width {
					dot += float64(qi[d]) * float64(kj[d])
				}
				scores, keys = append(scores, dot*scale), append(keys, j)
			}
			peak := math.Inf(-1)
			for _, s := range scores {
				peak = math.Max(peak, s)
			}
			var sum float64
			for n := range scores {
				scores[n] = math.Exp(scores[n] - peak)
				sum += scores[n]
			}
			for n, j := range keys {
				vj := v[(j*kvHeads+kh)*width:][:width]
				for d := range width {
					out[(i*heads+h)*width+d] += float32(scores[n] / sum * float64(vj[d]))
				}
			}
		}
	}
	return out
}

func TestSymmetricWindowAttention(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Skip("CPU backend unavailable")
	}
	ctx := backend.NewContext().WithBackend(cpu)
	const heads, kvHeads, width = 2, 1, 8
	rng := rand.New(rand.NewPCG(1, 2))
	random := func(n int) []float32 {
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(rng.NormFloat64())
		}
		return x
	}
	for _, c := range [][2]int{
		{1, 0}, {1, 3}, {2, 1}, {5, 0}, {5, 1}, {5, 2}, {5, 4}, {6, 3}, {7, 3}, {11, 5}, {12, 5}, {13, 5},
		{40, 3}, {40, 19}, {40, 20}, {300, 7}, {600, 280}, {700, 300},
	} {
		rows, half := c[0], c[1]
		q, k, v := random(rows*heads*width), random(rows*kvHeads*width), random(rows*kvHeads*width)
		got, err := symmetricWindowAttention(ctx, backend.AttnAttrs{Heads: heads, KVHeads: kvHeads}, q, k, v, rows, heads*width, kvHeads*width, half)
		if err != nil {
			t.Fatalf("rows %d half %d: %v", rows, half, err)
		}
		want := naiveSymmetricAttention(q, k, v, rows, heads, kvHeads, width, half)
		for i := range want {
			if math.Abs(float64(got[i]-want[i])) > 1e-4 {
				t.Fatalf("rows %d half %d: element %d (row %d) = %g, want %g", rows, half, i, i/(heads*width), got[i], want[i])
			}
		}
	}
}

// TestEmbeddingGemmaCheckpoint compares mean-pooled, L2-normalized
// EmbeddingGemma vectors with llama-server b13171 (--embedding -ub 2048) on
// ggml-org/embeddinggemma-300M-qat-q4_0-GGUF. The 1200-token input reaches
// past the sliding layers' 256-token half window.
func TestEmbeddingGemmaCheckpoint(t *testing.T) {
	path := os.Getenv("GOAI_EMBEDDINGGEMMA_GGUF")
	if path == "" {
		t.Skip("set GOAI_EMBEDDINGGEMMA_GGUF to embeddinggemma-300M-qat-Q4_0.gguf")
	}
	raw, err := gguf.OpenRawModelShards(path, nil, gguf.LoadMmap)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	encoder, err := NewQuantCPUEncoder(raw, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer encoder.Release()
	long := []int{2}
	for i := range 1198 {
		long = append(long, 1000+(i*37)%5000)
	}
	long = append(long, 1)
	for _, c := range []struct {
		tokens []int
		head   []float64
	}{
		{[]int{2, 23391, 1902, 1}, []float64{0.063204, 0.033707, -0.026918, 0.059678, -0.02213, -0.067583}}, // "hello world"
		{long, []float64{0.044942, -0.003955, 0.009346, -0.029256, -0.000261, -0.036233}},
	} {
		hidden, err := encoder.ForwardBatch([][]int{c.tokens})
		if err != nil {
			t.Fatal(err)
		}
		width := len(hidden[0]) / len(c.tokens)
		mean := make([]float64, width)
		for i, x := range hidden[0] {
			mean[i%width] += float64(x)
		}
		var norm float64
		for _, x := range mean {
			norm += x * x
		}
		norm = math.Sqrt(norm)
		for i, want := range c.head {
			if got := mean[i] / norm; math.Abs(got-want) > 1e-3 {
				t.Errorf("%d tokens: dimension %d = %.6f, llama-server %.6f", len(c.tokens), i, got, want)
			}
		}
	}
}
