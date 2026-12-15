package nlp

import (
	"math"
	"math/rand/v2"
	"runtime"
	"slices"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/testutil"
)

func TestQwen35DecodeAttentionHeadParity(t *testing.T) {
	if parallel.Workers() < 2 {
		t.Skip("requires two CPU workers")
	}

	raw, err := gguf.OpenRawModel(testutil.WriteQwen35GGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	model, err := QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()

	procs := runtime.GOMAXPROCS(0)
	t.Cleanup(func() { runtime.GOMAXPROCS(procs) })
	ctx := NewQuantProjectionContext(model.Out)
	const prefix = 128
	decode := func(workers int) ([]float32, int) {
		t.Helper()
		runtime.GOMAXPROCS(workers)
		st := model.NewDecodeState()
		st.pos = prefix
		for layer, weights := range model.Layers {
			if weights.Attn == nil {
				continue
			}
			size := prefix * model.Config.KVHeads * model.Config.HeadDim
			st.k[layer], st.v[layer] = make([]float32, size), make([]float32, size)
			for i := range size {
				st.k[layer][i] = float32(i%43-21) / 32
				st.v[layer][i] = float32(i%59-29) / 64
			}
		}
		logits, err := model.DecodeStep(ctx, st, 3)
		if err != nil {
			t.Fatal(err)
		}
		return logits, len(st.work.scores) / (prefix + 1)
	}

	want, serial := decode(1)
	got, concurrent := decode(2)
	if serial != 1 || concurrent != 2 {
		t.Fatalf("score buffers: serial %d, parallel %d; want 1 and 2", serial, concurrent)
	}
	for i, logit := range want {
		if math.Float32bits(got[i]) != math.Float32bits(logit) {
			t.Fatalf("logit %d: parallel %g, serial %g", i, got[i], logit)
		}
	}
}

func TestQwen35AttentionKernelsMatchScalar(t *testing.T) {
	rng := rand.New(rand.NewPCG(1797, 42))
	for _, width := range []int{15, 32, 128, 256} {
		for _, tokens := range []int{1, 3, 4, 5, 6, 7, 65, 257} {
			const headOffset = 7
			stride := 2*width + headOffset
			data := func(n int) []float32 {
				v := make([]float32, n)
				for i := range v {
					v[i] = 2*rng.Float32() - 1
				}
				return v
			}
			query := data(width)
			keys := data(tokens * stride)[headOffset:]
			values := data(tokens * stride)[headOffset:]
			const scale = float32(0.137)
			wantScore, gotScore := make([]float32, tokens), make([]float32, tokens)
			qwen35AttentionScoresScalar(wantScore, query, keys, stride, scale)
			qwen35AttentionScores(gotScore, query, keys, stride, scale)
			bitsEqual := func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }
			if !slices.EqualFunc(wantScore, gotScore, bitsEqual) {
				t.Fatalf("width %d, tokens %d: changed a score", width, tokens)
			}
			var sum float32
			for i, score := range wantScore {
				wantScore[i] = float32(math.Exp(float64(score)))
				sum += wantScore[i]
			}
			copy(gotScore, wantScore)
			want := data(width)
			got := slices.Clone(want)
			qwen35AttentionValuesScalar(want, values, wantScore, stride, sum)
			qwen35AttentionValues(got, values, gotScore, stride, sum)
			if !slices.EqualFunc(want, got, bitsEqual) {
				t.Fatalf("width %d, tokens %d: changed a weighted value", width, tokens)
			}
		}
	}
}
