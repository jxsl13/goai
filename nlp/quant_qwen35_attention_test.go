package nlp

import (
	"math"
	"math/rand/v2"
	"runtime"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/testutil"
)

type qwenAttentionTeam struct {
	backend.Backend
	calls int
	wide  bool
}

func (*qwenAttentionTeam) Name() backend.Name { return backend.CPUQ8K }

func (p *qwenAttentionTeam) RunDecodeRows(n int, wide bool, run func(int, int)) bool {
	p.calls++
	p.wide = wide
	// A native team may assign more than one score buffer to a worker.
	run(0, n)
	return true
}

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
	team := &qwenAttentionTeam{Backend: ctx.Backend}
	ctx = ctx.WithBackend(team)
	// Compare with the serial path on the same backend so fallback
	// projection choices cannot mask a scheduling error.
	want, _ = decode(1)
	got, _ = decode(2)
	if team.calls != 1 || !team.wide {
		t.Fatalf("attention team calls=%d wide=%t", team.calls, team.wide)
	}
	if !slices.EqualFunc(want, got, func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
		t.Fatal("native attention ranges changed the logits")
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

func TestQwen35AttentionGateMatchesScalar(t *testing.T) {
	rng := rand.New(rand.NewPCG(1797, 43))
	for _, width := range []int{0, 1, 3, 4, 7, 128, 256, 1027} {
		out, gate := make([]float32, width), make([]float32, width)
		for i := range out {
			out[i] = rng.Float32()*12 - 6
			gate[i] = rng.Float32()*80 - 40
		}
		if width > 8 {
			copy(gate, []float32{-600, 600, 0, 1e-10, -1e-10, -17.58, 1.2, 0.25})
		}
		for _, exception := range []float32{0, 1024, -1024, float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN())} {
			if width > 8 {
				gate[width/2] = exception
			}
			got := slices.Clone(out)
			qwen35ApplyAttentionGate(got, gate)
			for i, x := range out {
				want := x * sigmoid32(gate[i])
				if math.Float32bits(got[i]) != math.Float32bits(want) {
					t.Fatalf("width %d gate[%d]=%g: got %08x, want %08x", width, i, gate[i], math.Float32bits(got[i]), math.Float32bits(want))
				}
			}
		}
	}
}

func BenchmarkQwen35AttentionGate(b *testing.B) {
	gate := make([]float32, 256)
	for i := range gate {
		gate[i] = float32(i%43-21) / 5
	}
	for _, tc := range []struct {
		name  string
		apply func([]float32, []float32)
	}{
		{"scalar", func(out, gate []float32) {
			for i := range out {
				out[i] *= sigmoid32(gate[i])
			}
		}},
		{"dispatch", qwen35ApplyAttentionGate},
	} {
		b.Run(tc.name, func(b *testing.B) {
			out := make([]float32, len(gate))
			b.ReportAllocs()
			for b.Loop() {
				copy(out, gate)
				tc.apply(out, gate)
			}
		})
	}
}

func TestQwen35AttentionExpKeepsTokenOrder(t *testing.T) {
	rng := rand.New(rand.NewPCG(1797, 44))
	for _, n := range []int{1, 255, 256, 257, 1027, 4096} {
		const peak float32 = 5.375
		scores := make([]float32, n)
		for i := range scores {
			scores[i] = peak - rng.Float32()*36
		}
		scores[n-1] = peak
		for _, exception := range []float32{peak, -600, -1024, float32(math.Inf(-1)), float32(math.NaN())} {
			scores[n/2] = exception
			got := slices.Clone(scores)
			sum := qwen35AttentionExp(got, peak)
			var wantSum float32
			for i, x := range scores {
				want := float32(math.Exp(float64(x - peak)))
				if math.Float32bits(got[i]) != math.Float32bits(want) {
					t.Fatalf("n=%d, score %d = %g, want %g", n, i, got[i], want)
				}
				wantSum += want
			}
			if math.Float32bits(sum) != math.Float32bits(wantSum) {
				t.Fatalf("n=%d, sum = %g, want %g", n, sum, wantSum)
			}
		}
	}
}
