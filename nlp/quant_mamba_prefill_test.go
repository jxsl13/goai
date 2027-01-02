package nlp

import (
	"math"
	"os"
	"slices"
	"strconv"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func loadMambaPrefillModel(t testing.TB) *QuantMamba {
	t.Helper()
	path := os.Getenv("GOAI_BENCH_MAMBA_GGUF")
	if path == "" {
		t.Skip("set GOAI_BENCH_MAMBA_GGUF to a quantized Mamba GGUF")
	}
	f, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := f.Close(); err != nil {
			t.Error(err)
		}
	})
	m, err := QuantMambaFromGGUF(f.Metadata, f.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := m.Close(); err != nil {
			t.Error(err)
		}
	})
	return m
}

func TestQuantMambaPrefillState(t *testing.T) {
	m := loadMambaPrefillModel(t)
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Skip("requires CPU")
	}
	ctx := backend.NewContext().WithBackend(cpu)

	a, b := m.NewDecodeState(), m.NewDecodeState()
	equal := func(x, y float64) bool { return math.Float64bits(x) == math.Float64bits(y) }
	tileCtx := newPromptContext(ctx, 128)
	pos := 0
	for _, size := range []int{2, 3, 4, 7, 31, 32, 1} {
		tokens := make([]int, size)
		for i := range tokens {
			tokens[i] = (73*(pos+i) + 1) % m.Config.Vocab
		}
		active := ctx
		if size > 1 {
			active = tileCtx
		}
		got, err := m.decodeRows(active, a, tokens, pos, true)
		if err != nil {
			t.Fatal(err)
		}
		var want *tensor.Tensor
		for _, id := range tokens {
			want, err = m.DecodeStep(ctx, b, id)
			if err != nil {
				t.Fatal(err)
			}
			pos++
		}
		if !slices.EqualFunc(got.Storage().F32(), want.Storage().F32(), func(x, y float32) bool { return math.Float32bits(x) == math.Float32bits(y) }) {
			t.Fatalf("logits differ after %d tokens", pos)
		}
		for l, layer := range a.Layers {
			if !slices.EqualFunc(layer.ConvBuf, b.Layers[l].ConvBuf, equal) || !slices.EqualFunc(layer.H, b.Layers[l].H, equal) {
				t.Fatalf("layer %d state differs after %d tokens", l, pos)
			}
		}
	}
}

func BenchmarkQuantMambaGenerate(b *testing.B) {
	m := loadMambaPrefillModel(b)
	sampler := Greedy()
	for _, size := range []int{1, 8, 31, 32, 33, 64} {
		b.Run(strconv.Itoa(size), func(b *testing.B) {
			prompt := make([]int, size)
			for i := range prompt {
				prompt[i] = (1 + (73*i)%2048) % m.Config.Vocab
			}
			b.ReportAllocs()
			for b.Loop() {
				if _, err := m.Generate(prompt, 1, sampler); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestQuantMambaScanScalarOrder(t *testing.T) {
	const d = 17
	input := func(rows, cols int) *tensor.Tensor {
		x := tensor.New(tensor.F32, tensor.Shape{rows, cols})
		for i := range x.Storage().F32() {
			x.Storage().F32()[i] = float32(math.Sin(float64(i) * .37))
		}
		return x
	}
	for _, n := range []int{1, 15, 16, 32, 33, 64} {
		for _, rows := range []int{1, 7} {
			mixer := QuantMambaMixer{DInner: d, N: n, Dskip: tensor.New(tensor.F32, tensor.Shape{d})}
			ls := MambaLayerState{H: make([]float64, d*n), a: make([]float64, d*n)}
			for i := range ls.a {
				ls.a[i] = -float64(i%13) * .0625
				ls.H[i] = math.Cos(float64(i))
			}
			ls.a[0] = -900
			h := slices.Clone(ls.H)
			u, dt, b, c := input(rows, d), input(rows, d), input(rows, n), input(rows, n)
			for i, v := range dt.Storage().F32() {
				dt.Storage().F32()[i] = v + 1
			}
			for i := range mixer.Dskip.Storage().F32() {
				mixer.Dskip.Storage().F32()[i] = float32(i) * .01
			}
			got := mixer.scanRows(&ls, u, dt, b, c)
			for t0 := range rows {
				for ch := range d {
					step, x := dt.AtF64(t0, ch), u.AtF64(t0, ch)
					var sum float64
					for j := range n {
						i := ch*n + j
						h[i] = math.Exp(step*ls.a[i])*h[i] + step*b.AtF64(t0, j)*x
						sum += c.AtF64(t0, j) * h[i]
					}
					sum += mixer.Dskip.AtF64(ch) * x
					if math.Float32bits(got.Storage().F32()[t0*d+ch]) != math.Float32bits(float32(sum)) {
						t.Fatalf("n=%d row=%d channel=%d output differs", n, t0, ch)
					}
				}
			}
			for i, v := range h {
				if math.Float64bits(v) != math.Float64bits(ls.H[i]) {
					t.Fatalf("n=%d rows=%d state[%d] differs", n, rows, i)
				}
			}
		}
	}
}
