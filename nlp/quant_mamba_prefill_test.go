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
	pos := 0
	for _, size := range []int{2, 3, 4, 7, 31, 32, 1} {
		tokens := make([]int, size)
		for i := range tokens {
			tokens[i] = (73*(pos+i) + 1) % m.Config.Vocab
		}
		got, err := m.decodeRows(ctx, a, tokens, pos, true)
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
