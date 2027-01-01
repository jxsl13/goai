package nlp

import (
	"math"
	"os"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestQwen35CPUFFNRows(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Skip("requires CPU")
	}
	ctx := backend.NewContext().WithBackend(cpu)
	linear := func(n, k int, qt gguf.QuantType, seed float64) *nn.QuantLinear {
		w := tensor.New(tensor.F32, tensor.Shape{n, k})
		for i := range w.Storage().F32() {
			w.Storage().F32()[i] = float32(.05 * math.Sin(seed+float64(i)*.27))
		}
		raw, err := gguf.Quantize(w, qt)
		if err != nil {
			t.Fatal(err)
		}
		return &nn.QuantLinear{In: k, Out: n, Weight: raw, QT: qt}
	}
	ffn := &nn.QuantSwiGLU{
		Gate: linear(512, 256, gguf.Q4_K, .1),
		Up:   linear(512, 256, gguf.Q4_K, .3),
		Down: linear(256, 512, gguf.Q6_K, .7),
	}
	src := tensor.New(tensor.F32, tensor.Shape{34, 256})
	for i := range src.Storage().F32() {
		src.Storage().F32()[i] = float32(math.Cos(.39 * float64(i)))
	}
	for _, m := range []int{1, 2, 3, 4, 7, 32, 33} {
		x, err := src.Slice(0, 1, m+1)
		if err != nil {
			t.Fatal(err)
		}
		got, used := qwen35CPUFFN(ctx, x, ffn)
		if used != (m >= 2 && m <= 32) {
			t.Fatalf("rows %d used=%v", m, used)
		}
		if !used {
			continue
		}
		for r := range m {
			row, err := x.Slice(0, r, r+1)
			if err != nil {
				t.Fatal(err)
			}
			want, err := ffn.Forward(ctx, row)
			if err != nil {
				t.Fatal(err)
			}
			for i, v := range qwen35ProjectionData(want) {
				if math.Float32bits(got[r*256+i]) != math.Float32bits(v) {
					t.Fatalf("rows %d row %d output %d differs", m, r, i)
				}
			}
		}
	}
}

// Force the ordinary CPU even when the optional CPUQ8K backend is registered.
func TestQwen35CPUCheckpointRows(t *testing.T) {
	path := os.Getenv("GOAI_BENCH_QWEN35_GGUF")
	if path == "" {
		t.Skip("set GOAI_BENCH_QWEN35_GGUF to a Qwen3.5 GGUF")
	}
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Skip("requires CPU")
	}
	ctx := backend.NewContext().WithBackend(cpu)
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	m, err := QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	rows, serial := m.NewDecodeState(), m.NewDecodeState()
	equal := func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }
	for _, n := range []int{2, 3, 4, 7, 32, 1} {
		tokens := make([]int, n)
		for i := range tokens {
			tokens[i] = 5 + ((rows.Len()+i)*193)%1900
		}
		got, err := m.decodeRows(ctx, rows, tokens, true, nil)
		if err != nil {
			t.Fatal(err)
		}
		var want []float32
		for i := range tokens {
			want, err = m.decodeRows(ctx, serial, tokens[i:i+1], i == n-1, nil)
			if err != nil {
				t.Fatal(err)
			}
		}
		if !slices.EqualFunc(got, want, equal) {
			t.Fatalf("scores differ at position %d", rows.Len())
		}
		for _, pair := range []struct {
			name string
			a, b [][]float32
		}{
			{"K", rows.k, serial.k}, {"V", rows.v, serial.v}, {"conv", rows.conv, serial.conv}, {"SSM", rows.ssm, serial.ssm},
		} {
			for i := range pair.a {
				if !slices.EqualFunc(pair.a[i], pair.b[i], equal) {
					t.Fatalf("%s differs at position %d layer %d", pair.name, rows.Len(), i)
				}
			}
		}
	}
}
