//go:build darwin && arm64 && cgo

package nlp_test

import (
	"os"
	"testing"

	"github.com/jxsl13/goai/backend"

	_ "github.com/jxsl13/goai/backend/cpuq8k"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkQwen35CPUWorkingStorage(b *testing.B) {
	if _, ok := backend.Get(backend.CPUQ8K); !ok {
		b.Skip("native CPUQ8K backend unavailable")
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35MoEGGUF(b))
	if err != nil {
		b.Fatal(err)
	}
	defer raw.Close()
	m, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		b.Fatal(err)
	}
	defer m.Close()
	quantize := func(in, out int) *nn.QuantLinear {
		v := tensor.New(tensor.F32, tensor.Shape{out, in})
		for i := range v.Storage().F32() {
			v.Storage().F32()[i] = float32((i*73)%199-99) / 512
		}
		raw, err := gguf.Quantize(v, gguf.Q4_K)
		if err != nil {
			b.Fatal(err)
		}
		return &nn.QuantLinear{Weight: raw, QT: gguf.Q4_K, In: in, Out: out}
	}
	for i := range m.Layers {
		l := m.Layers[i]
		if err := l.MoE.Close(); err != nil {
			b.Fatal(err)
		}
		l.MoE = nil
		l.FFN = &nn.QuantSwiGLU{Gate: quantize(256, 512), Up: quantize(256, 512), Down: quantize(512, 256)}
		if a := l.Attn; a != nil {
			for _, w := range []**nn.QuantLinear{&a.Wq, &a.Wk, &a.Wv, &a.Wo} {
				*w = quantize((*w).In, (*w).Out)
			}
		} else if d := l.DeltaNet; d != nil {
			for _, w := range []**nn.QuantLinear{&d.QKV, &d.Gate, &d.Beta, &d.Alpha, &d.Out} {
				if *w != nil {
					*w = quantize((*w).In, (*w).Out)
				}
			}
		}
	}
	// Model-sized vocabulary for meaningful output-buffer allocation counts.
	m.Config.Vocab = 32000
	m.Out = quantize(256, m.Config.Vocab)
	m.TokEmb = gguf.QuantTensor{Data: m.Out.Weight, GGType: uint32(gguf.Q4_K), Shape: tensor.Shape{32000, 256}}
	prompt := []int{1, 2, 3, 4, 5, 6}
	expected, err := m.Generate(prompt, 32, nlp.Greedy())
	if err != nil {
		b.Fatal(err)
	}
	b.Logf("tokens %v", expected)
	b.ReportAllocs()
	b.ResetTimer()
	for range b.N {
		if _, err := m.Generate(prompt, 32, nlp.Greedy()); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkQwen35CPUDecode64 measures a fixed teacher-forced sequence.
// Warm the resident projections before timing and start each run at position zero.
func BenchmarkQwen35CPUDecode64(b *testing.B) {
	path := os.Getenv("GOAI_BENCH_QWEN35_GGUF")
	if path == "" {
		b.Skip("set GOAI_BENCH_QWEN35_GGUF to a Qwen3.5 GGUF")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		b.Fatal(err)
	}
	defer raw.Close()
	m, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		b.Fatal(err)
	}
	defer m.Close()
	ctx := nlp.NewQuantProjectionContext(m.Out)
	if ctx.Backend.Name() != backend.CPUQ8K {
		b.Skip("requires CPUQ8K")
	}
	warm := m.NewDecodeState()
	for i := range 12 {
		if _, err := m.DecodeStep(ctx, warm, (12+i*179)%m.Config.Vocab); err != nil {
			b.Fatal(err)
		}
	}
	var tokens [64]int
	for i := range tokens {
		tokens[i] = (13 + i*17461) % m.Config.Vocab
	}
	b.ReportAllocs()
	for b.Loop() {
		b.StopTimer()
		st := m.NewDecodeState()
		b.StartTimer()
		for _, token := range tokens {
			if _, err := m.DecodeStep(ctx, st, token); err != nil {
				b.Fatal(err)
			}
		}
	}
	b.ReportMetric(float64(b.N*len(tokens))/b.Elapsed().Seconds(), "tok/s")
}
