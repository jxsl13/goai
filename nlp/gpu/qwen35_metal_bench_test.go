//go:build darwin && cgo

package gpu

import (
	"fmt"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
)

func BenchmarkQuantQwen35Metal(b *testing.B) {
	benchmarkQuantQwen35Metal(b)
}

func BenchmarkQuantQwen35MetalQ8(b *testing.B) {
	benchmarkQuantQwen35Metal(b, WithQwen35Q8KV())
}

func openQwen35MetalBenchmark(b *testing.B) (*gguf.RawFileHandle, []int) {
	b.Helper()
	path := os.Getenv("GOAI_BENCH_QWEN35_GGUF")
	if path == "" {
		b.Skip("set GOAI_BENCH_QWEN35_GGUF to a Qwen3.5 GGUF")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		b.Fatal(err)
	}
	b.Cleanup(func() { raw.Close() })
	tokenizer, err := nlp.BPEFromGGUF(raw.Metadata)
	if err != nil {
		b.Fatal(err)
	}
	source, err := os.ReadFile("decoder.go")
	if err != nil {
		b.Fatal(err)
	}
	tokens := tokenizer.Encode("Review this Go GPU decoder for correctness and performance. Explain the most important findings.\n\n" + string(source))
	return raw, tokens
}

func benchmarkQuantQwen35Metal(b *testing.B, opts ...Qwen35MetalOption) {
	raw, tokens := openQwen35MetalBenchmark(b)
	model, err := nlp.QuantQwen35FromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		b.Fatal(err)
	}
	defer model.Close()

	const probeBytes = 1e9
	seconds := metal.ProbeReadBandwidth(probeBytes, 5)
	if seconds <= 0 {
		b.Fatal("Metal read-bandwidth probe failed")
	}
	probeGB := probeBytes / seconds / 1e9

	const promptRows, generated = 512, 64
	d, err := NewQuantQwen35MetalFromGGUF(raw, 8192+promptRows+generated, opts...)
	if err != nil {
		b.Fatal(err)
	}
	defer d.Release()
	sampler := nlp.Greedy()
	for _, contextRows := range []int{0, 2048, 8192} {
		b.Run(fmt.Sprintf("ctx%d", contextRows), func(b *testing.B) {
			rows := contextRows + promptRows
			if rows+generated > d.maxLen || rows > len(tokens) {
				b.Fatal("checkpoint context or coding fixture is too short")
			}
			traffic := qwen35DecodeTraffic(model, rows, generated, d.kvStorage)
			var prefill, decode time.Duration
			b.ResetTimer()
			for range b.N {
				b.StopTimer()
				for start := 0; start < contextRows; start += promptRows {
					if err := d.runPrefill(tokens[start:start+promptRows], start, true, true, nil); err != nil {
						b.Fatal(err)
					}
				}
				b.StartTimer()
				start := time.Now()
				var first time.Time
				out, err := d.generate(tokens[:rows], contextRows, generated, sampler, func() {
					first = time.Now()
				}, generation.Config{})
				finish := time.Now()
				if err != nil {
					b.Fatal(err)
				}
				if len(out) != rows+generated {
					b.Fatalf("generated %d tokens, want %d", len(out)-rows, generated)
				}
				prefill += first.Sub(start)
				decode += finish.Sub(first)
			}
			n := float64(b.N)
			b.ReportMetric(0, "ns/op")
			b.ReportMetric(n*promptRows/prefill.Seconds(), "pp512_tok/s")
			b.ReportMetric(n*generated/decode.Seconds(), "tg64_tok/s")
			b.ReportMetric(traffic/generated, "B/token")
			gb := traffic * n / decode.Seconds() / 1e9
			b.ReportMetric(gb, "GB/s")
			b.ReportMetric(probeGB, "probe_GB/s")
			b.ReportMetric(100*gb/probeGB, "%probe")
		})
	}
}

// BenchmarkQuantQwen35MetalPrefixCache times one-token generation
// after an 8192-token common prefix and a 512-token suffix.
func BenchmarkQuantQwen35MetalPrefixCache(b *testing.B) {
	raw, tokens := openQwen35MetalBenchmark(b)
	const shared, suffix = 8192, 512
	const promptRows = shared + suffix
	if len(tokens) < promptRows {
		b.Fatal("coding fixture is too short")
	}
	prompt := tokens[:promptRows]
	for _, mode := range []struct {
		name  string
		slots int
	}{{"cold", 0}, {"warm", 10}} {
		b.Run(mode.name, func(b *testing.B) {
			d, err := NewQuantQwen35MetalFromGGUF(raw, promptRows+1, WithQwen35PrefixCache(mode.slots))
			if err != nil {
				b.Fatal(err)
			}
			defer d.Release()
			prior := slices.Clone(prompt)
			prior[shared] = (prior[shared] + 1) % d.Vocab()
			sampler := nlp.Greedy()
			b.ResetTimer()
			for range b.N {
				if mode.slots > 0 {
					b.StopTimer()
					if _, err := d.Generate(prior, 1, sampler); err != nil {
						b.Fatal(err)
					}
					b.StartTimer()
				}
				if _, err := d.Generate(prompt, 1, sampler); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// Logical decode traffic counts packed projections, recurrent state reads
// and writes, and visible KV reads. It excludes the token embedding and
// temporary buffers, and accounts for the skipped final output projection.
func qwen35DecodeTraffic(m *nlp.QuantQwen35, position, steps int, storage kvStorage) float64 {
	c := m.Config
	var weights, state, kvPerRow int64
	for _, layer := range m.Layers {
		f := layer.FFN
		weights += int64(len(f.Gate.Weight) + len(f.Up.Weight) + len(f.Down.Weight))
		if a := layer.Attn; a != nil {
			weights += int64(len(a.Wq.Weight) + len(a.Wk.Weight) + len(a.Wv.Weight) + len(a.Wo.Weight))
			kvPerRow += 2 * storage.bytesFor(int64(c.KVHeads)*int64(c.HeadDim))
		} else if d := layer.DeltaNet; d != nil {
			for _, w := range []*nn.QuantLinear{d.QKV, d.Gate, d.QKVGate, d.Beta, d.Alpha, d.BetaAlpha, d.Out} {
				if w != nil {
					weights += int64(len(w.Weight))
				}
			}
			convDim := (2*c.KeyHeads + c.ValueHeads) * c.StateDim
			state += int64(2 * 4 * (c.ValueHeads*c.StateDim*c.StateDim + (c.ConvKernel-1)*convDim))
		}
	}
	n := int64(steps)
	visibleRows := n*int64(position+1) + n*(n-1)/2
	return float64(n*(weights+state) + (n-1)*int64(len(m.Out.Weight)) + visibleRows*kvPerRow)
}
