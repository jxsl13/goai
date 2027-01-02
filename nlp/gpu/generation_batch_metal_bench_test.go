//go:build darwin && cgo

package gpu

import (
	"fmt"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
)

type decodeOnlyBatch struct{ gpudecode.BatchedLlama }

// BenchmarkMetalBatchGenerateTTFT alternates the same prompt and decoder
// between the per-token fallback, GenerateBatch prefill, and bare Prefill.
func BenchmarkMetalBatchGenerateTTFT(b *testing.B) {
	if _, err := metalFactory(); err != nil {
		b.Skip(err)
	}
	path := os.Getenv("GOAI_TINYLLAMA_GGUF")
	if path == "" {
		b.Skip("set GOAI_TINYLLAMA_GGUF to TinyLlama Q4_K_M")
	}
	raw, err := gguf.OpenRaw(path)
	if err != nil {
		b.Fatal(err)
	}
	defer raw.Close()
	dec, err := NewBatchedMetalFromGGUF(raw, 4, 2048)
	if err != nil {
		b.Fatal(err)
	}
	defer dec.Close()
	prefiller := dec.(gpudecode.BatchedLlamaPrefiller)
	const rows = 512
	prompt := make([]int, rows)
	bareTokens := make([]int32, rows)
	for i := range prompt {
		prompt[i] = i%128 + 3
		bareTokens[i] = int32(prompt[i])
	}
	prompt[0], bareTokens[0] = 1, 1
	req := []BatchRequest{{Prompt: prompt, MaxNew: 1}}
	generate := func(dec gpudecode.BatchedLlama) (int, error) {
		out, err := GenerateBatch(dec, req)
		if err != nil {
			return 0, err
		}
		return out[0][rows], nil
	}
	arms := [...]func() (int, error){
		func() (int, error) { return generate(decodeOnlyBatch{dec}) },
		func() (int, error) { return generate(dec) },
		func() (int, error) {
			seq := dec.NewSequence()
			if seq == nil {
				return 0, fmt.Errorf("no free slot for benchmark prefill")
			}
			defer seq.Release()
			out, err := prefiller.Prefill([]gpudecode.BatchSequence{seq}, [][]int32{bareTokens})
			if err != nil {
				return 0, err
			}
			return int(out[0]), nil
		},
	}
	want, err := arms[0]()
	if err != nil {
		b.Fatal(err)
	}
	for i, arm := range arms[1:] {
		if got, err := arm(); err != nil || got != want {
			b.Fatalf("warmup arm %d: token %d, want %d, error %v", i+1, got, want, err)
		}
	}
	var times [len(arms)][]time.Duration
	for i := 0; b.Loop(); i++ {
		for j := range arms {
			k := (i + j) % len(arms)
			start := time.Now()
			got, err := arms[k]()
			times[k] = append(times[k], time.Since(start))
			if err != nil || got != want {
				b.Fatalf("arm %d: token %d, want %d, error %v", k, got, want, err)
			}
		}
	}
	var medians [len(arms)]float64
	for i, t := range times {
		slices.Sort(t)
		medians[i] = float64(t[len(t)/2])
	}
	speedup, overhead := medians[0]/medians[1], medians[1]/medians[2]
	b.ReportMetric(medians[0]/1e6, "decode-only_ms")
	b.ReportMetric(medians[1]/1e6, "generate_ms")
	b.ReportMetric(medians[2]/1e6, "prefill_ms")
	b.ReportMetric(speedup, "speedup")
	b.ReportMetric(overhead, "prefill_multiple")
	if b.N >= 3 && (speedup <= 3 || overhead > 1.3) {
		b.Fatalf("512-token TTFT: speedup %.2fx, bare prefill multiple %.2fx", speedup, overhead)
	}
}

// BenchmarkMetalMatchedPrefill measures a fresh sequence through the final
// vocabulary download. Fixed IDs let other engines run the identical prompt.
func BenchmarkMetalMatchedPrefill(b *testing.B) {
	benchmarkMetalMatchedPrefill(b, 1024, []int{256, 257, 280, 281, 320, 321, 384, 385, 448, 449, 511, 512})
}

// BenchmarkMetalMatchedPrefillPrecision covers short FP32 projections and
// their longer attention-only path with the same token IDs.
func BenchmarkMetalMatchedPrefillPrecision(b *testing.B) {
	benchmarkMetalMatchedPrefill(b, 1280, []int{
		1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 17, 20, 24, 28, 31, 32, 33,
		48, 64, 128, 192, 255, 256, 384, 512, 513, 768, 1024,
	})
}

// BenchmarkMetalMatchedPrefillBands covers the transition to direct Q5
// products and the narrow Q8 grid with an unchanged 32-token control.
func BenchmarkMetalMatchedPrefillBands(b *testing.B) {
	benchmarkMetalMatchedPrefill(b, 1280, []int{
		32, 33, 40, 48, 56, 64, 65, 80, 96, 112, 128, 129, 160, 192, 224,
		255, 256, 257, 320, 384, 448, 511, 512, 768, 1024,
	})
}

// BenchmarkMetalMatchedPrefillGrid sweeps every second, third and fourth
// eight-token tile, plus the single-tile and longer-prompt controls.
func BenchmarkMetalMatchedPrefillGrid(b *testing.B) {
	lengths := []int{4}
	for n := 8; n <= 33; n++ {
		lengths = append(lengths, n)
	}
	benchmarkMetalMatchedPrefill(b, 1280, lengths)
}

// BenchmarkMetalMatchedPrefillSlices crosses odd and even tile counts
// on two-slice projections. The 64-token case is a dispatch control.
func BenchmarkMetalMatchedPrefillSlices(b *testing.B) {
	benchmarkMetalMatchedPrefill(b, 1280, []int{64, 65, 72, 80, 81, 88, 96, 97, 104, 112, 113, 120, 128})
}

func benchmarkMetalMatchedPrefill(b *testing.B, capacity int, lengths []int) {
	b.Helper()
	path := os.Getenv("GOAI_BENCH_PREFILL_GGUF")
	if path == "" {
		b.Skip("set GOAI_BENCH_PREFILL_GGUF to a supported GGUF")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		b.Fatal(err)
	}
	defer raw.Close()
	d, err := NewMetalFromGGUF(raw, capacity)
	if err != nil {
		b.Fatal(err)
	}
	defer d.Release()
	tokens := make([]int, slices.Max(lengths))
	for i := range tokens {
		tokens[i] = 32 + (101*i+71*(i/13))%4096
		if tokens[i] >= d.Vocab() {
			b.Skip("fixed token IDs exceed the model vocabulary")
		}
	}
	out := make([]float32, d.Vocab())
	for _, n := range lengths {
		b.Run(fmt.Sprint(n), func(b *testing.B) {
			prompt := tokens[:n]
			if err := d.StepNLastInto(prompt, 0, out); err != nil {
				b.Fatal(err)
			}
			for b.Loop() {
				if err := d.StepNLastInto(prompt, 0, out); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
