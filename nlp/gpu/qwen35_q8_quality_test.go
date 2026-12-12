//go:build darwin && cgo

package gpu

import (
	"math"
	"os"
	"strings"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

// TestQwen35RealKVQuality compares FP16 and Q8 next-token distributions over
// a teacher-forced coding continuation. Run it with the Qwen3.5-9B Q4_K_M
// checkpoint in GOAI_TEST_QWEN35_32K_GGUF.
func TestQwen35RealKVQuality(t *testing.T) {
	path := os.Getenv("GOAI_TEST_QWEN35_32K_GGUF")
	if testing.Short() || path == "" {
		t.Skip("set GOAI_TEST_QWEN35_32K_GGUF to run the 32K quality check")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	tokenizer, err := nlp.BPEFromGGUF(raw.Metadata)
	if err != nil {
		t.Fatal(err)
	}
	var text strings.Builder
	text.WriteString("Review these Go decoder and Metal backend sources for correctness and performance.\n\n")
	for _, path := range []string{"decoder.go", "qwen35.go", "../../backend/metal/metal_bridge.m"} {
		source, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		text.Write(source)
	}
	tokens := tokenizer.Encode(text.String())
	const context, samples = 32768, 128
	if len(tokens) < context+samples {
		t.Fatalf("coding trace contains %d tokens, want at least %d", len(tokens), context+samples)
	}
	trace := func(opts ...Qwen35MetalOption) [][]float32 {
		t.Helper()
		d, err := NewQuantQwen35MetalFromGGUF(raw, context+samples, opts...)
		if err != nil {
			t.Fatal(err)
		}
		defer d.Release()
		rows := make([][]float32, samples)
		rows[0], err = d.StepNLast(tokens[:context], 0)
		if err != nil {
			t.Fatal(err)
		}
		for i := 1; i < samples; i++ {
			pos := context + i - 1
			rows[i], err = d.Step(tokens[pos], pos)
			if err != nil {
				t.Fatal(err)
			}
		}
		return rows
	}
	reference, q8 := trace(), trace(WithQwen35Q8KV())
	var f16Loss, q8Loss, kl float64
	for i, r := range reference {
		c := q8[i]
		rz, cz := qwenTestLogSumExp(r), qwenTestLogSumExp(c)
		target := tokens[context+i]
		f16Loss += rz - float64(r[target])
		q8Loss += cz - float64(c[target])
		for j, rv := range r {
			a, b := float64(rv)-rz, float64(c[j])-cz
			kl += math.Exp(a) * (a - b)
		}
	}
	f16PPL, q8PPL := math.Exp(f16Loss/samples), math.Exp(q8Loss/samples)
	relativeChange := math.Abs(q8PPL/f16PPL - 1)
	t.Logf("perplexity FP16 %.6f Q8 %.6f, relative change %.3f%%, mean KL %.6f nats",
		f16PPL, q8PPL, 100*relativeChange, kl/samples)
	if !(relativeChange <= .02 && kl/samples <= .01) {
		t.Fatal("Q8 changed perplexity by more than 2% or mean KL exceeded 0.01 nats")
	}
}

func qwenTestLogSumExp(row []float32) float64 {
	peak := float64(row[0])
	for _, v := range row[1:] {
		peak = max(peak, float64(v))
	}
	var sum float64
	for _, v := range row {
		sum += math.Exp(float64(v) - peak)
	}
	return math.Log(sum) + peak
}
