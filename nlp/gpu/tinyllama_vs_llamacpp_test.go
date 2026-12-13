//go:build darwin && cgo

package gpu

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"slices"
	"strconv"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

// TestTinyLlamaVsLlamaCpp measures synchronized Metal forward passes with
// identical quantized weights and f16 KV caches. Decode starts at the named
// prefix depth. The prefix is prepared before timing.
// Both engines compute logits. Sampling and host logits copies are excluded.
func TestTinyLlamaVsLlamaCpp(t *testing.T) {
	if testing.Short() || !metal.Available() {
		t.Skip("requires Metal and a full model run")
	}
	t.Logf("GoAI Metal device %q", metal.DeviceName())
	bin, err := exec.LookPath("llama-bench")
	if err != nil {
		t.Skip("llama-bench is required for a live comparison")
	}
	path := os.Getenv("GOAI_TINYLLAMA_GGUF")
	if path == "" {
		path = "../../models/tinyllama-1.1b-q4km.gguf"
		if _, err := os.Stat(path); errors.Is(err, os.ErrNotExist) {
			t.Skip("set GOAI_TINYLLAMA_GGUF to the TinyLlama Q4_K_M model")
		}
	}
	raw, err := gguf.OpenRaw(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	model, err := nlp.QuantLlamaFromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	dec, err := NewQuantF16KV(model)
	if err != nil {
		t.Fatal(err)
	}
	defer dec.Release()
	dec.SetFastCachedAttention(os.Getenv("GOAI_BENCH_FAST_CACHED_ATTENTION") == "1")

	const repeats = 3
	for _, workload := range []struct {
		prompt, gen, depth int
	}{
		{gen: 64}, {gen: 64, depth: 128}, {gen: 64, depth: 512},
		{gen: 64, depth: 1024}, {gen: 64, depth: 1536},
		{prompt: 16}, {prompt: 32}, {prompt: 64}, {prompt: 128},
		{prompt: 256}, {prompt: 512}, {prompt: 1024}, {prompt: 2048},
		{prompt: 32, depth: 128}, {prompt: 32, depth: 512}, {prompt: 32, depth: 1536},
		{prompt: 64, depth: 512}, {prompt: 128, depth: 1024}, {prompt: 256, depth: 1536},
	} {
		tokens := make([]int, workload.prompt)
		for i := range tokens {
			tokens[i] = 1 + i%2000
		}
		n := workload.gen + workload.prompt
		name := fmt.Sprintf("pp%d", n)
		if workload.gen > 0 {
			name = fmt.Sprintf("tg%d", n)
		}
		if workload.depth > 0 {
			name += fmt.Sprintf("_ctx%d", workload.depth)
		}
		t.Run(name, func(t *testing.T) {
			if workload.depth+n > dec.Ctx() {
				t.Skipf("requires %d context slots, model has %d", workload.depth+n, dec.Ctx())
			}
			if workload.depth > 0 {
				prefix := make([]int, workload.depth)
				for i := range prefix {
					prefix[i] = 1 + i%2000
				}
				if err := dec.stepNInto(prefix, 0, true, nil); err != nil {
					t.Fatal(err)
				}
			}
			goForward := func() {
				t.Helper()
				if len(tokens) > 0 {
					if err := dec.stepNInto(tokens, workload.depth, true, nil); err != nil {
						t.Fatal(err)
					}
					return
				}
				for i := range n {
					if err := dec.stepInto(1+i, workload.depth+i); err != nil {
						t.Fatal(err)
					}
				}
			}
			goForward() // warm scratch, weight caches and pipelines before timing
			cpp := llamaBenchSamples(t, bin, path, workload.prompt, workload.gen, workload.depth, repeats)
			var goRates []float64
			for range 2 * repeats {
				start := time.Now()
				goForward()
				goRates = append(goRates, float64(n)/time.Since(start).Seconds())
			}
			cpp = append(cpp, llamaBenchSamples(t, bin, path, workload.prompt, workload.gen, workload.depth, repeats)...)
			median := func(samples []float64) float64 {
				s := slices.Clone(samples)
				slices.Sort(s)
				return (s[(len(s)-1)/2] + s[len(s)/2]) / 2
			}
			t.Logf("f16 KV, %s: GoAI %.2f tok/s %v, llama.cpp %.2f tok/s %v",
				name, median(goRates), goRates, median(cpp), cpp)
		})
	}
}

func llamaBenchSamples(t *testing.T, bin, model string, prompt, gen, depth, repeats int) []float64 {
	t.Helper()
	cmd := exec.CommandContext(t.Context(), bin, "-m", model, "-ngl", "99",
		"-d", strconv.Itoa(depth), "-p", strconv.Itoa(prompt), "-n", strconv.Itoa(gen), "-r", strconv.Itoa(repeats),
		"-ctk", "f16", "-ctv", "f16", "-fa", "auto", "-o", "json")
	out, err := cmd.Output()
	if err != nil {
		var exit *exec.ExitError
		if errors.As(err, &exit) {
			t.Fatalf("llama-bench: %v\n%s", err, exit.Stderr)
		}
		t.Fatal(err)
	}
	var rows []struct {
		Depth   int     `json:"n_depth"`
		Commit  string  `json:"build_commit"`
		GPU     string  `json:"gpu_info"`
		TypeK   string  `json:"type_k"`
		TypeV   string  `json:"type_v"`
		Prompt  int     `json:"n_prompt"`
		Gen     int     `json:"n_gen"`
		Samples []int64 `json:"samples_ns"`
	}
	if err := json.Unmarshal(out, &rows); err != nil {
		t.Fatalf("decode llama-bench JSON: %v", err)
	}
	if len(rows) != 1 {
		t.Fatalf("llama-bench produced %d rows, want 1", len(rows))
	}
	row := rows[0]
	if row.Depth != depth || row.Prompt != prompt || row.Gen != gen || row.TypeK != "f16" || row.TypeV != "f16" ||
		row.Commit == "" || row.GPU == "" || len(row.Samples) != repeats {
		t.Fatalf("unexpected llama-bench configuration: %+v", row)
	}
	t.Logf("llama.cpp %s, GPU %s", row.Commit, row.GPU)
	rates := make([]float64, len(row.Samples))
	for i, ns := range row.Samples {
		if ns <= 0 {
			t.Fatalf("invalid llama-bench sample %d ns", ns)
		}
		rates[i] = float64(prompt+gen) * 1e9 / float64(ns)
	}
	return rates
}

// BenchmarkTinyLlamaDenseMetal times resident prefill and greedy decode using
// the dense checkpoint supplied in GOAI_TINYLLAMA_GGUF.
func BenchmarkTinyLlamaDenseMetal(b *testing.B) {
	path := os.Getenv("GOAI_TINYLLAMA_GGUF")
	if !metal.Available() || path == "" {
		b.Skip("requires Metal and GOAI_TINYLLAMA_GGUF")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		b.Fatal(err)
	}
	defer raw.Close()
	d, err := NewQuantMetalFromGGUF(raw, 1024)
	if err != nil {
		b.Fatal(err)
	}
	defer d.Release()
	const pp, tg = 512, 128
	prompt := make([]int, pp)
	for i := range prompt {
		prompt[i] = 1 + i%2000
	}
	if _, err := d.StepNLast(prompt, 0); err != nil {
		b.Fatal(err)
	}
	sampler := nlp.Greedy()
	if _, err := d.Generate(prompt[:1], 16, sampler); err != nil {
		b.Fatal(err)
	}
	var prefill, decode time.Duration
	b.ResetTimer()
	for range b.N {
		start := time.Now()
		if _, err := d.StepNLast(prompt, 0); err != nil {
			b.Fatal(err)
		}
		prefill += time.Since(start)
		start = time.Now()
		tokens, err := d.Generate(prompt[:1], tg+1, sampler)
		decode += time.Since(start)
		if err != nil || len(tokens) != tg+2 {
			b.Fatalf("decode returned %d tokens: %v", len(tokens), err)
		}
	}
	b.ReportMetric(0, "ns/op")
	b.ReportMetric(float64(b.N)*pp/prefill.Seconds(), "pp512_tok/s")
	b.ReportMetric(float64(b.N)*tg/decode.Seconds(), "tg128_tok/s")
}

// BenchmarkMappedTinyLlamaMetalDecode measures 128 decode steps through the
// mapped Metal decoder and reports the GPU dispatch count separately.
func BenchmarkMappedTinyLlamaMetalDecode(b *testing.B) {
	path := os.Getenv("GOAI_TINYLLAMA_GGUF")
	if !metal.Available() || path == "" {
		b.Skip("requires Metal and GOAI_TINYLLAMA_GGUF")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		b.Fatal(err)
	}
	defer raw.Close()
	d, err := NewQuantMetalFromGGUF(raw, 512)
	if err != nil {
		b.Fatal(err)
	}
	defer d.Release()
	const steps = 128
	prompt := []int{1}
	sampler := nlp.Greedy()
	if _, err := d.Generate(prompt, 16, sampler); err != nil {
		b.Fatal(err)
	}
	b.ResetTimer()
	for range b.N {
		if _, err := d.Generate(prompt, steps+1, sampler); err != nil {
			b.Fatal(err)
		}
	}
	b.StopTimer()
	b.ReportMetric(0, "ns/op")
	b.ReportMetric(float64(b.N)*steps/b.Elapsed().Seconds(), "tg128_tok/s")
	if metal.RecorderProfilingAvailable() {
		if _, err := d.Step(1, 0); err != nil {
			b.Fatal(err)
		}
		_, profile, err := d.ProfileMetalStep(2, 1, 1024)
		if err != nil {
			b.Fatal(err)
		}
		b.ReportMetric(float64(len(profile.Events)), "dispatches/token")
	}
}
