//go:build darwin && cgo

package gpu

import (
	"fmt"
	"io"
	"math"
	"os"
	"runtime"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
)

// BenchmarkQwen35ColdPrefillTiles measures a fresh prompt through the last
// score download, including partial projection and feed-forward tiles.
func BenchmarkQwen35ColdPrefillTiles(b *testing.B) {
	raw, tokens := openQwen35MetalBenchmark(b)
	if len(tokens) < 1024 {
		b.Fatal("insufficient input tokens")
	}
	d, err := NewQuantQwen35MetalFromGGUF(raw, 2048, WithQwen35PrefixCache(0))
	if err != nil {
		b.Fatal(err)
	}
	defer d.Release()
	out := make([]float32, d.Vocab())
	for _, rows := range []int{
		127, 128, 129, 137, 144, 145, 160, 161, 168, 169, 176, 192, 193, 201, 208, 224, 225, 240, 255, 256, 257,
		512, 513, 543, 544, 641, 777, 897, 1023, 1024,
	} {
		b.Run(fmt.Sprint(rows), func(b *testing.B) {
			prompt := tokens[:rows]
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

func BenchmarkQuantQwen35Metal(b *testing.B) {
	benchmarkQuantQwen35Metal(b)
}

func BenchmarkQuantQwen35MetalQ8(b *testing.B) {
	benchmarkQuantQwen35Metal(b, WithQwen35Q8KV())
}

// BenchmarkQwen35MoEShortFirstToken times an uncached scheduler request
// through the first generated token, including recurrent-state updates.
func BenchmarkQwen35MoEShortFirstToken(b *testing.B) {
	raw, tokens := openQwen35MetalBenchmark(b)
	const capacity = 1024
	model, err := NewBatchedMetalFromGGUF(raw, 1, capacity, WithMetalKVPoolTokens(capacity))
	if err != nil {
		b.Fatal(err)
	}
	if d := model.(*batchedMetalDecoder); d.sampleRowLimit == 0 || d.model.denseQwen35() {
		model.Close()
		b.Skip("requires the M2 Pro Qwen MoE short prefill path")
	}
	scheduler, err := NewBatchScheduler(model, BatchSchedulerConfig{PrefillBatch: 512, TokenBudget: 512, Speculative: SpeculativeOff})
	if err != nil {
		model.Close()
		b.Fatal(err)
	}
	defer scheduler.Close()
	for _, n := range []int{2, 4, 8, 12, 13, 16, 64, 65, 66, 96, 112, 128, 512} {
		b.Run(fmt.Sprintf("rows%d", n), func(b *testing.B) {
			request := func() {
				b.Helper()
				s, err := scheduler.Submit(b.Context(), BatchRequest{Prompt: tokens[:n], MaxNew: 1})
				if err != nil {
					b.Fatal(err)
				}
				if _, err = s.Next(b.Context()); err != nil {
					b.Fatal(err)
				}
				if _, err = s.Next(b.Context()); err != io.EOF || s.CachedPromptTokens() != 0 {
					b.Fatalf("completion error %v, reused %d tokens", err, s.CachedPromptTokens())
				}
			}
			request()
			for b.Loop() {
				request()
			}
		})
	}
}

func TestQwen35GroupedPrefill(t *testing.T) {
	if metal.DeviceName() != "Apple M2 Pro" || !metal.RecorderProfilingAvailable() {
		t.Skip("requires M2 Pro Metal counters")
	}
	raw, tokens := openQwen35MetalBenchmark(t)
	d, err := NewQuantQwen35MetalFromGGUF(raw, 512)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	if d.nExperts != 256 || d.topK != 8 || d.d != 2048 || d.hidden != 512 || len(d.blocks) != 40 || !qwen35Q8BlockMatrices(raw) {
		t.Skip("requires Qwen3.6-35B-A3B with dense Q8 projections")
	}
	if !d.qwen35.groupedExpertPrefill {
		t.Fatal("FP32 Q8 prefill grouping disabled")
	}
	for _, rows := range []int{64, 65, 127, 128} {
		logits, profile, err := d.ProfileMetalStepN(tokens[:rows], 0, 2048)
		if err != nil {
			t.Fatal(err)
		}
		group := false
		for _, event := range profile.Events {
			if event.Label == "moe.grouped_mm" {
				group = true
			}
		}
		if group != (rows > 64) {
			t.Fatalf("%d rows: grouped products = %v", rows, group)
		}
		for _, v := range logits {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("%d rows: nonfinite logit", rows)
			}
		}
	}
}

func openQwen35MetalBenchmark(b testing.TB) (*gguf.RawFileHandle, []int) {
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

// BenchmarkQwen35MetalLoad measures construction with the GGUF already
// mapped. Sample the live Go heap with the decoder reachable after a GC.
func BenchmarkQwen35MetalLoad(b *testing.B) {
	raw, _ := openQwen35MetalBenchmark(b)
	var retained float64
	for b.Loop() {
		b.StopTimer()
		runtime.GC()
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		b.StartTimer()
		d, err := NewBatchedQuantMetalFromGGUF(raw, 1, 8192, WithMetalKVPoolTokens(8192))
		b.StopTimer()
		if err != nil {
			b.Fatal(err)
		}
		runtime.GC()
		runtime.ReadMemStats(&after)
		retained += float64(after.HeapAlloc) - float64(before.HeapAlloc)
		d.Close()
		b.StartTimer()
	}
	b.ReportMetric(retained/(1<<20)/float64(b.N), "retained-Go-MiB/op")
}

// BenchmarkQwen35DraftPrefill measures the recurrent draft state needed
// before the first verification window on a repeated 4,096-token document.
func BenchmarkQwen35DraftPrefill(b *testing.B) {
	raw, tokens := openQwen35MetalBenchmark(b)
	const length = 4096
	if len(tokens) < length {
		b.Fatal("insufficient input tokens")
	}
	for _, slots := range []int{0, 2} {
		b.Run(fmt.Sprintf("slots%d", slots), func(b *testing.B) {
			d, err := NewQuantQwen35MetalFromGGUF(raw, length, WithQwen35PrefixCache(slots))
			if err != nil {
				b.Fatal(err)
			}
			defer d.Release()
			prefill := func() {
				if err := prefillSpeculativeCache(d, tokens[:length]); err != nil {
					b.Fatal(err)
				}
			}
			prefill()
			for b.Loop() {
				prefill()
			}
		})
	}
}

// BenchmarkQwen35RepeatedPromptScores measures a complete final vocabulary
// row for the same document, including the download into caller storage.
func BenchmarkQwen35RepeatedPromptScores(b *testing.B) {
	raw, tokens := openQwen35MetalBenchmark(b)
	const length = 4096
	if len(tokens) < length {
		b.Fatal("insufficient input tokens")
	}
	for _, slots := range []int{0, 2} {
		b.Run(fmt.Sprintf("slots%d", slots), func(b *testing.B) {
			d, err := NewQuantQwen35MetalFromGGUF(raw, length, WithQwen35PrefixCache(slots))
			if err != nil {
				b.Fatal(err)
			}
			defer d.Release()
			out := make([]float32, d.Vocab())
			if err := d.StepNLastInto(tokens[:length], 0, out); err != nil {
				b.Fatal(err)
			}
			for b.Loop() {
				if err := d.StepNLastInto(tokens[:length], 0, out); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkQwen35SharedPrefix alternates two documents with the same
// 3,072-token prefix. The two setup requests expose their branch point.
func BenchmarkQwen35SharedPrefix(b *testing.B) {
	benchmarkQwen35SharedPrefix(b, false)
}

// BenchmarkQwen35MTPSharedPrefix includes both prompt passes and the
// verification of four generated tokens using a checkpoint with MTP weights.
func BenchmarkQwen35MTPSharedPrefix(b *testing.B) {
	benchmarkQwen35SharedPrefix(b, true)
}

func benchmarkQwen35SharedPrefix(b *testing.B, mtp bool) {
	raw, tokens := openQwen35MetalBenchmark(b)
	const shared, suffix = 3072, 1280
	if len(tokens) < shared+2*suffix {
		b.Fatal("insufficient input tokens")
	}
	first := tokens[:shared+suffix]
	second := append(slices.Clone(tokens[:shared]), tokens[shared+suffix:shared+2*suffix]...)
	for _, slots := range []int{0, 2} {
		b.Run(fmt.Sprintf("slots%d", slots), func(b *testing.B) {
			d, err := NewQuantQwen35MetalFromGGUF(raw, len(first)+4, WithQwen35PrefixCache(slots))
			if err != nil {
				b.Fatal(err)
			}
			defer d.Release()
			var opts []nlp.GenerateOption
			if mtp {
				if d.qwen35.loadMTP == nil {
					b.Skip("requires embedded Qwen MTP weights")
				}
				opts = append(opts, nlp.WithMTP())
			}
			generate := func(prompt []int) {
				if _, err := d.Generate(prompt, 4, nlp.Greedy(), opts...); err != nil {
					b.Fatal(err)
				}
			}
			current, next := first, second
			generate(current)
			generate(next)
			for b.Loop() {
				generate(current)
				current, next = next, current
			}
		})
	}
}

// BenchmarkBatchedQwen35MTPFork measures verified generation through the
// serving scheduler on alternating documents sharing 3,072 prompt tokens.
func BenchmarkBatchedQwen35MTPFork(b *testing.B) {
	raw, tokens := openQwen35MetalBenchmark(b)
	const common, suffix = 3072, 1280
	if len(tokens) < common+2*suffix {
		b.Fatal("insufficient input tokens")
	}
	a := tokens[:common+suffix]
	c := append(slices.Clone(tokens[:common]), tokens[common+suffix:common+2*suffix]...)
	for _, reuse := range []bool{false, true} {
		b.Run(fmt.Sprintf("reuse=%t", reuse), func(b *testing.B) {
			model, err := NewBatchedQuantMetalFromGGUF(raw, 1, len(a)+8)
			if err != nil {
				b.Fatal(err)
			}
			scheduler, err := NewBatchScheduler(model, BatchSchedulerConfig{ReusePrompt: reuse, Speculative: SpeculativeMTP, PrefillBatch: 512, TokenBudget: 512})
			if err != nil {
				model.Close()
				b.Fatal(err)
			}
			defer scheduler.Close()
			run := func(prompt []int) (int, int) {
				b.Helper()
				stream, err := scheduler.Submit(b.Context(), BatchRequest{Prompt: prompt, MaxNew: 8})
				if err != nil {
					b.Fatal(err)
				}
				for {
					_, err := stream.Next(b.Context())
					if err == io.EOF {
						break
					}
					if err != nil {
						b.Fatal(err)
					}
				}
				proposals := stream.SpeculationStats().Proposed
				if proposals == 0 {
					b.Fatal("scheduler did not draft")
				}
				return stream.CachedPromptTokens(), int(proposals)
			}
			run(a)
			next, other := c, a
			var cached, proposals int
			for b.Loop() {
				n, p := run(next)
				cached += n
				proposals += p
				next, other = other, next
			}
			b.ReportMetric(float64(cached)/float64(b.N), "cached-tokens/op")
			b.ReportMetric(float64(proposals)/float64(b.N), "proposals/op")
			dec := model.(*batchedMetalDecoder)
			dec.mu.Lock()
			b.ReportMetric(float64(dec.checkpointBytes)/(1<<20), "checkpoint-MiB")
			dec.mu.Unlock()
		})
	}
}

// BenchmarkConcurrentQwen35MTPPrefill measures four live prompts with
// a common prefix. Change the first token each wave to exclude idle-slot hits.
func BenchmarkConcurrentQwen35MTPPrefill(b *testing.B) {
	benchmarkConcurrentQwen35MTPPrefill(b, 512)
}

// BenchmarkConcurrentQwen35MTPFirstToken gives each of the four clients
// a multi-group suffix so prompt rotation affects first-token delivery.
func BenchmarkConcurrentQwen35MTPFirstToken(b *testing.B) {
	benchmarkConcurrentQwen35MTPPrefill(b, 1280)
}

func benchmarkConcurrentQwen35MTPPrefill(b *testing.B, suffix int) {
	raw, tokens := openQwen35MetalBenchmark(b)
	const slots, common = 4, 3072
	if len(tokens) < common+slots*suffix {
		b.Fatal("insufficient input tokens")
	}
	for _, reuse := range []bool{false, true} {
		b.Run(fmt.Sprintf("reuse=%t", reuse), func(b *testing.B) {
			model, err := NewBatchedQuantMetalFromGGUF(raw, slots, common+suffix+8)
			if err != nil {
				b.Fatal(err)
			}
			cfg := BatchSchedulerConfig{ReusePrompt: reuse, Speculative: SpeculativeMTP, PrefillBatch: 512, TokenBudget: 512}
			scheduler, err := NewBatchScheduler(model, cfg)
			if err != nil {
				model.Close()
				b.Fatal(err)
			}
			defer scheduler.Close()
			var prompts [slots][]int
			for i := range prompts {
				begin := common + i*suffix
				prompts[i] = append(slices.Clone(tokens[:common]), tokens[begin:begin+suffix]...)
			}
			var cached, proposals, wave int
			var firstClient, medianClient time.Duration
			for b.Loop() {
				started := time.Now()
				var streams [slots]*BatchStream
				for i, prompt := range prompts {
					prompt[0] = 1 + wave%127
					streams[i], err = scheduler.Submit(b.Context(), BatchRequest{Prompt: prompt, MaxNew: 8})
					if err != nil {
						b.Fatal(err)
					}
				}
				// Record arrival independently for each stream. Reading them in
				// order can hide the first response behind a slower client.
				var first [slots]time.Duration
				var counts [slots]int
				var errs [slots]error
				var readers sync.WaitGroup
				for i, stream := range streams {
					readers.Go(func() {
						for {
							if _, err := stream.Next(b.Context()); err != nil {
								errs[i] = err
								return
							}
							if counts[i] == 0 {
								first[i] = time.Since(started)
							}
							counts[i]++
						}
					})
				}
				readers.Wait()
				slices.Sort(first[:])
				firstClient += first[0]
				medianClient += (first[1] + first[2]) / 2
				for i, stream := range streams {
					if counts[i] != 8 || errs[i] != io.EOF {
						b.Fatalf("stream %d ended after %d tokens: %v", i, counts[i], errs[i])
					}
					n := stream.SpeculationStats().Proposed
					if n == 0 {
						b.Fatal("scheduler did not draft")
					}
					proposals += int(n)
					cached += stream.CachedPromptTokens()
				}
				wave++
			}
			b.ReportMetric(firstClient.Seconds()*1e3/float64(b.N), "first-client-ms/op")
			b.ReportMetric(medianClient.Seconds()*1e3/float64(b.N), "median-client-ms/op")
			b.ReportMetric(float64(proposals)/float64(b.N), "proposals/op")
			b.ReportMetric(float64(cached)/float64(b.N), "cached-tokens/op")
		})
	}
}

// BenchmarkQwen35GrowingPrefix measures six successive Generate requests
// with one recurrent checkpoint. The final checkpoint in each sequence
// is beyond the first prompt of the next sequence.
func BenchmarkQwen35GrowingPrefix(b *testing.B) {
	raw, tokens := openQwen35MetalBenchmark(b)
	lengths := [...]int{2310, 2471, 2665, 2794, 3189, 3381}
	end := lengths[len(lengths)-1]
	if len(tokens) < end {
		b.Fatal("insufficient input tokens")
	}
	d, err := NewQuantQwen35MetalFromGGUF(raw, end+4, WithQwen35PrefixCache(1))
	if err != nil {
		b.Fatal(err)
	}
	defer d.Release()
	for b.Loop() {
		for _, n := range lengths {
			if _, err := d.Generate(tokens[:n], 4, nlp.Greedy()); err != nil {
				b.Fatal(err)
			}
		}
	}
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

// TestBatchedQwen35MetalPrefillSpeed is an opt-in real-model regression gate.
// Run it using the 9B Q4_K_M checkpoint on an idle Apple GPU.
func TestBatchedQwen35MetalPrefillSpeed(t *testing.T) {
	path := os.Getenv("GOAI_TEST_QWEN35_PREFILL_SPEED")
	if path == "" {
		t.Skip("set GOAI_TEST_QWEN35_PREFILL_SPEED to the Qwen3.5-9B-Q4_K_M GGUF")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	const promptRows, decodeRows, repetitions = 512, 16, 3
	batch, err := NewBatchedQuantMetalFromGGUF(raw, 4, promptRows+decodeRows)
	if err != nil {
		t.Fatal(err)
	}
	defer batch.Close()
	prefiller := batch.(gpudecode.BatchedLlamaPrefiller)
	for _, slots := range []int{1, 4} {
		t.Run(fmt.Sprint(slots), func(t *testing.T) {
			prompts := make([][]int32, slots)
			for i := range prompts {
				prompts[i] = make([]int32, promptRows)
				for j := range prompts[i] {
					prompts[i][j] = int32(32 + (i*19+j*7)%1024)
				}
			}
			var pp, tg []float64
			for repeat := -1; repeat < repetitions; repeat++ {
				seqs := make([]gpudecode.BatchSequence, slots)
				for i := range seqs {
					seqs[i] = batch.NewSequence()
					if seqs[i] == nil {
						t.Fatal("could not reserve batch slot")
					}
				}
				start := time.Now()
				next, err := prefiller.Prefill(seqs, prompts)
				prefill := time.Since(start)
				if err != nil {
					t.Fatal(err)
				}
				start = time.Now()
				for range decodeRows {
					next, err = batch.Decode(seqs, next)
					if err != nil {
						t.Fatal(err)
					}
				}
				decode := time.Since(start)
				for _, seq := range seqs {
					seq.Release()
				}
				if repeat >= 0 {
					pp = append(pp, float64(slots*promptRows)/prefill.Seconds())
					tg = append(tg, float64(slots*decodeRows)/decode.Seconds())
				}
			}
			slices.Sort(pp)
			slices.Sort(tg)
			prefill, decode := pp[repetitions/2], tg[repetitions/2]
			t.Logf("pp512 %.1f tok/s, tg16 %.1f tok/s, ratio %.2f", prefill, decode, prefill/decode)
			if prefill < 5*decode {
				t.Fatalf("pp512 needs at least 5x decode throughput, got %.2fx", prefill/decode)
			}
		})
	}
}

func TestBatchedQwen35MetalColdPrompt(t *testing.T) {
	path := os.Getenv("GOAI_TEST_QWEN35_PREFILL_SPEED")
	if path == "" {
		t.Skip("set GOAI_TEST_QWEN35_PREFILL_SPEED to the Qwen3.5-9B-Q4_K_M GGUF")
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
	source, err := os.ReadFile("decoder.go")
	if err != nil {
		t.Fatal(err)
	}
	prompt := tokenizer.Encode(string(source))
	if len(prompt) < 1856 {
		t.Fatal("coding fixture is too short")
	}
	prompt = prompt[:1856]
	batch, err := NewBatchedQuantMetalFromGGUF(raw, 4, 8192)
	if err != nil {
		t.Fatal(err)
	}
	seqs := []gpudecode.BatchSequence{batch.NewSequence()}
	defer batch.Close()
	for start := 0; start < len(prompt)-1; start += 512 {
		end := min(start+512, len(prompt)-1)
		tokens := make([]int32, end-start)
		for i, token := range prompt[start:end] {
			tokens[i] = int32(token)
		}
		if _, err := batch.(gpudecode.BatchedLlamaPrefiller).Prefill(seqs, [][]int32{tokens}); err != nil {
			t.Fatal(err)
		}
	}
	logits, err := batch.Logits(seqs, []int32{int32(prompt[len(prompt)-1])})
	if err != nil {
		t.Fatal(err)
	}
	values := make([]float32, logits.Cols())
	err = logits.DownloadF32(values)
	logits.Free()
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range values {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("non-finite logit at vocabulary index %d after the ragged append", i)
		}
	}
}

// Compare an exact hit and a subsequent stateful decode with a cold
// restart on the same trained model, without loading a second copy.
func TestQwen35MetalRepeatedScores(t *testing.T) {
	raw, tokens := openQwen35MetalBenchmark(t)
	const rows = 1025
	d, err := NewQuantQwen35MetalFromGGUF(raw, rows+1, WithQwen35PrefixCache(2))
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	same := func(x, y float32) bool { return math.Float32bits(x) == math.Float32bits(y) }
	prompt := tokens[:rows]
	want, err := d.StepNLast(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	got, err := d.StepNLast(prompt, 0)
	if err != nil || !slices.EqualFunc(got, want, same) {
		t.Fatalf("repeat differs: %v", err)
	}
	next, err := d.Step(tokens[rows], rows)
	if err != nil {
		t.Fatal(err)
	}
	d.qwen35.prefix.clear()
	got, err = d.StepNLast(prompt, 0)
	if err != nil || !slices.EqualFunc(got, want, same) {
		t.Fatalf("cold restart differs: %v", err)
	}
	cold, err := d.Step(tokens[rows], rows)
	if err != nil || !slices.EqualFunc(next, cold, same) {
		t.Fatalf("continuation differs: %v", err)
	}
}
