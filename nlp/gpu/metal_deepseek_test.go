//go:build darwin && cgo

package gpu

import (
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/bench"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func TestQuantDeepSeekV2MetalFromGGUF(t *testing.T) {
	if !metal.Available() || !strings.HasPrefix(metal.DeviceName(), "Apple") {
		t.Skip("requires Apple Metal")
	}
	for _, tc := range []struct {
		layout string
		hidden int
	}{{"Split", 32}, {"Fused", 1408}} {
		t.Run(tc.layout, func(t *testing.T) {
			const dim, vocab, heads, rank, nope, rope, value = 256, 64, 2, 32, 32, 8, 16
			mat := func(in, out int, seed uint64) *tensor.Tensor {
				return bench.RandF32(tensor.Shape{in, out}, seed)
			}
			cfg := nlp.DeepSeekV2Config{
				Dim: dim, Vocab: vocab, Ctx: 256, Layers: 1, Heads: heads, KVLoraRank: rank, QKNope: nope, QKRope: rope, VHead: value,
				Eps: 1e-6, MoEHidden: tc.hidden, NRoutedExperts: 4, NSharedExperts: 1, TopK: 2, RoutedScale: 1,
				YaRN: nlp.DeepSeekV2YaRN{Scale: 40, OriginalContext: 4096, LogMultiplier: .0707},
			}
			moe, err := nn.NewDeepSeekMoE(tensor.F32, dim, tc.hidden, cfg.NSharedExperts, cfg.NRoutedExperts, cfg.TopK, 31)
			if err != nil {
				t.Fatal(err)
			}
			block := &nlp.DeepSeekV2Block{
				InputNorm: nn.NewRMSNorm(tensor.F32, dim), PostAttnNorm: nn.NewRMSNorm(tensor.F32, dim),
				KvANorm: nn.NewRMSNorm(tensor.F32, rank), Wq: mat(dim, heads*(nope+rope), 3),
				WkvA: mat(dim, rank+rope, 5), WkvB: mat(rank, heads*(nope+value), 7), Wo: mat(heads*value, dim, 11),
				MoE: moe,
			}
			source := &nlp.DeepSeekV2{
				Config: cfg, TokEmb: mat(vocab, dim, 17), Blocks: []*nlp.DeepSeekV2Block{block},
				FinalNorm: nn.NewRMSNorm(tensor.F32, dim), LmHead: mat(dim, vocab, 19),
			}
			meta, weights := nlp.DeepSeekV2ToGGUF(source)
			if tc.layout == "Fused" {
				delete(meta, "deepseek2.attention.key_length_mla")
				delete(meta, "deepseek2.attention.value_length_mla")
				meta["deepseek2.attention.key_length"] = uint32(nope + rope)
				meta["deepseek2.attention.value_length"] = uint32(value)
				delete(weights, "blk.0.attn_k_b.weight")
				delete(weights, "blk.0.attn_v_b.weight")
				weights["blk.0.attn_kv_b.weight"], err = block.WkvB.Transpose(0, 1)
				if err != nil {
					t.Fatal(err)
				}
			}
			types := make(map[string]gguf.QuantType)
			for name, weight := range weights {
				if weight.Ndim() > 1 && name != "blk.0.ffn_gate_inp.weight" {
					types[name] = gguf.Q8_0
				}
			}
			types["blk.0.ffn_gate_exps.weight"] = gguf.Q4_K
			types["blk.0.ffn_up_exps.weight"] = gguf.Q4_K
			types["blk.0.ffn_down_exps.weight"] = gguf.Q5_0
			path := filepath.Join(t.TempDir(), "deepseek.gguf")
			writer, err := os.Create(path)
			if err != nil {
				t.Fatal(err)
			}
			err = gguf.WriteQuantized(writer, &gguf.File{Version: 3, Metadata: meta, Tensors: weights}, types)
			closeErr := writer.Close()
			if err != nil {
				t.Fatal(err)
			}
			if closeErr != nil {
				t.Fatal(closeErr)
			}
			raw, err := gguf.OpenRawModel(path)
			if err != nil {
				t.Fatal(err)
			}
			defer raw.Close()
			t.Run("Batch", func(t *testing.T) { checkDeepSeekBatch(t, raw) })
			t.Run("ReconstructedBatch", func(t *testing.T) { checkReconstructedBatch(t, raw) })
			t.Run("Disk", func(t *testing.T) {
				dir := t.TempDir()
				prompt := diskPrompt(71)
				for i := range prompt {
					prompt[i] %= vocab
				}
				options := WithMetalKVDiskCache(dir, 0, 0)
				cold := runDiskPrompt(t, raw, prompt, options)
				warm := runDiskPrompt(t, raw, prompt, options)
				if cold.cached != 0 || warm.cached != 64 {
					t.Fatalf("cached %d cold, %d warm", cold.cached, warm.cached)
				}
				sameDiskLogits(t, "latent page reload", warm, cold)
			})
			reference, err := nlp.QuantDeepSeekV2FromMappedGGUF(raw)
			if err != nil {
				t.Fatal(err)
			}
			defer reference.Close()
			for _, tc := range []struct {
				name    string
				compact bool
				storage kvStorage
				options []MetalGGUFOption
			}{
				{"Reconstructed", false, kvF32, []MetalGGUFOption{WithFullMetalGGUFKV()}},
				{"ReconstructedF16", false, kvF16, []MetalGGUFOption{WithFullF16MetalGGUFKV()}},
				{"Latent", true, kvF32, []MetalGGUFOption{WithFloatLatentMetalGGUFKV()}},
				{"LatentF16", true, kvF16, nil},
			} {
				t.Run(tc.name, func(t *testing.T) {
					decoder, err := NewMetalFromGGUF(raw, 16, tc.options...)
					if err != nil {
						t.Fatal(err)
					}
					defer decoder.Release()
					t.Run("PromptReuse", func(t *testing.T) { checkDeepSeekPromptReuse(t, raw, decoder, tc.options) })
					t.Run("SpeculativePrefix", func(t *testing.T) { checkDeepSeekSpeculativePrefix(t, raw, decoder, tc.options) })

					if decoder.maxLen != 16 || !decoder.residentMoE || decoder.blocks[0].moeBank == nil ||
						decoder.mappedEmbed.Shape == nil || decoder.table != nil {
						t.Fatal("expected context limit, a resident expert bank, and a mapped embedding")
					}
					if decoder.mlaCompact != tc.compact || decoder.kvStorage != tc.storage {
						t.Fatal("unexpected MLA cache mode")
					}
					if tc.compact {
						cache := decoder.blocks[0]
						if cache.vC != nil || cache.wkvB != nil || cache.mlaKeyWeights == nil || cache.mlaValueWeights == nil {
							t.Fatal("compact attention must retain only the shared latent cache")
						}
						elements := 16 * (rank + rope)
						cacheBuffer := cache.kC.(*metal.DeviceBuffer)
						bytes := 4
						if tc.storage == kvF16 {
							bytes = 2
						}
						if cacheBuffer.ByteLen() != elements*bytes {
							t.Fatal("latent cache retained more than one packed row per token")
						}
					} else {
						cache := decoder.blocks[0]
						keyBytes := tc.storage.bytesFor(int64(decoder.maxLen * heads * (nope + rope)))
						valueBytes := tc.storage.bytesFor(int64(decoder.maxLen * heads * value))
						if int64(cache.kC.(*metal.DeviceBuffer).ByteLen()) != keyBytes ||
							int64(cache.vC.(*metal.DeviceBuffer).ByteLen()) != valueBytes {
							t.Fatal("incorrect reconstructed cache allocation")
						}
						memory, err := deepSeekMetalMemoryProfile(raw, reference, false, tc.storage)
						if err != nil {
							t.Fatal(err)
						}
						if memory.KVBytes(false)*int64(decoder.maxLen) != keyBytes+valueBytes {
							t.Fatal("reconstructed cache estimate differs from allocation")
						}
					}
					prompt := []int{3, 5, 8, 13}
					const nextToken = 21
					want, err := reference.Forward(backend.NewContext().WithBackend(backend.Reference()), append(slices.Clone(prompt), nextToken))
					if err != nil {
						t.Fatal(err)
					}
					got, err := decoder.StepN(prompt, 0)
					if err != nil {
						t.Fatal(err)
					}
					var next []float32
					if tc.compact && metal.RecorderProfilingAvailable() {
						var profile backend.RecorderProfile
						next, profile, err = decoder.ProfileMetalStep(nextToken, len(prompt), 128)
						if err != nil {
							t.Fatal(err)
						}
						for _, label := range []string{"mla.latent.prepare", "mha.rect", "mla.latent.project"} {
							if !slices.ContainsFunc(profile.Events, func(event backend.RecorderProfileEvent) bool {
								return event.Label == label
							}) {
								t.Fatalf("missing compact MLA dispatch %s", label)
							}
						}
					} else {
						next, err = decoder.Step(nextToken, len(prompt))
						if err != nil {
							t.Fatal(err)
						}
					}
					if tc.compact {
						// Replace an unrelated prefix, then append at nonzero positions.
						if _, err := decoder.StepN([]int{8, 5, 3, 2}, 0); err != nil {
							t.Fatal(err)
						}
						for pos := 0; pos < len(prompt); pos += 2 {
							if err := decoder.runPrefill(prompt[pos:pos+2], pos, true, true, nil); err != nil {
								t.Fatal(err)
							}
						}
						cached, err := decoder.Step(nextToken, len(prompt))
						if err != nil {
							t.Fatal(err)
						}
						if !slices.Equal(cached, next) {
							t.Fatal("cache-only continuation differs from full prefill")
						}
					}
					output := append(got, next...)
					if len(output) != want.Numel() {
						t.Fatalf("Metal returned %d logits, want %d", len(output), want.Numel())
					}
					var errors, energy float64
					for i, v := range output {
						expected := want.AtF64(i/vocab, i%vocab)
						delta := float64(v) - expected
						errors += delta * delta
						energy += expected * expected
					}
					relative := math.Sqrt(errors / energy)
					if !(relative < .002) {
						t.Fatalf("quantized DeepSeek-V2 logit relative L2 = %g", relative)
					}
					t.Logf("quantized DeepSeek-V2 logit relative L2 = %.6g", relative)
				})
			}
		})
	}
}

func checkDeepSeekBatch(t *testing.T, raw *gguf.RawFileHandle) {
	t.Helper()
	const ctx = 64
	profile, err := ProfileGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	if !profile.Batchable || profile.KVBytes(false) != 2*(32+8) || profile.SupportsPagedQ8KV {
		t.Fatalf("unexpected latent memory plan: %+v", profile)
	}
	prompts := make([][]int32, 4)
	single, err := NewMetalFromGGUF(raw, ctx)
	if err != nil {
		t.Fatal(err)
	}
	var want [4][]float32
	for i, n := range []int{31, 32, 33, 40} {
		ids := make([]int, n)
		for j := range ids {
			ids[j] = 1 + (j*13+i*11)%61
			prompts[i] = append(prompts[i], int32(ids[j]))
		}
		if _, err := single.StepNLast(ids, 0); err != nil {
			t.Fatal(err)
		}
		want[i], err = single.Step(7+i, n)
		if err != nil {
			t.Fatal(err)
		}
	}
	single.Release()
	for _, slots := range []int{1, 4} {
		for _, paged := range []bool{false, true} {
			t.Run(fmt.Sprintf("slots%d/paged%t", slots, paged), func(t *testing.T) {
				var options []MetalBatchOption
				if paged {
					options = append(options, WithMetalKVPoolTokens((metalKVSeedPages+2)*metalKVPageTokens))
				}
				batch, err := NewBatchedMetalFromGGUF(raw, slots, ctx, options...)
				if err != nil {
					t.Fatal(err)
				}
				defer batch.Close()
				if paged {
					b := batch.(*batchedMetalDecoder)
					if err := b.paged.grow(b.model); err != nil {
						t.Fatal(err)
					}
					if len(b.paged.slabs[0]) != 2 || b.paged.layout.pageBytes != profile.KVBytes(false)*metalKVPageTokens {
						t.Fatal("latent pool did not allocate one slab per extent")
					}
				}
				run := func(cacheOnly bool) []float32 {
					t.Helper()
					active := make([]gpudecode.BatchSequence, slots)
					tokens := make([]int32, slots)
					for i := range active {
						active[i] = batch.NewSequence()
						defer active[i].Release()
						tokens[i] = int32(7 + i)
					}
					if cacheOnly {
						// Split off one token to exercise appends across a page boundary.
						prefix, tail := make([][]int32, slots), make([][]int32, slots)
						for i := range active {
							n := len(prompts[i]) - 1
							prefix[i], tail[i] = prompts[i][:n], prompts[i][n:]
						}
						b := batch.(*batchedMetalDecoder)
						if err := b.prefillBatchCache(active, prefix); err != nil {
							t.Fatal(err)
						}
						if err := b.prefillBatchCache(active, tail); err != nil {
							t.Fatal(err)
						}
					} else if _, err := batch.(gpudecode.BatchedLlamaPrefiller).Prefill(active, prompts[:slots]); err != nil {
						t.Fatal(err)
					}
					slices.Reverse(active)
					slices.Reverse(tokens)
					logits, err := batch.Logits(active, tokens)
					if err != nil {
						t.Fatal(err)
					}
					defer logits.Free()
					values := make([]float32, logits.Rows()*logits.Cols())
					if err := logits.DownloadF32(values); err != nil {
						t.Fatal(err)
					}
					for i, seq := range active {
						if seq.Len() != len(prompts[slots-i-1])+1 {
							t.Fatalf("bad position %d", seq.Len())
						}
					}
					return values
				}
				cached := run(true)
				got := run(false)
				if !slices.Equal(got, cached) {
					t.Fatal("cache-only batch continuation differs from full prefill")
				}
				for i := range slots {
					index := slots - i - 1
					var diff, scale float64
					for j, v := range want[index] {
						delta := float64(got[i*len(want[index])+j] - v)
						diff += delta * delta
						scale += float64(v) * float64(v)
					}
					rel := math.Sqrt(diff / scale)
					t.Logf("slot %d relative L2 %g", index, rel)
					if !(rel < 1e-5) {
						t.Errorf("slot %d logits differ from single decoder: %g", index, rel)
					}
				}
			})
		}
	}
}

// Fork a partial prefix between live slots, append different lengths, then
// decode in reverse slot order. Both K and V must use their own head width.
func checkReconstructedBatch(t *testing.T, raw *gguf.RawFileHandle) {
	t.Helper()
	const ctx = 128
	opt := WithMetalReconstructedMLA()
	profile, err := ProfileGGUF(raw, opt)
	if err != nil {
		t.Fatal(err)
	}
	if got := profile.KVBytes(false); got != 2*2*(32+8+16) {
		t.Fatalf("reconstructed KV bytes/token = %d", got)
	}
	if _, err := profile.PlanMetalMemory(MetalMemoryRequest{Paged: true, Slots: 1, Context: ctx, Budget: 1 << 30}); err == nil {
		t.Fatal("accepted shared pages for a contiguous layout")
	}
	m, err := NewBatchedMetalFromGGUF(raw, 3, ctx, opt)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	b := m.(*batchedMetalDecoder)
	seq := []gpudecode.BatchSequence{b.NewSequence(), b.NewSequence(), b.NewSequence()}
	for _, q := range seq {
		defer q.Release()
	}
	makeIDs := func(n, offset int) []int32 {
		s := make([]int32, n)
		for i := range s {
			s[i] = int32(1 + (i*11+offset)%61)
		}
		return s
	}
	first, second := makeIDs(37, 3), makeIDs(19, 11)
	if err := b.prefillBatchCache(seq[:2], [][]int32{first, second}); err != nil {
		t.Fatal(err)
	}
	if err := b.forkPromptPrefixes([]promptPrefixFork{{source: seq[0], target: seq[2], length: 23}}); err != nil {
		t.Fatal(err)
	}
	histories := [][]int32{first, second, slices.Clone(first[:23])}
	tails := [][]int32{makeIDs(5, 9), makeIDs(7, 21), makeIDs(13, 17)}
	if _, err := b.Prefill(seq, tails); err != nil {
		t.Fatal(err)
	}
	for i := range histories {
		histories[i] = append(histories[i], tails[i]...)
	}
	slices.Reverse(seq)
	tokens := []int32{9, 27, 51}
	logits, err := b.Logits(seq, tokens)
	if err != nil {
		t.Fatal(err)
	}
	defer logits.Free()
	got := make([]float32, logits.Rows()*logits.Cols())
	if err := logits.DownloadF32(got); err != nil {
		t.Fatal(err)
	}
	single, err := NewMetalFromGGUF(raw, ctx, WithFullF16MetalGGUFKV())
	if err != nil {
		t.Fatal(err)
	}
	defer single.Release()
	for i, q := range seq {
		history := histories[len(seq)-1-i]
		ids := make([]int, len(history))
		for j, id := range history {
			ids[j] = int(id)
		}
		if _, err := single.StepNLast(ids, 0); err != nil {
			t.Fatal(err)
		}
		want, err := single.Step(int(tokens[i]), len(ids))
		if err != nil {
			t.Fatal(err)
		}
		var diff, energy float64
		for j, y := range want {
			x := float64(got[i*len(want)+j] - y)
			diff += x * x
			energy += float64(y) * float64(y)
		}
		if rel := math.Sqrt(diff / energy); !(rel < 1e-5) || q.Len() != len(ids)+1 {
			t.Fatalf("slot %d: relative L2 %g, length %d", i, rel, q.Len())
		}
	}
}

// A 96-token HTTP prompt holds the last token for sampling. With a large
// context, the 95-row reconstructed pass exercises ragged expanded products.
func TestDeepSeekMetalReconstructedServingPrefill(t *testing.T) {
	raw, prompts := deepSeekPrefillFixtures(t)
	batch, err := NewBatchedMetalFromGGUF(raw, 1, 16640, WithMetalReconstructedMLA())
	if err != nil {
		t.Fatal(err)
	}
	defer batch.Close()
	seq := batch.NewSequence()
	defer seq.Release()
	ids := prompts[6144][:96]
	prefix := make([]int32, len(ids)-1)
	for i := range prefix {
		prefix[i] = int32(ids[i])
	}
	active := []gpudecode.BatchSequence{seq}
	if err := batch.(*batchedMetalDecoder).prefillBatchCache(active, [][]int32{prefix}); err != nil {
		t.Fatal(err)
	}
	logits, err := batch.Logits(active, []int32{int32(ids[len(prefix)])})
	if err != nil {
		t.Fatal(err)
	}
	defer logits.Free()
	values := make([]float32, logits.Cols())
	if err := logits.DownloadF32(values); err != nil {
		t.Fatal(err)
	}
	if len(values) != 102400 || seq.Len() != len(ids) {
		t.Fatalf("vocabulary %d, position %d", len(values), seq.Len())
	}
	for i, x := range values {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			t.Fatalf("nonfinite prompt logit %d", i)
		}
	}
}

// BenchmarkDeepSeekMetalServingKVLayout measures cold prompts through the first generated
// token, with prompt reuse and speculation disabled.
func BenchmarkDeepSeekMetalServingKVLayout(b *testing.B) {
	raw, prompts := deepSeekPrefillFixtures(b)
	report := prompts[6144]
	for _, tc := range []struct {
		name    string
		prompt  []int
		width   int
		options []MetalBatchOption
	}{
		{"compact", report, 512, []MetalBatchOption{WithMetalKVPoolTokens(8192)}},
		{"compact-fast", report, 512, []MetalBatchOption{WithMetalKVPoolTokens(8192), WithMetalFastCachedAttentionRows(512)}},
		{"reconstructed", report, 512, []MetalBatchOption{WithMetalReconstructedMLA()}},
		{"reconstructed-16k", slices.Repeat(report, 3)[:16384], 2048, []MetalBatchOption{WithMetalReconstructedMLA()}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			model, err := NewBatchedMetalFromGGUF(raw, 1, max(8192, len(tc.prompt)+256), tc.options...)
			if err != nil {
				b.Fatal(err)
			}
			scheduler, err := NewBatchScheduler(model, BatchSchedulerConfig{PrefillBatch: tc.width, TokenBudget: tc.width, Speculative: SpeculativeOff})
			if err != nil {
				model.Close()
				b.Fatal(err)
			}
			defer scheduler.Close()
			run := func(prompt []int) {
				stream, err := scheduler.Submit(b.Context(), BatchRequest{Prompt: prompt, MaxNew: 1})
				if err != nil {
					b.Fatal(err)
				}
				if _, err := stream.Next(b.Context()); err != nil {
					b.Fatal(err)
				}
				if _, err := stream.Next(b.Context()); err != io.EOF || stream.CachedPromptTokens() != 0 {
					b.Fatalf("completion: %v, cached %d", err, stream.CachedPromptTokens())
				}
			}
			run(report[:96])
			for b.Loop() {
				run(tc.prompt)
			}
		})
	}
}

// With the weight cache disabled, the second prefill reuses the full
// 512-row workspace for an 87-row tail. The next logit row must be finite.
func TestDeepSeekLatentWindowReuse(t *testing.T) {
	path := os.Getenv("GOAI_BENCH_DEEPSEEK_GGUF")
	if path == "" || !metal.Available() {
		t.Skip("requires Metal and GOAI_BENCH_DEEPSEEK_GGUF")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	_, limit := (metal.Backend{}).DecodeWeightCacheMemory()
	metal.SetWeightCacheGB(0)
	t.Cleanup(func() { metal.SetWeightCacheGB(float64(limit) / 1e9) })
	model, err := NewBatchedMetalFromGGUF(raw, 1, 8192, WithMetalKVPoolTokens(8192))
	if err != nil {
		t.Fatal(err)
	}
	scheduler, err := NewBatchScheduler(model, BatchSchedulerConfig{PrefillBatch: 512, TokenBudget: 512})
	if err != nil {
		model.Close()
		t.Fatal(err)
	}
	defer scheduler.Close()
	for _, length := range []int{96, 600, 601, 609, 1024} {
		t.Run(fmt.Sprint(length), func(t *testing.T) {
			prompt := make([]int, length)
			for i := range prompt {
				prompt[i] = 1 + (i*19+7)%21100
			}
			sampler := &prefixProbeSampler{}
			stream, err := scheduler.Submit(t.Context(), BatchRequest{Prompt: prompt, MaxNew: 8, Sampler: sampler})
			if err != nil {
				t.Fatal(err)
			}
			for range 8 {
				if _, err := stream.Next(t.Context()); err != nil {
					t.Fatal(err)
				}
			}
			if _, err := stream.Next(t.Context()); err != io.EOF {
				t.Fatalf("generation finished with %v", err)
			}
			if len(sampler.logits) == 0 {
				t.Fatal("missing logits")
			}
			for i, x := range sampler.logits {
				if math.IsNaN(x) || math.IsInf(x, 0) {
					t.Fatalf("nonfinite logit %d: %g", i, x)
				}
			}
		})
	}
}

// A generated continuation can extend the reusable KV past a page boundary.
// The next 512-row pass must stay finite when it starts at position 99.
func TestDeepSeekMetalUnalignedCachedPrefill(t *testing.T) {
	raw, prompts := deepSeekPrefillFixtures(t)
	d, err := NewBatchedMetalFromGGUF(raw, 1, 8192, WithMetalKVPoolTokens(8192))
	if err != nil {
		t.Fatal(err)
	}
	scheduler, err := NewBatchScheduler(d, BatchSchedulerConfig{ReusePrompt: true, PrefillBatch: 512, TokenBudget: 512, Speculative: SpeculativeOff})
	if err != nil {
		d.Close()
		t.Fatal(err)
	}
	defer scheduler.Close()
	prompt := slices.Clone(prompts[6144][:612])
	warm, err := scheduler.Submit(t.Context(), BatchRequest{Prompt: prompt[:96], MaxNew: 4})
	if err != nil {
		t.Fatal(err)
	}
	for i := range 4 {
		token, err := warm.Next(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		if i < 3 {
			prompt[96+i] = token
		}
	}
	if _, err := warm.Next(t.Context()); err != io.EOF {
		t.Fatalf("warmup ended with %v", err)
	}
	sampler := &prefixProbeSampler{}
	stream, err := scheduler.Submit(t.Context(), BatchRequest{Prompt: prompt, MaxNew: 1, Sampler: sampler})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := stream.Next(t.Context()); err != nil {
		t.Fatal(err)
	}
	if _, err := stream.Next(t.Context()); err != io.EOF {
		t.Fatalf("append ended with %v", err)
	}
	if stream.CachedPromptTokens() != 99 || len(sampler.logits) != 102400 {
		t.Fatalf("cached %d rows, read %d logits", stream.CachedPromptTokens(), len(sampler.logits))
	}
	for i, x := range sampler.logits {
		if math.IsNaN(x) || math.IsInf(x, 0) {
			t.Fatalf("nonfinite logit %d: %g", i, x)
		}
	}
}

// Exercise the direct decoder, which owns its recorder and compact KV cache.
func TestDeepSeekRaggedFreshPrefill(t *testing.T) {
	raw, prompts := deepSeekPrefillFixtures(t)
	d, err := NewMetalFromGGUF(raw, 8192)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	ids := prompts[6144]
	out := make([]float32, d.Vocab())
	for _, rows := range []int{33, 96, 111, 127, 128, 129, 255, 511} {
		t.Run(fmt.Sprint(rows), func(t *testing.T) {
			if err := d.StepNLastInto(ids[:rows], 0, out); err != nil {
				t.Fatal(err)
			}
			for step := range 3 {
				if step > 0 {
					pos := rows + step - 1
					if err := d.StepInto(ids[pos], pos, out); err != nil {
						t.Fatal(err)
					}
				}
				for i, x := range out {
					if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
						t.Fatalf("step %d, logit %d = %g", step, i, x)
					}
				}
			}
		})
	}
}

func deepSeekPrefillFixtures(b testing.TB) (*gguf.RawFileHandle, map[int][]int) {
	b.Helper()
	path := os.Getenv("GOAI_BENCH_DEEPSEEK_GGUF")
	if path == "" || metal.DeviceName() != "Apple M2 Pro" {
		b.Skip("requires M2 Pro and GOAI_BENCH_DEEPSEEK_GGUF")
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
	var text strings.Builder
	for i := 0; i < 650; i++ {
		fmt.Fprintf(&text, "Report %d. A public library shares books between local branches and runs free training sessions. The board is comparing ways to improve access without increasing fixed costs.\n", i)
	}
	bos, ok := raw.Metadata["tokenizer.ggml.bos_token_id"].(uint32)
	if !ok {
		b.Fatal("missing beginning-of-sequence token")
	}
	report := append([]int{int(bos)}, tokenizer.Encode(text.String())...)
	request := tokenizer.Encode("\nWrite an original essay of at least 900 words comparing the options discussed in this report. Provide concrete examples.\n")
	if len(report) < 6144 || len(request) >= 64 {
		b.Fatal("unexpected report length")
	}
	prompts := make(map[int][]int)
	for _, n := range []int{64, 512, 2048, 6144} {
		prompts[n] = append(slices.Clone(report[:n-len(request)]), request...)
	}
	return raw, prompts
}

// BenchmarkDeepSeekMetalPausedStream times a fresh request while another
// client leaves its output unread. Both sequences share one paged decoder.
func BenchmarkDeepSeekMetalPausedStream(b *testing.B) {
	raw, prompts := deepSeekPrefillFixtures(b)
	model, err := NewBatchedMetalFromGGUF(raw, 2, 2056, WithMetalKVPoolTokens(2*2056))
	if err != nil {
		b.Fatal(err)
	}
	scheduler, err := NewBatchScheduler(model, BatchSchedulerConfig{
		TokenBudget: 512, PrefillBatch: 512, PrefillChunk: 32, Speculative: SpeculativeOff,
	})
	if err != nil {
		model.Close()
		b.Fatal(err)
	}
	defer scheduler.Close()
	paused, err := scheduler.Submit(b.Context(), BatchRequest{Prompt: prompts[64], MaxNew: 8, DisableSpeculation: true})
	if err != nil {
		b.Fatal(err)
	}
	if _, err := paused.Next(b.Context()); err != nil {
		b.Fatal(err)
	}
	firstToken := func(b *testing.B, n int) {
		stream, err := scheduler.Submit(b.Context(), BatchRequest{Prompt: prompts[n], MaxNew: 1})
		if err != nil {
			b.Fatal(err)
		}
		if _, err := stream.Next(b.Context()); err != nil {
			b.Fatal(err)
		}
	}
	firstToken(b, 512)
	if len(paused.tokens) != cap(paused.tokens) {
		b.Fatal("paused stream did not fill its output buffer")
	}
	for _, rows := range []int{512, 2048} {
		b.Run(fmt.Sprint(rows), func(b *testing.B) {
			for b.Loop() {
				firstToken(b, rows)
			}
		})
	}
}

func TestDeepSeekMetalDirectPrefillTail(t *testing.T) {
	raw, prompts := deepSeekPrefillFixtures(t)
	ids := prompts[6144]
	d, err := NewMetalFromGGUF(raw, 4096)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	d.SetFastCachedAttention(true)
	const split = 2048
	got, want := make([]float32, d.v), make([]float32, d.v)
	// Explicit cache-only prefill followed by a single sampling row.
	if err := d.prefillCache(ids[:split]); err != nil {
		t.Fatal(err)
	}
	if err := d.StepInto(ids[split], split, want); err != nil {
		t.Fatal(err)
	}
	if err := d.StepNLastInto(ids[:split+1], 0, got); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, want) {
		t.Fatal("direct prompt logits differ from the explicit split")
	}
	// The cache-only entry point also has to populate the final layer's tail.
	if err := d.StepInto(ids[split+1], split+1, want); err != nil {
		t.Fatal(err)
	}
	if err := d.prefillCache(ids[:split+1]); err != nil {
		t.Fatal(err)
	}
	if err := d.StepInto(ids[split+1], split+1, got); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, want) {
		t.Fatal("continuation logits differ after cache-only prefill")
	}
	if d.fullScratch.rows > split {
		t.Fatalf("allocated scratch for %d rows", d.fullScratch.rows)
	}
}

// Compare a long append ending in a sampling row with an explicit
// cache-only tile followed by decode, using the same trained prefix.
func TestDeepSeekMetalLongDirectAppend(t *testing.T) {
	raw, prompts := deepSeekPrefillFixtures(t)
	const prefix, width = 32768, 2048
	d, err := NewMetalFromGGUF(raw, prefix+width+2)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	d.SetFastCachedAttention(true)
	ids := prompts[6144]
	seed := slices.Repeat(ids, (prefix+len(ids)-1)/len(ids))[:prefix]
	if err := d.prefillCache(seed); err != nil {
		t.Fatal(err)
	}
	want, got := make([]float32, d.v), make([]float32, d.v)
	for _, rows := range []int{1024, width} {
		if err := d.runPrefillChunk(ids[:rows], prefix, true, true, prefillResult{}); err != nil {
			t.Fatal(err)
		}
		if err := d.StepInto(ids[rows], prefix+rows, want); err != nil {
			t.Fatal(err)
		}
		if err := d.StepNLastInto(ids[:rows+1], prefix, got); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(got, want) {
			t.Fatalf("%d-row tile changed the sampling row", rows)
		}
	}
	if d.fullScratch.rows > width {
		t.Fatalf("allocated scratch for %d rows", d.fullScratch.rows)
	}
}

// BenchmarkDeepSeekMetalDirectFastAppend excludes creation of the prefix
// and includes prompt execution and the final vocabulary download.
func BenchmarkDeepSeekMetalDirectFastAppend(b *testing.B) {
	raw, prompts := deepSeekPrefillFixtures(b)
	const prefix = 32768
	d, err := NewMetalFromGGUF(raw, prefix+2048)
	if err != nil {
		b.Fatal(err)
	}
	defer d.Release()
	d.SetFastCachedAttention(true)
	ids := prompts[6144]
	seed := slices.Repeat(ids, (prefix+len(ids)-1)/len(ids))[:prefix]
	if err := d.prefillCache(seed); err != nil {
		b.Fatal(err)
	}
	out := make([]float32, d.v)
	for _, n := range []int{1024, 2048} {
		b.Run(strconv.Itoa(n), func(b *testing.B) {
			for b.Loop() {
				if err := d.StepNLastInto(ids[:n], prefix, out); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(float64(n)*float64(b.N)/b.Elapsed().Seconds(), "tokens/s")
		})
	}
}

// Exercise a ragged continuation that produced nonfinite scores in an
// unpartitioned pass. Check every row and the resident greedy verifier.
func TestDeepSeekMetalFullPrefillRows(t *testing.T) {
	raw, prompts := deepSeekPrefillFixtures(t)
	const pos, count = 4096, 4094
	d, err := NewMetalFromGGUF(raw, pos+count+4)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	d.SetFastCachedAttention(true)
	ids := slices.Repeat(prompts[6144], 2)
	if err := d.StepNLastInto(ids[:pos], 0, make([]float32, d.v)); err != nil {
		t.Fatal(err)
	}
	tokens := ids[pos : pos+count]
	guarded := make([]float32, count*d.v+2)
	guarded[0], guarded[len(guarded)-1] = -12345, 6789
	all := guarded[1 : len(guarded)-1]
	for i := range all {
		all[i] = float32(math.NaN())
	}
	if err := d.StepNInto(tokens, pos, all); err != nil {
		t.Fatal(err)
	}
	if guarded[0] != -12345 || guarded[len(guarded)-1] != 6789 {
		t.Fatal("overwrote output guard")
	}
	want := make([]int32, count)
	for row := range count {
		scores := all[row*d.v : (row+1)*d.v]
		best := 0
		for i, v := range scores {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("row %d contains a nonfinite logit", row)
			}
			if v > scores[best] {
				best = i
			}
		}
		want[row] = int32(best)
	}
	last := make([]float32, d.v)
	if err := d.StepNLastInto(tokens, pos, last); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(last, all[(count-1)*d.v:]) {
		t.Fatal("final vocabulary differs between scoring APIs")
	}
	indices := make([]int32, count)
	if ok, err := d.stepGreedyWindow(tokens, pos, indices); !ok || err != nil {
		t.Fatalf("resident verification used=%t: %v", ok, err)
	}
	if !slices.Equal(indices, want) {
		t.Fatal("resident greedy rows differ from full scores")
	}
	if d.fullLogits.n > mlaDirectPrefillRows*d.v || d.fullScratch.rows > mlaDirectPrefillRows {
		t.Fatal("scoring retained more than one wide tile of scratch")
	}
}

// A single F32 device buffer cannot hold every vocabulary row for this
// prompt. Cross the limit and finish with a ragged physical batch.
func TestDeepSeekMetalExactFullPrefillRows(t *testing.T) {
	raw, prompts := deepSeekPrefillFixtures(t)
	ids := prompts[6144]
	prompt := ids[:len(ids)-1]
	d, err := NewMetalFromGGUF(raw, len(ids))
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	all, err := d.StepN(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	for i, score := range all {
		if math.IsNaN(float64(score)) || math.IsInf(float64(score), 0) {
			t.Fatalf("nonfinite score at row %d", i/d.v)
		}
	}
	next, err := d.Step(ids[len(prompt)], len(prompt))
	if err != nil {
		t.Fatal(err)
	}
	tile := make([]float32, mlaDirectPrefillRows*d.v)
	for pos := 0; pos < len(prompt); pos += mlaDirectPrefillRows {
		end := min(pos+mlaDirectPrefillRows, len(prompt))
		dst := tile[:(end-pos)*d.v]
		if err := d.StepNInto(prompt[pos:end], pos, dst); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(dst, all[pos*d.v:end*d.v]) {
			t.Fatalf("vocabulary differs at positions [%d, %d)", pos, end)
		}
	}
	if err := d.StepInto(ids[len(prompt)], len(prompt), tile[:d.v]); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(next, tile[:d.v]) {
		t.Fatal("continuation differs after chunked prefill")
	}
}

// BenchmarkDeepSeekMetalFullPrefill times a complete vocabulary per prompt
// token, including the host download into reusable caller storage.
func BenchmarkDeepSeekMetalFullPrefill(b *testing.B) {
	benchmarkDeepSeekMetalFullPrefill(b, true)
}

func BenchmarkDeepSeekMetalExactFullPrefill(b *testing.B) {
	benchmarkDeepSeekMetalFullPrefill(b, false)
}

func benchmarkDeepSeekMetalFullPrefill(b *testing.B, fast bool) {
	raw, prompts := deepSeekPrefillFixtures(b)
	for _, n := range []int{4096, 6144} {
		b.Run(strconv.Itoa(n), func(b *testing.B) {
			d, err := NewMetalFromGGUF(raw, n+1)
			if err != nil {
				b.Fatal(err)
			}
			defer d.Release()
			d.SetFastCachedAttention(fast)
			ids := prompts[6144][:n]
			out := make([]float32, n*d.v)
			if err := d.StepNLastInto(ids[:96], 0, out[:d.v]); err != nil {
				b.Fatal(err)
			}
			for b.Loop() {
				if err := d.StepNInto(ids, 0, out); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(float64(n)*float64(b.N)/b.Elapsed().Seconds(), "tokens/s")
		})
	}
}

// Each physical pass must expose the same normalized activations as a hidden-only forward.
func TestDeepSeekMetalHiddenRowsAcrossTiles(t *testing.T) {
	raw, prompts := deepSeekPrefillFixtures(t)
	for _, tc := range []struct {
		name    string
		rows    int
		fast    bool
		options []MetalGGUFOption
	}{
		{"compact", 2049, false, nil},
		{"compact-fast", 64, true, nil},
		{"reconstructed", 3072, false, []MetalGGUFOption{WithFullF16MetalGGUFKV()}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d, err := NewMetalFromGGUF(raw, tc.rows+1, tc.options...)
			if err != nil {
				t.Fatal(err)
			}
			defer d.Release()
			d.SetFastCachedAttention(tc.fast)
			ids := prompts[6144][:tc.rows]
			scores, h, err := d.StepNHidden(ids, 0)
			if err != nil {
				t.Fatal(err)
			}
			for pos := 0; pos < len(ids); {
				n := d.prefillChunkRows(pos, len(ids)-pos)
				want := make([]float32, n*d.d)
				if err := d.runPrefillChunk(ids[pos:pos+n], pos, false, false, prefillResult{hidden: want}); err != nil {
					t.Fatal(err)
				}
				for j := 0; j < n; j++ {
					if !slices.Equal(h[(pos+j)*d.d:(pos+j+1)*d.d], want[j*d.d:(j+1)*d.d]) {
						t.Fatalf("hidden row %d differs from normalized residual", pos+j)
					}
				}
				out := make([]float32, n*d.v)
				if err := d.StepNInto(ids[pos:pos+n], pos, out); err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(out, scores[pos*d.v:(pos+n)*d.v]) {
					t.Fatalf("vocabulary differs at %d", pos)
				}
				pos += n
			}
			if d.fullScratch.rows > mlaDirectPrefillRows {
				t.Fatalf("allocated %d scratch rows", d.fullScratch.rows)
			}
		})
	}
}

// Compare a real shared-prefix hit with an independent cache-disabled
// forward after consuming the same continuation token.
func TestDeepSeekMetalPrefixForkScores(t *testing.T) {
	raw, prompts := deepSeekPrefillFixtures(t)
	for _, tc := range []struct {
		name string
		opts []MetalGGUFOption
	}{
		{"compact", nil}, {"reconstructed-f16", []MetalGGUFOption{WithFullF16MetalGGUFKV()}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			d, err := NewMetalFromGGUF(raw, 8192, append(tc.opts, WithDeepSeekPrefixCache())...)
			if err != nil {
				t.Fatal(err)
			}
			defer d.Release()
			first := prompts[6144]
			second := append(slices.Clone(first[:4200]), first[723:2667]...)
			out := make([]float32, d.v)
			if err := d.StepNLastInto(first, 0, out); err != nil {
				t.Fatal(err)
			}
			if rows := d.mlaPrefix.match(d, second, false); rows != 4096 {
				t.Fatalf("eligible prefix %d, want 4096", rows)
			}
			if err := d.StepNLastInto(second, 0, out); err != nil {
				t.Fatal(err)
			}
			next, err := d.Step(17, len(second))
			if err != nil {
				t.Fatal(err)
			}
			want := make([]float32, d.v)
			if err := d.runPrefill(second, 0, true, false, want); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(out, want) {
				t.Fatal("fork and cold prompt vocabularies differ")
			}
			if err := d.StepInto(17, len(second), want); err != nil {
				t.Fatal(err)
			}
			if !slices.Equal(next, want) {
				t.Fatal("fork and cold continuation vocabularies differ")
			}
		})
	}
}

// BenchmarkDeepSeekMetalPrefixFork alternates documents with 4,200 common
// input tokens and measures four generated tokens per call.
func BenchmarkDeepSeekMetalPrefixFork(b *testing.B) {
	benchmarkDeepSeekMetalPrefixFork(b, nil)
}

// BenchmarkDeepSeekMetalReconstructedPrefixFork times the same document fork
// with per-head binary16 keys and values.
func BenchmarkDeepSeekMetalReconstructedPrefixFork(b *testing.B) {
	benchmarkDeepSeekMetalPrefixFork(b, []MetalGGUFOption{WithFullF16MetalGGUFKV()})
}

func benchmarkDeepSeekMetalPrefixFork(b *testing.B, layout []MetalGGUFOption) {
	b.Helper()
	raw, prompts := deepSeekPrefillFixtures(b)
	first := prompts[6144]
	second := append(slices.Clone(first[:4200]), first[723:723+len(first)-4200]...)
	for _, reuse := range []bool{false, true} {
		b.Run(fmt.Sprintf("reuse=%t", reuse), func(b *testing.B) {
			opts := slices.Clone(layout)
			if reuse {
				opts = append(opts, WithDeepSeekPrefixCache())
			}
			d, err := NewMetalFromGGUF(raw, 8192, opts...)
			if err != nil {
				b.Fatal(err)
			}
			defer d.Release()
			next, other := first, second
			if _, err := d.Generate(other, 4, nlp.Greedy()); err != nil {
				b.Fatal(err)
			}
			for b.Loop() {
				if _, err := d.Generate(next, 4, nlp.Greedy()); err != nil {
					b.Fatal(err)
				}
				next, other = other, next
			}
		})
	}
}

// BenchmarkDeepSeekMetalLookupPrefix times a four-token speculative
// completion on a repeated 6,144-token document, through verification.
func BenchmarkDeepSeekMetalLookupPrefix(b *testing.B) {
	raw, prompts := deepSeekPrefillFixtures(b)
	prompt := prompts[6144]
	for _, reuse := range []bool{false, true} {
		b.Run(fmt.Sprintf("reuse=%t", reuse), func(b *testing.B) {
			var opts []MetalGGUFOption
			if reuse {
				opts = append(opts, WithDeepSeekPrefixCache())
			}
			d, err := NewMetalFromGGUF(raw, 8192, opts...)
			if err != nil {
				b.Fatal(err)
			}
			defer d.Release()
			generate := func() {
				if _, _, err := PromptLookupGenerate(d, prompt, 4, 3, 4, nlp.Greedy(), 7); err != nil {
					b.Fatal(err)
				}
			}
			generate()
			for b.Loop() {
				generate()
			}
		})
	}
}

// BenchmarkDeepSeekMetalDirectFastPrefill submits the full prompt through the
// public single-sequence API and includes the final vocabulary download.
func BenchmarkDeepSeekMetalDirectFastPrefill(b *testing.B) {
	raw, prompts := deepSeekPrefillFixtures(b)
	for _, n := range []int{6144, 12288} {
		b.Run(strconv.Itoa(n), func(b *testing.B) {
			d, err := NewMetalFromGGUF(raw, n+1)
			if err != nil {
				b.Fatal(err)
			}
			defer d.Release()
			d.SetFastCachedAttention(true)
			out := make([]float32, d.v)
			prompt := slices.Repeat(prompts[6144], n/6144)
			if err := d.StepNLastInto(prompt[:96], 0, out); err != nil {
				b.Fatal(err)
			}
			for b.Loop() {
				if err := d.StepNLastInto(prompt, 0, out); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(float64(n)*float64(b.N)/b.Elapsed().Seconds(), "tokens/s")
		})
	}
}

// BenchmarkDeepSeekMetalF16Request times the same fresh prompt and fixed
// continuation in each KV layout. All milestones include prefill.
func BenchmarkDeepSeekMetalF16Request(b *testing.B) {
	raw, prompts := deepSeekPrefillFixtures(b)
	prompt, continuation := prompts[6144], prompts[512][:384]
	for _, tc := range []struct {
		name    string
		options []MetalGGUFOption
	}{
		{name: "compact"},
		{name: "reconstructed", options: []MetalGGUFOption{WithFullF16MetalGGUFKV()}},
	} {
		b.Run(tc.name, func(b *testing.B) {
			d, err := NewMetalFromGGUF(raw, 8192, tc.options...)
			if err != nil {
				b.Fatal(err)
			}
			defer d.Release()
			out := make([]float32, d.v)
			if err := d.StepNLastInto(prompt[:96], 0, out); err != nil {
				b.Fatal(err)
			}
			var elapsed [4]time.Duration
			for b.Loop() {
				start := time.Now()
				for pos := 0; pos < len(prompt); pos += 512 {
					if err := d.StepNLastInto(prompt[pos:pos+512], pos, out); err != nil {
						b.Fatal(err)
					}
				}
				elapsed[0] += time.Since(start)
				for i, token := range continuation {
					if err := d.StepInto(token, len(prompt)+i, out); err != nil {
						b.Fatal(err)
					}
					if (i+1)%128 == 0 {
						elapsed[(i+1)/128] += time.Since(start)
					}
				}
			}
			for i, label := range []string{"s/prefill", "s/128steps", "s/256steps", "s/384steps"} {
				b.ReportMetric(elapsed[i].Seconds()/float64(b.N), label)
			}
			for _, value := range out {
				if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
					b.Fatal("nonfinite continuation logits")
				}
			}
		})
	}
}

// BenchmarkDeepSeekMetalReconstructedPrefill measures a fresh prompt through
// the final vocabulary logits with the public float32 reconstructed cache.
func BenchmarkDeepSeekMetalReconstructedPrefill(b *testing.B) {
	benchmarkDeepSeekReconstructedPrefill(b, WithFullMetalGGUFKV())
}

// BenchmarkDeepSeekMetalReconstructedF16Prefill measures the same fresh prompts with binary16 K/V.
func BenchmarkDeepSeekMetalReconstructedF16Prefill(b *testing.B) {
	benchmarkDeepSeekReconstructedPrefill(b, WithFullF16MetalGGUFKV())
}

func benchmarkDeepSeekReconstructedPrefill(b *testing.B, cache MetalGGUFOption) {
	b.Helper()
	raw, prompts := deepSeekPrefillFixtures(b)
	d, err := NewMetalFromGGUF(raw, 6208, cache)
	if err != nil {
		b.Fatal(err)
	}
	defer d.Release()
	out := make([]float32, d.Vocab())
	if err := d.StepNLastInto(prompts[512], 0, out); err != nil {
		b.Fatal(err)
	}
	for _, n := range []int{64, 512, 2048, 6144} {
		b.Run(fmt.Sprintf("rows%d", n), func(b *testing.B) {
			for b.Loop() {
				for pos := 0; pos < n; pos += 512 {
					if err := d.StepNLastInto(prompts[n][pos:min(pos+512, n)], pos, out); err != nil {
						b.Fatal(err)
					}
				}
			}
			b.ReportMetric(float64(n)*float64(b.N)/b.Elapsed().Seconds(), "tokens/s")
			for _, value := range out {
				if math.IsNaN(float64(value)) || math.IsInf(float64(value), 0) {
					b.Fatal("nonfinite prompt logits")
				}
			}
		})
	}
}

// BenchmarkDeepSeekMetalReconstructedAppend times a short append to a
// populated reconstructed cache, including retrieval of the final logits.
func BenchmarkDeepSeekMetalReconstructedAppend(b *testing.B) {
	benchmarkDeepSeekMetalAppend(b, WithFullMetalGGUFKV(), 6400,
		[]int{512, 1024, 2048, 6144}, []int{8, 16, 31, 32, 33, 48, 63, 64})
}

// BenchmarkDeepSeekMetalReconstructedF16Append measures the short-query kernel against a populated cache.
func BenchmarkDeepSeekMetalReconstructedF16Append(b *testing.B) {
	benchmarkDeepSeekMetalAppend(b, WithFullF16MetalGGUFKV(), 25088,
		[]int{512, 1024, 6144, 24576}, []int{1, 2, 7, 8, 9, 32, 512})
}

// BenchmarkDeepSeekMetalFloatLatentAppend exercises both sides of the
// score-workspace boundaries with a trained compact float32 cache.
func BenchmarkDeepSeekMetalFloatLatentAppend(b *testing.B) {
	benchmarkDeepSeekMetalAppend(b, WithFloatLatentMetalGGUFKV(), 38912,
		[]int{0, 512, 6144, 16352, 16384, 32760, 32761, 37442, 37443}, []int{6, 7, 8, 9, 31, 32, 33, 64})
}

func benchmarkDeepSeekMetalAppend(b *testing.B, opt MetalGGUFOption, limit int, prefixes, widths []int) {
	b.Helper()
	raw, prompts := deepSeekPrefillFixtures(b)
	d, err := NewMetalFromGGUF(raw, limit, opt)
	if err != nil {
		b.Fatal(err)
	}
	defer d.Release()
	report := prompts[6144]
	prefixIDs := slices.Repeat(report, (slices.Max(prefixes)+len(report)-1)/len(report))
	out := make([]float32, d.Vocab())
	pos := 0
	for _, prefix := range prefixes {
		b.Run(fmt.Sprintf("prefix%d", prefix), func(b *testing.B) {
			for pos < prefix {
				end := min(pos+512, prefix)
				if err := d.StepNLastInto(prefixIDs[pos:end], pos, out); err != nil {
					b.Fatal(err)
				}
				pos = end
			}
			for _, rows := range widths {
				b.Run(fmt.Sprintf("rows%d", rows), func(b *testing.B) {
					appendPrompt := func() {
						if err := d.StepNLastInto(report[:rows], prefix, out); err != nil {
							b.Fatal(err)
						}
					}
					appendPrompt()
					for b.Loop() {
						appendPrompt()
					}
				})
			}
		})
	}
}

// BenchmarkDeepSeekMetalLongPrefill times a prompt append to a populated
// compact cache. Prefix construction and warmup stay outside each timed call.
func BenchmarkDeepSeekMetalLongPrefill(b *testing.B) {
	raw, prompts := deepSeekPrefillFixtures(b)
	report := prompts[6144]
	ids := make([]int, 49152+512)
	for i := range ids {
		ids[i] = report[i%len(report)]
	}
	d, err := NewMetalFromGGUF(raw, len(ids))
	if err != nil {
		b.Fatal(err)
	}
	defer d.Release()
	if !d.mlaCompact || d.h != 16 || d.kvLoRA != 512 || d.qkRope != 64 || d.kvStorage != kvF16 {
		b.Fatal("benchmark requires the DeepSeek-V2-Lite compact F16 cache")
	}
	if text, ok := os.LookupEnv("GOAI_BENCH_MLA_SCORE_MIB"); ok {
		mib, err := strconv.Atoi(text)
		if err != nil || mib < 0 || mib > 128 {
			b.Fatal("GOAI_BENCH_MLA_SCORE_MIB must be between 0 and 128")
		}
		d.mlaScoreBytes = min(d.mlaScoreBytes, int64(mib)<<20)
	}
	d.SetFastCachedAttention(os.Getenv("GOAI_BENCH_FAST_CACHED_ATTENTION") == "1")
	out := make([]float32, d.Vocab())
	pos := 0
	for _, prefix := range []int{16384, 24064, 32256, 32768, 49152} {
		b.Run(fmt.Sprintf("prefix%d", prefix), func(b *testing.B) {
			for pos < prefix {
				end := min(prefix, pos+512)
				if err := d.StepNLastInto(ids[pos:end], pos, out); err != nil {
					b.Fatal(err)
				}
				pos = end
			}
			for _, rows := range []int{32, 128, 511, 512} {
				b.Run(fmt.Sprintf("rows%d", rows), func(b *testing.B) {
					appendPrompt := func() {
						if err := d.StepNLastInto(ids[prefix:prefix+rows], prefix, out); err != nil {
							b.Fatal(err)
						}
					}
					appendPrompt()
					for b.Loop() {
						appendPrompt()
					}
					b.ReportMetric(float64(rows)*float64(b.N)/b.Elapsed().Seconds(), "tokens/s")
					for _, v := range out {
						if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
							b.Fatal("nonfinite prompt logits")
						}
					}
				})
			}
		})
	}
}

func checkDeepSeekPromptReuse(t *testing.T, raw *gguf.RawFileHandle, cold *Decoder, options []MetalGGUFOption) {
	t.Helper()
	cached, err := NewMetalFromGGUF(raw, 16, append(slices.Clone(options), WithDeepSeekPrefixCache())...)
	if err != nil {
		t.Fatal(err)
	}
	defer cached.Release()
	prompt := []int{3, 5, 7, 9, 2, 12}
	want, err := cold.StepNLast(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	input := slices.Clone(prompt)
	got, err := cached.StepNLast(input, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, want) {
		t.Fatal("cold prefill logits differ")
	}
	got[0]++
	input[0]++
	check := func(hit int) {
		t.Helper()
		got := make([]float32, cached.v)
		n, err := cached.prefillMLAPrefix(prompt, got, false)
		if err != nil {
			t.Fatal(err)
		}
		if n != hit || !slices.Equal(got, want) {
			t.Fatalf("reused %d rows, want %d; logits equal %t", n, hit, slices.Equal(got, want))
		}
	}
	check(len(prompt))
	wantIDs, err := cold.Generate(prompt, 3, nlp.Greedy())
	if err != nil {
		t.Fatal(err)
	}
	gotIDs, err := cached.Generate(prompt, 3, nlp.Greedy())
	if err != nil || !slices.Equal(gotIDs, wantIDs) {
		t.Fatalf("cached generation %v, want %v: %v", gotIDs, wantIDs, err)
	}
	check(len(prompt))
	if err := cached.StepNLastInto([]int{-1}, 0, got); err == nil {
		t.Fatal("invalid input accepted")
	}
	check(len(prompt))
	if _, err := cached.Step(11, 2); err != nil {
		t.Fatal(err)
	}
	check(0)
	if _, err := cached.StepN([]int{6, 4}, 1); err != nil {
		t.Fatal(err)
	}
	check(0)
	cached.SetFastCachedAttention(true)
	defer cold.SetFastCachedAttention(cold.fastCachedAttention)
	cold.SetFastCachedAttention(true)
	want, err = cold.StepNLast(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	check(0)
	check(len(prompt))
	if metal.RecorderProfilingAvailable() {
		if _, _, err := cached.ProfileMetalStepN(prompt, 0, 2048); err != nil {
			t.Fatal(err)
		}
		check(0)
	}
	out := make([]float32, cached.v)
	if err := cached.StepNLastInto(prompt, 0, out); err != nil || !slices.Equal(out, want) {
		t.Fatalf("last-row restore: %v", err)
	}
	want, err = cold.Step(8, len(prompt))
	if err != nil {
		t.Fatal(err)
	}
	got, err = cached.Step(8, len(prompt))
	if err != nil || !slices.Equal(got, want) {
		t.Fatalf("continuation after restore: %v", err)
	}
}

func checkDeepSeekSpeculativePrefix(t *testing.T, raw *gguf.RawFileHandle, cold *Decoder, options []MetalGGUFOption) {
	t.Helper()
	open := func() *Decoder {
		d, err := NewMetalFromGGUF(raw, 16, append(slices.Clone(options), WithDeepSeekPrefixCache())...)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(d.Release)
		return d
	}
	cached, draft := open(), open()
	prompt := []int{3, 5, 7, 9, 2, 12}
	// A KV-only exact hit has no saved vocabulary. A subsequent scored call
	// must compute it, including when host storage holds an older prompt.
	kv := func(want int) {
		t.Helper()
		n, err := cached.prefillMLAPrefix(prompt, nil, true)
		if err != nil || n != want || len(cached.mlaPrefix.logits) != 0 {
			t.Fatalf("KV prefill reused %d, want %d: %v", n, want, err)
		}
		if err := cold.prefillCache(prompt); err != nil {
			t.Fatal(err)
		}
		a, err := cached.Step(11, len(prompt))
		if err != nil {
			t.Fatal(err)
		}
		b, err := cold.Step(11, len(prompt))
		if err != nil || !slices.Equal(a, b) {
			t.Fatalf("continuation differs: %v", err)
		}
	}
	kv(0)
	kv(len(prompt))
	for _, token := range []int{8, 6} {
		a, err := cached.StepNLast(prompt, 0)
		if err != nil {
			t.Fatal(err)
		}
		b, err := cold.StepNLast(prompt, 0)
		if err != nil || !slices.Equal(a, b) {
			t.Fatalf("score after KV-only prefill differs: %v", err)
		}
		prompt[1] = token
		kv(0)
		kv(len(prompt))
	}
	if err := cached.prefillCache([]int{-1}); err == nil {
		t.Fatal("invalid KV-only prompt accepted")
	}
	kv(len(prompt))
	// Both sides of the draft/target API hold back the lead token.
	run := func() ([]int, nlp.SpecStats) {
		ids, stats, err := SpeculativeGenerate(cached, draft, prompt, 4, 3, nlp.Greedy(), 7)
		if err != nil {
			t.Fatal(err)
		}
		return ids, stats
	}
	a, stats := run()
	prefix := prompt[:len(prompt)-1]
	for _, d := range []*Decoder{cached, draft} {
		if len(d.mlaPrefix.logits) != 0 || d.mlaPrefix.match(d, prefix, true) != len(prefix) {
			t.Fatal("speculative decoder did not retain its KV-only prefix")
		}
	}
	b, again := run()
	if stats.Proposed == 0 || again != stats || !slices.Equal(a, b) {
		t.Fatalf("speculative repeat differs: %v/%v, %v/%v", a, b, stats, again)
	}
}
