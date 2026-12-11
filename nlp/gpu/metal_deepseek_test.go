//go:build darwin && cgo

package gpu

import (
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend"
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
				Dim: dim, Vocab: vocab, Ctx: 64, Layers: 1, Heads: heads, KVLoraRank: rank, QKNope: nope, QKRope: rope, VHead: value,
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
			reference, err := nlp.QuantDeepSeekV2FromMappedGGUF(raw)
			if err != nil {
				t.Fatal(err)
			}
			defer reference.Close()
			for _, tc := range []struct {
				name    string
				compact bool
				storage kvStorage
				open    func(*gguf.RawFileHandle, int) (*Decoder, error)
			}{
				{"Reconstructed", false, kvF32, NewQuantDeepSeekV2MetalFromGGUF},
				{"Latent", true, kvF32, NewQuantDeepSeekV2LatentMetalFromGGUF},
				{"LatentF16", true, kvF16, NewQuantDeepSeekV2F16LatentMetalFromGGUF},
			} {
				t.Run(tc.name, func(t *testing.T) {
					decoder, err := tc.open(raw, 16)
					if err != nil {
						t.Fatal(err)
					}
					defer decoder.Release()
					if decoder.maxLen != 16 || !decoder.residentMoE || decoder.blocks[0].moeBank == nil ||
						decoder.mappedEmbed == nil || decoder.table != nil {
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
