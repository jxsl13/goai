//go:build darwin && cgo

package gpu

import (
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func mappedLlamaFixture(t *testing.T) *gguf.RawFileHandle {
	t.Helper()
	return mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 128, Ctx: 96, Dim: 256, Heads: 4, KVHeads: 1,
		Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}, nil)
}

// mappedLlamaFixtureWith writes cfg as a Q4_K GGUF. format may override the
// quantization of individual 2-D tensors.
func mappedLlamaFixtureWith(t *testing.T, cfg nlp.LlamaConfig, format func(name string) gguf.QuantType) *gguf.RawFileHandle {
	t.Helper()
	base, err := nlp.NewLlama(cfg, 7)
	if err != nil {
		t.Fatal(err)
	}
	meta, tensors := nlp.LlamaToGGUF(base)
	return mappedQuantFixture(t, meta, tensors, format)
}

func mappedQuantFixture(t *testing.T, meta map[string]any, tensors map[string]*tensor.Tensor, format func(name string) gguf.QuantType) *gguf.RawFileHandle {
	t.Helper()
	formats := make(map[string]gguf.QuantType)
	for name, value := range tensors {
		if value.Ndim() == 2 {
			formats[name] = gguf.Q4_K
			if format != nil {
				formats[name] = format(name)
			}
		}
	}
	path := filepath.Join(t.TempDir(), "llama.gguf")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	writeErr := gguf.WriteQuantized(f, &gguf.File{Version: 3, Metadata: meta, Tensors: tensors}, formats)
	closeErr := f.Close()
	if writeErr != nil || closeErr != nil {
		t.Fatalf("write GGUF: %v, close: %v", writeErr, closeErr)
	}
	raw, err := gguf.OpenRaw(path)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { raw.Close() })
	return raw
}

func TestMappedQuantLlamaMetal(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	raw := mappedLlamaFixture(t)
	mapped, err := NewMetalFromGGUF(raw, 64)
	if err != nil {
		t.Fatal(err)
	}
	defer mapped.Release()
	if mapped.Ctx() != 64 || mapped.kvStorage != kvF16 || mapped.table != nil || mapped.mappedEmbed.Shape == nil {
		t.Fatal("expected a bounded binary16 cache and a compact embedding")
	}
	_, _, before := metal.WeightCacheStats()
	prompt := make([]int, 48)
	for i := range prompt {
		prompt[i] = 1 + (i*31)%127
	}
	got, err := mapped.StepNLast(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	next, err := mapped.Step(13, len(prompt))
	if err != nil {
		t.Fatal(err)
	}
	_, _, after := metal.WeightCacheStats()
	if before != after {
		t.Fatalf("mapped prefill added %.0f bytes of persistent expanded weights", after-before)
	}

	model, err := nlp.QuantLlamaFromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	mappedModel, err := nlp.QuantDenseFromMappedGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	defer mappedModel.Close()
	q := raw.Tensors["blk.0.attn_q.weight"]
	k := raw.Tensors["blk.0.attn_k.weight"]
	if mappedModel.TokEmb != nil || !mappedModel.Blocks[0].RotaryInterleaved ||
		&mappedModel.Blocks[0].Wq.Weight[0] != &q.Data[0] || &mappedModel.Blocks[0].Wk.Weight[0] != &k.Data[0] {
		t.Fatal("mapped model copied interleaved projection weights or its token table")
	}
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("CPU backend unavailable")
	}
	ctx := backend.NewContext().WithBackend(cpu)
	plain, err := model.Forward(ctx, prompt[:4])
	if err != nil {
		t.Fatal(err)
	}
	compact, err := mappedModel.Forward(ctx, prompt[:4])
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(plain.Storage().F32(), compact.Storage().F32()) {
		t.Fatal("mapped CPU logits differ after restoring split-half rotary order")
	}
	uploaded, err := NewQuantMetal(model)
	if err != nil {
		t.Fatal(err)
	}
	defer uploaded.Release()
	if uploaded.kvStorage != kvF16 {
		t.Fatal("uploaded decoder did not default to binary16 KV")
	}
	want, err := uploaded.StepNLast(prompt, 0)
	if err != nil {
		t.Fatal(err)
	}
	wantNext, err := uploaded.Step(13, len(prompt))
	if err != nil {
		t.Fatal(err)
	}
	for stage, logits := range [2]struct{ got, want []float32 }{{got, want}, {next, wantNext}} {
		for i, v := range logits.got {
			ref := float64(logits.want[i])
			if diff := math.Abs(float64(v) - ref); math.IsNaN(diff) || diff > 0.008*math.Max(1, math.Abs(ref)) {
				t.Fatalf("stage %d, logit %d: mapped %g, uploaded %g", stage, i, v, ref)
			}
		}
	}
}

func TestDenseGGUFDispatchPreparesPortableModel(t *testing.T) {
	raw := mappedLlamaFixture(t)
	want := &Decoder{}
	got, err := newDenseDecoderFromGGUF(raw, 24, "test", func(m *nlp.QuantLlama) (*Decoder, error) {
		if m.Config.Ctx != 24 || m.TokEmb == nil || m.Blocks[0].RotaryInterleaved {
			t.Fatal("dense GPU upload needs the requested capacity, decoded embeddings and split-half rotary weights")
		}
		return want, nil
	})
	if err != nil || got != want {
		t.Fatalf("portable dispatch: got %p, %v", got, err)
	}
}

func TestBatchedQuantLlamaMetal(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	raw := mappedLlamaFixture(t)
	batch, err := NewBatchedMetalFromGGUF(raw, 2, 64)
	if err != nil {
		t.Fatal(err)
	}
	defer batch.Close()
	a, b := batch.NewSequence(), batch.NewSequence()
	if a == nil || b == nil || batch.NewSequence() != nil {
		t.Fatal("invalid sequence admission")
	}
	refA, err := NewQuantMetalFromGGUF(raw, 64)
	if err != nil {
		t.Fatal(err)
	}
	defer refA.Release()
	refB, err := NewQuantMetalFromGGUF(raw, 64)
	if err != nil {
		t.Fatal(err)
	}
	defer refB.Release()

	if _, err := batch.Decode([]gpudecode.BatchSequence{a, a}, []int32{7, 9}); err == nil || a.Len() != 0 {
		t.Fatal("duplicate sequence changed the batch")
	}
	if _, err := batch.Decode([]gpudecode.BatchSequence{b}, []int32{7}); err != nil {
		t.Fatal(err)
	}
	if _, err := refB.Step(7, 0); err != nil {
		t.Fatal(err)
	}
	checkRows := func(logits gpudecode.BatchLogits, want [][]float32) []float32 {
		t.Helper()
		if logits.Rows() != len(want) || logits.Cols() != len(want[0]) {
			t.Fatalf("unexpected batch geometry %d×%d", logits.Rows(), logits.Cols())
		}
		got := make([]float32, logits.Rows()*logits.Cols())
		if err := logits.DownloadF32(got); err != nil {
			t.Fatal(err)
		}
		for row, ref := range want {
			for i, v := range ref {
				diff := math.Abs(float64(got[row*logits.Cols()+i] - v))
				if math.IsNaN(diff) || diff > 0.008*math.Max(1, math.Abs(float64(v))) {
					t.Fatalf("row %d, logit %d: batched %g, serial %g", row, i, got[row*logits.Cols()+i], v)
				}
			}
		}
		return got
	}
	bLogits, err := refB.Step(8, 1)
	if err != nil {
		t.Fatal(err)
	}
	aLogits, err := refA.Step(9, 0)
	if err != nil {
		t.Fatal(err)
	}
	logits, err := batch.Logits([]gpudecode.BatchSequence{b, a}, []int32{8, 9})
	if err != nil {
		t.Fatal(err)
	}
	defer logits.Free()
	saved := checkRows(logits, [][]float32{bLogits, aLogits})
	if a.Len() != 1 || b.Len() != 2 {
		t.Fatalf("incorrect ragged lengths %d/%d", a.Len(), b.Len())
	}
	received, err := batch.Decode([]gpudecode.BatchSequence{a, b}, []int32{10, 11})
	if err != nil || len(received) != 2 || a.Len() != 2 || b.Len() != 3 {
		t.Fatalf("decode after reorder: %v, %v", received, err)
	}
	a.Release()
	replacement := batch.NewSequence()
	if replacement == nil || replacement.Len() != 0 {
		t.Fatal("released Metal sequence slot was not recycled")
	}
	if _, err := batch.Decode([]gpudecode.BatchSequence{a}, []int32{17}); err == nil || replacement.Len() != 0 {
		t.Fatal("released handle was accepted")
	}
	batch.Close()
	again := make([]float32, len(saved))
	if err := logits.DownloadF32(again); err != nil || !slices.Equal(saved, again) {
		t.Fatalf("caller-owned logits changed across later calls: %v", err)
	}
}

func TestMappedLlamaDenseGGUFMetal(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("CPU backend unavailable")
	}
	ctx := backend.NewContext().WithBackend(cpu)
	for _, format := range []struct {
		name string
		typ  gguf.QuantType
	}{{"F16", gguf.F16}, {"F32", gguf.F32}} {
		t.Run(format.name, func(t *testing.T) {
			cfg := nlp.LlamaConfig{Vocab: 128, Ctx: 288, Dim: 256, Heads: 4, KVHeads: 1,
				Layers: 2, Hidden: 256, Eps: 1e-5, RopeBase: 10000}
			raw := mappedLlamaFixtureWith(t, cfg, func(name string) gguf.QuantType {
				// Exercise mixed storage with a full-width F32 head.
				if name == "output.weight" {
					return gguf.F32
				}
				return format.typ
			})
			weight, err := (metal.Backend{}).MapDecodeWeight(raw, "blk.0.attn_q.weight")
			if err != nil {
				t.Fatal(err)
			}
			weight.Close()

			const prompt = 256
			input := make([]int, prompt+1)
			for i := range input {
				input[i] = 1 + (i*31)%127
			}
			ref, err := nlp.QuantLlamaFromGGUF(raw.Metadata, raw.Tensors)
			if err != nil {
				t.Fatal(err)
			}
			defer ref.Close()
			logits, err := ref.Forward(ctx, input)
			if err != nil {
				t.Fatal(err)
			}
			want := logits.Storage().F32()
			gpu, err := NewQuantMetalFromGGUF(raw, cfg.Ctx)
			if err != nil {
				t.Fatal(err)
			}
			defer gpu.Release()
			prefill, err := gpu.StepNLast(input[:prompt], 0)
			if err != nil {
				t.Fatal(err)
			}
			decode, err := gpu.Step(input[prompt], prompt)
			if err != nil {
				t.Fatal(err)
			}
			for row, got := range [][]float32{prefill, decode} {
				for i, x := range got {
					ref := want[(prompt-1+row)*cfg.Vocab+i]
					if !(math.Abs(float64(x)-float64(ref)) <= 0.003*math.Max(1, math.Abs(float64(ref)))) {
						t.Fatalf("row %d logit %d: Metal=%g CPU=%g", prompt-1+row, i, x, ref)
					}
				}
			}
		})
	}
}

func TestMappedDecodeQKVAppendParity(t *testing.T) {
	if !strings.HasPrefix(metal.DeviceName(), "Apple M2") || !metal.RecorderProfilingAvailable() {
		t.Skip("requires M2 Metal profiling")
	}
	raw := mappedLlamaFixtureWith(t, nlp.LlamaConfig{Vocab: 128, Ctx: 64, Dim: 256, Heads: 4, KVHeads: 1,
		Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}, func(name string) gguf.QuantType {
		if strings.HasSuffix(name, "attn_v.weight") {
			return gguf.Q6_K
		}
		return gguf.Q4_K
	})
	d, err := NewQuantMetalFromGGUF(raw, 64)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	previous := metal.SetRoPEF16KVAppend(false)
	t.Cleanup(func() { metal.SetRoPEF16KVAppend(previous) })
	prompt := make([]int, 32)
	for i := range prompt {
		prompt[i] = 1 + (i*23)%127
	}
	run := func(fused bool) ([]float32, backend.RecorderProfile) {
		t.Helper()
		metal.SetRoPEF16KVAppend(fused)
		if _, err := d.StepNLast(prompt, 0); err != nil {
			t.Fatal(err)
		}
		logits, profile, err := d.ProfileMetalStep(9, len(prompt), 128)
		if err != nil {
			t.Fatal(err)
		}
		return logits, profile
	}
	want, split := run(false)
	got, fused := run(true)
	if !slices.Equal(got, want) {
		t.Fatal("fused mapped QKV and cache append changed logits")
	}
	combined := 0
	for _, event := range fused.Events {
		if event.Label == "qmatmul.decode.qkv_append" {
			combined++
		}
	}
	if combined != len(d.blocks) || len(split.Events)-len(fused.Events) != 4*len(d.blocks) ||
		fused.OmittedUnsupported != 0 || fused.OmittedOverflow != 0 {
		t.Fatalf("unexpected dispatch counts: split=%d fused=%d combined=%d", len(split.Events), len(fused.Events), combined)
	}
}

func TestMappedDenseMetalGGUF(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	hunyuanFixture := func(m *nlp.Llama) (map[string]any, map[string]*tensor.Tensor) {
		qwen, tensors := nlp.Qwen3ToGGUF(m)
		meta := make(map[string]any, len(qwen))
		for key, value := range qwen {
			if suffix, ok := strings.CutPrefix(key, "qwen3."); ok {
				key = "hunyuan-dense." + suffix
			}
			meta[key] = value
		}
		meta["general.architecture"] = "hunyuan-dense"
		return meta, tensors
	}
	for name, exporter := range map[string]func(*nlp.Llama) (map[string]any, map[string]*tensor.Tensor){
		"granite":       nlp.GraniteToGGUF,
		"hunyuan-dense": hunyuanFixture,
		"phi3":          nlp.Phi3ToGGUF,
		"qwen2":         nlp.Qwen2ToGGUF,
		"qwen3":         nlp.Qwen3ToGGUF,
		"qwen3-yarn":    nlp.Qwen3ToGGUF,
	} {
		t.Run(name, func(t *testing.T) {
			arch, yarn := strings.CutSuffix(name, "-yarn")
			if yarn && metal.DeviceName() != "Apple M2 Pro" {
				t.Skip("requires M2 Pro mapped prefill")
			}

			const headDim = 128
			cfg := nlp.LlamaConfig{Vocab: 128, Ctx: 64, Dim: 256, Heads: 2, KVHeads: 1,
				Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000}
			if arch == "granite" {
				cfg.EmbeddingMult, cfg.AttentionMult, cfg.ResidualMult, cfg.LogitsScale = 1.5, 0.3, 0.65, 2.5
			}
			m, err := nlp.NewLlama(cfg, 7)
			if err != nil {
				t.Fatal(err)
			}
			random := rand.New(rand.NewPCG(19, 53))
			matrix := func(rows, cols int) *tensor.Tensor {
				w := tensor.New(tensor.F64, tensor.Shape{rows, cols})
				for i := range w.Storage().F64() {
					w.Storage().F64()[i] = (random.Float64() - 0.5) * 0.07
				}
				return w
			}
			if arch == "qwen3" || arch == "hunyuan-dense" {
				// Qwen3-8B head count and width, with smaller embedding and FFN tables.
				if arch == "qwen3" {
					m.Config.Heads, m.Config.KVHeads = 32, 8
				}
				q, kv := m.Config.Heads*headDim, m.Config.KVHeads*headDim
				for _, layer := range m.Blocks {
					layer.Wq, layer.Wk, layer.Wv = matrix(cfg.Dim, q), matrix(cfg.Dim, kv), matrix(cfg.Dim, kv)
					layer.Wo = matrix(q, cfg.Dim)
					layer.QNorm = nn.NewRMSNorm(tensor.F64, headDim)
					layer.KNorm = nn.NewRMSNorm(tensor.F64, headDim)
					for i := range headDim {
						layer.QNorm.Gamma.Storage().F64()[i] = 0.5 + float64(i%13)/13
						layer.KNorm.Gamma.Storage().F64()[i] = 0.7 + float64(i%7)/7
					}
				}
			}
			if arch == "qwen2" {
				bias := func(n int) *tensor.Tensor {
					b := tensor.New(tensor.F64, tensor.Shape{n})
					for i := range n {
						b.Storage().F64()[i] = (random.Float64() - 0.5) * 0.2
					}
					return b
				}
				for _, layer := range m.Blocks {
					layer.Bq, layer.Bk, layer.Bv = bias(cfg.Dim), bias(headDim), bias(headDim)
				}
			}
			if yarn {
				// Cross the original context in every row of the ragged batch.
				m.Config.YaRN = &nlp.YaRNScaling{Factor: 4, OrigCtx: 16}
			}
			meta, tensors := exporter(m)
			raw := mappedQuantFixture(t, meta, tensors, func(name string) gguf.QuantType {
				if strings.HasSuffix(name, "attn_v.weight") {
					return gguf.Q6_K
				}
				return gguf.Q4_K
			})
			var cpu *nlp.QuantLlama
			if arch == "hunyuan-dense" {
				cpu, err = nlp.QuantDenseFromMappedGGUF(raw)
			} else {
				cpu, err = denseGPUDecoders[arch](raw.Metadata, raw.Tensors)
			}
			if err != nil {
				t.Fatal(err)
			}
			defer cpu.Close()
			serial, err := NewMetalFromGGUF(raw, cfg.Ctx)
			if err != nil {
				t.Fatal(err)
			}
			defer serial.Release()
			if serial.dk != headDim || serial.mappedEmbed.Shape == nil {
				t.Fatalf("Metal head dimension %d or missing compact embedding", serial.dk)
			}
			const rows = 33
			prompt := make([]int, rows)
			for i := range prompt {
				prompt[i] = (i*13 + 19) % cfg.Vocab
			}
			cpuLogits := func(tokens []int) []float32 {
				t.Helper()
				out, err := cpu.Forward(backend.NewContext(), tokens)
				if err != nil {
					t.Fatal(err)
				}
				return out.Storage().F32()[(len(tokens)-1)*cfg.Vocab:]
			}
			check := func(stage string, got, want []float32) {
				t.Helper()
				for i, v := range want {
					diff := math.Abs(float64(got[i]) - float64(v))
					if math.IsNaN(diff) || diff > 0.008*math.Max(1, math.Abs(float64(v))) {
						t.Fatalf("%s logit %d: Metal %g, CPU %g", stage, i, got[i], v)
					}
				}
			}
			prefilled, err := serial.StepNLast(prompt, 0)
			if err != nil {
				t.Fatal(err)
			}
			check("serial prefill", prefilled, cpuLogits(prompt))
			next, err := serial.Step(54, rows)
			if err != nil {
				t.Fatal(err)
			}
			check("serial decode", next, cpuLogits(append(slices.Clone(prompt), 54)))

			if arch == "hunyuan-dense" {
				for _, layer := range cpu.Blocks {
					if !layer.QKNormAfterRoPE {
						t.Fatal("missing Hunyuan post-rotary head normalization")
					}
					layer.QKNormAfterRoPE = false
				}
				before := cpuLogits(prompt)
				var difference float64
				for i, v := range before {
					difference = max(difference, math.Abs(float64(prefilled[i]-v))/math.Max(1, math.Abs(float64(v))))
				}
				if difference < 0.01 {
					t.Fatal("fixture does not distinguish pre- and post-rotary head normalization")
				}
				return
			}

			if arch == "qwen2" || arch == "qwen3" {
				t.Run("concurrent decode", func(t *testing.T) { checkConcurrentBatch(t, raw, cfg.Ctx) })
			}
			if arch == "qwen3" {
				t.Run("encoder submissions", func(t *testing.T) { checkEncoderSubmissions(t, raw, cfg.Ctx) })
				encoder, err := NewMetalEncoderFromGGUF(raw, cfg.Ctx)
				if err != nil {
					t.Fatal(err)
				}
				defer encoder.Release()
				hidden, err := encoder.ForwardBatch([][]int{prompt})
				if err != nil {
					t.Fatal(err)
				}
				last, err := encoder.(*causalMetalEncoder).ForwardLastBatch([][]int{prompt})
				if err != nil {
					t.Fatal(err)
				}
				if len(hidden) != 1 || len(hidden[0]) != len(prompt)*cfg.Dim ||
					len(last) != 1 || len(last[0]) != cfg.Dim {
					t.Fatal("invalid embedding output shape")
				}
				check("encoder final row", last[0], hidden[0][(rows-1)*cfg.Dim:])
				// Include duplicate prompts, a single private token and a longer
				// suffix that must overwrite the preceding document's KV.
				inputs := [][]int{prompt, append(slices.Clone(prompt[:rows-1]), 17, 91, 4), prompt}
				got, err := encoder.(*causalMetalEncoder).ForwardLastBatch(inputs)
				if err != nil {
					t.Fatal(err)
				}
				for i, input := range inputs {
					want, err := encoder.ForwardBatch([][]int{input})
					if err != nil {
						t.Fatal(err)
					}
					check("shared encoder prefix", got[i], want[0][(len(input)-1)*cfg.Dim:])
				}
			}

			for _, pagedBytes := range []int64{0, 32 << 20} {
				t.Run(fmt.Sprintf("pagedBytes=%d", pagedBytes), func(t *testing.T) {
					batch, err := NewBatchedMetalFromGGUF(raw, 4, cfg.Ctx, WithMetalKVPoolBytes(pagedBytes))
					if err != nil {
						t.Fatal(err)
					}
					defer batch.Close()
					sequences := make([]gpudecode.BatchSequence, 4)
					prompts := make([][]int32, len(sequences))
					tokens := []int32{63, 54, 91, 47}
					for row := range sequences {
						sequences[row] = batch.NewSequence()
						for _, token := range prompt[row:] {
							prompts[row] = append(prompts[row], int32(token))
						}
					}
					if _, err := batch.(gpudecode.BatchedLlamaPrefiller).Prefill(sequences, prompts); err != nil {
						t.Fatal(err)
					}
					logits, err := batch.Logits(sequences, tokens)
					if err != nil {
						t.Fatal(err)
					}
					defer logits.Free()
					got := make([]float32, len(sequences)*cfg.Vocab)
					if err := logits.DownloadF32(got); err != nil {
						t.Fatal(err)
					}
					for row, token := range tokens {
						want := cpuLogits(append(slices.Clone(prompt[row:]), int(token)))
						check(fmt.Sprintf("batched row %d", row), got[row*cfg.Vocab:][:cfg.Vocab], want)
					}
				})
			}
		})
	}
}

func TestMappedMetalYaRN(t *testing.T) {
	if !metal.Available() {
		t.Skip("Metal unavailable")
	}
	raw := mappedLlamaFixture(t)
	const prefix = "llama.rope.scaling."
	raw.Metadata[prefix+"type"] = "yarn"
	raw.Metadata[prefix+"factor"] = float32(4)
	raw.Metadata[prefix+"original_context_length"] = uint32(24)
	raw.Metadata[prefix+"attn_factor"] = float32(0.75)
	raw.Metadata[prefix+"yarn_beta_fast"] = float32(12)
	raw.Metadata[prefix+"yarn_beta_slow"] = float32(0.5)
	d, err := NewMetalFromGGUF(raw, 64)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	gain := 0.75 * (1 + 0.1*math.Log(4))
	want := float32(gain * gain / math.Sqrt(64))
	if d.scale != want || d.posDiv != 1 {
		t.Fatalf("attention scale %g, position divisor %g, want %g and 1", d.scale, d.posDiv, want)
	}
	inv, _ := backend.RoPEFreqs(64, backend.RoPEAttrs{Base: 10000, YaRNScale: 4, YaRNOrigCtx: 24, YaRNBetaFast: 12, YaRNBetaSlow: 0.5})
	if len(d.invHost) != len(inv) {
		t.Fatalf("got %d rotary frequencies, want %d", len(d.invHost), len(inv))
	}
	for i, f := range inv {
		if d.invHost[i] != float32(f) {
			t.Fatalf("frequency %d = %g, want %g", i, d.invHost[i], f)
		}
	}
}

// checkConcurrentBatch compares every logit of prompts and of one- and
// three-row steps with the serial recorder.
func checkConcurrentBatch(t *testing.T, raw *gguf.RawFileHandle, ctxSize int) {
	if !(metal.Backend{}).PagedF16KVAvailable() {
		t.Skip("requires paged Metal KV")
	}
	previous := metal.SetConcurrentDecodeRecorder(false)
	defer metal.SetConcurrentDecodeRecorder(previous)
	run := func(concurrent bool) []float32 {
		metal.SetConcurrentDecodeRecorder(concurrent)
		dec, err := NewBatchedMetalFromGGUF(raw, 3, ctxSize, WithMetalKVPoolTokens(3*ctxSize))
		if err != nil {
			t.Fatal(err)
		}
		defer dec.Close()
		if dec.(*batchedMetalDecoder).model.ops.newDecodeRecorder == nil {
			t.Fatal("decoder uses the serial recorder")
		}
		var all []float32
		step := func(seqs []gpudecode.BatchSequence, tokens []int32) {
			out, err := dec.Logits(seqs, tokens)
			if err != nil {
				t.Fatal(err)
			}
			defer out.Free()
			values := make([]float32, out.Rows()*out.Cols())
			if err := out.DownloadF32(values); err != nil {
				t.Fatal(err)
			}
			all = append(all, values...)
		}
		seqs := make([]gpudecode.BatchSequence, 3)
		for i := range seqs {
			seqs[i] = dec.NewSequence()
			defer seqs[i].Release()
			prompt := make([]int32, 9+12*i)
			for j := range prompt {
				prompt[j] = int32((29*j + i) % 100)
			}
			if _, err := dec.(*batchedMetalDecoder).Prefill(seqs[i:i+1], [][]int32{prompt}); err != nil {
				t.Fatal(err)
			}
		}
		for i := range int32(8) {
			step(seqs[:1], []int32{i})
			step(seqs, []int32{i + 3, i + 5, i + 7})
		}
		return all
	}
	want := run(false)
	for range 3 {
		if !slices.Equal(run(true), want) {
			t.Fatal("concurrent recorder changed logits")
		}
	}
}
