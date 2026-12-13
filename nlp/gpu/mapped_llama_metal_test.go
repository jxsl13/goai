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
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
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
	if mapped.Ctx() != 64 || mapped.kvStorage != kvF16 || mapped.table != nil || mapped.mappedEmbed == nil {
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
	mappedModel, err := nlp.QuantLlamaFromMappedGGUF(raw)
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
