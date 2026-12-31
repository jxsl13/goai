//go:build darwin && cgo

package gpu

import (
	"math"
	"os"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/format/safetensors"
	"github.com/jxsl13/goai/internal/bench"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func mappedNemotronFixture(t *testing.T) *gguf.RawFileHandle {
	t.Helper()
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	weights, _, err := safetensors.LoadFile("../testdata/nemotron_hf.safetensors")
	if err != nil {
		t.Fatal(err)
	}
	model, err := nlp.NemotronFromHF(weights, nlp.NemotronConfig{Heads: 4, KVHeads: 4, Eps: 1e-5, RopeBase: 10000, RotaryPct: 0.5, Ctx: 32})
	if err != nil {
		t.Fatal(err)
	}
	meta, tensors := nlp.NemotronToGGUF(model)
	return mappedQuantFixture(t, meta, tensors, func(string) gguf.QuantType { return gguf.Q8_0 })
}

func TestMappedNemotronMetal(t *testing.T) {
	raw := mappedNemotronFixture(t)
	memory, err := ProfileGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	cpu, err := nlp.QuantNemotronFromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer cpu.Close()
	if memory.Batchable || memory.TrainedContext != 32 || memory.KVBytes(false) != int64(2*32*4*len(cpu.Blocks)) {
		t.Fatalf("unexpected memory plan: %+v", memory)
	}
	d, err := NewMetalFromGGUF(raw, 16)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	if d.table != nil || d.mappedEmbed.Shape == nil || d.rotaryDim != 4 || !d.profiledRotary || !d.lnBias || !d.ffnReLU2 || d.Ctx() != 16 {
		t.Fatal("incorrect decoder configuration")
	}
	tokens := []int{3, 7, 1, 9, 4, 2, 8}
	cpuBackend, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("CPU backend unavailable")
	}
	ctx := backend.NewContext().WithBackend(cpuBackend)
	want, err := cpu.Forward(ctx, tokens)
	if err != nil {
		t.Fatal(err)
	}
	check := func(row int, got []float32, err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != cpu.Config.Vocab {
			t.Fatalf("logit count %d", len(got))
		}
		var maxDelta float64
		for i, v := range got {
			maxDelta = max(maxDelta, math.Abs(float64(v)-want.AtF64(row, i)))
		}
		t.Logf("row %d maximum absolute difference %.6g", row, maxDelta)
		if !(maxDelta < 0.003) {
			t.Fatal("Metal logits diverged")
		}
	}
	first, err := d.StepNLast(tokens[:3], 0)
	check(2, first, err)
	second, err := d.StepNLast(tokens[3:6], 3)
	check(5, second, err)
	last, err := d.Step(tokens[6], 6)
	check(6, last, err)
	last = slices.Clone(last)
	again, err := d.StepNLast(tokens, 0)
	check(6, again, err)
	if slices.Index(last, slices.Max(last)) != slices.Index(again, slices.Max(again)) {
		t.Fatal("split prefill changed the top token")
	}
}

// Greedy IDs from llama-server 10566 on bartowski's Mini 4B Instruct Q4_K_M.
func TestNemotronMini4BMetal(t *testing.T) {
	path := os.Getenv("GOAI_TEST_NEMOTRON_MINI_4B")
	if path == "" || !metal.Available() {
		t.Skip("requires Mini 4B Q4_K_M and Metal")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	profile, err := ProfileGGUF(raw)
	if err != nil {
		t.Fatal(err)
	}
	if !profile.Batchable || profile.KVBytes(false) != 128<<10 || profile.TrainedContext != 4096 {
		t.Fatalf("memory plan %+v", profile)
	}
	d, err := NewMetalFromGGUF(raw, 128)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	for _, tc := range []struct{ prompt, want []int }{
		{[]int{1401, 5614, 1299, 6451, 1336}, []int{8045, 252327, 1627, 1336, 1647, 1276, 3361, 252337}},
		{[]int{8134, 108984, 1408}, []int{252303, 252334, 252927, 252336, 1300, 92187, 1408, 252303}},
	} {
		logits, err := d.StepNLast(tc.prompt, 0)
		for i, want := range tc.want {
			if err != nil {
				t.Fatal(err)
			}
			if got := slices.Index(logits, slices.Max(logits)); got != want {
				t.Fatalf("prompt %v token %d got %d want %d", tc.prompt, i, got, want)
			}
			if i+1 < len(tc.want) {
				logits, err = d.Step(want, len(tc.prompt)+i)
			}
		}
	}
}

// Use Mini's partial rotary and 3:1 grouped-query layout at a smaller width.
// Nonzero norm biases expose an accidental RMSNorm or missing final beta.
func TestBatchedNemotronMetal(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	const dim, kv, hidden, vocab = 192, 64, 256, 96
	model := &nlp.Nemotron{Config: nlp.NemotronConfig{
		Dim: dim, Heads: 3, KVHeads: 1, HeadDim: kv, RotaryDim: 32, Layers: 2, Hidden: hidden, Vocab: vocab, Ctx: 128, Eps: 1e-5, RopeBase: 10000,
	}}
	seed := uint64(40)
	weight := func(shape ...int) *tensor.Tensor {
		seed++
		x := bench.RandF32(shape, seed)
		for i := range x.Storage().F32() {
			x.Storage().F32()[i] *= 0.07
		}
		return x
	}
	norm := func() *nn.LayerNorm {
		n := nn.NewLayerNorm(tensor.F32, dim)
		n.Beta = weight(dim)
		return n
	}
	model.TokEmb, model.Out, model.Norm = weight(vocab, dim), weight(dim, vocab), norm()
	for range model.Config.Layers {
		model.Blocks = append(model.Blocks, &nlp.NemotronBlock{
			InputNorm: norm(), PostAttnNorm: norm(), Wq: weight(dim, dim), Wk: weight(dim, kv), Wv: weight(dim, kv), Wo: weight(dim, dim),
			Wup: weight(dim, hidden), Wdown: weight(hidden, dim),
		})
	}
	meta, ts := nlp.NemotronToGGUF(model)
	raw := mappedQuantFixture(t, meta, ts, func(string) gguf.QuantType { return gguf.Q8_0 })
	profile, err := ProfileGGUF(raw)
	if err != nil || !profile.Batchable || profile.SupportsPagedQ8KV {
		t.Fatalf("profile %+v, error %v", profile, err)
	}
	cpu, err := nlp.QuantNemotronFromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer cpu.Close()
	cpuBackend, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("missing CPU backend")
	}
	ctx := backend.NewContext().WithBackend(cpuBackend)
	for _, paged := range []bool{false, true} {
		name := "contiguous"
		if paged {
			name = "paged"
		}
		t.Run(name, func(t *testing.T) {
			var opts []MetalBatchOption
			if paged {
				if !(metal.Backend{}).PagedF16KVAvailable() {
					t.Skip("requires Metal tier-2 argument buffers")
				}
				opts = append(opts, WithMetalKVPoolTokens(256))
			}
			dec, err := NewBatchedMetalFromGGUF(raw, 2, 128, opts...)
			if err != nil {
				t.Fatal(err)
			}
			defer dec.Close()
			seqs := []gpudecode.BatchSequence{dec.NewSequence(), dec.NewSequence()}
			defer seqs[0].Release()
			defer seqs[1].Release()
			prompts := [][]int32{make([]int32, 31), make([]int32, 65)}
			for i, p := range prompts {
				for j := range p {
					p[j] = int32((j*11 + i*7) % vocab)
				}
			}
			prefillChunks(t, dec, seqs, prompts, 23)
			for step := range 3 {
				// Change slot order across a page transition.
				slices.Reverse(seqs)
				slices.Reverse(prompts)
				ids := []int32{int32(step + 1), int32(step + 11)}
				got := batchLogits(t, dec, seqs, ids)
				for i, id := range ids {
					prompts[i] = append(prompts[i], id)
					tokens := make([]int, len(prompts[i]))
					for j, x := range prompts[i] {
						tokens[j] = int(x)
					}
					want, err := cpu.Forward(ctx, tokens)
					if err != nil {
						t.Fatal(err)
					}
					if seqs[i].Len() != len(tokens) {
						t.Fatal("incorrect KV position")
					}
					var delta float64
					for j, v := range got[i*vocab : (i+1)*vocab] {
						delta = max(delta, math.Abs(float64(v)-want.AtF64(len(tokens)-1, j)))
					}
					t.Logf("step %d row %d maximum logit delta %g", step, i, delta)
					if !(delta < 0.003) {
						t.Fatal("batched logits differ from CPU")
					}
				}
			}
		})
	}
}
