package nlp

import (
	"errors"
	"math"
	"runtime"
	"slices"
	"strconv"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpuq8k"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

type quantLookupControlSampler struct{ TokenSampler }

func TestShortQuantDraftRequiresConsistentContinuations(t *testing.T) {
	history := []int{7, 1, 2, 3, 8, 7, 1, 2, 3, 9, 7}
	if got := corroboratedQuantDraft(history, true); !slices.Equal(got, []int{1, 2, 3}) {
		t.Fatalf("draft = %v, want [1 2 3]", got)
	}
	history = append(history, 1, 2, 4, 10, 7)
	if got := corroboratedQuantDraft(history, true); got != nil {
		t.Fatalf("draft = %v with conflicting continuations", got)
	}
}

func TestPromptContinuationDraft(t *testing.T) {
	prompt := []int{
		10, 1, 2, 3, 4, 5, 6, 7, 8, 41, 42, 43,
		20, 1, 2, 3, 4, 5, 6, 7, 8, 51, 52, 53,
	}
	for _, tt := range []struct {
		name            string
		generated, want []int
	}{
		{"insufficient match", []int{1, 2, 3, 4, 5, 6}, nil},
		{"unambiguous probe", []int{10, 1, 2, 3, 4, 5, 6}, []int{7}},
		{"conflicting continuations", []int{1, 2, 3, 4, 5, 6, 7, 8}, nil},
		{"longer match resolves conflict", []int{10, 1, 2, 3, 4, 5, 6, 7, 8}, []int{41, 42, 43}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			if got := promptContinuationDraft(prompt, tt.generated); !slices.Equal(got, tt.want) {
				t.Fatalf("draft = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestQuantLlamaPromptLookup(t *testing.T) {
	b, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		t.Skip("requires CPUQ8K")
	}
	workers := runtime.GOMAXPROCS(4)
	t.Cleanup(func() { runtime.GOMAXPROCS(workers) })
	ctx := backend.NewContext().WithBackend(b)
	const prefix = shortQuantLookupPrompt
	prompt := make([]int, prefix)
	for _, format := range []gguf.QuantType{gguf.Q4_K, gguf.Q6_K} {
		t.Run(strconv.Itoa(int(format)), func(t *testing.T) {
			model, err := NewLlama(LlamaConfig{
				Vocab: 256, Ctx: prefix + 13, Dim: 256, Heads: 4, KVHeads: 2,
				Layers: 2, Hidden: 512, Eps: 1e-5, RopeBase: 10000,
			}, 719)
			if err != nil {
				t.Fatal(err)
			}
			clear(model.Out.Storage().F64()) // greedy always chooses the first token
			quant, err := QuantizeLlama(model, format)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = quant.Close() })
			if !quant.supportsQuantPromptLookup(ctx, Greedy()) {
				t.Skip("requires native exact short-batch verification")
			}
			for _, input := range [][]int{prompt[:32], prompt} {
				for _, limit := range []int{1, 4, 9, 20} {
					want, err := quant.Generate(input, limit, quantLookupControlSampler{Greedy()}, WithBackend(b))
					if err != nil {
						t.Fatal(err)
					}
					got, err := quant.Generate(input, limit, Greedy(), WithBackend(b))
					if err != nil || !slices.Equal(got, want) {
						t.Fatalf("prefix %d, limit %d: greedy lookup mismatch: %v", len(input), limit, err)
					}
				}
			}

			cache := quant.NewCache()
			if _, err := quant.prefillLastLogits(ctx, cache, prompt, 7); err != nil {
				t.Fatal(err)
			}
			kernels := quant.appendOnlyAttention(ctx)
			_, accepted, err := quant.verifyQuantDraft(ctx, cache, prefix, kernels, 0, []int{0, 1, 1})
			if err != nil || accepted != 1 {
				t.Fatalf("expected one accepted draft token, got %d: %v", accepted, err)
			}
			if err := cache.truncate(prefix + 2); err != nil {
				t.Fatal(err)
			}
			quant.TokEmb.Storage().F32()[251*256] = float32(math.NaN())
			_, _, err = quant.verifyQuantDraft(ctx, cache, prefix+2, quant.appendOnlyAttention(ctx), 0, []int{251, 0, 0})
			if !errors.Is(err, backend.ErrQuantUnsupported) {
				t.Fatalf("expected an unsupported batch, got %v", err)
			}
			if err := cache.truncate(prefix + 2); err != nil {
				t.Fatal(err)
			}
			kernels = quant.appendOnlyAttention(ctx)
			kernels[1] = func(q, k, v *tensor.Tensor, attrs backend.AttnAttrs) (*tensor.Tensor, error) {
				return nil, backend.ErrQuantUnsupported
			}
			_, _, err = quant.verifyQuantDraft(ctx, cache, prefix+2, kernels, 0, []int{0, 0, 0})
			if !errors.Is(err, backend.ErrQuantUnsupported) || cache.K[0].Shape()[0] != prefix+6 || cache.K[1].Shape()[0] != prefix+3 {
				t.Fatalf("expected partial cache advancement before rejection: %v", err)
			}
			if err := cache.truncate(prefix + 2); err != nil {
				t.Fatal(err)
			}
			logits, err := quant.decodeStep(ctx, cache, 0, prefix+2, quant.appendOnlyAttention(ctx), new(nn.QuantProjectionWorkspace))
			if err != nil || sampleToken(Greedy(), logits, nil) != 0 {
				t.Fatalf("single-token retry changed output: %v", err)
			}
			control := quant.NewCache()
			if _, err := quant.prefillLastLogits(ctx, control, prompt, 7); err != nil {
				t.Fatal(err)
			}
			kernels = quant.appendOnlyAttention(ctx)
			for i := range 3 {
				if _, err := quant.decodeStep(ctx, control, 0, prefix+i, kernels, nil); err != nil {
					t.Fatal(err)
				}
			}
			for i := range cache.K {
				for _, pair := range [][2]*tensor.Tensor{{cache.K[i], control.K[i]}, {cache.V[i], control.V[i]}} {
					a, b := pair[0], pair[1]
					if !a.Shape().Equal(b.Shape()) ||
						!slices.Equal(a.Storage().F32()[a.Offset():][:a.Numel()], b.Storage().F32()[b.Offset():][:b.Numel()]) {
						t.Fatalf("rollback changed layer %d's cache", i)
					}
				}
			}
		})
	}
}
