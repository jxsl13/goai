package nlp

import (
	"math"
	"os"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestDecodeAttentionRowPrefixes(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Skip("requires CPU")
	}
	ctx := backend.NewContext().WithBackend(cpu)
	makeInput := func(rows, width int, scale float64) *tensor.Tensor {
		x := tensor.New(tensor.F32, tensor.Shape{rows, width})
		for i := range x.Storage().F32() {
			x.Storage().F32()[i] = float32(math.Sin(float64(i) * scale))
		}
		return x
	}
	for _, kv := range []int{1, 2, 4} {
		for _, prefix := range []int{0, 7, 32} {
			for _, rows := range []int{2, 7, 32} {
				attr := backend.AttnAttrs{Heads: 4, KVHeads: kv}
				q, k, v := makeInput(rows, 128, .1), makeInput(prefix+rows, kv*32, .21), makeInput(prefix+rows, kv*32, .44)
				got, err := decodeAttentionRows(ctx, attr, q, k, v)
				if err != nil {
					t.Fatal(err)
				}
				for i := range rows {
					kk, _ := k.Slice(0, 0, prefix+i+1)
					vv, _ := v.Slice(0, 0, prefix+i+1)
					want, err := exec1(ctx, backend.OpMHA, attr, rowCopy(q, i), kk, vv)
					if err != nil {
						t.Fatal(err)
					}
					if !equalAttentionBits(rowCopy(got, i), want) {
						t.Fatalf("kv=%d prefix=%d rows=%d query=%d", kv, prefix, rows, i)
					}
				}
			}
		}
	}
}

func equalAttentionBits(a, b *tensor.Tensor) bool {
	return a.Shape().Equal(b.Shape()) && slices.EqualFunc(a.Storage().F32()[a.Offset():][:a.Numel()], b.Storage().F32()[b.Offset():][:b.Numel()], func(x, y float32) bool { return math.Float32bits(x) == math.Float32bits(y) })
}

func TestQuantGPTNeoXPrefillState(t *testing.T) {
	path := os.Getenv("GOAI_BENCH_PYTHIA_GGUF")
	if path == "" {
		t.Skip("set GOAI_BENCH_PYTHIA_GGUF to a quantized Pythia GGUF")
	}
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Skip("requires CPU")
	}
	ctx := backend.NewContext().WithBackend(cpu)
	file, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	m, err := QuantGPTNeoXFromGGUF(file.Metadata, file.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	a, b := m.NewCache(), m.NewCache()
	pos := 0
	for _, rows := range []int{2, 3, 7, 31, 32, 1, 32, 16, 1} {
		tokens := make([]int, rows)
		for i := range tokens {
			tokens[i] = (73*(pos+i) + 1) % m.Config.Vocab
		}
		wantLogits := pos != 0
		got, err := m.decodeRows(ctx, a, tokens, pos, wantLogits)
		if err != nil {
			t.Fatal(err)
		}
		var want *tensor.Tensor
		for _, id := range tokens {
			want, err = m.DecodeStep(ctx, b, id, pos)
			if err != nil {
				t.Fatal(err)
			}
			pos++
		}
		if wantLogits && !equalAttentionBits(got, want) || !wantLogits && got != nil {
			t.Fatalf("logits differ at position %d", pos)
		}
		for i := range m.Blocks {
			if !equalAttentionBits(a.K[i], b.K[i]) || !equalAttentionBits(a.V[i], b.V[i]) {
				t.Fatalf("layer %d cache differs at position %d", i, pos)
			}
		}
	}
}
