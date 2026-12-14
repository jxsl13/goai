package nlp

import (
	"fmt"
	"maps"
	"math"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/testutil"
	"github.com/jxsl13/goai/tensor"
)

func TestSparkPackedGroupedAndChunkedParity(t *testing.T) {
	meta, tensors := testutil.SparkFixture(t, 64)
	weights := make(map[string]gguf.QuantTensor, len(tensors))
	for name, x := range tensors {
		data, err := gguf.Quantize(x, gguf.F32)
		if err != nil {
			t.Fatal(err)
		}
		weights[name] = gguf.QuantTensor{Data: data, Shape: x.Shape(), GGType: uint32(gguf.F32)}
	}
	const width, vocab = 64, 32
	split := maps.Clone(weights)
	for i, heads := range []int{2, 1} {
		p := fmt.Sprintf("blk.%d.", i)
		packed := weights[p+"attn_qkv.weight"]
		offsets := [4]int{0, heads * width, (heads + 1) * width, (heads + 2) * width}
		for j, name := range []string{"attn_q", "attn_k", "attn_v"} {
			w, err := quantSliceRows(packed, offsets[j], offsets[j+1])
			if err != nil {
				t.Fatal(err)
			}
			split[p+name+".weight"] = w
		}
		delete(split, p+"attn_qkv.weight")
	}
	tokens := []int{1, 5, 8, 7, 9, 13, 16, 19, 3, 7, 11, 2, 23}
	run := func(banks map[string]gguf.QuantTensor, parts []int) []float32 {
		t.Helper()
		raw := &gguf.RawFileHandle{RawFile: &gguf.RawFile{Metadata: meta, Tensors: banks}}
		model, err := loadQuantSpark(raw)
		if err != nil {
			t.Fatal(err)
		}
		defer model.Close()
		if len(model.layers[0].inv) != 32 || len(model.layers[1].inv) != 8 ||
			model.layers[0].inv[1] == model.layers[1].inv[1] {
			t.Fatal("local and global rotary profiles were not preserved")
		}
		cache := &sparkCache{kv: LlamaCache{K: make([]*tensor.Tensor, 2), V: make([]*tensor.Tensor, 2)}}
		ctx := backend.NewContext()
		var result *tensor.Tensor
		start := 0
		for i, n := range parts {
			result, err = model.forward(ctx, cache, tokens[start:start+n], i == len(parts)-1)
			if err != nil {
				t.Fatal(err)
			}
			start += n
		}
		if cache.kv.K[0].Shape()[0] != 3 || cache.kv.K[1].Shape()[0] != len(tokens) {
			t.Fatal("Spark local and global caches used the wrong lengths")
		}
		return result.Storage().F32()[result.Offset():][:vocab]
	}
	want := run(weights, []int{len(tokens)})
	for _, got := range [][]float32{run(weights, []int{3, 4, 5, 1}), run(split, []int{3, 4, 5, 1})} {
		for i, v := range want {
			if delta := math.Abs(float64(v - got[i])); !(delta <= 2e-5*max(1, math.Abs(float64(v)))) {
				t.Fatalf("logit %d: want %g, got %g", i, v, got[i])
			}
		}
	}
}
