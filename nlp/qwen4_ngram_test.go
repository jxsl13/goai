package nlp

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestQwen4NGramEmbedding(t *testing.T) {
	const perGram, order, eos = 2, 4, int32(7)
	const width = 2
	sizes := []uint64{1, 4, 17, 3, 5, 12}
	mult := []uint64{math.MaxUint64, 23703573157769, 20109073645365, 8052911324071}
	offsets := make([]uint64, len(sizes))
	var count uint64
	for h, size := range sizes {
		offsets[h] = count
		count += size
	}
	array := func(v []uint64) []any {
		result := make([]any, len(v))
		for i, x := range v {
			result[i] = x
		}
		return result
	}
	meta := map[string]any{
		"general.architecture": "qwen4exp", "qwen4exp.ple.ngram_size": uint32(order),
		"qwen4exp.ple.heads_per_ngram": uint32(perGram), "qwen4exp.ple.eos_token_id": uint32(eos),
		"qwen4exp.embedding_length_per_layer_input": uint32(width),
		"qwen4exp.ple.layer_multipliers":            array(mult), "qwen4exp.ple.head_offsets": array(offsets),
		"qwen4exp.ple.head_vocab_sizes": array(sizes),
	}
	// Include padding beyond the last head, as in the released GGUF.
	raw := make([]byte, 0, (int(count)+2)*width*4)
	for i := range (int(count) + 2) * width {
		raw = binary.LittleEndian.AppendUint32(raw, math.Float32bits(float32(i)))
	}
	tensors := map[string]gguf.QuantTensor{
		"per_layer_token_embd.weight": {GGType: 0, Shape: tensor.Shape{int(count) + 2, width}, Data: raw},
		"per_layer_token_embd.scale":  {GGType: 0, Shape: tensor.Shape{1}, Data: binary.LittleEndian.AppendUint32(nil, math.Float32bits(.5))},
	}
	e, err := Qwen4NGramEmbeddingFromGGUF(meta, tensors)
	if err != nil {
		t.Fatal(err)
	}
	if e.Width() != len(sizes)*width {
		t.Fatal(e.Width())
	}
	rng := rand.New(rand.NewSource(27))
	out := make([]float32, e.Width())
	for sample := range 1024 {
		token := int32(rng.Int31())
		history := make([]int32, sample%7)
		for j := range history {
			history[j] = rng.Int31()
		}
		if sample%3 == 0 && len(history) > 0 {
			history[sample%len(history)] = eos
		}
		if sample%5 == 0 && len(history) > 0 {
			history[len(history)-1] = -1
		}
		if sample%7 == 0 {
			token = eos
		}
		if err := e.Lookup(out, token, history); err != nil {
			t.Fatal(err)
		}
		ctx := []int32{token, eos, eos, eos}
		for d := 1; d < order && d <= len(history); d++ {
			v := history[len(history)-d]
			if v < 0 || v == eos {
				break
			}
			ctx[d] = v
		}
		for n := 2; n <= order; n++ {
			var hash uint64
			for i := range n {
				hash ^= uint64(ctx[i]) * mult[i]
			}
			for h := range perGram {
				i := (n-2)*perGram + h
				index := int(offsets[i] + hash%sizes[i])
				for f := range width {
					if got, want := out[i*width+f], float32(index*width+f)*.5; got != want {
						t.Fatalf("sample %d head %d feature %d: %g, want %g", sample, i, f, got, want)
					}
				}
			}
		}
	}
	if alloc := testing.AllocsPerRun(30, func() {
		if err := e.Lookup(out, 9, []int32{5, 6}); err != nil {
			t.Fatal(err)
		}
	}); alloc != 0 {
		t.Fatalf("lookup allocated %g", alloc)
	}
	prev := slices.Clone(out)
	if e.Lookup(out, -1, nil) == nil || e.Lookup(out[:1], 9, nil) == nil || !slices.Equal(prev, out) {
		t.Fatal("invalid lookup changed destination or returned success")
	}
	for key, bad := range map[string]any{
		"general.architecture": "qwen3", "qwen4exp.ple.heads_per_ngram": uint32(100),
		"qwen4exp.ple.ngram_size": uint32(1), "qwen4exp.ple.eos_token_id": uint32(math.MaxUint32),
		"qwen4exp.ple.layer_multipliers": []any{uint64(1)}, "qwen4exp.embedding_length_per_layer_input": uint32(64),
		"qwen4exp.ple.head_vocab_sizes": []any{uint64(0), uint64(1), uint64(1), uint64(1), uint64(1), uint64(1)},
		"qwen4exp.ple.head_offsets":     []any{uint64(math.MaxUint64), uint64(0), uint64(0), uint64(0), uint64(0), uint64(0)},
	} {
		saved := meta[key]
		meta[key] = bad
		if _, err := Qwen4NGramEmbeddingFromGGUF(meta, tensors); err == nil {
			t.Fatalf("accepted invalid %s", key)
		}
		meta[key] = saved
	}
}

func ExampleQwen4NGramEmbedding() {
	// A small bigram table with one head and one feature per row.
	meta := map[string]any{
		"general.architecture": "qwen4exp", "qwen4exp.ple.ngram_size": uint32(2),
		"qwen4exp.ple.heads_per_ngram": uint32(1), "qwen4exp.ple.eos_token_id": uint32(0),
		"qwen4exp.embedding_length_per_layer_input": uint32(1),
		"qwen4exp.ple.layer_multipliers":            []any{uint64(3), uint64(5)},
		"qwen4exp.ple.head_offsets":                 []any{uint64(0)}, "qwen4exp.ple.head_vocab_sizes": []any{uint64(5)},
	}
	var data []byte
	for _, v := range []float32{10, 20, 30, 40, 50} {
		data = binary.LittleEndian.AppendUint32(data, math.Float32bits(v))
	}
	weights := map[string]gguf.QuantTensor{"per_layer_token_embd.weight": {Shape: tensor.Shape{5, 1}, Data: data}}
	embedding, err := Qwen4NGramEmbeddingFromGGUF(meta, weights)
	if err != nil {
		panic(err)
	}
	dst := make([]float32, embedding.Width())
	if err := embedding.Lookup(dst, 7, []int32{3}); err != nil {
		panic(err)
	}
	fmt.Println(dst)
	// Output: [20]
}
