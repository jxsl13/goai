package litertlm

import (
	"encoding/json"
	"os"
	"slices"
	"testing"
)

// See README.md for the pinned public bundle and checksum.
func TestQwen3Bundle(t *testing.T) {
	path := os.Getenv("GOAI_TEST_LITERTLM_QWEN3")
	if path == "" {
		t.Skip("set GOAI_TEST_LITERTLM_QWEN3 to the Qwen3-0.6B dynamic INT4 bundle")
	}
	f, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if f.Version != [3]uint32{1, 7, 0} || len(f.Sections) != 5 || f.System["Authors"] != "ODML" {
		t.Fatal(f)
	}
	for i, k := range []Kind{LLMMetadata, ExecutorMetadata, HuggingFaceZlib, TFLiteModel, TFLiteWeights} {
		if f.Sections[i].Kind != k {
			t.Fatalf("section %d: want %d", i, k)
		}
	}
	m, err := f.Sections[0].Metadata()
	if err != nil || m.ModelType != 5 || m.MaxTokens != 4096 || len(m.Stop) != 1 || m.Stop[0].Text != "<|im_end|>" || m.TopK != 20 || m.TopP != 0.95 || m.Temperature != 0.6 || len(m.Template) != 3175 {
		t.Fatalf("metadata mismatch: %v", err)
	}
	tok, err := f.Sections[2].Tokenizer()
	if err != nil || len(tok) != 11422654 || !json.Valid(tok) {
		t.Fatalf("invalid tokenizer: %v", err)
	}
	model, weights := f.Sections[3], f.Sections[4]
	if model.Items["model_type"] != "tf_lite_prefill_decode" || model.Items["model_type"] != weights.Items["model_type"] {
		t.Fatal(model.Items, weights.Items)
	}
	var graphs [3][]Tensor
	count, last := 0, 0
	err = model.Tensors(func(x Tensor) error {
		count++
		last = x.GraphIndex
		if last < len(graphs) {
			graphs[last] = append(graphs[last], x)
		}
		return nil
	})
	if err != nil || count != 13946 || last != 509 {
		t.Fatalf("walked %d tensors through graph %d: %v", count, last, err)
	}
	type span struct{ off, n int64 }
	ranges := map[span]int{}
	for _, g := range graphs {
		matrices := 0
		for _, x := range g {
			if x.Type != 17 {
				continue
			}
			matrices++
			if x.Group != "tflite_weights" || x.Packing != "unpacked" || len(x.Shape) != 2 || x.BlockSize != 32 || x.ZeroTensor != -1 || x.ScaleTensor < 0 {
				t.Fatal(x)
			}
			rows, cols := int64(x.Shape[0]), int64(x.Shape[1])
			if x.Length != rows*cols/2 || x.Offset > weights.Reader().Size()-x.Length {
				t.Fatal(x)
			}
			scale := g[x.ScaleTensor]
			if scale.Type != 1 || !slices.Equal(scale.Shape, []int32{x.Shape[0], x.Shape[1] / 32}) || scale.Length != rows*cols/16 {
				t.Fatal(scale)
			}
			ranges[span{x.Offset, x.Length}]++
		}
		if matrices != 113 {
			t.Fatalf("got %d INT4 matrices", matrices)
		}
	}
	if len(ranges) != 113 {
		t.Fatalf("got %d distinct weight ranges", len(ranges))
	}
	for k, n := range ranges {
		if n != 3 {
			t.Fatalf("weight %v used %d times", k, n)
		}
	}
}
