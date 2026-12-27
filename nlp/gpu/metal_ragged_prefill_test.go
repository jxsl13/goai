//go:build cgo && darwin

package gpu

import (
	"os"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
)

// Without padding, the first of these prompts left NaN in the second layer's
// cache in every new process on M2 Pro. Isolated products of the same shapes do
// not fail, so the test needs a checkpoint: set GOAI_TEST_RAGGED_PREFILL_GGUF to
// a dense model such as Qwen3-8B Q4_K_M.
func TestMetalRaggedPrefillFinite(t *testing.T) {
	path := os.Getenv("GOAI_TEST_RAGGED_PREFILL_GGUF")
	if testing.Short() || path == "" {
		t.Skip("set GOAI_TEST_RAGGED_PREFILL_GGUF to check prompts that end in a partial tile")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	d, err := NewMetalFromGGUF(raw, 32001)
	if err != nil {
		t.Fatal(err)
	}
	defer d.Release()
	blocks := d.blocks
	defer func() { d.blocks = blocks }()
	d.blocks = blocks[:2]
	for _, rows := range []int{32001, 20007, 9001, 301, 33} {
		tokens := make([]int, rows)
		for i := range tokens {
			tokens[i] = 100 + i*7919%20000
		}
		if err := d.runPrefill(tokens, 0, true, true, nil); err != nil {
			t.Fatal(err)
		}
		data := make([]byte, 2*rows*d.kvDim)
		for layer, block := range d.blocks {
			for part, cache := range []buffer{block.kC, block.vC} {
				if err := cache.(interface {
					DownloadBytesRange(int, []byte) error
				}).DownloadBytesRange(0, data); err != nil {
					t.Fatal(err)
				}
				for i := 1; i < len(data); i += 2 {
					if data[i]&0x7c == 0x7c {
						t.Fatalf("%d rows: layer %d %s has a nonfinite value in row %d", rows, layer, "KV"[part:part+1], i/(2*d.kvDim))
					}
				}
			}
		}
	}
}
