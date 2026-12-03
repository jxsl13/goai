//go:build darwin && cgo

package llamagpu

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/csv"
	"fmt"
	"os"
	"strconv"
	"testing"
	"time"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

// TestTinyLlamaWeightCacheReload measures independent GPU decoder lifetimes
// in one process. The host model and its immutable GGUF weights are shared.
func TestTinyLlamaWeightCacheReload(t *testing.T) {
	path := os.Getenv("GOAI_WEIGHT_RELOAD_CSV")
	if path == "" {
		t.Skip("set GOAI_WEIGHT_RELOAD_CSV to measure model reloads")
	}
	raw, err := gguf.OpenRaw(os.Getenv("GOAI_TINYLLAMA_GGUF"))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	model, err := nlp.QuantLlamaFromGGUF(raw.Metadata, raw.Tensors)
	if err != nil {
		t.Fatal(err)
	}
	defer model.Close()
	metal.SetWeightCacheGB(0)
	metal.SetWeightCacheGB(4)
	t.Cleanup(func() { metal.SetWeightCacheGB(0); metal.SetWeightCacheGB(4) })
	tokens := make([]int, 64)
	for i := range tokens {
		tokens[i] = i + 1
	}
	rows := [][]string{{"model", "sample", "ns_per_forward", "live_cache_bytes", "closed_cache_bytes", "logits_sha256"}}
	for load := 1; load <= 3; load++ {
		d, err := NewQuantF16KV(model)
		if err != nil {
			t.Fatal(err)
		}
		samples := make([]time.Duration, 8)
		var digest string
		var live float64
		func() {
			defer d.Release()
			logits, err := d.StepNLast(tokens, 0)
			if err != nil {
				t.Fatal(err)
			}
			h := sha256.New()
			if err = binary.Write(h, binary.LittleEndian, logits); err != nil {
				t.Fatal(err)
			}
			digest = fmt.Sprintf("%x", h.Sum(nil))
			for i := range samples {
				start := time.Now()
				if err := d.stepNInto(tokens, 0, true, nil); err != nil {
					t.Fatal(err)
				}
				samples[i] = time.Since(start)
			}
			_, _, live = metal.WeightCacheStats()
		}()
		_, _, closed := metal.WeightCacheStats()
		for i, sample := range samples {
			rows = append(rows, []string{strconv.Itoa(load), strconv.Itoa(i + 1), strconv.FormatInt(sample.Nanoseconds(), 10), strconv.FormatFloat(live, 'f', 0, 64), strconv.FormatFloat(closed, 'f', 0, 64), digest})
		}
	}
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	writeErr := csv.NewWriter(f).WriteAll(rows)
	closeErr := f.Close()
	if writeErr != nil {
		t.Fatal(writeErr)
	}
	if closeErr != nil {
		t.Fatal(closeErr)
	}
}
