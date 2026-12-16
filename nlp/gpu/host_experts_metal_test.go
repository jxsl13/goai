//go:build darwin && cgo

package gpu

import (
	"fmt"
	"math"
	"testing"

	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/backend/gpudecode"
	_ "github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/internal/testutil"
)

// TestBatchedQwen35MoEHostExperts serves the routed fixture with the experts
// of some and of all layers on the CPU and compares each step's logits with
// the all-Metal decoder, through prefill and batched decode.
func TestBatchedQwen35MoEHostExperts(t *testing.T) {
	if _, err := metalFactory(); err != nil {
		t.Skip(err)
	}
	raw, err := gguf.OpenRawModel(testutil.WriteQwen35MoEGGUF(t))
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	const n = 2
	run := func(t *testing.T, hostLayers int, options ...MetalBatchOption) [][]float32 {
		t.Helper()
		batch, err := NewBatchedMetalFromGGUF(raw, n, 24, options...)
		if err != nil {
			t.Fatal(err)
		}
		defer batch.Close()
		host := 0
		for _, b := range batch.(*batchedMetalDecoder).model.blocks {
			if b.hostExperts != nil {
				host++
				if b.moeBank != nil {
					t.Fatal("a host layer also uploaded its expert bank")
				}
			}
		}
		if host != hostLayers {
			t.Fatalf("%d layers run experts on the host, want %d", host, hostLayers)
		}
		active := make([]gpudecode.BatchSequence, n)
		prompts := [][]int32{{5, 9, 11, 2}, {7, 3}}
		for i := range active {
			active[i] = batch.NewSequence()
			defer active[i].Release()
		}
		tokens, err := batch.(gpudecode.BatchedLlamaPrefiller).Prefill(active, prompts)
		if err != nil {
			t.Fatal(err)
		}
		var steps [][]float32
		for range 4 {
			logits, err := batch.Logits(active, tokens)
			if err != nil {
				t.Fatal(err)
			}
			data := make([]float32, logits.Rows()*logits.Cols())
			err = logits.DownloadF32(data)
			cols := logits.Cols()
			logits.Free()
			if err != nil {
				t.Fatal(err)
			}
			steps = append(steps, data)
			for i := range tokens {
				tokens[i] = int32(sampling.Argmax(data[i*cols:][:cols]))
			}
		}
		return steps
	}
	want := run(t, 0)
	for _, layers := range []int{2, 99} {
		t.Run(fmt.Sprint(layers), func(t *testing.T) {
			got := run(t, min(layers, testutil.Qwen35Fixture.Layers), WithMetalHostExperts(layers))
			for step := range want {
				for j, v := range want[step] {
					if !(math.Abs(float64(got[step][j]-v)) <= 0.01*max(1, math.Abs(float64(v)))) {
						t.Fatalf("step %d logit %d: host experts %g, Metal %g", step, j, got[step][j], v)
					}
				}
			}
		})
	}
}
