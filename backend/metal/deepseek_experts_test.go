//go:build darwin && cgo

package metal_test

import (
	"fmt"
	"os"
	"testing"

	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
)

// Compare the grouped projections with indexed dispatches over the same
// tokens. The Lite Q4_K_M checkpoint mixes Q8_0 and Q5_0 down projections.
func TestDeepSeekGroupedExperts(t *testing.T) {
	path := os.Getenv("GOAI_BENCH_DEEPSEEK_GGUF")
	if path == "" || !metal.Available() {
		t.Skip("requires Metal and GOAI_BENCH_DEEPSEEK_GGUF (DeepSeek-V2-Lite-Chat Q4_K_M)")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	const rows, dim, experts, topK = 97, 2048, 64, 6
	x := make([]float32, rows*dim)
	for i := range x {
		x[i] = float32((i*37+i/97)%509-254) / 256
	}
	// Keep one expert active throughout (three full tiles and a single
	// trailing row). Rotate the rest to exercise partially filled tiles.
	logits := make([]float32, rows*experts)
	for r := range rows {
		logits[r*experts] = 6
		for j := range topK - 1 {
			logits[r*experts+1+(r+j)%17] = float32(j + 1)
		}
	}
	dev := metal.Backend{}
	for _, layer := range []int{1, 3} {
		prefix := fmt.Sprintf("blk.%d.ffn_", layer)
		t.Run(fmt.Sprint(layer), func(t *testing.T) {
			names := [3]string{prefix + "gate_exps.weight", prefix + "up_exps.weight", prefix + "down_exps.weight"}
			bank, err := dev.MapDecodeMoEExperts(raw, names)
			if err != nil {
				t.Fatal(err)
			}
			defer bank.Close()
			checkGroupedExperts(t, bank, x, logits, rows, topK, 1e-4, "moe.group")
		})
	}
}
