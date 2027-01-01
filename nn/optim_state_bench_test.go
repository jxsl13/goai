package nn_test

import (
	"fmt"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/format/safetensors"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// Separate an independent snapshot, a validated in-memory restore and
// a warm-cache safetensors restore. Each AdamW parameter has two moments.
func BenchmarkAdamCheckpoint(b *testing.B) {
	for _, tc := range []struct{ count, rows, cols int }{{1, 4096, 16}, {1, 1024, 1024}, {16, 256, 256}} {
		for _, op := range []string{"snapshot", "restore", "bf16", "transpose", "file"} {
			b.Run(fmt.Sprintf("%s-%dx%dx%d", op, tc.count, tc.rows, tc.cols), func(b *testing.B) {
				shape := tensor.Shape{tc.rows, tc.cols}
				ps := make([]*tensor.Tensor, tc.count)
				for i := range ps {
					ps[i] = tensor.New(tensor.F32, shape)
				}
				opt := nn.NewAdamW(ps, .001, .01)
				st := opt.State()
				st["t"].SetF64(23, 0)
				for i := range ps {
					for j, key := range []string{"m", "v"} {
						k := fmt.Sprintf("%s/%d", key, i)
						x := st[k]
						if op == "bf16" {
							x = tensor.New(tensor.BF16, shape)
						}
						if op == "transpose" {
							x = mustTransposedViewBench(b, tensor.F64, shape)
						}
						for idx := range x.Numel() {
							x.SetF64(float64((idx+i+j)%251)/256, idx/tc.cols, idx%tc.cols)
						}
						st[k] = x
					}
				}
				if err := opt.LoadState(st); err != nil {
					b.Fatal(err)
				}
				b.ReportAllocs()
				switch op {
				case "snapshot":
					for b.Loop() {
						opt.State()
					}
				case "file":
					path := filepath.Join(b.TempDir(), "state.safetensors")
					if err := safetensors.SaveFile(path, st, map[string]string{"format": "goai-optimizer-state"}); err != nil {
						b.Fatal(err)
					}
					if err := nn.LoadOptimizerState(path, opt); err != nil {
						b.Fatal(err)
					}
					for b.Loop() {
						if err := nn.LoadOptimizerState(path, opt); err != nil {
							b.Fatal(err)
						}
					}
				default:
					for b.Loop() {
						if err := opt.LoadState(st); err != nil {
							b.Fatal(err)
						}
					}
				}
			})
		}
	}
}
