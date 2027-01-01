package safetensors

import (
	"fmt"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

// Reopen a warm file for each operation and require independent storage
// for loads. The split case has the same payload as the two moments.
func BenchmarkCheckpointIO(b *testing.B) {
	for _, tc := range []struct {
		dtype             tensor.Dtype
		count, rows, cols int
	}{
		{tensor.F64, 2, 4096, 16},
		{tensor.F64, 2, 1024, 1024},
		{tensor.F64, 32, 256, 256},
		{tensor.BF16, 1, 4096, 4096},
		{tensor.F32, 1, 2048, 4096},
	} {
		for _, op := range []string{"save", "load", "single"} {
			if op == "single" && tc.count == 1 {
				continue
			}
			b.Run(fmt.Sprintf("%s-%s-%dx%dx%d", op, tc.dtype, tc.count, tc.rows, tc.cols), func(b *testing.B) {
				tensors := make(map[string]*tensor.Tensor, tc.count)
				for i := range tc.count {
					t := tensor.New(tc.dtype, tensor.Shape{tc.rows, tc.cols})
					switch tc.dtype {
					case tensor.F32:
						for j := range t.Storage().F32() {
							t.Storage().F32()[j] = float32(j % 251)
						}
					case tensor.F64:
						for j := range t.Storage().F64() {
							t.Storage().F64()[j] = float64(j % 251)
						}
					default:
						for j := range t.Storage().U16() {
							t.Storage().U16()[j] = uint16(j % 251)
						}
					}
					tensors[fmt.Sprintf("p%02d", i)] = t
				}
				path := filepath.Join(b.TempDir(), "state.safetensors")
				if err := SaveFile(path, tensors, nil); err != nil {
					b.Fatal(err)
				}
				b.ReportAllocs()
				for b.Loop() {
					var err error
					switch op {
					case "save":
						err = SaveFile(path, tensors, nil)
					case "load":
						_, _, err = LoadFile(path)
					case "single":
						_, err = LoadTensor(path, "p00")
					}
					if err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
