package nn

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/format/safetensors"
	"github.com/jxsl13/goai/tensor"
)

// BenchmarkAPOLLOProjectedStep isolates the work after sampling a basis.
// Both the Go and Python benchmarks consume identical projection values.
func BenchmarkAPOLLOProjectedStep(b *testing.B) {
	for _, shape := range []tensor.Shape{{256, 4096}, {4096, 256}} {
		for _, rank := range []int{1, 16, 128} {
			name := fmt.Sprintf("%dx%d-r%d", shape[0], shape[1], rank)
			b.Run(name, func(b *testing.B) {
				p, g := tensor.New(tensor.F32, shape), tensor.New(tensor.F32, shape)
				pv, gv := p.Storage().F32(), g.Storage().F32()
				for i := range pv {
					pv[i] = float32(i%251-125) / 256
					gv[i] = float32(i%239-119) / 1024
				}
				mode := WithAPOLLORank(rank)
				if rank == 1 {
					mode = WithAPOLLOMini()
				}
				opt := NewAPOLLO([]*tensor.Tensor{p}, 1e-3, 42, mode)
				if err := opt.Step(func(*tensor.Tensor) *tensor.Tensor { return g }); err != nil {
					b.Fatal(err)
				}
				st := opt.st[0]
				proj := st.projection(shape[0], shape[1])
				if dir := os.Getenv("GOAI_BENCH_APOLLO_EXPORT"); dir != "" {
					basis := tensor.New(tensor.F64, tensor.Shape{rank, len(proj[0])})
					for i, v := range proj {
						copy(basis.Storage().F64()[i*len(v):], v)
					}
					if err := safetensors.SaveFile(filepath.Join(dir, name+".safetensors"), map[string]*tensor.Tensor{"basis": basis}, nil); err != nil {
						b.Fatal(err)
					}
				}
				for b.Loop() {
					opt.t++
					opt.stepMatrix(p, g, st, proj, 1-math.Pow(opt.Beta1, float64(opt.t)), 1-math.Pow(opt.Beta2, float64(opt.t)))
				}
			})
		}
	}
}
