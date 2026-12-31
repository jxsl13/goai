package cpu_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkTrainingLog(b *testing.B) {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, n := range []int{1024, 65536, 1 << 20} {
			b.Run(fmt.Sprintf("%v-%d", dt, n), func(b *testing.B) {
				x := tensor.New(dt, tensor.Shape{n})
				for i := range n {
					x.SetF64(float64(1+(i*71)%32768)/32768, i)
				}
				benchOn(b, backend.CPU, backend.OpLog, x)
			})
		}
	}
}
