package linalg_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/internal/bench"
	"github.com/jxsl13/goai/linalg"
	"github.com/jxsl13/goai/tensor"
)

func TestAbsNormBoundaries(t *testing.T) {
	for _, shape := range []tensor.Shape{{1, 1}, {7, 31}, {8, 32}, {9, 33}, {17, 257}, {263, 255}, {513, 137}} {
		for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
			m, n := shape[0], shape[1]
			a := bench.RandF64(shape, 19)
			data := a.Storage().F64()
			for i := range data {
				data[i] = math.Ldexp(data[i], i%65-32)
			}
			for _, special := range []float64{math.SmallestNonzeroFloat32, math.NaN(), math.Inf(-1)} {
				data[0] = special
				data[len(data)-1] = -1e15
				x := a.Cast(dtype)
				// A non-finite sum is compared with > just as in the accessor path.
				// In particular a NaN must not mask a later winning row or column.
				cols := make([]float64, n)
				var one, inf float64
				for i := range m {
					var sum float64
					for j := range n {
						v := math.Abs(x.AtF64(i, j))
						sum += v
						cols[j] += v
					}
					if sum > inf {
						inf = sum
					}
				}
				for _, v := range cols {
					if v > one {
						one = v
					}
				}
				if got, err := linalg.Norm1(x); err != nil || got != one {
					t.Fatalf("Norm1 %v %v got %v %v want %v", dtype, shape, got, err, one)
				}
				if got, err := linalg.NormInf(x); err != nil || got != inf {
					t.Fatalf("NormInf %v %v got %v %v want %v", dtype, shape, got, err, inf)
				}
			}
		}
	}
}

func BenchmarkAbsNorms(b *testing.B) {
	for _, shape := range []tensor.Shape{{64, 32}, {4096, 256}, {256, 4096}, {513, 137}} {
		for _, dtype := range []tensor.Dtype{tensor.F64, tensor.F32} {
			x := bench.RandF64(shape, 1).Cast(dtype)
			for _, op := range []struct {
				name string
				fn   func(*tensor.Tensor) (float64, error)
			}{{"one", linalg.Norm1}, {"inf", linalg.NormInf}} {
				b.Run(fmt.Sprintf("%dx%d/%v/%s", shape[0], shape[1], dtype, op.name), func(b *testing.B) {
					b.ReportAllocs()
					for b.Loop() {
						if _, err := op.fn(x); err != nil {
							b.Fatal(err)
						}
					}
				})
			}
		}
	}
}
