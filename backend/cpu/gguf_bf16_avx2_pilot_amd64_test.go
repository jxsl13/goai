//go:build goexperiment.simd

package cpu

import (
	"fmt"
	"math"
	"math/rand/v2"
	"simd/archsimd"
	"slices"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

//go:noescape
func checkpointBF16AVX2Pilot1(x *float32, weights *uint16, dst *float32, k, lda, ldc int)

//go:noescape
func checkpointBF16AVX2Pilot4(x *float32, weights *uint16, dst *float32, k, lda, ldc int)

//go:noescape
func checkpointF32AVX2Pilot1(x, weights, dst *float32, k, lda, ldc int)

//go:noescape
func checkpointF32AVX2Pilot4(x, weights, dst *float32, k, lda, ldc int)

func BenchmarkBF16AVX2Pilot(b *testing.B) {
	if !gemmHasFMA || !archsimd.X86.AVX2() {
		b.Skip("AVX2 or FMA unavailable")
	}
	cases := [][3]int{{1, 576, 1536}, {1, 2048, 5632}, {4, 2048, 5632}, {4, 5632, 2048}, {1, 2048, 32000}}
	for _, shape := range cases {
		m, k, n := shape[0], shape[1], shape[2]
		b.Run(fmt.Sprintf("%dx%dx%d", m, k, n), func(b *testing.B) {
			random := rand.New(rand.NewPCG(4, 29))
			x := tensor.New(tensor.F32, tensor.Shape{m, k})
			input := x.Storage().F32()
			for i := range input {
				input[i] = random.Float32()*2 - 1
			}
			weight := tensor.New(tensor.F32, tensor.Shape{n, k})
			rowOrder := weight.Storage().F32()
			packed32, packed16 := make([]float32, n*k), make([]uint16, n*k)
			for panel := range n / 16 {
				for feature := range k {
					for col := range 16 {
						word := math.Float32bits(random.Float32()*2-1) & 0xffff0000
						value := math.Float32frombits(word)
						rowOrder[(panel*16+col)*k+feature] = value
						pos := (panel*k+feature)*16 + col
						packed32[pos], packed16[pos] = value, uint16(word>>16)
					}
				}
			}
			view, err := weight.Transpose(0, 1)
			if err != nil {
				b.Fatal(err)
			}
			oView := tensor.New(tensor.F32, tensor.Shape{m, n})
			o32, o16 := make([]float32, m*n), make([]float32, m*n)
			dot32, dot16 := checkpointF32AVX2Pilot1, checkpointBF16AVX2Pilot1
			if m == 4 {
				dot32, dot16 = checkpointF32AVX2Pilot4, checkpointBF16AVX2Pilot4
			}
			projectView := func() {
				if err := matmulInto(x, view, oView, m, k, n, true); err != nil {
					b.Fatal(err)
				}
			}
			project32 := func() {
				parallelWork(n/16, m*k*16, func(lo, hi int) {
					for panel := lo; panel < hi; panel++ {
						dot32(&input[0], &packed32[panel*k*16], &o32[panel*16], k, k, n)
					}
				})
			}
			project16 := func() {
				parallelWork(n/16, m*k*16, func(lo, hi int) {
					for panel := lo; panel < hi; panel++ {
						dot16(&input[0], &packed16[panel*k*16], &o16[panel*16], k, k, n)
					}
				})
			}
			projectView()
			project32()
			project16()
			exact := func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }
			if !slices.EqualFunc(o32, o16, exact) {
				b.Fatal("packed BF16 changes the packed F32 result")
			}
			for i, v := range oView.Storage().F32() {
				if math.Abs(float64(v)-float64(o16[i])) > 1e-4+2e-3*math.Abs(float64(v)) {
					b.Fatalf("output %d: BF16 %g, FP32 view %g", i, o16[i], v)
				}
			}
			for _, variant := range []struct {
				name string
				run  func()
			}{{"FP32View", projectView}, {"FP32Packed", project32}, {"BF16Packed", project16}} {
				b.Run(variant.name, func(b *testing.B) {
					for b.Loop() {
						variant.run()
					}
				})
			}
		})
	}
}
