package gguf

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func BenchmarkDirectBF16ARM64Pilot(b *testing.B) {
	for _, dims := range [][2]int{{576, 576}, {576, 1536}, {576, 8192}, {2048, 2048}, {2048, 5632}, {2048, 32000}} {
		k, n := dims[0], dims[1]
		b.Run(fmt.Sprintf("%dx%d", k, n), func(b *testing.B) {
			rng := rand.New(rand.NewPCG(50, 12))
			x := tensor.New(tensor.F32, tensor.Shape{1, k})
			xs := x.Storage().F32()
			for i := range xs {
				xs[i] = rng.Float32()*2 - 1
			}
			raw := make([]byte, n*k*2)
			for i := range n * k {
				word := uint16(math.Float32bits(rng.Float32()*2-1) >> 16)
				binary.LittleEndian.PutUint16(raw[i*2:], word)
			}
			result, err := QMatMul(x, raw, BF16, n, k)
			if err != nil {
				b.Fatal(err)
			}
			out := make([]float32, n)
			project := func() {
				qmatmulParallelChunks(n/8, k*8, func(lo, hi int) {
					for t := lo; t < hi; t++ {
						col := t * 8
						directBF16F64Tile1x8(&xs[0], &raw[col*k*2], &out[col], k)
					}
				})
			}
			project()
			equal := func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }
			if !slices.EqualFunc(out, result.Storage().F32(), equal) {
				b.Fatalf("direct NEON output differs at %dx%d", k, n)
			}
			b.Run("Go", func(b *testing.B) {
				for b.Loop() {
					if _, err := QMatMul(x, raw, BF16, n, k); err != nil {
						b.Fatal(err)
					}
				}
			})
			b.Run("NEONF64", func(b *testing.B) {
				for b.Loop() {
					project()
				}
			})
		})
	}
}
