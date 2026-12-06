package gguf

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func BenchmarkPortableBF16DecodePilot(b *testing.B) {
	for _, rows := range []int{2, 4} {
		for _, dims := range [][2]int{{576, 576}, {576, 1536}, {576, 8192}, {2048, 2048}, {2048, 5632}, {2048, 32000}} {
			k, n := dims[0], dims[1]
			b.Run(fmt.Sprintf("%d/%dx%d", rows, k, n), func(b *testing.B) {
				rng := rand.New(rand.NewPCG(50, 12))
				x := tensor.New(tensor.F32, tensor.Shape{rows, k})
				for i := range rows * k {
					x.Storage().F32()[i] = rng.Float32()*2 - 1
				}
				raw := make([]byte, n*k*2)
				for i := range n * k {
					word := uint16(math.Float32bits(rng.Float32()*2-1) >> 16)
					binary.LittleEndian.PutUint16(raw[2*i:], word)
				}
				result, err := QMatMul(x, raw, BF16, n, k)
				if err != nil {
					b.Fatal(err)
				}
				bits := make([]byte, 4*rows*n)
				for i, v := range result.Storage().F32() {
					binary.LittleEndian.PutUint32(bits[4*i:], math.Float32bits(v))
				}
				b.Logf("hash %x", sha256.Sum256(bits))
				for b.Loop() {
					if _, err := QMatMul(x, raw, BF16, n, k); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
