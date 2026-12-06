package cpu

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkResidentBF16Single(b *testing.B) {
	if gemmHasAVX512 {
		b.Fatal("the native AVX2 benchmark requires AVX-512 dispatch to be disabled")
	}
	if !bf16CheckpointSupported {
		b.Skip("packed BF16 projection instructions unavailable")
	}
	for _, dims := range [][2]int{{576, 576}, {576, 592}, {576, 1536}, {576, 8192}, {2048, 5632}, {2048, 32000}} {
		k, n := dims[0], dims[1]
		b.Run(fmt.Sprintf("%dx%d", k, n), func(b *testing.B) {
			random := rand.New(rand.NewPCG(50, 12))
			x := tensor.New(tensor.F32, tensor.Shape{1, k})
			for i := range x.Numel() {
				x.Storage().F32()[i] = random.Float32()*2 - 1
			}
			raw := make([]byte, n*k*2)
			for i := range n * k {
				binary.LittleEndian.PutUint16(raw[2*i:], uint16(math.Float32bits(random.Float32()*2-1)>>16))
			}
			weight, err := std.UploadQuant(raw, uint32(gguf.BF16), n, k)
			if err != nil {
				b.Fatal(err)
			}
			defer weight.Close()
			out, err := weight.QMatMul(x)
			if err != nil {
				b.Fatal(err)
			}
			bits := make([]byte, 4*n)
			for i, value := range out.Storage().F32() {
				binary.LittleEndian.PutUint32(bits[4*i:], math.Float32bits(value))
			}
			b.Logf("hash %x", sha256.Sum256(bits))
			for b.Loop() {
				if _, err := weight.QMatMul(x); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
