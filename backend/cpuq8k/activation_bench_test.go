//go:build q8k && cgo && (arm64 || amd64) && (darwin || linux)

package cpuq8k_test

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpuq8k"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// BenchmarkResidentProjection includes activation preparation and output
// allocation. A four-row projection exposes their cost for a single tile.
func BenchmarkResidentProjection(b *testing.B) {
	p, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		b.Skip("requires a supported CPU vector instruction set")
	}
	for _, qt := range []gguf.QuantType{gguf.Q4_K, gguf.Q6_K} {
		for _, shape := range [][2]int{{4, 256}, {4, 2048}, {4, 8192}, {256, 2048}, {2048, 2048}, {2048, 5632}} {
			rows, cols := shape[0], shape[1]
			b.Run(fmt.Sprintf("%v/%dx%d", qt, rows, cols), func(b *testing.B) {
				x := tensor.New(tensor.F32, tensor.Shape{1, cols})
				rng := rand.New(rand.NewPCG(7927, 34081))
				for i := range x.Storage().F32() {
					x.Storage().F32()[i] = 2*rng.Float32() - 1
				}
				// Repeat one valid encoded row. Every call streams the same
				// number of weight bytes as a dense resident projection.
				row, err := gguf.Quantize(x, qt)
				if err != nil {
					b.Fatal(err)
				}
				weight := make([]byte, rows*len(row))
				for i := range rows {
					copy(weight[i*len(row):], row)
				}
				w, err := p.(backend.ResidentQuantMatMuler).UploadQuant(weight, uint32(qt), rows, cols)
				if err != nil {
					b.Fatal(err)
				}
				defer w.Close()
				b.ReportAllocs()
				for b.Loop() {
					if _, err := w.QMatMul(x); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
