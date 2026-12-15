package nlp

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestQwen35OrderedDeltaHead(t *testing.T) {
	for _, width := range []int{7, 8, 16, 24, 32, 48, 64, 96, 128} {
		t.Run(fmt.Sprint(width), func(t *testing.T) {
			rng := rand.New(rand.NewPCG(19, 83))
			randomize := func(dst []float32) {
				for i := range dst {
					dst[i] = (2*rng.Float32() - 1) * .125
				}
			}
			stateIndex := func(value, key int) int {
				if width%8 != 0 {
					return value*width + key
				}
				return (value/8*width+key)*8 + value%8
			}
			scalar, packed := make([]float32, width*width), make([]float32, width*width)
			randomize(scalar)
			for j := range width {
				for i := range width {
					packed[stateIndex(j, i)] = scalar[j*width+i]
				}
			}
			query, key, value := make([]float32, width), make([]float32, width), make([]float32, width)
			want, got := make([]float32, width), make([]float32, width)
			equal := func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }
			for pos := range 12 {
				randomize(query)
				randomize(key)
				randomize(value)
				decay, beta := .5+.5*rng.Float32(), rng.Float32()
				scale := float32(1 / math.Sqrt(float64(width)))
				qwen35DeltaHeadScalar(scalar, want, query, key, value, decay, beta, scale)
				qwen35DeltaHead(packed, got, query, key, value, decay, beta, scale)
				if !slices.EqualFunc(got, want, equal) {
					t.Fatalf("position %d changed the recurrent output", pos)
				}
				for j := range width {
					for i := range width {
						if !equal(packed[stateIndex(j, i)], scalar[j*width+i]) {
							t.Fatalf("position %d changed state (%d, %d)", pos, j, i)
						}
					}
				}
			}
		})
	}
}
