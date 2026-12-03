//go:build darwin && arm64 && goexperiment.simd

package classic

import (
	"math/rand/v2"
	"testing"
)

func TestKNNDotMasks(t *testing.T) {
	if !knnPackedAvailable {
		t.Skip("requires ARM dot product")
	}
	rng := rand.New(rand.NewPCG(73, 52))
	for _, groups := range []int{1, 4, 5, 32} {
		const tiles = 4
		codes := make([]uint32, tiles*groups*knnTile)
		q := make([]uint32, groups)
		for j := range q {
			q[j] = rng.Uint32()
		}
		norms := make([]int32, tiles*knnTile)
		scores := make([]int32, len(norms))
		for i := range norms {
			for j, word := range q {
				for k := range 4 {
					c := byte(rng.Uint32())
					codes[(i/knnTile*groups+j)*knnTile+i%knnTile] |= uint32(c) << uint(8*k)
					v := int32(c)
					norms[i] += v * v
					scores[i] += v*v - 2*v*int32(byte(word>>(8*k)))
				}
			}
		}
		for _, score := range scores {
			for _, limit := range []int32{score - 1, score, score + 1} {
				var masks [tiles + 2]uint64
				const guard = 0xDEADBEEF
				masks[0], masks[tiles+1] = guard, guard
				knnDotMasks(&masks[1], &codes[0], &q[0], &norms[0], groups, tiles, limit)
				if masks[0] != guard || masks[tiles+1] != guard {
					t.Fatal("mask output exceeded its tile count")
				}
				for i, value := range scores {
					got := masks[1+i/knnTile] >> (4 * (i % knnTile)) & 15
					want := uint64(0)
					if value <= limit {
						want = 15
					}
					if got != want {
						t.Fatalf("groups=%d point=%d score=%d limit=%d: mask %x, want %x", groups, i, value, limit, got, want)
					}
				}
			}
		}
	}
}
