//go:build darwin && !purego

package classic

import (
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func BenchmarkDotThree(b *testing.B) {
	if !knnPackedAvailable {
		b.Skip()
	}
	for _, d := range []int{20, 32, 64, 128} {
		x, _ := knnGeometryData(4096, d, "uniform")
		p := buildPackedIndex(x, 1)
		q := p.codes[:3*p.groups]
		dst := make([]int32, 3*4096)
		var mins [3][16]int32
		b.Run(fmt.Sprintf("%d/single", d), func(b *testing.B) {
			for b.Loop() {
				for j := range 3 {
					knnDotScores(&dst[j*4096], &p.codes[0], &q[j*p.groups], &p.norms[0], p.groups, 256, &mins[j])
				}
			}
		})
		b.Run(fmt.Sprintf("%d/triple", d), func(b *testing.B) {
			for b.Loop() {
				knnDotThree(&dst[0], &p.codes[0], &q[0], &p.norms[0], p.groups, 256, &mins)
			}
		})
	}
}

func TestKNNDotThree(t *testing.T) {
	if !knnPackedAvailable {
		t.Skip("requires ARM dot products")
	}
	rng := rand.New(rand.NewPCG(4, 17))
	for _, groups := range []int{1, 4, 5, 16, 31, 32, 33, 196, 256} {
		for _, tiles := range []int{1, 3, 32, 256} {
			n := tiles * knnTile
			codes, queries := make([]uint32, n*groups), make([]uint32, 3*groups)
			norms := make([]int32, n)
			for i := range codes {
				codes[i] = rng.Uint32()
			}
			for i := range queries {
				queries[i] = rng.Uint32()
			}
			for i := range norms {
				norms[i] = int32(rng.Uint32N(65025 * 4 * uint32(groups)))
			}
			var mins [3][knnTile]int32
			got := make([]int32, 3*n+2)
			got[0], got[3*n+1] = math.MinInt32, math.MaxInt32
			knnDotThree(&got[1], &codes[0], &queries[0], &norms[0], groups, tiles, &mins)
			if got[0] != math.MinInt32 || got[3*n+1] != math.MaxInt32 {
				t.Fatal("score overrun")
			}
			want := make([]int32, n)
			for j := range 3 {
				var ref [knnTile]int32
				knnDotScores(&want[0], &codes[0], &queries[j*groups], &norms[0], groups, tiles, &ref)
				if mins[j] != ref || !slices.Equal(got[1+j*n:1+(j+1)*n], want) {
					t.Fatalf("groups=%d tiles=%d query=%d", groups, tiles, j)
				}
			}
		}
	}
}

func TestKNNTripleRanks(t *testing.T) {
	if !knnPackedAvailable {
		t.Skip("requires ARM dot products")
	}
	var s knnScratch
	for _, tc := range []struct{ n, d int }{{512, 64}, {527, 1024}, {4111, 129}, {4129, 64}, {8193, 32}} {
		x, _ := knnGeometryData(tc.n+3, tc.d, "uniform")
		train, queries := x[:tc.n], x[tc.n:]
		if tc.n == 527 {
			// Concentrate the projection so even an endpoint qualifies.
			for j := range train {
				train[j][0] *= 16
			}
		}
		for _, k := range []int{1, 7, 16} {
			cfg := knnConfig{k: k, metric: KNNEuclidean}
			p := newPackedKNNSearch(train, cfg)
			if p == nil {
				t.Fatal("expected packed index")
			}
			// Include exact matches in a later block and in a partial tile.
			for i := range 3 {
				queries[i] = train[p.order[tc.n/2+i]]
			}
			if tc.n == 527 {
				queries[0] = train[p.order[tc.n-1]]
			}
			if !p.nearestThree(queries, &s) {
				t.Fatalf("expected shared scan for %v", tc)
			}
			for i, q := range queries {
				got, want := s.triple[i].ranked(), nearest(train, q, cfg)
				if !slices.Equal(got, want) {
					t.Fatalf("%v k=%d q=%d got %v want %v", tc, k, i, got, want)
				}
			}
			bad := slices.Clone(queries)
			bad[2] = slices.Clone(queries[2])
			bad[2][0] = math.NaN()
			if p.nearestThree(bad, &s) {
				t.Fatal("accepted NaN query")
			}
		}
	}
}
