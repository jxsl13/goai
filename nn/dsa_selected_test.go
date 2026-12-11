package nn

import (
	"math"
	"slices"
	"sort"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestDSASelectedAttentionMatchesDenseMask(t *testing.T) {
	const seq, heads, dk = 37, 2, 3
	const dim = heads * dk
	qi := tensor.Full(tensor.F64, tensor.Shape{seq, 1}, 1)
	ki := tensor.New(tensor.F64, qi.Shape())
	for i := range seq {
		ki.SetF64(float64(i+1), i, 0)
	}
	for _, test := range []string{"finite", "nonfinite scores", "masked nonfinite value", "signed zeros"} {
		t.Run(test, func(t *testing.T) {
			q := tensor.New(tensor.F64, tensor.Shape{seq, dim})
			k := tensor.New(tensor.F64, q.Shape())
			v := tensor.New(tensor.F64, q.Shape())
			for j := range q.Numel() {
				q.Storage().F64()[j] = math.Sin(float64(j) * .7)
				k.Storage().F64()[j] = math.Cos(float64(j) * .3)
				v.Storage().F64()[j] = float64(j - 7)
			}
			switch test {
			case "nonfinite scores":
				k.SetF64(math.Inf(1), 5, 0)
				q.SetF64(math.NaN(), 7, dk)
			case "masked nonfinite value":
				v.SetF64(math.Float64frombits(0xfff8000000000034), 0, 1)
				v.SetF64(math.Inf(1), 1, dk)
			case "signed zeros":
				for i := range seq {
					v.SetF64(math.Copysign(0, -1), i, 0)
					v.SetF64(-math.SmallestNonzeroFloat64, i, 1)
				}
			}
			for _, top := range []int{1, 2, 4, 8, 9, seq} {
				got, err := DSAAttention(q, k, v, qi, ki, []float64{1}, heads, top, 0.5)
				if err != nil {
					t.Fatal(err)
				}
				want := tensor.New(tensor.F64, q.Shape())
				scores := make([]float64, seq)
				for i := range seq {
					// Strictly increasing index scores select the most recent visible positions.
					keep := func(j int) bool { return j > i-top }
					for h := range heads {
						off := h * dk
						attendMask(q.Storage().F64()[i*dim+off:][:dk], k, v, want, i, off, dk, .5, scores, keep)
					}
				}
				for i, val := range want.Storage().F64() {
					if g, w := math.Float64bits(got.Storage().F64()[i]), math.Float64bits(val); g != w {
						t.Fatalf("top=%d element %d got %x want %x", top, i, g, w)
					}
				}
			}
		})
	}
}

func TestDSASmallRankingCutoff(t *testing.T) {
	const self = 79
	for _, test := range []struct {
		name  string
		score func(int) float64
		fast  bool
	}{
		{"increasing", func(j int) float64 { return float64(j) }, true},
		{"decreasing", func(j int) float64 { return float64(-j) }, true},
		{"tie above cutoff", func(j int) float64 {
			if j < 2 {
				return 100
			}
			return float64(-j)
		}, true},
		{"tie across cutoff", func(j int) float64 {
			if j < 6 {
				return 100
			}
			return 0
		}, false},
		{"NaN at self", func(j int) float64 {
			if j == self {
				return math.NaN()
			}
			return float64(j)
		}, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			candidates := make([]dsaRank, self+1)
			for j := range candidates {
				candidates[j] = dsaRank{j, test.score(j)}
			}
			got := make([]int, self+1)
			if fast := dsaSelectSmall(candidates, 8, got, self); fast != test.fast {
				t.Fatalf("used short selection = %t, want %t", fast, test.fast)
			}
			for j, c := range candidates {
				if c.j != j || math.Float64bits(c.s) != math.Float64bits(test.score(j)) {
					t.Fatalf("modified candidate %d", j)
				}
			}
			if !test.fast {
				for _, mark := range got {
					if mark != 0 {
						t.Fatal("marked candidate before fallback")
					}
				}
				return
			}
			sort.Slice(candidates, func(i, j int) bool { return candidates[i].s > candidates[j].s })
			want := make([]int, self+1)
			remaining := 7
			for _, c := range candidates {
				if c.j != self {
					want[c.j] = self
					remaining--
					if remaining == 0 {
						break
					}
				}
			}
			if !slices.Equal(got, want) {
				t.Fatalf("selected marks %v, want %v", got, want)
			}
		})
	}
}

func TestDSAPartitionPreservesMembershipAndFallback(t *testing.T) {
	const rows, topK, self = 83, 24, 82
	for _, test := range []struct {
		name   string
		mutate func([]dsaRank)
		fast   bool
	}{
		{"distinct", func([]dsaRank) {}, true},
		{"tie above cutoff", func(r []dsaRank) { r[80].s = r[81].s }, true},
		{"tie across cutoff", func(r []dsaRank) { r[58].s = r[59].s }, false},
		{"unordered score", func(r []dsaRank) { r[0].s = math.NaN() }, false},
		{"equal scores", func(r []dsaRank) {
			for i := range r {
				r[i].s = 0
			}
		}, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			ranks := make([]dsaRank, rows)
			for i := range ranks {
				ranks[i] = dsaRank{i, float64(i)}
			}
			test.mutate(ranks)
			original := slices.Clone(ranks)
			got := make([]int, rows)
			if fast := dsaSelectPartition(ranks, topK, got, make([]int, rows-1), self); fast != test.fast {
				t.Fatalf("used partition = %t, want %t", fast, test.fast)
			}
			for i, rank := range ranks {
				if rank.j != original[i].j || math.Float64bits(rank.s) != math.Float64bits(original[i].s) {
					t.Fatalf("modified candidate %d", i)
				}
			}
			want := make([]int, rows)
			if test.fast {
				sort.Slice(original, func(i, j int) bool { return original[i].s > original[j].s })
				remaining := topK - 1
				for _, rank := range original {
					if rank.j == self {
						continue
					}
					want[rank.j] = self
					remaining--
					if remaining == 0 {
						break
					}
				}
			}
			if !slices.Equal(got, want) {
				t.Fatalf("selected marks %v, want %v", got, want)
			}
		})
	}
}

func TestDSARankScoresMatchesOrderedDots(t *testing.T) {
	weights := []float64{1, -0.75, 0.125}
	for _, rows := range []int{1, 7, 8, 9, 17} {
		for _, dim := range []int{0, 1, 7, 16, 65} {
			width := len(weights) * dim
			query, keys := make([]float64, width), make([]float64, rows*width)
			for i := range query {
				query[i] = math.Sin(float64(i*5 + 3))
			}
			for i := range keys {
				keys[i] = math.Cos(float64(i*7 - 1))
			}
			got := make([]dsaRank, rows)
			dsaRankScores(got, query, keys, weights, width, dim)
			if dsaRankTiles != nil && width != 0 {
				packed := make([]dsaRank, rows)
				dsaRankPacked(packed, query, keys, dsaPackKeys(keys, width), weights, width, dim)
				for i, rank := range packed {
					if rank.j != got[i].j || math.Float64bits(rank.s) != math.Float64bits(got[i].s) {
						t.Fatalf("packed rows=%d dim=%d key=%d: got %+v, want %+v", rows, dim, i, rank, got[i])
					}
				}
			}
			for j, c := range got {
				var want float64
				for h, weight := range weights {
					var dot float64
					for i := 0; i < dim; i++ {
						dot += query[h*dim+i] * keys[j*width+h*dim+i]
					}
					if dot > 0 {
						want += weight * dot
					}
				}
				if c.j != j || math.Float64bits(c.s) != math.Float64bits(want) {
					t.Fatalf("rows=%d dim=%d key=%d: got %+v, want %g", rows, dim, j, c, want)
				}
			}
		}
	}
}
