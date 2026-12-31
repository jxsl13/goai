package classic

import (
	"math"
	"slices"
	"testing"
)

var densityCases = []struct {
	name string
	n, d int
	eps  float64
}{
	{"line", 2048, 1, .1},
	{"plane", 2048, 2, .5},
	{"dense", 2048, 8, 100},
	{"blobs", 2048, 20, 6},
	{"sparse", 4000, 20, 2},
}

func BenchmarkClusterDensity(b *testing.B) {
	for _, tc := range densityCases {
		b.Run(tc.name, func(b *testing.B) {
			x, _ := spatialData(tc.n, tc.d)
			for b.Loop() {
				if _, err := NewDBSCAN(WithDBSCANEps(tc.eps)).Fit(x); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkLloyd(b *testing.B) {
	x, _ := spatialData(4000, 20)
	for b.Loop() {
		if _, _, err := KMeans(x, x[:8], 20); err != nil {
			b.Fatal(err)
		}
	}
}

// Compare both membership and discovery order with a direct graph traversal.
func TestDBSCANOptimized(t *testing.T) {
	for _, d := range []int{1, 2, 3, 4, 7, 8, 15, 16, 19, 32, 128} {
		x, _ := spatialData(353, d)
		for i := range x {
			if i%7 == 0 {
				x[i] = x[0]
			}
		}
		for _, metric := range []DBSCANMetric{DBSCANEuclidean, DBSCANManhattan} {
			for _, eps := range []float64{.01, .5, 2, 6, math.Sqrt(squaredEuclidean(x[1], x[2])), 10000} {
				m := NewDBSCAN(WithDBSCANEps(eps), WithDBSCANMetric(metric), WithDBSCANMinSamples(7))
				got, err := m.Fit(x)
				if err != nil {
					t.Fatal(err)
				}
				want := make([]int, len(x))
				neighbors := make([][]int, len(x))
				for i, a := range x {
					want[i] = -1
					for j, b := range x {
						if m.dist(a, b, eps*eps) {
							neighbors[i] = append(neighbors[i], j)
						}
					}
					if m.core[i] != (len(neighbors[i]) >= 7) {
						t.Fatalf("core d=%d metric=%v eps=%g i=%d", d, metric, eps, i)
					}
				}
				id := 0
				for i := range x {
					if want[i] != -1 || !m.core[i] {
						continue
					}
					queue := []int{i}
					want[i] = id
					for len(queue) > 0 {
						cur := queue[0]
						queue = queue[1:]
						for _, j := range neighbors[cur] {
							if want[j] == -1 {
								want[j] = id
								if m.core[j] {
									queue = append(queue, j)
								}
							}
						}
					}
					id++
				}
				if !slices.Equal(got, want) {
					t.Fatalf("labels d=%d metric=%v eps=%g", d, metric, eps)
				}
			}
		}
	}
}

func TestDBSCANSharedBorder(t *testing.T) {
	// The right component starts first in input order. The middle point
	// touches one core from each component and cannot expand either one.
	x := [][]float64{{2}, {1}, {0}}
	for range 40 {
		x = append(x, []float64{-1}, []float64{3})
	}
	m := NewDBSCAN(WithDBSCANEps(1), WithDBSCANMinSamples(4))
	labels, err := m.Fit(x)
	if err != nil || m.core[1] || !slices.Equal(labels[:3], []int{0, 0, 1}) {
		t.Fatalf("shared border %v %v", labels, err)
	}
}

// Exercise the final partial tile and both sides of the floating-point
// threshold. Labels alone can hide a missed edge in a connected component.
func TestRadiusCandidatesBoundary(t *testing.T) {
	for _, d := range []int{2, 4, 5, 6, 8, 9, 15, 17, 20, 127} {
		x, _ := spatialData(517, d)
		p := newPackedIndex(x)
		if d > 2 && p == nil {
			if !knnPackedAvailable {
				continue
			}
			t.Fatal("expected packed index")
		}
		masks := make([]uint64, (len(x)+knnTile-1)/knnTile)
		var buf []int
		for i := range 24 {
			q := x[i]
			r := math.Sqrt(squaredEuclidean(q, x[i+1]))
			for _, eps := range []float64{math.Nextafter(r, 0), r, math.Nextafter(r, math.Inf(1))} {
				eps2 := eps * eps
				if d == 2 {
					g := newPlaneGrid(x, eps)
					if g == nil {
						continue
					}
					count := 0
					for _, row := range x {
						if squaredEuclidean(q, row) <= eps2 {
							count++
						}
					}
					if !g.core(i, q, eps2, count) || g.core(i, q, eps2, count+1) {
						t.Fatalf("grid boundary query=%d eps=%g", i, eps)
					}
					continue
				} else {
					buf, _ = p.radiusCandidates(q, eps, eps2, masks, buf[:0], 0)
				}
				slices.Sort(buf)
				var want []int
				for j, row := range x {
					if squaredEuclidean(q, row) <= eps2 {
						want = append(want, j)
					}
				}
				if !slices.Equal(buf, want) {
					t.Fatalf("d=%d query=%d eps=%g got %d want %d", d, i, eps, len(buf), len(want))
				}
			}
		}
	}
}
