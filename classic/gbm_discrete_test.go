package classic

import (
	"math"
	"math/rand/v2"
	"reflect"
	"slices"
	"sort"
	"testing"
)

// Reconstruct the original sorted quantiles independently, including
// the redundant maximum threshold and all empty bins.
func sortedHistReference(x [][]float64, depth, minLeaf, bins int) *histBuilder {
	n, d := len(x), len(x[0])
	b := &histBuilder{n: n, d: d, maxDepth: depth, minLeaf: minLeaf, nbins: bins, edges: make([][]float64, d), binned: make([]uint16, n*d), hist: make([][]histBin, depth), idxbuf: make([]int, n), contrib: make([]float64, n), leafSums: make([]float64, bins)}
	for level := range depth {
		b.hist[level] = make([]histBin, d*bins)
	}
	col := make([]float64, n)
	for f := range d {
		for i, r := range x {
			col[i] = r[f]
		}
		slices.Sort(col)
		var edges []float64
		for q := 1; q < bins; q++ {
			v := col[q*n/bins]
			if len(edges) == 0 || v > edges[len(edges)-1] {
				edges = append(edges, v)
			}
		}
		b.edges[f] = edges
		for i, r := range x {
			b.binned[i*d+f] = uint16(sort.SearchFloat64s(edges, r[f]))
		}
	}
	return b
}

func TestDiscreteGBMMatchesSorted(t *testing.T) {
	rng := rand.New(rand.NewPCG(1234, 521))
	for _, shape := range [][4]int{{128, 16, 2, 2}, {257, 17, 2, 255}, {541, 33, 8, 7}, {521, 65, 256, 1024}, {1031, 129, 2, 255}, {301, 35, 7, 3}, {513, 31, 2, 17}} {
		n, d, k, bins := shape[0], shape[1], shape[2], shape[3]
		x, y := gmmRows(n, d), make([]float64, n)
		for i, r := range x {
			for j := range r {
				r[j] = float64(rng.IntN(k))
			}
			r[1] = 0
			r[2] = 255
			r[3] = 1
			r[4] = 0
			r[5] = r[0]
			if d == 35 {
				r[0] = rng.NormFloat64()
			}
			y[i] = rng.Float64() - .5
		}
		x[0][3] = 0
		x[0][4] = 1
		fast, ref := newHistBuilder(x, n, d, 4, 2, bins), sortedHistReference(x, 4, 2, bins)
		for i, v := range fast.binned {
			if v != ref.binned[i] {
				t.Fatalf("%v code %d got %d want %d", shape, i, v, ref.binned[i])
			}
		}
		order := rng.Perm(n)
		for _, idx := range [][]int{order[:31], order[:32], order[:n/2], allIndices(n), order, allIndices(n)} {
			for _, newton := range []bool{false, true} {
				fast.newton, ref.newton = newton, newton
				a, b := fast.grow(y, idx), ref.grow(y, idx)
				if !reflect.DeepEqual(a, b) || !slices.Equal(fast.contrib, ref.contrib) {
					t.Fatalf("tree mismatch shape=%v rows=%d newton=%t", shape, len(idx), newton)
				}
				fast.buildHist(idx, 0)
				for f := range d {
					var sums [256]float64
					var counts [256]int32
					for _, i := range idx {
						bin := int(fast.binned[i*d+f])
						if fast.flat {
							bin -= f * fast.nbins
						}
						sums[bin] += y[i]
						counts[bin]++
					}
					for j := 0; j <= len(fast.edges[f]); j++ {
						v := fast.hist[0][f*fast.nbins+j]
						if v.sum != sums[j] || v.cnt != counts[j] {
							t.Fatalf("%v histogram %d/%d", shape, f, j)
						}
					}
				}
			}
		}
	}
}

func TestByteColumnFallback(t *testing.T) {
	b := histBuilder{n: 128, d: 1, nbins: 255, edges: make([][]float64, 1), binned: make([]uint16, 128)}
	x := gmmRows(128, 1)
	for _, v := range []float64{-1, 256, math.Copysign(0, -1), math.NaN(), math.Inf(1), math.Nextafter(1, 0)} {
		x[127][0] = v
		if b.binByteColumn(x, 0) {
			t.Fatalf("accepted %g", v)
		}
	}
}

func TestHistogramPairBoundary(t *testing.T) {
	const d, n = 35, 131077
	b := histBuilder{n: n, d: d, flat: true, nbins: 2, edges: make([][]float64, d), binned: make([]uint16, n*d), hist: [][]histBin{make([]histBin, d*2)}, y: make([]float64, n)}
	for f := range d {
		b.edges[f] = []float64{0}
	}
	for i := range n {
		b.y[i] = math.Sin(float64(i))
		for f := range d {
			bin := (i + f) % 2
			if f == 1 {
				bin = 1
			}
			b.binned[i*d+f] = uint16(2*f + bin)
		}
	}
	idx := allIndices(n)
	slices.Reverse(idx)
	for _, size := range []int{65535, 65536, n} {
		b.buildHist(idx[:size], 0)
		var want [2 * d]histBin
		for _, i := range idx[:size] {
			for _, code := range b.binned[i*d:][:d] {
				want[code].cnt++
				want[code].sum += b.y[i]
			}
		}
		if !slices.Equal(b.hist[0], want[:]) {
			t.Fatalf("sum or count mismatch for %d samples", size)
		}
	}
}
