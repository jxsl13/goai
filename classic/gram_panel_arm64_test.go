//go:build !purego && !race

package classic

import (
	"math"
	"runtime"
	"testing"
)

func TestDenseGramPanel(t *testing.T) {
	for _, workers := range []int{1, 4} {
		old := runtime.GOMAXPROCS(workers)
		defer runtime.GOMAXPROCS(old)
		for _, d := range []int{32, 33, 63, 97, 128, 159, 257, 511, 512} {
			n := 73
			if d == 257 {
				n = 521
			}
			x, y, _ := (olsCase{"panel", n, d, 0, false}).data()
			for _, ols := range []bool{false, true} {
				size := d
				var mean, target []float64
				if ols {
					size += 2
					target = y
				} else {
					mean = x[0]
				}
				data, stride := gramStorage(size)
				denseGramPanel(data, stride, x, mean, target)
				ref := make([]float64, len(data))
				row := make([]float64, size)
				for i, r := range x {
					if ols {
						copy(row, r)
						row[d] = 1
						row[d+1] = y[i]
					} else {
						for j, v := range r {
							row[j] = v - mean[j]
						}
					}
					for a, v := range row {
						dst := ref[a*stride:][:a+1]
						for b, w := range row[:a+1] {
							dst[b] = math.FMA(v, w, dst[b])
						}
					}
				}
				for a := range size {
					for b := 0; b <= a; b++ {
						j := a*stride + b
						if data[j] != ref[j] {
							t.Fatalf("workers=%d d=%d ols=%v [%d,%d] got %g want %g", workers, d, ols, a, b, data[j], ref[j])
						}
					}
				}
			}
		}
	}
}

func TestPCAOrderedSum(t *testing.T) {
	for _, d := range []int{8, 9, 10, 11, 12, 13, 14, 15, 16, 97, 100, 513} {
		x, _, _ := (olsCase{"mean", 1031, d, 0, false}).data()
		got, want := make([]float64, d), make([]float64, d)
		n := pcaSumPrefix(got, x)
		if n != 1028 {
			t.Fatalf("processed %d rows", n)
		}
		for _, row := range x[:n] {
			for j, v := range row {
				want[j] += v
			}
		}
		for j, v := range got {
			if v != want[j] {
				t.Fatalf("d=%d j=%d sum=%g want %g", d, j, v, want[j])
			}
		}
	}
}
