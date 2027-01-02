//go:build !purego

package realfft

import (
	"fmt"
	"testing"
)

func BenchmarkSplitContiguous(b *testing.B) {
	for _, n := range []int{64, 128, 256, 512, 1024} {
		s, d := make([]complex128, n), make([]complex128, n)
		r := cpuPlan(n).rotations
		for i := range s {
			s[i] = complex(float64(i), float64(2*i))
		}
		b.Run(fmt.Sprintf("%d/strided", n), func(b *testing.B) {
			for b.Loop() {
				splitBins(&d[1], &s[1], &s[n-2], &r[1], 1, (n-1)/2, .5)
			}
		})
		b.Run(fmt.Sprintf("%d/contiguous", n), func(b *testing.B) {
			for b.Loop() {
				splitContiguous(&d[0], &s[0], &r[0], n, .5)
			}
		})
	}
}

func TestSplitContiguous(t *testing.T) {
	for _, n := range []int{64, 124, 128, 132, 192, 256, 384, 512, 1024, 2048} {
		src := make([]complex128, n)
		roots := cpuPlan(n).rotations
		for i := range src {
			src[i] = complex(float64(i%13-6)/7, float64(i%19-9)/17)
		}
		for _, scale := range []float64{.5, 1} {
			want := make([]complex128, n)
			splitBins(&want[1], &src[1], &src[n-2], &roots[1], 1, (n-1)/2, scale)
			got := make([]complex128, n+1)
			got[0], got[n] = 3, 9
			splitContiguous(&got[0], &src[0], &roots[0], n, scale)
			if got[0] != 3 || got[n] != 9 {
				t.Fatalf("n=%d guard overwritten", n)
			}
			for i := 1; i < n-1; i++ {
				if got[i] != want[i] {
					t.Fatalf("n=%d scale=%g bin=%d got %v want %v", n, scale, i, got[i], want[i])
				}
			}
		}
	}
}

// Compare chained passes against the same butterflies with ordinary
// complex storage at every boundary. A fused first pass starts at index 1.
func TestPackedRadixFour(t *testing.T) {
	for _, n := range []int{16, 32, 64, 128, 192, 256, 320, 448, 512, 768, 1024, 2048, 4096} {
		p := cpuPlan(n)
		for _, start := range []int{0, 1} {
			left, right := make([]complex128, n+2), make([]complex128, n+2)
			left[0], left[n+1], right[0], right[n+1] = 1, 2, 3, 4
			src, dst := left[1:n+1], right[1:n+1]
			a, b := make([]complex128, n), make([]complex128, n)
			for i := range src {
				src[i] = complex(float64(i%11-5)/13, float64(i%23-11)/19)
			}
			copy(a, src)
			for i := start; i < len(p.stages); i++ {
				a, b = runStages(p.stages[i:i+1], a, b)
			}
			got, _ := runStages(p.stages[start:], src, dst)
			if left[0] != 1 || left[n+1] != 2 || right[0] != 3 || right[n+1] != 4 {
				t.Fatalf("n=%d start=%d guard overwritten", n, start)
			}
			for i, v := range a {
				if got[i] != v {
					t.Fatalf("n=%d start=%d bin=%d got %v want %v", n, start, i, got[i], v)
				}
			}
		}
	}
}

func TestStoreRow64(t *testing.T) {
	for _, n := range []int{8, 24, 128, 256, 512, 768, 1024} {
		src := make([]complex128, n/2)
		for i := range src {
			src[i] = complex(float64(i-31), float64(57-i))
		}
		for _, scale := range []float64{1, 1 / float64(n), .123} {
			dst := make([]float64, n+2)
			dst[0], dst[n+1] = 7, 9
			if !storeRow(dst[1:n+1], src, scale) || dst[0] != 7 || dst[n+1] != 9 {
				t.Fatalf("n=%d output bounds", n)
			}
			for i, v := range src {
				if dst[2*i+1] != real(v)*scale || dst[2*i+2] != -imag(v)*scale {
					t.Fatalf("n=%d scale=%g pair=%d", n, scale, i)
				}
			}
		}
	}
}
