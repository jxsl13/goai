//go:build darwin && arm64 && goexperiment.simd

package cpu

import (
	"math"
	"testing"
)

const (
	gemmAMXGenerationRowPeriod = 13
	gemmAMXGenerationColPeriod = 15
	gemmAMXGenerationPoison    = uint32(0x7fc0beef)
)

// Retain the destination after each benchmark so the complete GEMM remains
// observable to the compiler. The timed operation itself overwrites it.
var gemmAMXGenerationBenchOutput []float32

func gemmAMXGenerationA(i, p int) float32 {
	return float32((i+3*p+1)%gemmAMXGenerationRowPeriod-6) / 16
}

func gemmAMXGenerationB(p, j int) float32 {
	return float32((5*p+2*j+3)%gemmAMXGenerationColPeriod-7) / 32
}

// gemmAMXGenerationOracle exploits the periodic dyadic fixture: it computes
// every distinct dot product once, then validation maps every output element
// to its residue class. This keeps the large-cell warmup check linear in the
// output size instead of performing a second full GEMM.
func gemmAMXGenerationOracle(k int) []float64 {
	want := make([]float64, gemmAMXGenerationRowPeriod*gemmAMXGenerationColPeriod)
	for i := 0; i < gemmAMXGenerationRowPeriod; i++ {
		for j := 0; j < gemmAMXGenerationColPeriod; j++ {
			var sum float64
			for p := 0; p < k; p++ {
				sum += float64(gemmAMXGenerationA(i, p)) * float64(gemmAMXGenerationB(p, j))
			}
			want[i*gemmAMXGenerationColPeriod+j] = sum
		}
	}
	return want
}

func checkGemmAMXGenerationWarmup(b *testing.B, got []float32, want []float64, m, k, n int) {
	b.Helper()
	const rtol, atol = 2e-3, 1e-4
	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			idx := i*n + j
			v := got[idx]
			if math.Float32bits(v) == gemmAMXGenerationPoison {
				b.Fatalf("%dx%dx%d: output %d retained its poison sentinel", m, k, n, idx)
			}
			vf := float64(v)
			if math.IsNaN(vf) || math.IsInf(vf, 0) {
				b.Fatalf("%dx%dx%d: output %d is not finite: %v", m, k, n, idx, v)
			}
			expect := want[(i%gemmAMXGenerationRowPeriod)*gemmAMXGenerationColPeriod+j%gemmAMXGenerationColPeriod]
			diff := math.Abs(vf - expect)
			limit := atol + rtol*math.Abs(expect)
			if diff > limit {
				b.Fatalf("%dx%dx%d: output %d got %v want %v (diff %g > %g)", m, k, n, idx, v, expect, diff, limit)
			}
		}
	}
}

func benchGemmAMXGeneration(b *testing.B, m, k, n int) {
	b.StopTimer()
	if gemmF32AMX == nil {
		b.Skip("raw AMX unavailable on this host")
	}

	a := make([]float32, m*k)
	for i := 0; i < m; i++ {
		for p := 0; p < k; p++ {
			a[i*k+p] = gemmAMXGenerationA(i, p)
		}
	}
	bm := make([]float32, k*n)
	for p := 0; p < k; p++ {
		for j := 0; j < n; j++ {
			bm[p*n+j] = gemmAMXGenerationB(p, j)
		}
	}
	c := make([]float32, m*n)
	for i := range c {
		c[i] = math.Float32frombits(gemmAMXGenerationPoison)
	}

	if !gemmF32AMXCompute(a, bm, c, m, k, n) {
		b.Fatalf("%dx%dx%d: AMX path unexpectedly unsupported", m, k, n)
	}
	checkGemmAMXGenerationWarmup(b, c, gemmAMXGenerationOracle(k), m, k, n)

	b.ReportAllocs()
	b.ResetTimer()
	b.StartTimer()
	for range b.N {
		if !gemmF32AMXCompute(a, bm, c, m, k, n) {
			b.Fatalf("%dx%dx%d: AMX path unexpectedly unsupported", m, k, n)
		}
	}
	b.StopTimer()
	gemmAMXGenerationBenchOutput = c
}

func BenchmarkGemmAMXGeneration(b *testing.B) {
	shapes := []struct {
		name    string
		m, k, n int
	}{
		{"m32_k64_n32", 32, 64, 32},
		{"m64_k64_n64", 64, 64, 64},
		{"m256_k256_n256", 256, 256, 256},
		{"m1024_k1024_n1024", 1024, 1024, 1024},
		{"m512_k2048_n4096", 512, 2048, 4096},
	}
	for _, shape := range shapes {
		b.Run(shape.name, func(b *testing.B) {
			benchGemmAMXGeneration(b, shape.m, shape.k, shape.n)
		})
	}
}
