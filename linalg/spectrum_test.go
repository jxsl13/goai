package linalg_test

import (
	"math"
	"runtime"
	"slices"
	"testing"

	"github.com/jxsl13/goai/internal/bench"
	"github.com/jxsl13/goai/linalg"
	"github.com/jxsl13/goai/tensor"
)

func TestJacobiWaveOrder(t *testing.T) {
	prev := runtime.GOMAXPROCS(1)
	defer runtime.GOMAXPROCS(prev)
	for _, shape := range []tensor.Shape{{75, 75}, {129, 49}, {49, 129}, {1025, 25}} {
		a := bench.RandF64(shape, 13)
		runtime.GOMAXPROCS(1)
		u, s, v, err := linalg.SVD(a)
		if err != nil {
			t.Fatal(err)
		}
		runtime.GOMAXPROCS(4)
		up, sp, vp, err := linalg.SVD(a)
		if err != nil {
			t.Fatal(err)
		}
		for _, pair := range [][2]*tensor.Tensor{{u, up}, {s, sp}, {v, vp}} {
			if !slices.Equal(pair[0].Storage().F64(), pair[1].Storage().F64()) {
				t.Fatalf("parallel SVD changed %v", shape)
			}
		}
		checkSpectrum(t, a, s)
	}
}

func checkSpectrum(t *testing.T, a, s *tensor.Tensor) {
	t.Helper()
	vals := s.Storage().F64()
	maxDim := max(a.Shape()[0], a.Shape()[1])
	wantRank := 0
	for _, v := range vals {
		if v > vals[0]*float64(maxDim)*0x1p-52 {
			wantRank++
		}
	}
	if got, err := linalg.Rank(a); err != nil || got != wantRank {
		t.Fatalf("rank %v %v want %v", got, err, wantRank)
	}
	if got, err := linalg.Norm2(a); err != nil || got != vals[0] {
		t.Fatalf("norm2 %v %v want %v", got, err, vals[0])
	}
	wantCond := math.Inf(1)
	if last := vals[len(vals)-1]; last != 0 {
		wantCond = vals[0] / last
	}
	if got, err := linalg.Cond(a); err != nil || got != wantCond {
		t.Fatalf("cond %v %v want %v", got, err, wantCond)
	}
}

func TestDisjointSpectrum(t *testing.T) {
	for _, dtype := range []tensor.Dtype{tensor.F32, tensor.F64} {
		a := tensor.New(dtype, tensor.Shape{129, 9})
		for i := range 129 {
			a.SetF64(math.Sin(float64(i)), i, i%8)
		}
		for _, overlap := range []bool{false, true} {
			if overlap {
				a.SetF64(1, 128, 8)
			}
			u, s, v, err := linalg.SVD(a)
			if err != nil {
				t.Fatal(err)
			}
			checkSpectrum(t, a, s)
			for i := range 129 {
				for j := range 9 {
					var got float64
					for k := range 9 {
						got += u.AtF64(i, k) * s.AtF64(k) * v.AtF64(j, k)
					}
					if math.Abs(got-a.AtF64(i, j)) > 1e-12 {
						t.Fatalf("reconstruction failed at %d,%d", i, j)
					}
				}
			}
		}
	}
}

func TestNormStridedParity(t *testing.T) {
	for _, dtype := range []tensor.Dtype{tensor.F64, tensor.F32, tensor.F16} {
		base := bench.RandF64(tensor.Shape{520, 265}, 21).Cast(dtype)
		rows, err := base.Slice(0, 3, 516)
		if err != nil {
			t.Fatal(err)
		}
		a, err := rows.Slice(1, 2, 263)
		if err != nil {
			t.Fatal(err)
		}
		tr, err := a.Transpose(0, 1)
		if err != nil {
			t.Fatal(err)
		}
		for _, x := range []*tensor.Tensor{a, tr} {
			m, n := x.Shape()[0], x.Shape()[1]
			var fro, inf, one float64
			cols := make([]float64, n)
			for i := range m {
				var sum float64
				for j := range n {
					v := x.AtF64(i, j)
					fro += v * v
					cols[j] += math.Abs(v)
					sum += math.Abs(v)
				}
				inf = max(inf, sum)
			}
			one = slices.Max(cols)
			for _, tc := range []struct {
				fn   func(*tensor.Tensor) (float64, error)
				want float64
			}{{linalg.Norm1, one}, {linalg.NormInf, inf}, {linalg.NormFro, math.Sqrt(fro)}} {
				if got, err := tc.fn(x); err != nil || got != tc.want {
					t.Fatalf("%v %v got %v %v want %v", dtype, x.Shape(), got, err, tc.want)
				}
			}
		}
	}
}
