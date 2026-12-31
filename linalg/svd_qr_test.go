package linalg

import (
	"fmt"
	"math"
	"math/bits"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestReducedSVDFactors(t *testing.T) {
	for _, shape := range [][2]int{{256, 8}, {512, 17}, {1025, 25}, {97, 97}, {111, 96}, {513, 96}} {
		m, n := shape[0], shape[1]
		t.Run(fmt.Sprintf("%dx%d", m, n), func(t *testing.T) {
			rng := rand.New(rand.NewPCG(8, 19))
			base := tensor.New(tensor.F64, tensor.Shape{m + 1, n + 3})
			for i := range base.Storage().F64() {
				base.Storage().F64()[i] = rng.NormFloat64()
			}
			orig := slices.Clone(base.Storage().F64())
			a, err := base.Slice(0, 1, m+1)
			if err != nil {
				t.Fatal(err)
			}
			a, err = a.Slice(1, 2, n+2)
			if err != nil {
				t.Fatal(err)
			}
			for _, dtype := range []tensor.Dtype{tensor.F64, tensor.F32} {
				x := a.Cast(dtype)
				if _, ok := reducedSVD(x, m, n, false, true); !ok {
					t.Fatal("unexpected fallback")
				}
				checkReduced(t, x)
				wide, err := x.Transpose(0, 1)
				if err != nil {
					t.Fatal(err)
				}
				checkReduced(t, wide)
			}
			if !slices.Equal(orig, base.Storage().F64()) {
				t.Fatal("modified strided input")
			}
		})
	}
}

func checkReduced(t *testing.T, a *tensor.Tensor) {
	t.Helper()
	m, n := a.Shape()[0], a.Shape()[1]
	p := min(m, n)
	u, s, v, err := SVD(a)
	if err != nil {
		t.Fatal(err)
	}
	us, vs, values := u.Storage().F64(), v.Storage().F64(), s.Storage().F64()
	if got, err := Norm2(a); err != nil || got != values[0] {
		t.Fatalf("Norm2 %g %v", got, err)
	}
	if got, err := Rank(a); err != nil || got != p {
		t.Fatalf("Rank %d %v", got, err)
	}
	if got, err := Cond(a); err != nil || got != values[0]/values[p-1] {
		t.Fatalf("Cond %g %v", got, err)
	}
	for k, sk := range values {
		if !(sk > 0) || k > 0 && sk > values[k-1] {
			t.Fatalf("invalid singular value %d %g", k, sk)
		}
	}
	for _, mat := range []*tensor.Tensor{u, v} {
		data := mat.Storage().F64()
		for i := range p {
			for j := 0; j <= i; j++ {
				var dot float64
				for k := range mat.Shape()[0] {
					dot += data[k*p+i] * data[k*p+j]
				}
				if i == j {
					dot--
				}
				if !(math.Abs(dot) < 1e-11) {
					t.Fatalf("orthogonality %d %d %g", i, j, dot)
				}
			}
		}
	}
	var residual, norm float64
	for i := range m {
		for j := range n {
			var sum float64
			for k, sk := range values {
				sum += us[i*p+k] * sk * vs[j*p+k]
			}
			x := a.AtF64(i, j)
			residual += (sum - x) * (sum - x)
			norm += x * x
		}
	}
	if !(math.Sqrt(residual/norm) < 2e-12) {
		t.Fatalf("reconstruction residual %g", math.Sqrt(residual/norm))
	}
	inv, err := Pinv(a)
	if err != nil {
		t.Fatal(err)
	}
	// Compare the implicit expansion to the explicit product V Σ⁺ Uᵀ.
	var delta, ref float64
	for i := range n {
		for j := range m {
			var sum float64
			for k, sk := range values {
				sum += vs[i*p+k] / sk * us[j*p+k]
			}
			diff := sum - inv.AtF64(i, j)
			delta += diff * diff
			ref += sum * sum
		}
	}
	if !(math.Sqrt(delta/ref) < 1e-11) {
		t.Fatalf("inverse residual %g", math.Sqrt(delta/ref))
	}
}

func TestReducedSVDGuard(t *testing.T) {
	// Orthogonal sign columns with repeated singular values. The last
	// column controls the condition number independently of the others.
	for _, shape := range [][2]int{{128, 128}, {512, 17}} {
		m, n := shape[0], shape[1]
		for _, scale := range []float64{1, 0x1p-100, 0x1p100, 0x1p-220, 0x1p220} {
			for _, last := range []float64{1, 1e-3, 1e-8, 0} {
				a := tensor.New(tensor.F64, tensor.Shape{m, n})
				for i := range m {
					for j := range n {
						x := scale
						if bits.OnesCount(uint(i&j))%2 != 0 {
							x = -x
						}
						if j == n-1 {
							x *= last
						}
						a.SetF64(x, i, j)
					}
				}
				_, ok := reducedSVD(a, m, n, false, true)
				if want := last >= 1e-3 && scale >= 0x1p-100 && scale <= 0x1p100; ok != want {
					t.Fatalf("shape=%v scale=%g last=%g accepted=%v", shape, scale, last, ok)
				}
				_, s, _, err := SVD(a)
				if err != nil {
					t.Fatal(err)
				}
				want := math.Sqrt(float64(m)) * scale * last
				if got := s.AtF64(n - 1); !(math.Abs(got-want) <= 2e-11*want) {
					t.Fatalf("smallest got %g want %g", got, want)
				}
			}
		}
	}
}

func TestReductionWithSingularBlocks(t *testing.T) {
	// Individual blocks need not have full rank when the stack does.
	const m, n = 1024, 16
	a := tensor.New(tensor.F64, tensor.Shape{m, n})
	for i := range m {
		for j := range n {
			if i == 0 || i/256 == j%4 {
				a.SetF64(math.Cos(float64(i*9+j*j))+float64(i%7), i, j)
			}
		}
	}
	// Give each block four independent columns.
	for j := range n {
		a.SetF64(25, j%4*256+1+j, j)
	}
	if f, err := factorSVD(a, true); err != nil || f.qr == nil || len(f.qr.leaves) < 2 {
		t.Fatal("expected blocked reduction")
	}
	checkReduced(t, a)
}

func TestBidiagonalRowKernels(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 3))
	for n := 1; n < 165; n++ {
		v, row := make([]float64, n), make([]float64, n+2)
		var dot float64
		for j := range n {
			v[j], row[j+1] = rng.Float64()-.5, rng.Float64()-.5
			dot += v[j] * row[j+1]
		}
		want := slices.Clone(row)
		for j := range v {
			want[j+1] -= .4 * dot * v[j]
		}
		reflectRow(row[1:n+1], v, .4)
		for j, x := range row {
			if !(math.Abs(x-want[j]) < 2e-14) {
				t.Fatalf("width=%d index=%d", n, j)
			}
		}
	}
}

func TestReducedSVDIllConditionedUnitDiagonal(t *testing.T) {
	// Equal diagonal magnitudes in R hide the exponential growth of
	// the inverse along the superdiagonals. Check the spectrum too.
	const m, n = 256, 24
	a := tensor.New(tensor.F64, tensor.Shape{m, n})
	for i := range n {
		a.SetF64(1, i, i)
		if i+1 < n {
			a.SetF64(2, i, i+1)
		}
		if i > 1 {
			a.SetF64(0.01, 0, i)
		}
	}
	for _, vectors := range []bool{false, true} {
		if _, ok := reducedSVD(a, m, n, false, vectors); ok {
			t.Fatalf("accepted ill-conditioned matrix with vectors=%v", vectors)
		}
	}
}
