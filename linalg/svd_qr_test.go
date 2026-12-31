package linalg

import (
	"fmt"
	"math"
	"math/bits"
	"math/rand/v2"
	"runtime"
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
		reflectRows(row[1:n+1], n, 1, v, .4)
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

func TestBidiagonalStridedReflectors(t *testing.T) {
	rng := rand.New(rand.NewPCG(92, 12))
	for n := 2; n <= 99; n++ {
		stride := n + 3
		a := make([]float64, stride*n+2)
		for j := range a {
			a[j] = rng.Float64() - .5
		}
		want := slices.Clone(a)
		for j := 1; j < n; j++ {
			var dot float64
			for i := range n {
				dot += want[i*stride+1] * want[i*stride+1+j]
			}
			for i := range n {
				want[i*stride+1+j] -= .25 * dot * want[i*stride+1]
			}
		}
		reflectColumns(a[1:], stride, n, .25, make([]float64, n))
		for j, v := range a {
			if !(math.Abs(v-want[j]) < 2e-14) {
				t.Fatalf("left n=%d j=%d", n, j)
			}
		}
		v := slices.Clone(a[1 : n+1])
		copy(want, a)
		for i := range n {
			row := want[1+i*stride:][:n]
			var dot float64
			for j, x := range v {
				dot += x * row[j]
			}
			for j, x := range v {
				row[j] -= .375 * dot * x
			}
		}
		reflectRows(a[1:], stride, n, v, .375)
		for j, x := range a {
			if !(math.Abs(x-want[j]) < 2e-14) {
				t.Fatalf("right n=%d j=%d", n, j)
			}
		}
	}
}

func TestBidiagonalWorkerCounts(t *testing.T) {
	const n = 129
	rng := rand.New(rand.NewPCG(5, 16))
	r := make([]float64, n*n)
	for j := range r {
		r[j] = rng.NormFloat64()
	}
	defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(1))
	u, v, d, ok := bidiagonalSVD(slices.Clone(r), n, true)
	if !ok {
		t.Fatal("serial convergence")
	}
	for _, workers := range []int{2, 3, 5} {
		runtime.GOMAXPROCS(workers)
		gotU, gotV, gotD, ok := bidiagonalSVD(slices.Clone(r), n, true)
		if !ok || !slices.Equal(d, gotD) || !slices.Equal(v, gotV) || !slices.EqualFunc(u, gotU, slices.Equal[[]float64]) {
			t.Fatalf("different factors with %d workers", workers)
		}
	}
}

func TestBidiagonalLength(t *testing.T) {
	for _, x := range []float64{0, 0x1p-1020, 0x1p-520, 1, 0x1p520, 0x1p1000} {
		if got, want := bidiagLength(3*x, -4*x), 5*x; got != want {
			t.Fatalf("got %g want %g", got, want)
		}
	}
}

// Compare replay with direct row rotations across native and scalar tails,
// nonzero starting rows, partial sweeps and successive workspace reuses.
func TestSVDSweepReplay(t *testing.T) {
	rng := rand.New(rand.NewPCG(50, 81))
	for _, n := range []int{2, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 127, 128, 129, 152, 159, 192, 320} {
		u, v := make([]float64, n*n), make([]float64, n*n)
		for i := range u {
			u[i], v[i] = rng.NormFloat64(), rng.NormFloat64()
		}
		wantU, wantV := slices.Clone(u), slices.Clone(v)
		var tape svdTape
		for batch := range 5 {
			for sw := range 13 {
				first := rng.IntN(n - 1)
				count := 1 + rng.IntN(n-1-first)
				if sw == 0 {
					first, count = 0, n-1
				}
				tape.sweeps = append(tape.sweeps, svdSweep{first, count})
				for i := first; i < first+count; i++ {
					s, c := math.Sincos(rng.NormFloat64())
					tape.left = append(tape.left, c, s)
					rotateBidiagonal(wantU, n, i, c, s)
					s, c = math.Sincos(rng.NormFloat64())
					tape.right = append(tape.right, c, s)
					rotateBidiagonal(wantV, n, i, c, s)
				}
			}
			tape.flush(u, v, n)
			if len(tape.left)+len(tape.right)+len(tape.sweeps) != 0 {
				t.Fatal("unconsumed rotations")
			}
			if !slices.Equal(u, wantU) || !slices.Equal(v, wantV) {
				t.Fatalf("n=%d batch=%d factors differ", n, batch)
			}
		}
	}
}

// Force the scalar and grouped paths of the same architecture and verify
// that the reduction tree and padding remain identical.
func TestSVDGroupedRowOrder(t *testing.T) {
	rng := rand.New(rand.NewPCG(13, 17))
	for _, width := range []int{7, 8, 9, 12, 15, 16, 17, 31, 32, 33, 63, 64, 65, 191, 320} {
		stride := width + 5
		for count := 1; count <= 13; count++ {
			a, v := make([]float64, stride*count+2), make([]float64, width)
			for i := range a {
				a[i] = rng.NormFloat64()
			}
			for i := range v {
				v[i] = rng.NormFloat64()
			}
			want := slices.Clone(a)
			for i := range count {
				reflectRows(want[1+i*stride:], stride, 1, v, .37)
			}
			reflectRows(a[1:], stride, count, v, .37)
			if !slices.Equal(a, want) {
				t.Fatalf("width=%d count=%d grouped rows differ", width, count)
			}
		}
	}
}
