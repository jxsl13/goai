package linalg_test

import (
	"encoding/binary"
	"fmt"
	"github.com/jxsl13/goai/linalg"
	"github.com/jxsl13/goai/tensor"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"
)

func ExampleFactorQRExplicit() {
	a := tensor.FromFloat64(tensor.Shape{3, 2}, []float64{1, 0, 1, 1, 1, 2})
	f, err := linalg.FactorQRExplicit(a)
	if err != nil {
		panic(err)
	}
	for _, y := range [][]float64{{1, 3, 5}, {3, 2, 1}} {
		x, err := f.Solve(tensor.FromFloat64(tensor.Shape{3}, y))
		if err != nil {
			panic(err)
		}
		fmt.Printf("%.1f %.1f\n", x.AtF64(0), x.AtF64(1))
	}
	// Output:
	// 1.0 2.0
	// 3.0 -1.0
}

func BenchmarkQRExplicit(b *testing.B) {
	for _, tc := range qrCases {
		a, rhs := qrData(tc.m, tc.n, tc.c)
		f, err := linalg.FactorQRExplicit(a)
		if err != nil {
			b.Fatal(err)
		}
		b.Run(tc.name+"/explicit", func(b *testing.B) {
			for b.Loop() {
				if _, err := f.Solve(rhs); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestQRExplicit(t *testing.T) {
	dir := os.Getenv("GOAI_QR_DIR")
	for _, tc := range qrCases {
		t.Run(tc.name, func(t *testing.T) {
			a, b := qrData(tc.m, tc.n, tc.c)
			want, err := linalg.Lstsq(a, b)
			if err != nil {
				t.Fatal(err)
			}
			f, err := linalg.FactorQRExplicit(a)
			if err != nil {
				t.Fatal(err)
			}
			clear(a.Storage().F64())
			orig := slices.Clone(b.Storage().F64())
			x, err := f.Solve(b)
			if err != nil {
				t.Fatal(err)
			}
			compareExplicit(t, x, want)
			if dir != "" {
				file, err := os.Create(filepath.Join(dir, tc.name+"-explicit.bin"))
				if err != nil {
					t.Fatal(err)
				}
				err = binary.Write(file, binary.LittleEndian, x.Storage().F64())
				if closeErr := file.Close(); closeErr != nil {
					t.Fatal(closeErr)
				}
				if err != nil {
					t.Fatal(err)
				}
			}
			var wg sync.WaitGroup
			for range 3 {
				wg.Go(func() {
					y, err := f.Solve(b)
					if err != nil {
						t.Error(err)
						return
					}
					if !slices.Equal(x.Storage().F64(), y.Storage().F64()) {
						t.Error("concurrent solution differs")
					}
					clear(y.Storage().F64())
				})
			}
			wg.Wait()
			if !slices.Equal(orig, b.Storage().F64()) {
				t.Fatal("modified RHS")
			}
		})
	}
}

func compareExplicit(t *testing.T, got, want *tensor.Tensor) {
	t.Helper()
	if !got.Shape().Equal(want.Shape()) || got.Dtype() != tensor.F64 {
		t.Fatalf("invalid result %v %v", got.Shape(), got.Dtype())
	}
	var delta, norm float64
	for i, v := range want.Storage().F64() {
		d := got.Storage().F64()[i] - v
		delta += d * d
		norm += v * v
	}
	if !(math.Sqrt(delta) <= 2e-11*math.Sqrt(norm)) {
		t.Fatalf("shape %v relative error %g", got.Shape(), math.Sqrt(delta/norm))
	}
}

func TestQRExplicitEdges(t *testing.T) {
	for _, shape := range []tensor.Shape{{2, 3}, {3, 2}, {3}, {0, 1}} {
		if _, err := linalg.FactorQRExplicit(tensor.New(tensor.F64, shape)); err == nil {
			t.Fatalf("accepted %v", shape)
		}
	}
	for _, n := range []int{1, 2, 3, 4, 5, 7, 8, 13, 31, 65} {
		m := n + 52
		a, _ := qrData(m, n, 1)
		f, err := linalg.FactorQRExplicit(a)
		if err != nil {
			t.Fatal(err)
		}
		for _, c := range []int{0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 29, 47, 48, 49, 65, 127, 129} {
			_, b := qrData(m, n, c)
			x, err := f.Solve(b)
			if err != nil {
				t.Fatal(err)
			}
			want, err := linalg.Lstsq(a, b)
			if err != nil {
				t.Fatal(err)
			}
			compareExplicit(t, x, want)
			if c == 0 {
				continue
			}
			_, raw := qrData(c, n, m+1)
			view, err := raw.Slice(1, 1, m+1)
			if err != nil {
				t.Fatal(err)
			}
			rhs, err := view.Transpose(0, 1)
			if err != nil {
				t.Fatal(err)
			}
			for _, dt := range []tensor.Dtype{tensor.F64, tensor.F32, tensor.F16} {
				v := rhs.Cast(dt)
				x, err = f.Solve(v)
				if err != nil {
					t.Fatal(err)
				}
				want, err = linalg.Lstsq(a, v)
				if err != nil {
					t.Fatal(err)
				}
				compareExplicit(t, x, want)
			}
		}
	}
}

func BenchmarkQRPrepare(b *testing.B) {
	for _, tc := range qrCases {
		a, _ := qrData(tc.m, tc.n, tc.c)
		for _, op := range []struct {
			name  string
			build func(*tensor.Tensor) (*linalg.QRFactor, error)
		}{{"compact", linalg.FactorQR}, {"explicit", linalg.FactorQRExplicit}} {
			b.Run(tc.name+"/"+op.name, func(b *testing.B) {
				for b.Loop() {
					if _, err := op.build(a); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

// A matrix with columns separated by 1e-8 still has a nonzero pivot.
// Check the fitted response directly, since small perturbations can
// change individual coefficients much more than the residual.
func TestQRExplicitNearDependent(t *testing.T) {
	const m = 257
	a := tensor.New(tensor.F64, tensor.Shape{m, 3})
	b := tensor.New(tensor.F64, tensor.Shape{m})
	for i := range m {
		x := float64(i) / m
		a.SetF64(1, i, 0)
		a.SetF64(x, i, 1)
		a.SetF64(x+1e-8*x*x, i, 2)
		b.SetF64(3-x+1e-8*x*x, i)
	}
	f, err := linalg.FactorQRExplicit(a)
	if err != nil {
		t.Fatal(err)
	}
	sol, err := f.Solve(b)
	if err != nil {
		t.Fatal(err)
	}
	for i := range m {
		var pred float64
		for j := range 3 {
			pred += a.AtF64(i, j) * sol.AtF64(j)
		}
		if !(math.Abs(pred-b.AtF64(i)) < 1e-12) {
			t.Fatalf("row %d residual %g", i, pred-b.AtF64(i))
		}
	}
}
