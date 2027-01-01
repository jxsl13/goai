package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

func TestOLSActiveColumns(t *testing.T) {
	var r olsRow
	for _, d := range []int{1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 257, 4096} {
		row := make([]float64, d+1)[1:]
		for i := range row {
			row[i] = math.Copysign(0, -1)
		}
		r.scan(row, 1)
		if r.count != 0 {
			t.Fatal("signed zero")
		}
		for _, v := range []float64{math.SmallestNonzeroFloat64, -1, math.MaxFloat64, math.NaN(), math.Inf(1), math.Inf(-1)} {
			for i := range row {
				row[i] = v
				r.scan(row, 1)
				if math.IsInf(v, 0) || math.IsNaN(v) {
					if r.count != -1 {
						t.Fatalf("accepted %g at %d/%d", v, i, d)
					}
				} else if r.count != 1 || int(r.cols[0]) != i {
					t.Fatalf("missed %g at %d/%d", v, i, d)
				}
				row[i] = 0
			}
		}
		for i := range min(33, d) {
			row[i] = 1
			r.scan(row, 1)
			if i == 32 && r.count != -1 || i < 32 && r.count != i+1 {
				t.Fatalf("%d values, count %d", i+1, r.count)
			}
		}
	}
}

func TestOLSBandAgainstFullGram(t *testing.T) {
	const d = 257
	rng := rand.New(rand.NewPCG(417, 33))
	for _, width := range []int{1, 2, 7, 16, 32, 63, 64, 65, 257} {
		x := gmmRows(517, d)
		y := make([]float64, len(x))
		stride := (d + 5) &^ 3
		data := make([]float64, (d+2)*stride)
		for i, row := range x {
			y[i] = rng.NormFloat64()
			start := i % d
			row[start] = rng.NormFloat64()
			if start+width <= d {
				row[start+width-1] = rng.NormFloat64()
				for j := start + 1; j < start+min(width-1, 31); j++ {
					row[j] = rng.NormFloat64()
				}
			}
			if i == len(x)-1 {
				clear(row)
			}
			// Form the full lower triangle including the intercept in sample order.
			for j := 0; j <= d; j++ {
				v := 1.
				if j < d {
					v = row[j]
				}
				for k := 0; k <= j; k++ {
					w := 1.
					if k < d {
						w = row[k]
					}
					data[j*stride+k] += v * w
				}
				data[(d+1)*stride+j] += v * y[i]
			}
		}
		var ref, got LinearRegression
		if err := ref.solveOLSGram(data, stride, d); err != nil {
			t.Fatal(err)
		}
		if ok, err := got.fitSparseRows(x, y, d); !ok || err != nil {
			t.Fatalf("width=%d handled=%v err=%v", width, ok, err)
		}
		if got.Intercept != ref.Intercept || !slices.Equal(got.Coef, ref.Coef) {
			t.Fatalf("width %d differs from ordered dense solve", width)
		}
	}
}

func TestOLSBandFallback(t *testing.T) {
	x, y, _ := (olsCase{"diagonal", 513, 128, 0, true}).data()
	m := LinearRegression{Coef: []float64{7}, Intercept: 2}
	for _, v := range []float64{math.NaN(), math.Inf(1), 1} {
		for j := range 33 {
			x[511][j] = v
		}
		if ok, _ := m.fitSparseRows(x, y, 128); ok {
			t.Fatalf("accepted bad late row with %g", v)
		}
	}
	clear(x[511])
	y[511] = math.NaN()
	if ok, _ := m.fitSparseRows(x, y, 128); ok {
		t.Fatal("accepted NaN target")
	}
	y[511] = 1
	for _, row := range x {
		row[27] = 0
	}
	if err := m.Fit(x, y); err == nil {
		t.Fatal("accepted missing pivot")
	}
	if m.Intercept != 2 || !slices.Equal(m.Coef, []float64{7}) {
		t.Fatal("failed fit modified receiver")
	}
}
