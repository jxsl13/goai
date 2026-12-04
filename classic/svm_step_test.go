package classic

import (
	"math"
	"math/rand/v2"
	"testing"
)

func TestSVCPairStepBounds(t *testing.T) {
	const C = 1.
	near := math.Nextafter(C, 0)
	for _, yi := range []float64{-1, 1} {
		for _, yj := range []float64{-1, 1} {
			for _, ai := range []float64{0, 9e-17, .2, .8, near, C} {
				for _, aj := range []float64{0, 9e-17, .2, .8, near, C} {
					for _, request := range []float64{8e-17, .25, 2} {
						i, j, move := svcPairStep(ai, aj, yi, yj, C, request)
						if i < 0 || i > C || j < 0 || j > C || move < 0 || move > request {
							t.Fatalf("out-of-box step (%g,%g) to (%g,%g)", ai, aj, i, j)
						}
						if residual := yi*(i-ai) + yj*(j-aj); math.Abs(residual) > 2e-16 {
							t.Fatalf("signed constraint changed by %g", residual)
						}
						if move < request && i != 0 && i != C && j != 0 && j != C {
							t.Fatalf("clipped step left both coefficients free: %g %g", i, j)
						}
					}
				}
			}
		}
	}
}

// A rounded coefficient just inside a bound used to select the same
// immovable pair until the stall limit, well outside the requested tolerance.
func TestSVCOverlappingMargins(t *testing.T) {
	const n, d, C = 32, 2, 16.
	rng := rand.New(rand.NewPCG(1, 317))
	x, y := make([][]float64, n), make([]float64, n)
	for i := range x {
		y[i] = 1
		if rng.Uint64()%2 == 0 {
			y[i] = -1
		}
		x[i] = make([]float64, d)
		for j := range x[i] {
			x[i][j] = rng.NormFloat64() + .4*y[i]
		}
	}
	for _, kernel := range []SVMKernel{SVMKernelLinear, SVMKernelRBF, SVMKernelPoly} {
		m := NewSVC(WithSVMKernel(kernel), WithSVMC(C))
		if err := m.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		checkSVCMargins(t, m, x, y, C)
	}
}

func checkSVCMargins(t *testing.T, m *SVC, x [][]float64, y []float64, C float64) {
	t.Helper()
	scores, err := m.DecisionFunction(x)
	if err != nil {
		t.Fatal(err)
	}
	alpha := svcTrainingAlphas(t, m, x, y)
	var equality float64
	for i, a := range alpha {
		margin := y[i] * scores[i]
		if math.IsNaN(margin) || a < 0 || a > C || (a < C && margin < 1-.00101) || (a > 0 && margin > 1+.00101) {
			t.Fatalf("%s row %d: alpha %g, signed margin %g", m.cfg.kernel, i, a, margin)
		}
		equality += y[i] * a
	}
	if math.Abs(equality) > 1e-10 {
		t.Fatalf("%s signed dual sum %g", m.cfg.kernel, equality)
	}
}

// The global gap can remain above a previous minimum for thousands of
// useful steps on a nonseparable problem.
func TestSVCProgressBetweenGapMinima(t *testing.T) {
	const n, d, C = 128, 6, 16.
	rng := rand.New(rand.NewPCG(7, 317))
	x, y := make([][]float64, n), make([]float64, n)
	for i := range x {
		y[i] = 1
		if rng.Uint64()%2 == 0 {
			y[i] = -1
		}
		x[i] = make([]float64, d)
		for j := range x[i] {
			x[i][j] = rng.NormFloat64()
			if i > 0 && i%4 == 0 {
				x[i][j] = x[i-1][j]
			}
		}
	}
	m := NewSVC(WithSVMKernel(SVMKernelLinear), WithSVMC(C))
	if err := m.Fit(x, y); err != nil {
		t.Fatal(err)
	}
	checkSVCMargins(t, m, x, y, C)
}

func TestSVCTinyPositiveBox(t *testing.T) {
	const C = 1e-15
	m := NewSVC(WithSVMKernel(SVMKernelLinear), WithSVMC(C))
	x, y := [][]float64{{-1}, {1}}, []float64{-1, 1}
	if err := m.Fit(x, y); err != nil {
		t.Fatal(err)
	}
	if a := m.Alphas(); len(a) != 2 || a[0] != C || a[1] != C {
		t.Fatalf("support coefficients %v", a)
	}
	got, err := m.Predict(x)
	if err != nil {
		t.Fatal(err)
	}
	if got[0] != y[0] || got[1] != y[1] {
		t.Fatalf("predictions %v", got)
	}
}
