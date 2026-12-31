package classic

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// Use the ordered scalar kernel as the reference, independently of the
// size of the query batch and which label shortcut is selected.
func checkSVCExpansion(t *testing.T, m *SVC, x [][]float64) {
	t.Helper()
	got, err := m.DecisionFunction(x)
	if err != nil {
		t.Fatal(err)
	}
	labels, err := m.Predict(x)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(x) || len(labels) != len(x) {
		t.Fatal("prediction length changed")
	}
	for i, row := range x {
		want := m.decision(row)
		if math.Float64bits(got[i]) != math.Float64bits(want) && !(math.IsNaN(got[i]) && math.IsNaN(want)) {
			t.Fatalf("%v d=%d n=%d row=%d score %g want %g", m.cfg.kernel, m.nFeat, len(x), i, got[i], want)
		}
		label := m.classNeg
		if want >= 0 {
			label = m.classPos
		}
		if labels[i] != label {
			t.Fatalf("%v d=%d n=%d row=%d label %g want %g (score %g)", m.cfg.kernel, m.nFeat, len(x), i, labels[i], label, want)
		}
	}
}

func TestSVCBatchMatchesExpansion(t *testing.T) {
	rng := rand.New(rand.NewPCG(45, 253))
	for _, d := range []int{1, 4, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 19, 64, 127, 128, 129} {
		rows, _ := svmBenchData(163, d)
		for _, test := range []struct {
			k      SVMKernel
			degree int
		}{{SVMKernelLinear, 0}, {SVMKernelRBF, 0}, {SVMKernelPoly, 2}, {SVMKernelPoly, 3}, {SVMKernelPoly, 4}} {
			m := NewSVC(WithSVMKernel(test.k), WithSVMDegree(test.degree), WithSVMCoef0(-.5))
			m.sv = rows[:66]
			m.dualCoef = make([]float64, len(m.sv))
			for i := range m.dualCoef {
				m.dualCoef[i] = rng.NormFloat64()
			}
			m.gammaVal, m.b, m.nFeat, m.fitted = .05, -.3, d, true
			m.classNeg, m.classPos = -9, 17
			m.linear = m.prepareLinearPredictor()
			m.poly = m.preparePolynomialPredictor()
			q := rows[66:]
			for _, n := range []int{0, 1, 2, 3, 4, 7, 8, 9, 16, 31, 32, 33, 65, 97} {
				checkSVCExpansion(t, m, q[:n])
			}
		}
	}
}

func TestSVCLinearRoundingFallback(t *testing.T) {
	for _, d := range []int{1, 7, 8, 9, 15, 16, 33, 128} {
		m := NewSVC(WithSVMKernel(SVMKernelLinear))
		m.b, m.nFeat, m.fitted = -1, d, true
		m.classNeg, m.classPos = -3, 4
		m.sv = make([][]float64, 4)
		for i := range m.sv {
			m.sv[i] = make([]float64, d)
		}
		// (-1 + 2^60) - 2^60 rounds to zero. A direct dot product
		// would cancel the weights first and predict the negative class.
		m.sv[0][0], m.sv[1][0] = 0x1p60, 0x1p60
		m.dualCoef = []float64{1, -1, 1, -1}
		m.linear = m.prepareLinearPredictor()
		if m.linear == nil {
			t.Fatal("expected linear predictor")
		}
		q := make([][]float64, 75)
		for i := range q {
			q[i] = make([]float64, d)
			switch i % 7 {
			case 0:
				q[i][0] = 1
			case 1:
				q[i][0] = math.NaN()
			case 2:
				q[i][0] = math.Inf(1)
			case 3:
				q[i][0] = 0x1p301
			case 4:
				q[i][0] = math.SmallestNonzeroFloat64
			}
		}
		if m.decision(q[0]) != 0 || m.linear.w[0] != 0 {
			t.Fatal("fixture no longer crosses the rounded boundary")
		}
		checkSVCExpansion(t, m, q)
		m.sv[0][0] = math.MaxFloat64
		if m.prepareLinearPredictor() != nil {
			t.Fatal("unsafe linear model accepted")
		}
	}
}

func TestSVCPolynomialLabelBounds(t *testing.T) {
	rng := rand.New(rand.NewPCG(21, 46))
	for _, degree := range []int{2, 3} {
		for _, d := range []int{1, 3, 8, 16} {
			m := NewSVC(WithSVMKernel(SVMKernelPoly), WithSVMDegree(degree), WithSVMCoef0(.75))
			m.gammaVal, m.b, m.nFeat, m.fitted = .12, -.125, d, true
			m.classNeg, m.classPos = -1, 1
			m.sv, _ = svmBenchData(513, d)
			m.dualCoef = make([]float64, len(m.sv))
			for i := range m.dualCoef {
				m.dualCoef[i] = rng.NormFloat64()
			}
			m.poly = m.preparePolynomialPredictor()
			if m.poly == nil {
				t.Fatal("expected polynomial predictor")
			}
			q, _ := svmBenchData(97, d)
			q[0][0], q[1][0], q[2][0] = math.Inf(-1), math.NaN(), 0x1p61
			checkSVCExpansion(t, m, q)
			// Force a nearly cancelled intercept on ordinary data.
			m.b = 0
			m.b = -m.decision(q[3])
			m.poly = m.preparePolynomialPredictor()
			if got, want := m.polynomialSign(q[3]), m.decision(q[3]); got != want {
				t.Fatalf("close score %g, want %g", got, want)
			}
			checkSVCExpansion(t, m, q)
		}
	}
}

func TestSVCPanelOffsets(t *testing.T) {
	for _, d := range []int{4, 5, 16, 31, 64, 129} {
		rows, _ := svmBenchData(55, d)
		packed := make([]float64, len(rows)/8*8*d)
		svcPack(packed, rows, d)
		for _, rbf := range []bool{false, true} {
			for lo := 0; lo < 16; lo++ {
				for hi := lo; hi <= len(rows); hi++ {
					got, want := make([]float64, hi-lo), make([]float64, hi-lo)
					svcProducts(got, rows[0], rows[lo:hi], packed, lo, rbf)
					svcPlainProducts(want, rows[0], rows[lo:hi], rbf)
					if !slices.Equal(got, want) {
						t.Fatalf("d=%d rbf=%t [%d,%d)", d, rbf, lo, hi)
					}
				}
			}
		}
	}
}

func TestSVCCacheColumnLifetime(t *testing.T) {
	x, _ := svmBenchData(19, 5)
	m := NewSVC(WithSVMKernel(SVMKernelLinear))
	kc := newKernelCache(m, x, len(x))
	kc.cap = 2
	first := kc.column(0)
	kc.column(1)
	// A hit on the oldest column can be followed by eviction while
	// both sides of the working pair are still needed.
	if &kc.column(0)[0] != &first[0] {
		t.Fatal("cache hit missed")
	}
	second := kc.column(2)
	for j, row := range x {
		if first[j] != m.kernel(x[0], row) || second[j] != m.kernel(x[2], row) {
			t.Fatalf("pair invalidated at %d", j)
		}
	}
	if &kc.column(3)[0] != &first[0] {
		t.Fatal("retired storage was not reused")
	}
	kc.hold = true
	var held [][]float64
	for i := range x {
		held = append(held, kc.column(i))
	}
	kc.hold = false
	for i, col := range held {
		for j, row := range x {
			if col[j] != m.kernel(x[i], row) {
				t.Fatalf("overwrote held column %d row %d", i, j)
			}
		}
	}
}

func TestSVCRefitRebuildsPredictor(t *testing.T) {
	m := NewSVC(WithSVMKernel(SVMKernelLinear), WithSVMC(.05))
	for _, d := range []int{16, 8, 21} {
		x, y := svmBenchData(97, d)
		for i := range y {
			y[i] = float64(i % 2)
		}
		if err := m.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		if m.linear == nil || len(m.linear.w) != d {
			t.Fatal("stale predictor")
		}
		held, _ := svmBenchData(17, d)
		for _, row := range x {
			clear(row)
		}
		checkSVCExpansion(t, m, held)
	}
}

func TestSVCSmallPanelRemoval(t *testing.T) {
	rng := rand.New(rand.NewPCG(50, 62))
	for _, d := range []int{12, 17, 64, 128} {
		x, _ := svmBenchData(113, d)
		m := NewSVC()
		m.gammaVal = .03
		kc := newKernelCache(m, x, len(x))
		if kc.smallRBF == nil || (svcVectorRows && len(kc.smallRBF.packed) == 0) {
			t.Fatal("missing small RBF data")
		}
		for _, i := range rng.Perm(len(x)) {
			col := kc.column(i)
			for j, row := range x {
				if math.Float64bits(col[j]) != math.Float64bits(m.kernel(x[i], row)) {
					t.Fatalf("d=%d column %d row %d differs after cache removal", d, i, j)
				}
			}
		}
		kc.releasePanels()
	}
}

func TestSVCPolynomialRoundingFallback(t *testing.T) {
	for _, degree := range []int{2, 3} {
		m := NewSVC(WithSVMKernel(SVMKernelPoly), WithSVMDegree(degree))
		m.gammaVal, m.b, m.nFeat, m.fitted = 1, -1, 1, true
		m.classNeg, m.classPos = -9, 7
		m.sv = make([][]float64, 32)
		m.dualCoef = make([]float64, 32)
		for i := range m.sv {
			m.sv[i] = []float64{0x1p32}
			m.dualCoef[i] = float64(1 - 2*(i%2))
		}
		m.poly = m.preparePolynomialPredictor()
		if m.poly == nil {
			t.Fatal("expected a folded polynomial")
		}
		q := []float64{1}
		if m.decision(q) != 0 || m.polynomialSign(q) != 0 {
			t.Fatal("incorrect cancellation fallback")
		}
		checkSVCExpansion(t, m, [][]float64{q, {0}, {-1}, {math.MaxFloat64}})
		m.sv[0][0] = math.MaxFloat64
		if m.preparePolynomialPredictor() != nil {
			t.Fatal("unsafe polynomial model accepted")
		}
	}
}

func TestSVCTiledScores(t *testing.T) {
	rng := rand.New(rand.NewPCG(1234, 56))
	for _, d := range []int{1, 7, 128, 129, 257, 784, 1024, 1025, svcMaxQueryWidth, svcMaxQueryWidth + 1} {
		count := 9 + d%4
		rows := make([][]float64, count+17)
		for i := range rows {
			row := make([]float64, d+3)
			rows[i] = row[i%4:][:d]
			for j := range rows[i] {
				rows[i][j] = rng.NormFloat64()
			}
		}
		q := rows[count:]
		q[0][0] = math.NaN()
		q[3][d-1] = math.Inf(-1)
		q[7][0] = math.MaxFloat64
		for _, kernel := range []SVMKernel{SVMKernelLinear, SVMKernelPoly, SVMKernelRBF} {
			m := NewSVC(WithSVMKernel(kernel))
			m.sv = rows[:count]
			m.dualCoef = make([]float64, count)
			for i := range m.dualCoef {
				m.dualCoef[i] = rng.NormFloat64()
			}
			m.gammaVal, m.b, m.nFeat, m.fitted = 1/float64(d), -.15, d, true
			m.classNeg, m.classPos = -3, 4
			for _, n := range []int{1, 2, 3, 4, 7, 8, 9, 15, 16, 17} {
				checkSVCExpansion(t, m, q[:n])
			}
		}
	}
}

func TestSVCShortQueryRefit(t *testing.T) {
	m := NewSVC(WithSVMKernel(SVMKernelRBF), WithSVMC(.01))
	for _, n := range []int{130, 67, 6, 71} {
		d := n%17 + 9
		x, y := svmBenchData(n, d)
		for i := range y {
			y[i] = float64(i % 2)
		}
		if err := m.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		for _, row := range x {
			clear(row)
		}
		q, _ := svmBenchData(11, d)
		q[0][0] = math.Inf(1)
		for _, k := range []int{1, 2, 3, 11} {
			checkSVCExpansion(t, m, q[:k])
		}
	}
}
