package classic

import (
	"math"
	"slices"
	"testing"
)

func checkSVCInto(t *testing.T, m *SVC, q [][]float64) {
	t.Helper()
	n := len(q)
	x := CSR{Cols: m.nFeat, RowPtr: []int{0}}
	if n > 0 {
		x = olsCSR(q)
	}
	for _, csr := range []bool{false, true} {
		var scores, labels []float64
		var err error
		if csr {
			scores, err = m.DecisionFunctionCSR(x)
		} else {
			scores, err = m.DecisionFunction(q)
		}
		if err != nil {
			t.Fatal(err)
		}
		if csr {
			labels, err = m.PredictCSR(x)
		} else {
			labels, err = m.Predict(q)
		}
		if err != nil {
			t.Fatal(err)
		}
		for mask := range 4 {
			var a, b []float64
			if mask&1 != 0 {
				a = make([]float64, n)
				for i := range a {
					a[i] = math.NaN()
				}
			}
			if mask&2 != 0 {
				b = make([]float64, n)
				for i := range b {
					b[i] = math.NaN()
				}
			}
			if csr {
				err = m.EvaluateCSRInto(a, b, x)
			} else {
				err = m.EvaluateInto(a, b, q)
			}
			if err != nil {
				t.Fatal(err)
			}
			for i, v := range a {
				if math.Float64bits(v) != math.Float64bits(scores[i]) {
					t.Fatalf("CSR=%v mask=%d score %d", csr, mask, i)
				}
			}
			if b != nil && !slices.Equal(b, labels) {
				t.Fatalf("CSR=%v mask=%d labels differ", csr, mask)
			}
		}
	}
}

func TestSVCEvaluateInto(t *testing.T) {
	for _, kernel := range []SVMKernel{SVMKernelLinear, SVMKernelPoly, SVMKernelRBF} {
		for _, active := range []int{3, 8} {
			tc := sparseSVCFixture{"into", kernel, 163, 8, active}
			x, y, q, _ := tc.data()
			for _, csr := range []bool{false, true} {
				m := tc.model()
				var err error
				if csr {
					err = m.FitCSR(olsCSR(x), y)
				} else {
					err = m.Fit(x, y)
				}
				if err != nil {
					t.Fatal(err)
				}
				for _, n := range []int{0, 1, 2, 7, 8, 31, 32, 129} {
					checkSVCInto(t, m, q[:n])
				}
				repeated := slices.Clone(q)
				for i := range repeated {
					repeated[i] = q[i%5]
				}
				checkSVCInto(t, m, repeated)
			}
		}
	}
}

func TestSVCEvaluateValidation(t *testing.T) {
	m := NewSVC()
	q := [][]float64{{-1, 2}, {1, -2}}
	x := olsCSR(q)
	if m.EvaluateInto(nil, nil, q) == nil || m.EvaluateCSRInto(nil, nil, x) == nil {
		t.Fatal("unfitted")
	}
	if err := m.Fit(q, []float64{-2, 7}); err != nil {
		t.Fatal(err)
	}
	a, b := []float64{13, 15}, []float64{17, 19}
	bad := olsCSR(q)
	bad.ColInd[3] = 0
	if m.EvaluateInto(a, b, [][]float64{q[0], {1}}) == nil || m.EvaluateCSRInto(a, b, bad) == nil ||
		m.EvaluateInto(a[:1], b, q) == nil || m.EvaluateInto(a, b[:1], q) == nil ||
		m.EvaluateCSRInto(a[:1], b, x) == nil || m.EvaluateCSRInto(a, b[:1], x) == nil {
		t.Fatal("invalid input accepted")
	}
	if !slices.Equal(a, []float64{13, 15}) || !slices.Equal(b, []float64{17, 19}) {
		t.Fatal("validation modified outputs")
	}
}

func benchmarkSVCOutputs(b *testing.B, m *SVC, q [][]float64, csr bool) {
	x := olsCSR(q)
	scores, labels := make([]float64, len(q)), make([]float64, len(q))
	for _, op := range []string{"separate", "combined", "labels", "intoLabels"} {
		b.Run(op, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				var err error
				switch op {
				case "separate", "labels":
					if op == "separate" {
						if csr {
							_, err = m.DecisionFunctionCSR(x)
						} else {
							_, err = m.DecisionFunction(q)
						}
						if err != nil {
							b.Fatal(err)
						}
					}
					if csr {
						_, err = m.PredictCSR(x)
					} else {
						_, err = m.Predict(q)
					}
				case "combined":
					if csr {
						err = m.EvaluateCSRInto(scores, labels, x)
					} else {
						err = m.EvaluateInto(scores, labels, q)
					}
				case "intoLabels":
					if csr {
						err = m.EvaluateCSRInto(nil, labels, x)
					} else {
						err = m.EvaluateInto(nil, labels, q)
					}
				}
				if err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkSVCEvaluateInto(b *testing.B) {
	for _, c := range svcFitCases(b) {
		b.Run(c.Name, func(b *testing.B) {
			m := NewSVC(c.options(b)...)
			if err := m.Fit(c.X, c.Y); err != nil {
				b.Fatal(err)
			}
			benchmarkSVCOutputs(b, m, c.Query, false)
		})
	}
}

func BenchmarkSVCEvaluateCSRInto(b *testing.B) {
	for _, tc := range sparseSVCCases {
		b.Run(tc.name, func(b *testing.B) {
			x, y, q, _ := tc.data()
			m := tc.model()
			if err := m.FitCSR(olsCSR(x), y); err != nil {
				b.Fatal(err)
			}
			benchmarkSVCOutputs(b, m, q, true)
		})
	}
}

// A certified row must not hide an ambiguous neighbor in the paired
// linear kernel. Test both positions and a final unpaired query.
func TestSVCLinearPairFallback(t *testing.T) {
	m := NewSVC(WithSVMKernel(SVMKernelLinear))
	m.b, m.nFeat, m.fitted = -1, 8, true
	m.classNeg, m.classPos = -3, 4
	m.sv = gmmRows(4, 8)
	m.sv[0][0], m.sv[1][0] = 0x1p60, 0x1p60
	m.dualCoef = []float64{1, -1, 1, -1}
	m.linear = m.prepareLinearPredictor()
	q := gmmRows(9, 8)
	for i := range q {
		q[i][0] = 1
		checkSVCExpansion(t, m, q)
		checkSVCInto(t, m, q)
		for _, v := range []float64{math.NaN(), math.Inf(1), 0x1p301} {
			q[i][0] = v
			checkSVCExpansion(t, m, q)
		}
		q[i][0] = 0
	}
}

func TestSVCCombinedFixtures(t *testing.T) {
	for _, c := range svcFitCases(t) {
		m := NewSVC(c.options(t)...)
		if err := m.Fit(c.X, c.Y); err != nil {
			t.Fatal(err)
		}
		s, err := m.DecisionFunction(c.Query)
		if err != nil {
			t.Fatal(err)
		}
		y, err := m.Predict(c.Query)
		if err != nil {
			t.Fatal(err)
		}
		a, b := make([]float64, len(s)), make([]float64, len(y))
		if err := m.EvaluateInto(a, b, c.Query); err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(a, s) || !slices.Equal(b, y) {
			t.Fatalf("%s combined output differs", c.Name)
		}
	}
}

func TestSVCCSRProductBufferBoundary(t *testing.T) {
	for _, n := range []int{1023, 1024, 1025} {
		tc := sparseSVCFixture{"boundary", SVMKernelLinear, n, 17, 4}
		x, _, q, _ := tc.data()
		train, query := olsCSR(x), olsCSR(q)
		m := tc.model()
		m.fitted, m.nFeat, m.sv = true, tc.d, x
		m.classNeg, m.classPos = -2, 5
		m.dualCoef = make([]float64, n)
		for i := range m.dualCoef {
			m.dualCoef[i] = float64(i%5 - 2)
		}
		m.sparse = newSparseSVCIndex(&train, SVMKernelLinear)
		scores, labels := make([]float64, len(q)), make([]float64, len(q))
		if err := m.EvaluateCSRInto(scores, labels, query); err != nil {
			t.Fatal(err)
		}
		for i, row := range q {
			v := m.decision(row)
			want := m.classNeg
			if v >= 0 {
				want = m.classPos
			}
			if scores[i] != v || labels[i] != want {
				t.Fatalf("supports=%d row=%d got %g want %g", n, i, scores[i], v)
			}
		}
	}
}
