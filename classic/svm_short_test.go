package classic

import (
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
	"slices"
	"sync"
	"testing"
)

func TestSVCShortSupportOrder(t *testing.T) {
	prev := runtime.GOMAXPROCS(4)
	defer runtime.GOMAXPROCS(prev)
	rng := rand.New(rand.NewPCG(594, 71))
	const d = 259
	rows := make([][]float64, 536)
	for i := range rows {
		rows[i] = make([]float64, d)
		for j := range rows[i] {
			rows[i][j] = rng.NormFloat64()
		}
	}
	for _, k := range []SVMKernel{SVMKernelRBF, SVMKernelLinear, SVMKernelPoly} {
		m := NewSVC(WithSVMKernel(k))
		m.sv = rows[:519]
		m.dualCoef = make([]float64, len(m.sv))
		for i := range m.dualCoef {
			m.dualCoef[i] = rng.NormFloat64()
		}
		m.gammaVal, m.b, m.nFeat, m.fitted = 1./d, -.125, d, true
		m.classNeg, m.classPos = -2, 5
		if svcVectorRows {
			m.short = make([]float64, 512*d)
			svcPack(m.short, m.sv[:512], d)
		}
		q := rows[519:]
		for _, n := range []int{1, 2, 3, 4, 7, 8, 9, 15, 16, 17} {
			checkSVCExpansion(t, m, q[:n])
		}
		m.short = nil
		checkSVCExpansion(t, m, q[:9])
		orig := q[0][0]
		q[0][0] = math.NaN()
		checkSVCExpansion(t, m, q[:7])
		q[0][0] = orig
	}
}

func TestSVCShortConcurrent(t *testing.T) {
	x, y := svmBenchData(289, 47)
	for i := range y {
		y[i] = float64(i % 2)
	}
	m := NewSVC(WithSVMC(.01), WithSVMPackedSupports(true))
	if err := m.Fit(x, y); err != nil {
		t.Fatal(err)
	}
	want := []float64{m.decision(x[0]), m.decision(x[1])}
	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			got, err := m.DecisionFunction(x[:2])
			if err != nil || !slices.Equal(got, want) {
				t.Errorf("concurrent result %v, %v want %v", got, err, want)
			}
		})
	}
	wg.Wait()
	if svcVectorRows && (m.short == nil || len(m.short) != (len(m.sv)&^7)*m.nFeat) {
		t.Fatal("missing packed supports")
	}
	if err := m.Fit(x[:12], y[:12]); err != nil {
		t.Fatal(err)
	}
	if m.short != nil {
		t.Fatal("refit retained cache")
	}
}

func BenchmarkSVCPackedShort(b *testing.B) {
	for _, c := range svcFitCases(b) {
		opts := append(c.options(b), WithSVMPackedSupports(true))
		m := NewSVC(opts...)
		if err := m.Fit(c.X, c.Y); err != nil {
			b.Fatal(err)
		}
		for _, n := range []int{1, 4, 16} {
			if n > len(c.Query) {
				continue
			}
			b.Run(fmt.Sprintf("%s/q%d", c.Name, n), func(b *testing.B) {
				defer b.ReportMetric(float64(len(m.short)*8), "packed-B")
				for b.Loop() {
					if _, err := m.DecisionFunction(c.Query[:n]); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
		b.Run(c.Name+"/fit", func(b *testing.B) {
			for b.Loop() {
				if err := NewSVC(opts...).Fit(c.X, c.Y); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestSVCShortFixtures(t *testing.T) {
	for _, c := range svcFitCases(t) {
		opts := c.options(t)
		plain, packed := NewSVC(opts...), NewSVC(append(opts, WithSVMPackedSupports(true))...)
		for _, m := range []*SVC{plain, packed} {
			if err := m.Fit(c.X, c.Y); err != nil {
				t.Fatal(err)
			}
		}
		want, err := plain.DecisionFunction(c.Query)
		if err != nil {
			t.Fatal(err)
		}
		for _, m := range []*SVC{plain, packed} {
			for _, n := range []int{1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 128} {
				if n > len(c.Query) {
					continue
				}
				scores, err := m.DecisionFunction(c.Query[:n])
				if err != nil || !slices.Equal(scores, want[:n]) {
					t.Fatalf("%s n=%d packed=%v error=%v", c.Name, n, m == packed, err)
				}
			}
		}
	}
}
