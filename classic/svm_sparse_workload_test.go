package classic

import (
	"encoding/binary"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

type sparseSVCFixture struct {
	name         string
	kernel       SVMKernel
	n, d, active int
}

var sparseSVCCases = []sparseSVCFixture{
	{"linear", SVMKernelLinear, 768, 256, 7},
	{"linearWide", SVMKernelLinear, 1024, 1024, 12},
	{"poly", SVMKernelPoly, 768, 256, 7},
	{"polyWide", SVMKernelPoly, 1024, 1024, 12},
	{"rbf", SVMKernelRBF, 768, 256, 7},
	{"rbfWide", SVMKernelRBF, 1024, 1024, 12},
	{"rbfLong", SVMKernelRBF, 512, 2048, 5},
	{"rbfShort", SVMKernelRBF, 517, 128, 3},
	{"rbfMedium", SVMKernelRBF, 641, 512, 8},
	{"rbfUneven", SVMKernelRBF, 521, 1537, 17},
	{"rbfBroad", SVMKernelRBF, 513, 2048, 30},
	{"odd", SVMKernelPoly, 513, 131, 5},
	{"dense", SVMKernelLinear, 512, 128, 128},
}

func (tc sparseSVCFixture) data() ([][]float64, []float64, [][]float64, []float64) {
	rng := rand.New(rand.NewPCG(311, 71))
	x := gmmRows(tc.n+129, tc.d)
	y := make([]float64, len(x))
	for i, r := range x {
		y[i] = float64((i%2)*2 - 1)
		r[0] = rng.NormFloat64()*.35 + y[i]*.3
		active := tc.active
		if tc.name == "rbfUneven" {
			active = 1 + rng.IntN(active)
		}
		for j := 1; j < active; j++ {
			c := j
			if tc.active != tc.d {
				c = 1 + rng.IntN(tc.d-1)
			}
			r[c] = rng.NormFloat64() * .4
		}
	}
	return x[:tc.n], y[:tc.n], x[tc.n:], y[tc.n:]
}
func (tc sparseSVCFixture) model() *SVC {
	return NewSVC(WithSVMKernel(tc.kernel), WithSVMGamma(.25), WithSVMCoef0(.5), WithSVMDegree(2))
}

func BenchmarkSparseSVC(b *testing.B) {
	for _, tc := range sparseSVCCases {
		x, y, q, _ := tc.data()
		m := tc.model()
		if err := m.Fit(x, y); err != nil {
			b.Fatal(err)
		}
		b.Run(tc.name+"/fit", func(b *testing.B) {
			for b.Loop() {
				if err := tc.model().Fit(x, y); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/scores", func(b *testing.B) {
			for b.Loop() {
				if _, err := m.DecisionFunction(q); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/labels", func(b *testing.B) {
			for b.Loop() {
				if _, err := m.Predict(q); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportSparseSVC(t *testing.T) {
	exportSparseSVC(t, func(m *SVC, x [][]float64, y []float64, q [][]float64) (int, []float64, []float64, error) {
		steps, err := m.fit(x, y)
		if err != nil {
			return 0, nil, nil, err
		}
		scores, err := m.DecisionFunction(q)
		if err != nil {
			return 0, nil, nil, err
		}
		labels, err := m.Predict(q)
		return steps, scores, labels, err
	})
}

func exportSparseSVC(t *testing.T, run func(*SVC, [][]float64, []float64, [][]float64) (int, []float64, []float64, error)) {
	dir := os.Getenv("GOAI_SPARSE_SVC")
	if dir == "" {
		t.Skip("set GOAI_SPARSE_SVC to export")
	}
	for _, tc := range sparseSVCCases {
		x, y, q, target := tc.data()
		m := tc.model()
		steps, scores, labels, err := run(m, x, y, q)
		if err != nil {
			t.Fatal(err)
		}
		f, err := os.Create(filepath.Join(dir, tc.name+".bin"))
		if err != nil {
			t.Fatal(err)
		}
		write := func(v any) {
			if err := binary.Write(f, binary.LittleEndian, v); err != nil {
				t.Fatal(err)
			}
		}
		write([]int64{int64(tc.n), int64(tc.d), int64(tc.kernel), int64(len(q)), int64(steps), int64(len(m.DualCoef()))})
		for _, matrix := range [][][]float64{x, q, m.SupportVectors()} {
			for _, r := range matrix {
				write(r)
			}
		}
		write(y)
		write(target)
		write(m.Gamma())
		write(m.Intercept())
		write(m.DualCoef())
		write(scores)
		write(labels)
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
