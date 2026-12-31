package classic

import (
	"encoding/binary"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

type nbCase struct {
	name       string
	n, d, k, q int
}

var nbCases = []nbCase{
	{"single", 128, 4, 2, 1},
	{"short", 512, 8, 3, 128},
	{"binary", 4096, 24, 2, 2048},
	{"three", 4000, 20, 3, 4000},
	{"odd", 1027, 33, 5, 513},
	{"tail", 1009, 17, 15, 1031},
	{"medium", 4096, 48, 8, 2048},
	{"large", 4096, 64, 64, 1024},
	{"many", 4096, 16, 32, 2048},
	{"wide", 8192, 128, 4, 4096},
	{"pixels", 2048, 784, 10, 1024},
}

func (tc nbCase) data() ([][]float64, []int, [][]float64) {
	rng := rand.New(rand.NewPCG(313, 5))
	rows := make([][]float64, tc.n+tc.q)
	y := make([]int, tc.n)
	for i := range rows {
		c := i % tc.k
		x := make([]float64, tc.d)
		for j := range x {
			x[j] = rng.NormFloat64() * (1 + .05*float64((j+c)%4))
		}
		x[c%tc.d] += .7
		rows[i] = x
		if i < tc.n {
			y[i] = c*7 - 13
		}
	}
	return rows[:tc.n], y, rows[tc.n:]
}
func BenchmarkNBWorkload(b *testing.B) {
	for _, tc := range nbCases {
		x, y, q := tc.data()
		m := NewGaussianNB()
		if err := m.Fit(x, y); err != nil {
			b.Fatal(err)
		}
		b.Run(tc.name+"/fit", func(b *testing.B) {
			for b.Loop() {
				if err := m.Fit(x, y); err != nil {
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
		b.Run(tc.name+"/joint", func(b *testing.B) {
			for b.Loop() {
				if _, err := m.JointLogLikelihood(q); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/proba", func(b *testing.B) {
			for b.Loop() {
				if _, err := m.PredictProba(q); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportNBWorkload(t *testing.T) {
	dir := os.Getenv("GOAI_NB_DIR")
	if dir == "" {
		t.Skip("set GOAI_NB_DIR to export")
	}
	for _, tc := range nbCases {
		x, y, q := tc.data()
		m := NewGaussianNB()
		if err := m.Fit(x, y); err != nil {
			t.Fatal(err)
		}
		pred, err := m.Predict(q)
		if err != nil {
			t.Fatal(err)
		}
		joint, err := m.JointLogLikelihood(q)
		if err != nil {
			t.Fatal(err)
		}
		prob, err := m.PredictProba(q)
		if err != nil {
			t.Fatal(err)
		}
		file, err := os.Create(filepath.Join(dir, tc.name+".bin"))
		if err != nil {
			t.Fatal(err)
		}
		write := func(row []float64) {
			if err := binary.Write(file, binary.LittleEndian, row); err != nil {
				t.Fatal(err)
			}
		}
		for _, data := range [][][]float64{x, q, m.Theta(), m.Sigma(), joint, prob} {
			for _, row := range data {
				write(row)
			}
		}
		labels := make([]float64, len(pred))
		for i, v := range pred {
			labels[i] = float64(v)
		}
		write(labels)
		write([]float64{m.Epsilon()})
		if err := file.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
