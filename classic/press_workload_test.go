package classic

import (
	"encoding/binary"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"
)

type pressCase struct {
	name string
	n, d int
}

var pressCases = []pressCase{
	{"tiny", 32, 3}, {"small", 256, 8}, {"medium", 1024, 20}, {"tall", 4096, 20}, {"wide", 1024, 100},
	{"odd", 2051, 33}, {"large", 8192, 64}, {"offset", 1024, 20}, {"correlated", 1024, 20}, {"leverage", 1024, 20},
}

func (c pressCase) data() ([][]float64, []float64) {
	rng := rand.New(rand.NewPCG(85, 901))
	x := gmmRows(c.n, c.d)
	y := make([]float64, c.n)
	for i, r := range x {
		for j := range r {
			r[j] = rng.NormFloat64()
		}
		switch c.name {
		case "offset":
			r[0] += 1e6
		case "correlated":
			r[1] = r[0] + 1e-5*r[1]
		case "leverage":
			if i == 0 {
				r[0] = 300
			}
		}
		y[i] = 3 + 2*(r[0]-r[1]) + rng.NormFloat64()
	}
	return x, y
}

func BenchmarkPRESS(b *testing.B) {
	for _, c := range pressCases {
		x, y := c.data()
		b.Run(c.name, func(b *testing.B) {
			for b.Loop() {
				if _, err := new(LinearRegression).LeaveOneOut(x, y); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportPRESS(t *testing.T) {
	dir := os.Getenv("GOAI_PRESS_DIR")
	if dir == "" {
		t.Skip("set GOAI_PRESS_DIR for external comparison")
	}
	for _, c := range pressCases {
		x, y := c.data()
		pred, err := new(LinearRegression).LeaveOneOut(x, y)
		if err != nil {
			t.Fatal(err)
		}
		f, err := os.Create(filepath.Join(dir, c.name+".bin"))
		if err != nil {
			t.Fatal(err)
		}
		write := func(v any) {
			if err := binary.Write(f, binary.LittleEndian, v); err != nil {
				t.Fatal(err)
			}
		}
		write([]int64{int64(c.n), int64(c.d)})
		for _, r := range x {
			write(r)
		}
		write(y)
		write(pred)
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
