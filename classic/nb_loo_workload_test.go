package classic

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"
)

var nbLOOCases = []nbCase{
	{"tiny", 32, 3, 2, 0},
	{"small", 256, 8, 2, 0},
	{"medium", 1024, 20, 2, 0},
	{"tall", 4096, 20, 2, 0},
	{"wide", 1024, 100, 2, 0},
	{"odd", 2051, 33, 5, 0},
	{"many", 2048, 16, 32, 0},
	{"large", 1024, 64, 64, 0},
	{"pixels", 1024, 784, 10, 0},
	{"binary", 2048, 128, 4, 0},
}

func looData(c nbCase) ([][]float64, []int) {
	x, y, _ := c.data()
	if c.name == "binary" {
		for _, r := range x {
			for j, v := range r {
				r[j] = 0
				if v > 0 {
					r[j] = 1
				}
			}
		}
	}
	return x, y
}

func BenchmarkNBLeaveOneOut(b *testing.B) {
	for _, c := range nbLOOCases {
		x, y := looData(c)
		b.Run(c.name, func(b *testing.B) {
			for b.Loop() {
				if _, err := NewGaussianNB().LeaveOneOut(x, y); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportNBLeaveOneOut(t *testing.T) {
	dir := os.Getenv("GOAI_NB_LOO_DIR")
	if dir == "" {
		t.Skip("set GOAI_NB_LOO_DIR for comparison")
	}
	for _, c := range nbLOOCases {
		x, y := looData(c)
		pred, err := NewGaussianNB().LeaveOneOut(x, y)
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
		for _, a := range [][]int{y, pred} {
			for _, v := range a {
				write(int64(v))
			}
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
