package linalg_test

import (
	"encoding/binary"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/linalg"
	"github.com/jxsl13/goai/tensor"
)

type cholCase struct {
	name          string
	n, cols, band int
}

var cholCases = []cholCase{
	{"tiny", 16, 2, 15}, {"tri", 1024, 1, 1}, {"narrow", 513, 3, 5}, {"broad", 1024, 16, 47},
	{"mid", 384, 3, 383}, {"tail", 769, 16, 768}, {"multi", 1024, 32, 1023},
	{"small", 32, 1, 31}, {"odd", 129, 5, 128}, {"dense", 512, 8, 511}, {"large", 1024, 1, 1023}, {"many", 256, 128, 255}, {"band", 1024, 8, 13}, {"diagonal", 1024, 1, 0},
}

func (tc cholCase) data() (*tensor.Tensor, *tensor.Tensor) {
	rng := rand.New(rand.NewPCG(313, 5))
	a := tensor.New(tensor.F64, tensor.Shape{tc.n, tc.n})
	data := a.Storage().F64()
	for i := range tc.n {
		data[i*tc.n+i] = float64(tc.band+2) + rng.Float64()
		for j := max(0, i-tc.band); j < i; j++ {
			v := rng.Float64() - .5
			data[i*tc.n+j], data[j*tc.n+i] = v, v
		}
	}
	b := randRect(rng, tc.n, tc.cols)
	if tc.cols == 1 {
		b, _ = b.Reshape(tensor.Shape{tc.n})
	}
	return a, b
}
func BenchmarkSPDWorkload(b *testing.B) {
	for _, tc := range cholCases {
		a, rhs := tc.data()
		b.Run(tc.name+"/factor", func(b *testing.B) {
			for b.Loop() {
				if _, err := linalg.Cholesky(a); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/solve", func(b *testing.B) {
			for b.Loop() {
				if _, err := linalg.CholSolve(a, rhs); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportSPD(t *testing.T) {
	dir := os.Getenv("GOAI_SPD_DIR")
	if dir == "" {
		t.Skip("set GOAI_SPD_DIR to export")
	}
	for _, tc := range cholCases {
		a, b := tc.data()
		l, err := linalg.Cholesky(a)
		if err != nil {
			t.Fatal(err)
		}
		x, err := linalg.CholSolve(a, b)
		if err != nil {
			t.Fatal(err)
		}
		for key, mat := range map[string]*tensor.Tensor{"a": a, "b": b, "l": l, "x": x} {
			f, err := os.Create(filepath.Join(dir, tc.name+"-"+key+".bin"))
			if err != nil {
				t.Fatal(err)
			}
			err = binary.Write(f, binary.LittleEndian, mat.Storage().F64())
			if e := f.Close(); e != nil {
				t.Fatal(e)
			}
			if err != nil {
				t.Fatal(err)
			}
		}
	}
}
