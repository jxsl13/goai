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

type luCase struct {
	name          string
	n, cols, band int
}

var luCases = []luCase{
	{"pair", 96, 2, 95}, {"triple", 384, 3, 383}, {"tail", 513, 17, 512}, {"block", 512, 64, 511},
	{"small", 32, 1, 31}, {"odd", 131, 5, 130}, {"dense", 512, 8, 511}, {"large", 768, 1, 767}, {"many", 256, 128, 255}, {"band", 512, 16, 7}, {"diagonal", 512, 1, 0},
}

func (tc luCase) data() (*tensor.Tensor, *tensor.Tensor) {
	rng := rand.New(rand.NewPCG(314, 55))
	a := tensor.New(tensor.F64, tensor.Shape{tc.n, tc.n})
	data := a.Storage().F64()
	for i := range tc.n {
		for j := max(0, i-tc.band); j < min(tc.n, i+tc.band+1); j++ {
			data[i*tc.n+j] = rng.Float64() - .5
		}
		data[i*tc.n+i] += 2
	}
	if tc.band > 0 {
		// Force pivoting, including in the banded case.
		for i := 0; i+1 < tc.n; i += 2 {
			for j := range tc.n {
				x, y := i*tc.n+j, (i+1)*tc.n+j
				data[x], data[y] = data[y], data[x]
			}
		}
	}
	b := randRect(rng, tc.n, tc.cols)
	if tc.cols == 1 {
		b, _ = b.Reshape(tensor.Shape{tc.n})
	}
	return a, b
}
func BenchmarkLUWorkload(b *testing.B) {
	for _, tc := range luCases {
		a, rhs := tc.data()
		f, err := linalg.Factor(a)
		if err != nil {
			b.Fatal(err)
		}
		b.Run(tc.name+"/factor", func(b *testing.B) {
			for b.Loop() {
				if _, err := linalg.Factor(a); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/reuse", func(b *testing.B) {
			for b.Loop() {
				if _, err := f.Solve(rhs); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/solve", func(b *testing.B) {
			for b.Loop() {
				if _, err := linalg.Solve(a, rhs); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/inverse", func(b *testing.B) {
			for b.Loop() {
				if _, err := linalg.Inverse(a); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportLU(t *testing.T) {
	dir := os.Getenv("GOAI_LU_DIR")
	if dir == "" {
		t.Skip("set GOAI_LU_DIR to export")
	}
	for _, tc := range luCases {
		a, b := tc.data()
		f, err := linalg.Factor(a)
		if err != nil {
			t.Fatal(err)
		}
		x, err := f.Solve(b)
		if err != nil {
			t.Fatal(err)
		}
		inv, err := f.Inverse()
		if err != nil {
			t.Fatal(err)
		}
		for key, mat := range map[string]*tensor.Tensor{"a": a, "b": b, "inv": inv, "x": x} {
			file, err := os.Create(filepath.Join(dir, tc.name+"-"+key+".bin"))
			if err != nil {
				t.Fatal(err)
			}
			err = binary.Write(file, binary.LittleEndian, mat.Storage().F64())
			if e := file.Close(); e != nil {
				t.Fatal(e)
			}
			if err != nil {
				t.Fatal(err)
			}
		}
	}
}
