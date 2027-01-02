package linalg_test

import (
	"encoding/binary"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	internal "github.com/jxsl13/goai/internal/linalg"
	"github.com/jxsl13/goai/linalg"
	"github.com/jxsl13/goai/tensor"
)

var eigenCases = []struct {
	name string
	n, k int
}{
	{"small", 32, 4}, {"odd", 129, 9}, {"dense", 256, 16}, {"large", 512, 32}, {"clustered", 256, 12}, {"blocks", 512, 24}, {"diagonal", 512, 16}, {"tridiagonal", 512, 16},
	{"uneven", 385, 13}, {"bridge", 385, 13},
}

func eigenGroup(i int) int {
	for b, end := range [...]int{1, 49, 56, 161, 162, 291, 338, 385} {
		if i < end {
			return b
		}
	}
	panic("index outside fixture")
}

func eigenInput(name string, n int) (*tensor.Tensor, [][]float64) {
	rng := rand.New(rand.NewPCG(41, 82))
	a := tensor.New(tensor.F64, tensor.Shape{n, n})
	z := a.Storage().F64()
	rows := make([][]float64, n)
	for i := range n {
		rows[i] = z[i*n : (i+1)*n]
		for j := 0; j <= i; j++ {
			v := rng.NormFloat64()
			switch name {
			case "diagonal":
				if i != j {
					v = 0
				}
			case "tridiagonal":
				if i-j > 1 {
					v = 0
				}
			case "uneven", "bridge":
				if eigenGroup(i) != eigenGroup(j) && !(name == "bridge" && i == n-1 && j == 0) {
					v = 0
				}
			case "blocks":
				if i/32 != j/32 {
					v = 0
				}
			case "clustered":
				v *= 1e-8
				if i == j {
					v += 2
				}
			}
			z[i*n+j], z[j*n+i] = v, v
		}
	}
	return a, rows
}

func BenchmarkEigenWorkload(b *testing.B) {
	for _, tc := range eigenCases {
		x, a := eigenInput(tc.name, tc.n)
		b.Run(tc.name+"/full", func(b *testing.B) {
			for b.Loop() {
				if _, _, err := linalg.Eigh(x); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/top", func(b *testing.B) {
			for b.Loop() {
				internal.SymEigTop(a, tc.k)
			}
		})
	}
}

func TestExportEigen(t *testing.T) {
	dir := os.Getenv("GOAI_EIGEN_DIR")
	if dir == "" {
		t.Skip("set GOAI_EIGEN_DIR to export")
	}
	for _, tc := range eigenCases {
		x, a := eigenInput(tc.name, tc.n)
		w, v, err := linalg.Eigh(x)
		if err != nil {
			t.Fatal(err)
		}
		vals, vecs := internal.SymEigTop(a, tc.k)
		flat := make([]float64, 0, tc.k*tc.n)
		for _, row := range vecs {
			flat = append(flat, row...)
		}
		for key, data := range map[string][]float64{"a": x.Storage().F64(), "w": w.Storage().F64(), "v": v.Storage().F64(), "top": vals, "vectors": flat} {
			f, err := os.Create(filepath.Join(dir, fmt.Sprintf("%s-%s.bin", tc.name, key)))
			if err != nil {
				t.Fatal(err)
			}
			err = binary.Write(f, binary.LittleEndian, data)
			if e := f.Close(); e != nil {
				t.Fatal(e)
			}
			if err != nil {
				t.Fatal(err)
			}
		}
	}
}

func TestEighViewOwnership(t *testing.T) {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		const n = 99
		a, _ := eigenInput("odd", n)
		base := tensor.New(dt, tensor.Shape{n + 2, n + 2})
		for i := range n {
			for j := range n {
				base.SetF64(a.AtF64(i, j), i+1, j+1)
			}
		}
		rows, err := base.Slice(0, 1, n+1)
		if err != nil {
			t.Fatal(err)
		}
		x, err := rows.Slice(1, 1, n+1)
		if err != nil {
			t.Fatal(err)
		}
		x, err = x.Transpose(0, 1)
		if err != nil {
			t.Fatal(err)
		}
		snapshot := x.Contiguous()
		w, v, err := linalg.Eigh(x)
		if err != nil {
			t.Fatal(err)
		}
		if v.Storage() == x.Storage() || w.Storage() == x.Storage() {
			t.Fatal("aliased input")
		}
		for i := range n {
			for j := range n {
				if x.AtF64(i, j) != snapshot.AtF64(i, j) {
					t.Fatal("mutated input")
				}
			}
		}
		for k := range n {
			for i := range n {
				var av float64
				for j := range n {
					av += x.AtF64(i, j) * v.AtF64(j, k)
				}
				if !(math.Abs(av-w.AtF64(k)*v.AtF64(i, k)) < 1e-10) {
					t.Fatalf("residual %v column %d row %d", dt, k, i)
				}
			}
		}
	}
}
