package linalg_test

import (
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/internal/bench"
	"github.com/jxsl13/goai/linalg"
	"github.com/jxsl13/goai/tensor"
)

type spectrumCase struct {
	name string
	m, n int
}

var spectrumCases = []spectrumCase{{"small", 32, 16}, {"square", 192, 192}, {"tall", 2048, 48}, {"wide", 48, 2048}, {"onehot", 4096, 128}}

func (tc spectrumCase) data() *tensor.Tensor {
	shape := tensor.Shape{tc.m, tc.n}
	if tc.name == "onehot" {
		a := tensor.New(tensor.F64, shape)
		for i := range tc.m {
			a.SetF64(1, i, i%tc.n)
		}
		return a
	}
	return bench.RandF64(shape, 1)
}
func BenchmarkSpectrum(b *testing.B) {
	for _, tc := range spectrumCases {
		a := tc.data()
		b.Run(tc.name+"/svd", func(b *testing.B) {
			for b.Loop() {
				if _, _, _, err := linalg.SVD(a); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/norm2", func(b *testing.B) {
			for b.Loop() {
				if _, err := linalg.Norm2(a); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkMatrixNorms(b *testing.B) {
	for _, shape := range []tensor.Shape{{64, 32}, {4096, 256}, {256, 4096}} {
		a := bench.RandF64(shape, 1)
		for _, op := range []struct {
			name string
			fn   func(*tensor.Tensor) (float64, error)
		}{{"one", linalg.Norm1}, {"inf", linalg.NormInf}, {"fro", linalg.NormFro}} {
			b.Run(fmt.Sprintf("%dx%d/%s", shape[0], shape[1], op.name), func(b *testing.B) {
				for b.Loop() {
					if _, err := op.fn(a); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

func TestExportSpectrum(t *testing.T) {
	dir := os.Getenv("GOAI_SPECTRUM_DIR")
	if dir == "" {
		t.Skip("set GOAI_SPECTRUM_DIR to export")
	}
	write := func(name string, v []float64) {
		f, err := os.Create(filepath.Join(dir, name+".bin"))
		if err != nil {
			t.Fatal(err)
		}
		err = binary.Write(f, binary.LittleEndian, v)
		if e := f.Close(); e != nil {
			t.Fatal(e)
		}
		if err != nil {
			t.Fatal(err)
		}
	}
	for _, tc := range spectrumCases {
		a := tc.data()
		u, s, v, err := linalg.SVD(a)
		if err != nil {
			t.Fatal(err)
		}
		rank, err := linalg.Rank(a)
		if err != nil {
			t.Fatal(err)
		}
		metrics := []float64{float64(rank)}
		for _, op := range []func(*tensor.Tensor) (float64, error){linalg.Cond, linalg.Norm2, linalg.Norm1, linalg.NormInf, linalg.NormFro} {
			val, err := op(a)
			if err != nil {
				t.Fatal(err)
			}
			metrics = append(metrics, val)
		}
		write(tc.name+"-a", a.Storage().F64())
		write(tc.name+"-u", u.Storage().F64())
		write(tc.name+"-s", s.Storage().F64())
		write(tc.name+"-v", v.Storage().F64())
		write(tc.name+"-metrics", metrics)
	}
}

func TestExportMatrixNorms(t *testing.T) {
	dir := os.Getenv("GOAI_SPECTRUM_DIR")
	if dir == "" {
		t.Skip("set GOAI_SPECTRUM_DIR to export")
	}
	for _, shape := range []tensor.Shape{{64, 32}, {4096, 256}, {256, 4096}} {
		a := bench.RandF64(shape, 1)
		file, err := os.Create(filepath.Join(dir, fmt.Sprintf("%dx%d.bin", shape[0], shape[1])))
		if err != nil {
			t.Fatal(err)
		}
		for _, op := range []func(*tensor.Tensor) (float64, error){linalg.Norm1, linalg.NormInf, linalg.NormFro} {
			val, err := op(a)
			if err != nil {
				t.Fatal(err)
			}
			if err = binary.Write(file, binary.LittleEndian, val); err != nil {
				t.Fatal(err)
			}
		}
		if err := binary.Write(file, binary.LittleEndian, a.Storage().F64()); err != nil {
			t.Fatal(err)
		}
		if err := file.Close(); err != nil {
			t.Fatal(err)
		}
	}
}
