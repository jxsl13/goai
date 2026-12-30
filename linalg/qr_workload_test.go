package linalg_test

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/internal/bench"
	"github.com/jxsl13/goai/linalg"
	"github.com/jxsl13/goai/tensor"
)

var qrCases = []struct {
	name    string
	m, n, c int
}{
	{"small", 32, 16, 3}, {"square", 192, 192, 1}, {"tall", 2048, 48, 8}, {"many", 256, 64, 128}, {"odd", 513, 71, 29}, {"skinny", 8192, 8, 1},
}

func qrData(m, n, c int) (a, b *tensor.Tensor) {
	a = bench.RandF64(tensor.Shape{m, n}, 1)
	b = bench.RandF64(tensor.Shape{m, c}, 2)
	if c == 1 {
		b, _ = b.Reshape(tensor.Shape{m})
	}
	return
}

func BenchmarkQRWorkload(b *testing.B) {
	for _, tc := range qrCases {
		a, rhs := qrData(tc.m, tc.n, tc.c)
		b.Run(tc.name+"/qr", func(b *testing.B) {
			for b.Loop() {
				if _, _, err := linalg.QR(a); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/solve", func(b *testing.B) {
			for b.Loop() {
				if _, err := linalg.Lstsq(a, rhs); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportQRWorkload(t *testing.T) {
	dir := os.Getenv("GOAI_QR_DIR")
	if dir == "" {
		t.Skip("set GOAI_QR_DIR to export")
	}
	for _, tc := range qrCases {
		a, b := qrData(tc.m, tc.n, tc.c)
		q, r, err := linalg.QR(a)
		if err != nil {
			t.Fatal(err)
		}
		x, err := linalg.Lstsq(a, b)
		if err != nil {
			t.Fatal(err)
		}
		for key, mat := range map[string]*tensor.Tensor{"a": a, "b": b, "q": q, "r": r, "x": x} {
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
