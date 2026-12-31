package linalg_test

import (
	"encoding/binary"
	"os"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/linalg"
	"github.com/jxsl13/goai/tensor"
)

var inverseCases = append([]spectrumCase{
	{"odd", 129, 129}, {"large", 320, 320},
	{"thin", 8192, 8}, {"panel", 1025, 25},
	{"rect", 512, 96}, {"reverse", 96, 512}, {"edge", 256, 64},
	{"sparse", 512, 128}, {"blocks", 512, 128}, {"dependent", 256, 64},
}, spectrumCases...)

func inverseData(tc spectrumCase) *tensor.Tensor {
	a := tc.data()
	d := a.Storage().F64()
	for i := range tc.m {
		row := d[i*tc.n:][:tc.n]
		switch tc.name {
		case "sparse":
			for j := range row {
				if j%8 != 0 {
					row[j] = 0
				}
			}
		case "blocks":
			for j := range row {
				if j%8 != i%8 {
					row[j] = 0
				}
			}
		case "dependent":
			for j := range tc.n / 2 {
				row[j+tc.n/2] = row[j] + 1e-8*row[j+tc.n/2]
			}
		}
	}
	return a
}

func BenchmarkInverseWorkload(b *testing.B) {
	for _, tc := range inverseCases {
		a := inverseData(tc)
		b.Run(tc.name+"/norm2", func(b *testing.B) {
			for b.Loop() {
				if _, err := linalg.Norm2(a); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/pinv", func(b *testing.B) {
			for b.Loop() {
				if _, err := linalg.Pinv(a); err != nil {
					b.Fatal(err)
				}
			}
		})
		b.Run(tc.name+"/svd", func(b *testing.B) {
			for b.Loop() {
				if _, _, _, err := linalg.SVD(a); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestExportInverseWorkload(t *testing.T) {
	dir := os.Getenv("GOAI_INVERSE_DIR")
	if dir == "" {
		t.Skip("set GOAI_INVERSE_DIR to export")
	}
	for _, tc := range inverseCases {
		a := inverseData(tc)
		u, s, v, err := linalg.SVD(a)
		if err != nil {
			t.Fatal(err)
		}
		inv, err := linalg.Pinv(a)
		if err != nil {
			t.Fatal(err)
		}
		norm, err := linalg.Norm2(a)
		if err != nil {
			t.Fatal(err)
		}
		if norm != s.AtF64(0) {
			t.Fatalf("%s norm2 differs from SVD", tc.name)
		}
		for key, matrix := range map[string]*tensor.Tensor{"norm2": tensor.FromFloat64(tensor.Shape{1}, []float64{norm}), "a": a, "u": u, "s": s, "v": v, "pinv": inv} {
			f, err := os.Create(filepath.Join(dir, tc.name+"-"+key+".bin"))
			if err != nil {
				t.Fatal(err)
			}
			err = binary.Write(f, binary.LittleEndian, matrix.Storage().F64())
			if e := f.Close(); e != nil {
				t.Fatal(e)
			}
			if err != nil {
				t.Fatal(err)
			}
		}
	}
}
