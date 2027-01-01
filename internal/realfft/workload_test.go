package realfft

import (
	"encoding/binary"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

type imageCase struct {
	name        string
	batch, h, w int
	dtype       tensor.Dtype
}

var imageCases = []imageCase{
	{"patch", 64, 28, 28, tensor.F32},
	{"small", 8, 64, 64, tensor.F32},
	{"crop", 3, 224, 224, tensor.F32},
	{"photo", 1, 480, 640, tensor.F32},
	{"square", 1, 512, 512, tensor.F32},
	{"video", 1, 720, 1280, tensor.F32},
	{"mixed", 1, 300, 450, tensor.F64},
	{"odd", 2, 135, 225, tensor.F64},
	{"prime", 1, 127, 257, tensor.F64},
	{"power", 1, 256, 256, tensor.F64},
	{"rows", 128, 1, 400, tensor.F64},
}

func (c imageCase) inputs(t testing.TB) (Geometry, Geometry) {
	t.Helper()
	rng := rand.New(rand.NewPCG(13, 17))
	build := func(shape tensor.Shape, inverse bool) Geometry {
		data := make([]float64, shape.Numel())
		for i := range data {
			data[i] = rng.NormFloat64()
		}
		x := tensor.FromFloat64(shape, data).Cast(c.dtype)
		attrs := backend.FFT2Attrs{Norm: backend.FFTBackward}
		if inverse {
			attrs.Width = c.w
		}
		g, err := Validate([]*tensor.Tensor{x}, attrs, inverse)
		if err != nil {
			t.Fatal(err)
		}
		return g
	}
	return build(tensor.Shape{c.batch, c.h, c.w}, false), build(tensor.Shape{c.batch, c.h, c.w/2 + 1, 2}, true)
}

func BenchmarkImageFFT(b *testing.B) { benchmarkImages(b, imageCases) }

func benchmarkImages(b *testing.B, cases []imageCase) {
	for _, c := range cases {
		b.Run(c.name, func(b *testing.B) {
			f, i := c.inputs(b)
			for index, g := range []Geometry{f, i} {
				name := [2]string{"forward", "inverse"}[index]
				b.Run(name, func(b *testing.B) {
					b.ReportAllocs()
					for b.Loop() {
						Transform(tensor.CPU(), g, true)
					}
				})
			}
		})
	}
}

func TestExportImageFFT(t *testing.T) { exportImageFFT(t, imageCases) }
func TestExportPrimeFFT(t *testing.T) { exportImageFFT(t, primeImageCases) }
func exportImageFFT(t *testing.T, cases []imageCase) {
	dir := os.Getenv("GOAI_FFT_DIR")
	if dir == "" {
		t.Skip("set GOAI_FFT_DIR to export image fixtures")
	}
	for _, c := range cases {
		f, i := c.inputs(t)
		for index, g := range []Geometry{f, i} {
			name := [2]string{"forward", "inverse"}[index]
			out := Transform(tensor.CPU(), g, true)
			file, err := os.Create(filepath.Join(dir, fmt.Sprintf("%s-%s-%d-%d-%d-%s.bin", c.name, name, c.batch, c.h, c.w, c.dtype)))
			if err != nil {
				t.Fatal(err)
			}
			for _, x := range []*tensor.Tensor{g.Input, out} {
				var values any
				if c.dtype == tensor.F32 {
					values = x.Storage().F32()
				} else {
					values = x.Storage().F64()
				}
				if err := binary.Write(file, binary.LittleEndian, values); err != nil {
					file.Close()
					t.Fatal(err)
				}
			}
			if err := file.Close(); err != nil {
				t.Fatal(err)
			}
		}
	}
}
