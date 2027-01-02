package ops_test

import (
	"encoding/binary"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/tensor"
)

type outputFFTCase struct {
	name        string
	batch, h, w int
	dtype       tensor.Dtype
}

var outputFFTCases = []outputFFTCase{
	{"patch", 64, 28, 28, tensor.F32},
	{"tiles", 16, 56, 56, tensor.F32},
	{"crop", 4, 112, 112, tensor.F32},
	{"image", 1, 224, 224, tensor.F32},
	{"large", 1, 448, 448, tensor.F32},
	{"photo", 1, 480, 640, tensor.F32},
	{"video", 1, 720, 1280, tensor.F32},
	{"fullhd", 1, 1080, 1920, tensor.F32},
	{"square", 1, 512, 512, tensor.F32},
	{"odd", 2, 135, 225, tensor.F64},
	{"thirds", 1, 243, 243, tensor.F64},
	{"fifths", 4, 125, 125, tensor.F64},
	{"mixed", 2, 150, 250, tensor.F64},
	{"prime", 1, 127, 257, tensor.F64},
	{"power", 1, 256, 256, tensor.F64},
	{"pow128", 4, 128, 128, tensor.F64},
	{"pow512", 1, 512, 512, tensor.F64},
	{"pow1024", 1, 1024, 1024, tensor.F64},
	{"rect64", 1, 320, 768, tensor.F64},
}

func (c outputFFTCase) inputs(inverse bool) (*tensor.Tensor, *tensor.Tensor, backend.Op, backend.FFT2Attrs) {
	real := tensor.Shape{c.batch, c.h, c.w}
	packed := tensor.Shape{c.batch, c.h, c.w/2 + 1, 2}
	in, out := real, packed
	op, attrs := backend.OpRFFT2, backend.FFT2Attrs{Norm: backend.FFTBackward}
	rng := rand.New(rand.NewPCG(13, 17))
	if inverse {
		in, out = packed, real
		op, attrs.Width = backend.OpIRFFT2, c.w
		for range real.Numel() {
			rng.NormFloat64()
		}
	}
	data := make([]float64, in.Numel())
	for i := range data {
		data[i] = rng.NormFloat64()
	}
	return tensor.FromFloat64(in, data).Cast(c.dtype), tensor.New(c.dtype, out), op, attrs
}

func BenchmarkFFTOutputs(b *testing.B) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		b.Fatal("CPU missing")
	}
	ctx := backend.NewContext().WithBackend(cpu)
	for _, c := range outputFFTCases {
		for _, direction := range []string{"forward", "inverse"} {
			x, dst, op, attrs := c.inputs(direction == "inverse")
			inputs, outputs := []*tensor.Tensor{x}, []*tensor.Tensor{dst}
			key := c.name + "/" + direction + "/"
			b.Run(key+"execute", func(b *testing.B) {
				for b.Loop() {
					if _, err := backend.Execute(ctx, op, inputs, attrs); err != nil {
						b.Fatal(err)
					}
				}
			})
			b.Run(key+"into", func(b *testing.B) {
				for b.Loop() {
					if err := backend.ExecuteInto(ctx, op, inputs, outputs, attrs); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}

func TestExportFFTOutputs(t *testing.T) {
	dir := os.Getenv("GOAI_FFT_DIR")
	if dir == "" {
		t.Skip("set GOAI_FFT_DIR to export")
	}
	for _, c := range outputFFTCases {
		for _, direction := range []string{"forward", "inverse"} {
			x, dst, op, attrs := c.inputs(direction == "inverse")
			if err := backend.ExecuteInto(backend.NewContext(), op, []*tensor.Tensor{x}, []*tensor.Tensor{dst}, attrs); err != nil {
				t.Fatal(err)
			}
			f, err := os.Create(filepath.Join(dir, fmt.Sprintf("%s-%s-%d-%d-%d-%s.bin", c.name, direction, c.batch, c.h, c.w, c.dtype)))
			if err != nil {
				t.Fatal(err)
			}
			for _, a := range []*tensor.Tensor{x, dst} {
				var data any
				if c.dtype == tensor.F32 {
					data = a.Storage().F32()
				} else {
					data = a.Storage().F64()
				}
				if err := binary.Write(f, binary.LittleEndian, data); err != nil {
					t.Fatal(err)
				}
			}
			if err := f.Close(); err != nil {
				t.Fatal(err)
			}
		}
	}
}
