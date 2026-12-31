package nn_test

import (
	"fmt"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// BenchmarkGKDTraining measures generalized Jensen-Shannon loss and student
// gradients for a fixed teacher. No optimizer or output head is timed.
func BenchmarkGKDTraining(b *testing.B) {
	benchGKDTraining(b, backend.Default())
}

func benchGKDTraining(b *testing.B, be backend.Backend) {
	for _, shape := range []tensor.Shape{{128, 8192}, {64, 128256}} {
		b.Run(fmt.Sprintf("%dx%d", shape[0], shape[1]), func(b *testing.B) {
			student, teacher := tensor.New(tensor.F32, shape), tensor.New(tensor.F32, shape)
			s, t := student.Storage().F32(), teacher.Storage().F32()
			for i := range s {
				s[i] = float32(i%251-125) / 64
				t[i] = float32(i%239-119) / 64
			}
			b.ReportAllocs()
			for b.Loop() {
				tape := autograd.NewTapeOn(be)
				loss, err := nn.GKDLoss(tape.Context(), student, teacher, 0.5)
				if err != nil {
					b.Fatal(err)
				}
				if err = tape.BackwardOnce(loss, []*tensor.Tensor{student}); err != nil {
					b.Fatal(err)
				}
				if tape.Grad(student) == nil {
					b.Fatal("no student gradient")
				}
			}
		})
	}
}

// BenchmarkSoftmaxTraining includes the backward pass with a nonuniform
// cotangent, so the vector-Jacobian product is nonzero.
func BenchmarkSoftmaxTraining(b *testing.B) {
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		for _, shape := range []tensor.Shape{{1, 32000}, {32, 2048}, {512, 512}, {64, 128256}} {
			b.Run(fmt.Sprintf("%v-%dx%d", dt, shape[0], shape[1]), func(b *testing.B) {
				x, g := tensor.New(dt, shape), tensor.New(dt, shape)
				for i := range x.Numel() {
					x.SetF64(float64(i%251-125)/64, i/shape[1], i%shape[1])
					g.SetF64(float64(i%239-119)/64, i/shape[1], i%shape[1])
				}
				b.ReportAllocs()
				for b.Loop() {
					tape := autograd.NewTape()
					y, err := backend.Execute(tape.Context(), backend.OpSoftmax, []*tensor.Tensor{x}, nil)
					if err != nil {
						b.Fatal(err)
					}
					if err = tape.BackwardOnceGrad(y[0], g, []*tensor.Tensor{x}); err != nil {
						b.Fatal(err)
					}
					if tape.Grad(x) == nil {
						b.Fatal("no softmax gradient")
					}
				}
			})
		}
	}
}
