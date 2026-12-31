package nn_test

import (
	"fmt"
	"math"
	"testing"

	"github.com/jxsl13/goai/autograd"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func BenchmarkDistillDirect(b *testing.B) {
	benchDistillTraining(b, tensor.F32, 0, nn.DistillLossAndGrad)
}
func BenchmarkDistillDirect64(b *testing.B) {
	benchDistillTraining(b, tensor.F64, 0, nn.DistillLossAndGrad)
}
func BenchmarkDistillDirectPadded(b *testing.B) {
	benchDistillTraining(b, tensor.F32, 64, nn.DistillLossAndGrad)
}

func ExampleDistillLossAndGrad() {
	tape := autograd.NewTape()
	student := nn.NewLinear(tensor.F32, 2, 3, 7)
	logits, err := student.Forward(tape.Context(), tensor.Ones(tensor.F32, tensor.Shape{4, 2}))
	if err != nil {
		panic(err)
	}
	teacher := tensor.Ones(tensor.F32, tensor.Shape{4, 3})
	_, seed, err := nn.DistillLossAndGrad(tape.Context(), logits, teacher, 2)
	if err != nil {
		panic(err)
	}
	if err = tape.BackwardOnceGrad(logits, seed, student.Params()); err != nil {
		panic(err)
	}
	fmt.Println(tape.Grad(student.W).Shape())
	// Output: (2, 3)
}

func TestDistillLossAndGrad(t *testing.T) {
	for _, name := range []backend.Name{backend.CPU, backend.BLAS, backend.Ref} {
		be, ok := backend.Get(name)
		if !ok {
			continue
		}
		for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
			for _, width := range []int{1, 17, 513, 8193} {
				const rows = 13
				makeLogits := func(pad, period int) *tensor.Tensor {
					base := tensor.Full(dt, tensor.Shape{rows, width + pad}, math.NaN())
					x, err := base.Slice(1, 1, width+1)
					if err != nil {
						t.Fatal(err)
					}
					for i := range x.Numel() {
						x.SetF64(float64(i%period-period/2)/11, i/width, i%width)
					}
					x.SetF64(-2000, 3, width-1)
					return x
				}
				s, teacher := makeLogits(5, 251), makeLogits(9, 239)
				for _, temp := range []float64{0, 1.7, 2} {
					tape := autograd.NewTapeOn(be)
					dense, td := s.Contiguous(), teacher.Contiguous()
					want, err := nn.DistillLoss(tape.Context(), dense, td, temp)
					if err != nil {
						t.Fatal(err)
					}
					if err = tape.Backward(want); err != nil {
						t.Fatal(err)
					}
					ctx := tape.Context()
					if temp == 0 {
						ctx = ctx.WithOpBackend(backend.OpDistill, be.Name())
					}
					loss, g, err := nn.DistillLossAndGrad(ctx, s, teacher, temp)
					if err != nil {
						t.Fatal(err)
					}
					if tape.Len() != 1 || tape.Grad(td) != nil || !g.Shape().Equal(s.Shape()) || g.Dtype() != dt || g.Storage() == s.Storage() || g.Storage() == teacher.Storage() {
						t.Fatal("unexpected graph or gradient ownership")
					}
					if math.Float64bits(loss.AtF64()) != math.Float64bits(want.AtF64()) {
						t.Fatalf("%v %v %d temp %g loss %g want %g", name, dt, width, temp, loss.AtF64(), want.AtF64())
					}
					for i := range g.Numel() {
						got, ref := g.AtF64(i/width, i%width), tape.Grad(dense).AtF64(i/width, i%width)
						if math.Float64bits(got) != math.Float64bits(ref) {
							t.Fatalf("%v %v %d temp %g gradient %d = %g want %g", name, dt, width, temp, i, got, ref)
						}
					}
				}
			}
		}
	}
}

func TestDistillLossAndGradInvalid(t *testing.T) {
	x := tensor.New(tensor.F32, tensor.Shape{2, 3})
	for _, y := range []*tensor.Tensor{nil, tensor.New(tensor.F32, tensor.Shape{3, 2}), tensor.New(tensor.F32, tensor.Shape{6})} {
		if _, _, err := nn.DistillLossAndGrad(nil, x, y, 2); err == nil {
			t.Fatal("accepted invalid teacher")
		}
	}
}

func TestDistillLossAndGradStudentStep(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("missing CPU backend")
	}
	x := tensor.New(tensor.F32, tensor.Shape{17, 16})
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = float32(i%31-15) / 16
	}
	teacher := tensor.New(tensor.F32, tensor.Shape{17, 521})
	for i := range teacher.Storage().F32() {
		teacher.Storage().F32()[i] = float32(i%59-29) / 32
	}
	train := func(direct bool) []*tensor.Tensor {
		model := nn.NewLinear(tensor.F32, 16, 513, 31)
		opt := nn.NewAdam(model.Params(), 0.01)
		labels, err := teacher.Slice(1, 3, 516)
		if err != nil {
			t.Fatal(err)
		}
		for step := 0; step < 3; step++ {
			tape := autograd.NewTapeOn(cpu)
			y, err := model.Forward(tape.Context(), x)
			if err != nil {
				t.Fatal(err)
			}
			if direct {
				_, grad, err := nn.DistillLossAndGrad(tape.Context(), y, labels, 2)
				if err != nil {
					t.Fatal(err)
				}
				if err = tape.BackwardOnceGrad(y, grad, model.Params()); err != nil {
					t.Fatal(err)
				}
			} else {
				loss, err := nn.DistillLoss(tape.Context(), y, labels, 2)
				if err != nil {
					t.Fatal(err)
				}
				if err = tape.BackwardOnce(loss, model.Params()); err != nil {
					t.Fatal(err)
				}
			}
			if err = opt.Step(tape.Grad); err != nil {
				t.Fatal(err)
			}
		}
		return model.Params()
	}
	got, want := train(true), train(false)
	for i, param := range got {
		for j, v := range param.Storage().F32() {
			if math.Float32bits(v) != math.Float32bits(want[i].Storage().F32()[j]) {
				t.Fatalf("parameter %d entry %d differs", i, j)
			}
		}
	}
}

// A combined objective sends a non-unit seed through the ordinary tape.
func TestDistillPaddedScaled(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("missing CPU backend")
	}
	for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
		const rows, width = 23, 2053
		view := func(pad int) *tensor.Tensor {
			x := tensor.Full(dt, tensor.Shape{rows, width + pad}, math.NaN())
			y, err := x.Slice(1, 1, width+1)
			if err != nil {
				t.Fatal(err)
			}
			for i := range y.Numel() {
				y.SetF64(float64(i%pad)/3, i/width, i%width)
			}
			return y
		}
		s, teacher := view(13), view(19)
		run := func(x, y *tensor.Tensor) (float64, *tensor.Tensor) {
			tape := autograd.NewTapeOn(cpu)
			loss, err := nn.DistillLoss(tape.Context(), x, y, 1.3)
			if err != nil {
				t.Fatal(err)
			}
			if err = tape.BackwardScaled(loss, -1.75); err != nil {
				t.Fatal(err)
			}
			return loss.AtF64(), tape.Grad(x)
		}
		want, dwant := run(s.Contiguous(), teacher.Contiguous())
		got, dgot := run(s, teacher)
		if math.Float64bits(got) != math.Float64bits(want) {
			t.Fatalf("loss %g want %g", got, want)
		}
		for i := range s.Numel() {
			if math.Float64bits(dgot.AtF64(i/width, i%width)) != math.Float64bits(dwant.AtF64(i/width, i%width)) {
				t.Fatalf("%v gradient mismatch at %d", dt, i)
			}
		}
	}
}

func TestDistillRoutedCPUFallback(t *testing.T) {
	// Mixed dtypes require the reference kernel even on ARM64.
	s := tensor.FromFloat32(tensor.Shape{2, 3}, []float32{1, 2, -1, -3, 2, 1})
	teacher := tensor.FromFloat64(tensor.Shape{2, 3}, []float64{-2, 3, 7, 0, 1, -1})
	be := backend.Reference()
	tape := autograd.NewTapeOn(be)
	want, err := nn.DistillLoss(tape.Context(), s, teacher, 2)
	if err != nil {
		t.Fatal(err)
	}
	if err = tape.Backward(want); err != nil {
		t.Fatal(err)
	}
	ctx := tape.Context().WithOpBackend(backend.OpDistill, backend.CPU)
	got, g, err := nn.DistillLossAndGrad(ctx, s, teacher, 2)
	if err != nil {
		t.Fatal(err)
	}
	if got.AtF64() != want.AtF64() || tape.Len() != 1 {
		t.Fatalf("routed loss %g want %g, tape length %d", got.AtF64(), want.AtF64(), tape.Len())
	}
	for i, v := range g.Storage().F32() {
		if v != tape.Grad(s).Storage().F32()[i] {
			t.Fatalf("routed gradient mismatch at %d", i)
		}
	}
	if _, _, err = nn.DistillLossAndGrad(ctx, s, tensor.New(tensor.F32, tensor.Shape{2, 4}), 2); err == nil {
		t.Fatal("routed shape mismatch accepted")
	}
}
