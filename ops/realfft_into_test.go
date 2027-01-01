package ops_test

import (
	"fmt"
	"math"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/ops"
	"github.com/jxsl13/goai/tensor"
)

func TestFFTIntoMatchesAllocated(t *testing.T) {
	for _, c := range []outputFFTCase{
		{"empty", 0, 3, 7, tensor.F32}, {"one", 1, 1, 1, tensor.F64}, {"odd", 5, 31, 45, tensor.F64},
		{"prime", 2, 127, 257, tensor.F32}, {"frame", 2, 144, 480, tensor.F32}, {"power", 1, 256, 256, tensor.F64},
	} {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			for _, inverse := range []bool{false, true} {
				x, out, _, _ := c.inputs(inverse)
				for _, norm := range []backend.FFTNorm{backend.FFTBackward, backend.FFTForward, backend.FFTOrtho} {
					var want *tensor.Tensor
					var err error
					if inverse {
						want, err = ops.IRFFT2(x, c.w, norm)
					} else {
						want, err = ops.RFFT2(x, norm)
					}
					if err != nil {
						t.Fatal(err)
					}
					for range 2 {
						if c.dtype == tensor.F32 {
							for i := range out.Storage().F32() {
								out.Storage().F32()[i] = float32(math.NaN())
							}
						} else {
							for i := range out.Storage().F64() {
								out.Storage().F64()[i] = math.NaN()
							}
						}
						if inverse {
							err = ops.IRFFT2Into(out, x, c.w, norm)
						} else {
							err = ops.RFFT2Into(out, x, norm)
						}
						if err != nil {
							t.Fatal(err)
						}
						if c.dtype == tensor.F32 {
							if !slices.Equal(out.Storage().F32(), want.Storage().F32()) {
								t.Fatal("F32 mismatch", inverse, norm)
							}
						} else if !slices.Equal(out.Storage().F64(), want.Storage().F64()) {
							t.Fatal("F64 mismatch", inverse, norm)
						}
					}
				}
			}
		})
	}
}

func TestFFTIntoOverlappingWraps(t *testing.T) {
	for _, inverse := range []bool{false, true} {
		for _, shift := range []int{-10, 0, 10} {
			for _, fallback := range []bool{false, true} {
				c := outputFFTCase{"frame", 2, 144, 480, tensor.F32}
				x, out, op, attrs := c.inputs(inverse)
				if fallback {
					x.Storage().F32()[x.Numel()-1] = math.SmallestNonzeroFloat32
				}
				ctx := backend.NewContext()
				want, err := backend.Execute(ctx, op, []*tensor.Tensor{x}, attrs)
				if err != nil {
					t.Fatal(err)
				}
				a, b := 1+max(0, -shift), 1+max(0, shift)
				raw := make([]float32, max(a+x.Numel(), b+out.Numel())+1)
				raw[0], raw[len(raw)-1] = 7, 9
				in := tensor.WrapFloat32(x.Shape(), raw[a:a+x.Numel()])
				dst := tensor.WrapFloat32(out.Shape(), raw[b:b+out.Numel()])
				copy(in.Storage().F32(), x.Storage().F32())
				if err := backend.ExecuteInto(ctx, op, []*tensor.Tensor{in}, []*tensor.Tensor{dst}, attrs); err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(dst.Storage().F32(), want[0].Storage().F32()) || raw[0] != 7 || raw[len(raw)-1] != 9 {
					t.Fatal("overlap", inverse, shift, fallback)
				}
			}
		}
	}
}

func TestFFTIntoViews(t *testing.T) {
	x, err := tensor.FromFloat64(tensor.Shape{3, 2}, []float64{1, 2, 3, 4, 5, 6}).Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	want, err := ops.RFFT2(x, backend.FFTBackward)
	if err != nil {
		t.Fatal(err)
	}
	backing := tensor.New(tensor.F64, tensor.Shape{want.Numel() + 1})
	backing.Storage().F64()[want.Numel()] = 17
	head, err := backing.Slice(0, 0, want.Numel())
	if err != nil {
		t.Fatal(err)
	}
	dst, err := head.Reshape(want.Shape())
	if err != nil {
		t.Fatal(err)
	}
	if err := ops.RFFT2Into(dst, x, backend.FFTBackward); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(dst.Storage().F64()[:dst.Numel()], want.Storage().F64()) || backing.Storage().F64()[want.Numel()] != 17 {
		t.Fatal("view mismatch")
	}
	real, err := backing.Slice(0, 0, x.Numel())
	if err != nil {
		t.Fatal(err)
	}
	restored, err := real.Reshape(x.Shape())
	if err != nil {
		t.Fatal(err)
	}
	if err := ops.IRFFT2Into(restored, dst, 3, backend.FFTBackward); err != nil {
		t.Fatal(err)
	}
	for i, v := range x.Contiguous().Storage().F64() {
		if math.Abs(restored.Storage().F64()[i]-v) > 1e-12 {
			t.Fatal(i, v)
		}
	}
}

type fftRecorder struct {
	seen  *tensor.Tensor
	calls int
}

func (r *fftRecorder) Record(_ backend.Op, _, outputs []*tensor.Tensor, _ backend.Attrs) {
	r.calls++
	r.seen = outputs[0]
}

func TestFFTIntoDispatch(t *testing.T) {
	cpu, ok := backend.Get(backend.CPU)
	if !ok {
		t.Fatal("missing cpu")
	}
	for _, op := range []backend.Op{backend.OpRFFT2, backend.OpIRFFT2} {
		for _, dt := range []tensor.Dtype{tensor.F32, tensor.F64} {
			if _, ok := cpu.(backend.IntoBackend).IntoKernel(op, dt); !ok {
				t.Fatal("missing native dispatch", dt, op)
			}
		}
	}
	c := outputFFTCase{"tile", 1, 4, 6, tensor.F64}
	x, out, op, attrs := c.inputs(false)
	for _, be := range []backend.Backend{cpu, backend.Reference()} {
		rec := new(fftRecorder)
		ctx := backend.NewContext().WithBackend(be).WithRecorder(rec)
		if err := backend.ExecuteInto(ctx, op, []*tensor.Tensor{x}, []*tensor.Tensor{out}, attrs); err != nil {
			t.Fatal(err)
		}
		if rec.calls != 1 || rec.seen != out {
			t.Fatal("recorder", be.Name())
		}
	}
}

func TestFFTIntoValidation(t *testing.T) {
	x := tensor.New(tensor.F32, tensor.Shape{2, 4})
	backing := tensor.New(tensor.F32, tensor.Shape{3, 3, 2})
	offset, err := backing.Slice(0, 1, 3)
	if err != nil {
		t.Fatal(err)
	}
	strided, err := tensor.New(tensor.F32, tensor.Shape{3, 2, 2}).Transpose(0, 1)
	if err != nil {
		t.Fatal(err)
	}
	for _, dst := range []*tensor.Tensor{nil, x, offset, strided, tensor.New(tensor.F64, tensor.Shape{2, 3, 2})} {
		if err := ops.RFFT2Into(dst, x, backend.FFTBackward); err == nil {
			t.Fatal("invalid destination")
		}
	}
	out := tensor.New(tensor.F32, tensor.Shape{2, 3, 2})
	out.Storage().F32()[0] = 19
	if err := ops.RFFT2Into(out, nil, backend.FFTBackward); err == nil {
		t.Fatal("nil input")
	}
	if err := ops.IRFFT2Into(x, nil, 4, backend.FFTBackward); err == nil {
		t.Fatal("nil spectrum")
	}
	if err := ops.IRFFT2Into(x, out, 2, backend.FFTBackward); err == nil {
		t.Fatal("invalid width")
	}
	if err := ops.RFFT2Into(out, x, backend.FFTNorm(255)); err == nil {
		t.Fatal("invalid norm")
	}
	if err := backend.ExecuteInto(backend.NewContext(), backend.OpRFFT2, []*tensor.Tensor{x}, []*tensor.Tensor{out, out}, nil); err == nil {
		t.Fatal("multiple outputs")
	}
	if out.Storage().F32()[0] != 19 {
		t.Fatal("wrote invalid output")
	}
}

func ExampleRFFT2Into() {
	x := tensor.FromFloat64(tensor.Shape{2, 3}, []float64{1, 2, 3, 4, 5, 6})
	spectrum := tensor.New(tensor.F64, tensor.Shape{2, 2, 2})
	if err := ops.RFFT2Into(spectrum, x, backend.FFTBackward); err != nil {
		panic(err)
	}
	fmt.Println(spectrum.AtF64(0, 0, 0))
	// Output: 21
}

func ExampleIRFFT2Into() {
	spectrum := tensor.FromFloat64(tensor.Shape{1, 2, 2}, []float64{6, 0, 0, 0})
	restored := tensor.New(tensor.F64, tensor.Shape{1, 2})
	if err := ops.IRFFT2Into(restored, spectrum, 2, backend.FFTBackward); err != nil {
		panic(err)
	}
	fmt.Println(restored.Storage().F64())
	// Output: [3 3]
}

func TestFFTIntoConcurrent(t *testing.T) {
	for _, c := range []outputFFTCase{{"blocks", 1, 128, 256, tensor.F32}, {"prime", 1, 127, 257, tensor.F64}} {
		x, _, _, _ := c.inputs(false)
		want, err := ops.RFFT2(x, backend.FFTBackward)
		if err != nil {
			t.Fatal(err)
		}
		for i := range 20 {
			t.Run(fmt.Sprintf("%s/%d", c.name, i), func(t *testing.T) {
				t.Parallel()
				dst := tensor.New(c.dtype, want.Shape())
				for range 4 {
					if err := ops.RFFT2Into(dst, x, backend.FFTBackward); err != nil {
						t.Fatal(err)
					}
					if c.dtype == tensor.F32 {
						if !slices.Equal(dst.Storage().F32(), want.Storage().F32()) {
							t.Fatal("shared float32 scratch")
						}
					} else if !slices.Equal(dst.Storage().F64(), want.Storage().F64()) {
						t.Fatal("shared float64 scratch")
					}
				}
			})
		}
	}
}
