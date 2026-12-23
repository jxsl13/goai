package backend_test

import (
	"fmt"
	"slices"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"

	_ "github.com/jxsl13/goai/backend/cpu"
	_ "github.com/jxsl13/goai/backend/ref"
)

// --- Level 1: trivial — the zero-effort automatic path -----------------------

// You write no backend-selection code. NewContext uses the best available backend
// automatically: a GPU if you built with its tag (-tags cuda/metal/vulkan) and one
// is present, otherwise the CPU. Here, a plain CPU build reports "cpu".
func Example() {
	ctx := backend.NewContext()
	fmt.Println("running on:", ctx.Backend.Name())
	// Output: running on: cpu
}

// --- Level 2: use-case — override the preference or probe support ------------

// Force your own descending-performance order. Unregistered names (a GPU you did
// not build, or whose device is absent) are safely skipped, so it is fine to list
// every backend you might build with; the reference is always the last resort.
func ExampleSetPreference() {
	defer backend.SetPreference(backend.Preference()...) // restore afterwards
	backend.SetPreference(backend.CUDA, backend.CPU)     // prefer CUDA, fall back to CPU
	fmt.Println(backend.Default().Name())
	// Output: cpu
}

// Available lists exactly the backends that can run on this machine — feature
// detection with no guessing.
func ExampleAvailable() {
	fmt.Println("cpu present:", slices.Contains(backend.Available(), backend.CPU))
	// Output: cpu present: true
}

// Reduction controls whether a batch of per-row losses is averaged, summed,
// or returned intact. Mean and sum therefore produce one scalar; none keeps
// one value per input row so callers can apply their own weighting or mask.
// String uses the same names as PyTorch's reduction argument.
func ExampleReduction() {
	ctx := backend.NewContext()
	logits := tensor.FromFloat64(tensor.Shape{2, 2}, []float64{2, 0, 0, 2})
	targets := tensor.FromFloat64(tensor.Shape{2}, []float64{0, 1})
	reductions := []backend.Reduction{
		backend.ReductionMean,
		backend.ReductionSum,
		backend.ReductionNone,
	}

	for _, reduction := range reductions {
		out, err := backend.Execute(ctx, backend.OpCrossEntropy,
			[]*tensor.Tensor{logits, targets},
			backend.CrossEntropyAttrs{Reduction: reduction})
		if err != nil {
			panic(err)
		}
		fmt.Printf("%s: %v\n", reduction.String(), out[0].Shape())
	}
	// Output:
	// mean: ()
	// sum: ()
	// none: (2)
}

// SwiGLUInPlaceFuser is an optional eager-inference capability. Callers must
// own gate exclusively and retain the ordinary SiLU-plus-Mul path when the
// selected backend does not expose it or rejects the tensor layout.
func ExampleSwiGLUInPlaceFuser() {
	gate := tensor.FromFloat32(tensor.Shape{1, 2}, []float32{0, 0})
	up := tensor.FromFloat32(tensor.Shape{1, 2}, []float32{2, 3})
	fuser, available := backend.Default().(backend.SwiGLUInPlaceFuser)
	fused := available && fuser.FuseSwiGLUInPlace(gate, up)
	fmt.Println(fused, gate.Storage().F32())
	// Output: true [0 0]
}

// SwiGLUF32ChunkFuser lets a fused producer apply SwiGLU before its temporary
// sibling output leaves the current chunk. The slices are disjoint from other
// concurrent chunks and remain valid only for the duration of the call.
func ExampleSwiGLUF32ChunkFuser() {
	gate := []float32{0, 0}
	up := []float32{2, 3}
	fuser, available := backend.Default().(backend.SwiGLUF32ChunkFuser)
	if available {
		fuser.FuseSwiGLUF32Chunk(gate, up)
	}
	fmt.Println(available, gate)
	// Output: true [0 0]
}

// IntoBackend is the optional capability for operations that can write into a
// caller-owned tensor. Call ExecuteInto rather than invoking the kernel directly;
// capability detection is useful when reporting backend support.
func ExampleIntoBackend() {
	_, available := backend.Default().(backend.IntoBackend)
	fmt.Println(available)
	// Output: true
}

// IntoKernel is the implementation hook used by backend authors. The output is
// supplied by the caller and must be completely overwritten by the kernel.
func ExampleIntoKernel() {
	kernel := backend.IntoKernel(func(_ *backend.Context, inputs, outputs []*tensor.Tensor, _ backend.Attrs) error {
		copy(outputs[0].Storage().F64(), inputs[0].Storage().F64())
		return nil
	})
	in := tensor.FromFloat64(tensor.Shape{2}, []float64{3, 7})
	out := tensor.New(tensor.F64, tensor.Shape{2})
	_ = kernel(backend.NewContext(), []*tensor.Tensor{in}, []*tensor.Tensor{out}, nil)
	fmt.Println(out.Storage().F64())
	// Output: [3 7]
}

// --- Level 3: embedded — a real matmul on the auto-selected backend ----------

// End to end with zero configuration: build tensors and run a matmul. It executes
// on whatever backend was auto-selected — a GPU if one was built in and detected,
// otherwise the CPU — with identical results either way.
func Example_autoSelectedMatmul() {
	ctx := backend.NewContext() // best available backend, chosen for you
	a := tensor.FromFloat64(tensor.Shape{1, 2}, []float64{1, 2})
	W := tensor.FromFloat64(tensor.Shape{2, 1}, []float64{3, 4})

	y, _ := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{a, W}, nil)
	fmt.Println(y[0].AtF64(0, 0)) // 1·3 + 2·4
	// Output: 11
}

// An extension can observe operations handed from its backend to the CPU.
type routeReporter struct{ backend.Backend }

func (routeReporter) BeforeRoutedKernel(dst backend.Backend, op backend.Op, _ []*tensor.Tensor, _ backend.Attrs) {
	fmt.Println(op, dst.Name())
}

func ExampleRoutedKernelObserver() {
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(routeReporter{cpu}).
		WithOpBackend(backend.OpAdd, backend.CPU)
	x := tensor.FromFloat64(tensor.Shape{1}, []float64{2})
	out, err := backend.Execute(ctx, backend.OpAdd, []*tensor.Tensor{x, x}, nil)
	if err != nil {
		panic(err)
	}
	fmt.Println(out[0].Storage().F64())
	// Output:
	// add cpu
	// [4]
}

type decodeProviderExample struct{ backend.Backend }

func (p decodeProviderExample) NewAppendOnlyAttention(dtype tensor.Dtype) (backend.Kernel, bool) {
	// A provider with reusable packed data would allocate its state here.
	return p.Kernel(backend.OpMHA, dtype)
}

func ExampleAppendOnlyAttentionBackend() {
	cpu, _ := backend.Get(backend.CPU)
	ctx := backend.NewContext().WithBackend(decodeProviderExample{cpu})
	attend := ctx.NewAppendOnlyAttention(tensor.F32)
	q := tensor.FromFloat32(tensor.Shape{1, 2}, []float32{1, 0})
	k := tensor.FromFloat32(tensor.Shape{1, 2}, []float32{1, 0})
	v := tensor.FromFloat32(tensor.Shape{1, 2}, []float32{3, 4})
	out, err := attend(q, k, v, backend.AttnAttrs{})
	if err != nil {
		panic(err)
	}
	fmt.Println(out.Storage().F32())
	// Output: [3 4]
}

// ExampleUpsampleMode resizes a 1×3 row to 1×6 with each interpolation mode.
func ExampleUpsampleMode() {
	x := tensor.FromFloat64(tensor.Shape{1, 1, 1, 3}, []float64{0, 3, 6})
	for _, mode := range []backend.UpsampleMode{backend.UpsampleNearest, backend.UpsampleBilinear} {
		y, _ := backend.Execute(backend.NewContext(), backend.OpUpsample2D, []*tensor.Tensor{x},
			backend.UpsampleAttrs{OutH: 1, OutW: 6, Mode: mode})
		fmt.Println(y[0].Storage().F64())
	}
	// Output:
	// [0 0 3 3 6 6]
	// [0 0.75 2.25 3.75 5.25 6]
}

func ExampleFFTNorm() {
	ctx := backend.NewContext()
	x := tensor.WrapFloat32(tensor.Shape{2, 2}, []float32{1, 1, 1, 1})
	for _, norm := range []backend.FFTNorm{backend.FFTBackward, backend.FFTOrtho} {
		spectrum, err := backend.Execute(ctx, backend.OpRFFT2, []*tensor.Tensor{x}, backend.FFT2Attrs{Norm: norm})
		if err != nil {
			panic(err)
		}
		fmt.Println(spectrum[0].AtF64(0, 0, 0))
	}
	// Output:
	// 4
	// 2
}
