//go:build cgo && !goexperiment.simd

package cpuq8k_test

import (
	"errors"
	"math"
	"os"
	"runtime"
	"slices"
	"strconv"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestResidentSwiGLUIntoMatchesSeparateProjections(t *testing.T) {
	// Both shapes have four hidden blocks. The larger down projection
	// takes the total over the M2 Pro threshold for a second cluster.
	for _, output := range []int{512, 4608} {
		t.Run(strconv.Itoa(output), func(t *testing.T) {
			testResidentSwiGLUIntoMatchesSeparateProjections(t, output)
		})
	}
}

func testResidentSwiGLUIntoMatchesSeparateProjections(t *testing.T, output int) {
	t.Helper()
	b, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		t.Skip("requires CPUQ8K")
	}
	fused, ok := b.(interface {
		QMatMulResidentSwiGLUInto(*tensor.Tensor, [3]backend.ResidentWeight, [3]*tensor.Tensor) bool
	})
	if !ok {
		t.Skip("requires a native SwiGLU backend")
	}
	if workers := runtime.GOMAXPROCS(0); workers < 2 {
		runtime.GOMAXPROCS(2)
		t.Cleanup(func() { runtime.GOMAXPROCS(workers) })
	}
	const input, hidden = 256, 1024
	makeWeight := func(rows, cols int, qt gguf.QuantType, large bool) backend.ResidentWeight {
		t.Helper()
		w := tensor.New(tensor.F32, tensor.Shape{rows, cols})
		for i := range w.Storage().F32() {
			w.Storage().F32()[i] = float32(math.Sin(float64(i) * 0.731))
			if large {
				w.Storage().F32()[i] = 128
			}
		}
		raw, err := gguf.Quantize(w, qt)
		if err != nil {
			t.Fatal(err)
		}
		handle, err := b.(backend.ResidentQuantMatMuler).UploadQuant(raw, uint32(qt), rows, cols)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = handle.Close() })
		return handle
	}
	handles := [3]backend.ResidentWeight{
		makeWeight(hidden, input, gguf.Q4_K, false),
		makeWeight(hidden, input, gguf.Q4_K, false),
		makeWeight(output, hidden, gguf.Q6_K, false),
	}
	x := tensor.New(tensor.F32, tensor.Shape{1, input})
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = 1
	}
	out := [3]*tensor.Tensor{
		tensor.New(tensor.F32, tensor.Shape{1, hidden}),
		tensor.New(tensor.F32, tensor.Shape{1, hidden}),
		tensor.New(tensor.F32, tensor.Shape{1, output}),
	}
	pair, used, err := b.(backend.ResidentQuantMatMulGrouper).QMatMulResidentGroup(x, handles[:2])
	if err != nil || !used {
		t.Fatalf("separate gate/up projections did not run: %v", err)
	}
	if !b.(backend.SwiGLUInPlaceFuser).FuseSwiGLUInPlace(pair[0], pair[1]) {
		t.Fatal("separate SwiGLU did not run")
	}
	want, err := handles[2].QMatMul(pair[0])
	if err != nil {
		t.Fatal(err)
	}
	check := func() {
		t.Helper()
		if !fused.QMatMulResidentSwiGLUInto(x, handles, out) {
			t.Fatal("native SwiGLU did not run")
		}
		if !slices.Equal(out[2].Storage().F32(), want.Storage().F32()) {
			t.Fatal("native SwiGLU changed the down projection")
		}
	}
	check()
	rejected := handles
	rejected[0] = makeWeight(hidden, input, gguf.Q4_K, true)
	if fused.QMatMulResidentSwiGLUInto(x, rejected, out) {
		t.Fatal("accepted gate values outside the native activation range")
	}
	check()
	for _, value := range x.Storage().F32() {
		if value != 1 {
			t.Fatal("native SwiGLU changed its input")
		}
	}
}

func TestSwiGLUStrictBatchMatchesSeparateProjections(t *testing.T) {
	for _, workers := range []int{6, 8} {
		t.Run(strconv.Itoa(workers)+" workers", func(t *testing.T) {
			testSwiGLUStrictBatchMatchesSeparateProjections(t, workers)
		})
	}
}

func testSwiGLUStrictBatchMatchesSeparateProjections(t *testing.T, workers int) {
	t.Helper()
	b, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		t.Skip("requires native CPUQ8K")
	}
	fused, ok := b.(interface {
		QMatMulSwiGLUStrictBatch(*tensor.Tensor, [3]backend.ResidentWeight) (*tensor.Tensor, bool, error)
		FuseSwiGLUStrictBatch(*tensor.Tensor, *tensor.Tensor) bool
	})
	if !ok {
		t.Skip("requires the native batched FFN")
	}
	old := runtime.GOMAXPROCS(workers)
	defer runtime.GOMAXPROCS(old)
	const cols, hidden, out = strictSwiGLUCols, strictSwiGLUHidden, strictSwiGLUOutput
	handles := strictSwiGLUWeights(t, b.(backend.ResidentQuantMatMuler))
	rejected := handles
	rejected[0] = strictSwiGLUWeight(t, b.(backend.ResidentQuantMatMuler), hidden, cols, gguf.Q4_K, true)
	for _, tc := range []struct {
		name string
		rows int
	}{{"two rows", 2}, {"four rows", 4}, {"five rows", 5}, {"thirty-one rows", 31}, {"thirty-two rows", 32}} {
		t.Run(tc.name, func(t *testing.T) {
			x := tensor.New(tensor.F32, tensor.Shape{tc.rows, cols})
			for i := range x.Storage().F32() {
				x.Storage().F32()[i] = float32(math.Sin(float64(i) * .31))
			}
			g, err := handles[0].QMatMul(x)
			if err != nil {
				t.Fatal(err)
			}
			u, err := handles[1].QMatMul(x)
			if err != nil {
				t.Fatal(err)
			}
			if !fused.FuseSwiGLUStrictBatch(g, u) {
				t.Fatal("reference activation rejected")
			}
			want, err := handles[2].QMatMul(g)
			if err != nil {
				t.Fatal(err)
			}
			got, used, err := fused.QMatMulSwiGLUStrictBatch(x, handles)
			if !used || err != nil {
				t.Fatalf("native batch did not run: %v", err)
			}
			if !slices.EqualFunc(got.Storage().F32(), want.Storage().F32(), func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
				t.Fatal("native batch changed the projection bits")
			}
			// Check both a packed row and the tail against the one-token path.
			for _, row := range []int{0, tc.rows - 1} {
				one, err := x.Slice(0, row, row+1)
				if err != nil {
					t.Fatal(err)
				}
				gate, err := handles[0].QMatMul(one)
				if err != nil {
					t.Fatal(err)
				}
				up, err := handles[1].QMatMul(one)
				if err != nil {
					t.Fatal(err)
				}
				if !fused.FuseSwiGLUStrictBatch(gate, up) {
					t.Fatal("single-row activation rejected")
				}
				want, err := handles[2].QMatMul(gate)
				if err != nil {
					t.Fatal(err)
				}
				if !slices.EqualFunc(got.Storage().F32()[row*out:][:out], want.Storage().F32(), func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
					t.Fatalf("native batch changed the one-token arithmetic for row %d", row)
				}
			}
			for i := range x.Storage().F32() {
				x.Storage().F32()[i] = 1
			}
			if got, handled, err := fused.QMatMulSwiGLUStrictBatch(x, rejected); !handled || got != nil || !errors.Is(err, backend.ErrQuantUnsupported) {
				t.Fatal("native verifier accepted a gate outside its activation range")
			}
			x.Storage().F32()[cols*(tc.rows-1)] = float32(math.NaN())
			if got, handled, err := fused.QMatMulSwiGLUStrictBatch(x, handles); !handled || got != nil || !errors.Is(err, backend.ErrQuantUnsupported) {
				t.Fatal("native verifier accepted a nonfinite row")
			}
		})
	}
}

const strictSwiGLUCols, strictSwiGLUHidden, strictSwiGLUOutput = 768, 2048, 512

func strictSwiGLUWeight(t testing.TB, uploader backend.ResidentQuantMatMuler, rows, cols int, qt gguf.QuantType, large bool) backend.ResidentWeight {
	t.Helper()
	w := tensor.New(tensor.F32, tensor.Shape{rows, cols})
	for i := range w.Storage().F32() {
		w.Storage().F32()[i] = float32(math.Sin(float64(i) * .78))
		if large {
			w.Storage().F32()[i] = 128
		}
	}
	raw, err := gguf.Quantize(w, qt)
	if err != nil {
		t.Fatal(err)
	}
	handle, err := uploader.UploadQuant(raw, uint32(qt), rows, cols)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = handle.Close() })
	return handle
}

func strictSwiGLUWeights(t testing.TB, uploader backend.ResidentQuantMatMuler) [3]backend.ResidentWeight {
	t.Helper()
	const cols, hidden, out = strictSwiGLUCols, strictSwiGLUHidden, strictSwiGLUOutput
	return [3]backend.ResidentWeight{strictSwiGLUWeight(t, uploader, hidden, cols, gguf.Q4_K, false),
		strictSwiGLUWeight(t, uploader, hidden, cols, gguf.Q6_K, false), strictSwiGLUWeight(t, uploader, out, hidden, gguf.Q4_K, false)}
}

func BenchmarkSwiGLUStrictPrefillStorage(b *testing.B) {
	cpu, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		b.Skip("requires native CPUQ8K")
	}
	plan, ok := cpu.(interface {
		QMatMulSwiGLUStrictBatch(*tensor.Tensor, [3]backend.ResidentWeight) (*tensor.Tensor, bool, error)
		FuseSwiGLUStrictBatch(*tensor.Tensor, *tensor.Tensor) bool
	})
	if !ok {
		b.Skip("requires the native batched FFN")
	}
	old := runtime.GOMAXPROCS(8)
	defer runtime.GOMAXPROCS(old)
	weights := strictSwiGLUWeights(b, cpu.(backend.ResidentQuantMatMuler))
	x := tensor.New(tensor.F32, tensor.Shape{32, strictSwiGLUCols})
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = float32(math.Sin(float64(i) * .31))
	}
	if _, used, err := plan.QMatMulSwiGLUStrictBatch(x, weights); !used || err != nil {
		b.Skipf("native prefill unavailable: %v", err)
	}
	b.Run("separate", func(b *testing.B) {
		old := runtime.GOMAXPROCS(8)
		defer runtime.GOMAXPROCS(old)
		b.ReportAllocs()
		b.ResetTimer()
		for range b.N {
			gate, err := weights[0].QMatMul(x)
			if err != nil {
				b.Fatal(err)
			}
			up, err := weights[1].QMatMul(x)
			if err != nil {
				b.Fatal(err)
			}
			if !plan.FuseSwiGLUStrictBatch(gate, up) {
				b.Fatal("separate activation rejected")
			}
			if _, err := weights[2].QMatMul(gate); err != nil {
				b.Fatal(err)
			}
		}
	})
	b.Run("fused", func(b *testing.B) {
		old := runtime.GOMAXPROCS(8)
		defer runtime.GOMAXPROCS(old)
		b.ReportAllocs()
		b.ResetTimer()
		for range b.N {
			if _, used, err := plan.QMatMulSwiGLUStrictBatch(x, weights); !used || err != nil {
				b.Fatalf("native prefill did not run: %v", err)
			}
		}
	})
}

func TestQwen35CheckpointSwiGLUPrefill(t *testing.T) {
	path := os.Getenv("GOAI_TEST_QWEN35_CPU_GGUF")
	if path == "" {
		t.Skip("set GOAI_TEST_QWEN35_CPU_GGUF to the Qwen3.5-9B GGUF checkpoint")
	}
	cpu, ok := backend.Get(backend.CPUQ8K)
	if !ok {
		t.Skip("requires native CPUQ8K")
	}
	plan, ok := cpu.(interface {
		QMatMulSwiGLUStrictBatch(*tensor.Tensor, [3]backend.ResidentWeight) (*tensor.Tensor, bool, error)
		FuseSwiGLUStrictBatch(*tensor.Tensor, *tensor.Tensor) bool
	})
	if !ok {
		t.Skip("requires native prefill activation fusion")
	}
	old := runtime.GOMAXPROCS(8)
	defer runtime.GOMAXPROCS(old)
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	var bank [3]backend.ResidentWeight
	var dim int
	uploader := cpu.(backend.ResidentQuantMatMuler)
	for i, name := range []string{"blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight"} {
		q := raw.Tensors[name]
		if len(q.Shape) != 2 {
			t.Fatalf("%s is not a projection matrix", name)
		}
		if i == 0 {
			dim = q.Shape[1]
		}
		w, err := uploader.UploadQuant(q.Data, q.GGType, q.Shape[0], q.Shape[1])
		if err != nil {
			t.Fatal(err)
		}
		bank[i] = w
		defer w.Close()
	}
	x := tensor.New(tensor.F32, tensor.Shape{32, dim})
	for i := range x.Storage().F32() {
		x.Storage().F32()[i] = float32(math.Sin(float64(i) * .138))
	}
	gate, err := bank[0].QMatMul(x)
	if err != nil {
		t.Fatal(err)
	}
	up, err := bank[1].QMatMul(x)
	if err != nil {
		t.Fatal(err)
	}
	if !plan.FuseSwiGLUStrictBatch(gate, up) {
		t.Fatal("reference activation rejected")
	}
	want, err := bank[2].QMatMul(gate)
	if err != nil {
		t.Fatal(err)
	}
	got, used, err := plan.QMatMulSwiGLUStrictBatch(x, bank)
	if !used || err != nil {
		t.Fatalf("fused prefill unavailable for the real checkpoint: %v", err)
	}
	if !slices.EqualFunc(got.Storage().F32(), want.Storage().F32(), func(a, b float32) bool { return math.Float32bits(a) == math.Float32bits(b) }) {
		t.Fatal("fusing the real checkpoint changed projection bits")
	}
	t.Logf("matched all %d activation values", got.Numel())
}
