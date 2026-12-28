//go:build darwin && cgo

package metal_test

import (
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

func TestMappedGroupedQ8(t *testing.T) {
	testMappedGroupedPrompt(t, gguf.Q8_0, 96)
}

func TestMappedGroupedQ5K(t *testing.T) {
	testMappedGroupedPrompt(t, gguf.Q5_K, 512)
}

func testMappedGroupedPrompt(t *testing.T, qt gguf.QuantType, k int) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	const n = 192
	w := tensor.New(tensor.F32, tensor.Shape{n, k})
	for j := range w.Storage().F32() {
		w.Storage().F32()[j] = float32(math.Sin(float64(j)*.173) * .03)
	}
	file, err := os.Create(filepath.Join(t.TempDir(), "stack.gguf"))
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	if err := gguf.WriteQuantized(file, &gguf.File{Tensors: map[string]*tensor.Tensor{"stack": w}}, map[string]gguf.QuantType{"stack": qt}); err != nil {
		t.Fatal(err)
	}
	if _, err := file.Write(make([]byte, os.Getpagesize())); err != nil {
		t.Fatal(err)
	}
	if err := file.Close(); err != nil {
		t.Fatal(err)
	}
	raw, err := gguf.OpenRaw(file.Name())
	if err != nil {
		t.Fatal(err)
	}
	defer raw.Close()
	dev := metal.Backend{}
	mapper, other := dev.MapGroupedQ8, dev.MapGroupedQ5K
	if qt == gguf.Q5_K {
		mapper, other = other, mapper
	}
	if _, err := other(raw, "stack", 1); !errors.Is(err, backend.ErrQuantUnsupported) {
		t.Fatalf("wrong weight type: %v", err)
	}
	for _, groups := range []int{0, 5, 32} {
		if _, err := mapper(raw, "stack", groups); !errors.Is(err, backend.ErrQuantUnsupported) {
			t.Fatalf("groups %d: %v", groups, err)
		}
	}
	// The M2Dense library is registered only for Apple M2 devices. Other
	// Metal devices must return the fallback signal even for valid weights.
	if !strings.HasPrefix(metal.DeviceName(), "Apple M2") {
		if _, err := mapper(raw, "stack", 1); !errors.Is(err, backend.ErrQuantUnsupported) {
			t.Fatalf("%s: expected host fallback, got %v", metal.DeviceName(), err)
		}
		return
	}
	dense, err := gguf.Dequantize(raw.Tensors["stack"].Data, qt, n*k)
	if err != nil {
		t.Fatal(err)
	}
	weights := dense.Storage().F32()
	for _, groups := range []int{1, 3, 4, 8, 12, 24} {
		mapped, err := mapper(raw, "stack", groups)
		if err != nil {
			t.Fatal(err)
		}
		width := groups * k
		all := tensor.New(tensor.F32, tensor.Shape{66, width})
		for j := range all.Storage().F32() {
			all.Storage().F32()[j] = float32(math.Cos(.073 * float64(j)))
		}
		for _, rows := range []int{1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 65} {
			x, err := all.Slice(0, 1, 1+rows)
			if err != nil {
				t.Fatal(err)
			}
			y, err := mapped.QMatMul(x)
			if err != nil {
				t.Fatal(err)
			}
			for row := range rows {
				for col := range n {
					group := col / (n / groups)
					base := (row+1)*width + group*k
					var expected float64
					for i, v := range weights[col*k:][:k] {
						expected += float64(v) * float64(all.Storage().F32()[base+i])
					}
					got := y.Storage().F32()[row*n+col]
					if !(math.Abs(float64(got)-expected) < 1e-5) {
						t.Fatalf("%d groups, %d rows, output [%d,%d] = %g, want %g", groups, rows, row, col, got, expected)
					}
				}
			}
		}
		if err := mapped.Close(); err != nil {
			t.Fatal(err)
		}
		if _, err := mapped.QMatMul(all); !errors.Is(err, backend.ErrQuantUnsupported) {
			t.Fatalf("closed weight: %v", err)
		}
	}
}

func BenchmarkGroupedQ8DeepSeekV4(b *testing.B) {
	benchmarkGroupedDeepSeekV4(b, false)
}

func BenchmarkGroupedQ5KDeepSeekV4(b *testing.B) {
	benchmarkGroupedDeepSeekV4(b, true)
}

func benchmarkGroupedDeepSeekV4(b *testing.B, q5 bool) {
	path := os.Getenv("GOAI_BENCH_DEEPSEEK_V4_GGUF")
	if path == "" || !metal.Available() || !strings.HasPrefix(metal.DeviceName(), "Apple M2") {
		b.Skip("requires Apple M2 and GOAI_BENCH_DEEPSEEK_V4_GGUF")
	}
	raw, err := gguf.OpenRawModel(path)
	if err != nil {
		b.Fatal(err)
	}
	defer raw.Close()
	groups, ok := raw.Metadata["deepseek4.attention.output_group_count"].(uint32)
	if !ok || groups == 0 {
		b.Fatal("missing DeepSeek-V4 output group count")
	}
	type projection struct {
		name   string
		groups int
	}
	mapper := (metal.Backend{}).MapGroupedQ8
	specs := []projection{{"attn_q_b", 1}, {"attn_output_a", int(groups)}, {"attn_output_b", 1}, {"attn_kv", 1}}
	if q5 {
		specs = []projection{{"attn_q_a", 1}}
		mapper = (metal.Backend{}).MapGroupedQ5K
	}
	for _, spec := range specs {
		key := "blk.0." + spec.name + ".weight"
		w, err := mapper(raw, key, spec.groups)
		if err != nil {
			b.Fatalf("%s: %v", key, err)
		}
		defer w.Close()
		width := raw.Tensors[key].Shape[1] * spec.groups
		for _, rows := range []int{32, 115, 256} {
			b.Run(fmt.Sprintf("%s/%d", spec.name, rows), func(b *testing.B) {
				x := tensor.New(tensor.F32, tensor.Shape{rows, width})
				data := x.Storage().F32()
				for j := range data {
					data[j] = float32(j%31) / 31
				}
				for b.Loop() {
					if _, err := w.QMatMul(x); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	}
}
