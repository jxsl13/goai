package nlp

import (
	"testing"

	"github.com/jxsl13/goai/tensor"
)

func TestF32WorkspaceLayers(t *testing.T) {
	w := &f32Workspace{blockSize: 8}
	for layer := range 5 {
		var buffers [][]float32
		for _, size := range []int{3, 5, 13, 7} {
			buf := w.Alloc(tensor.F32, size).([]float32)
			if len(buf) != size || cap(buf) != size {
				t.Fatalf("size %d: len %d cap %d", size, len(buf), cap(buf))
			}
			for i, v := range buf {
				if v != 0 {
					t.Fatalf("layer %d: stale or aliased value %v", layer, v)
				}
				buf[i] = float32(size)
			}
			buffers = append(buffers, buf)
		}
		for _, buf := range buffers {
			for _, v := range buf {
				if v != float32(len(buf)) {
					t.Fatalf("layer %d: overwritten buffer", layer)
				}
			}
		}
		if w.total != 29 {
			t.Fatalf("layer %d allocated %d elements, want 29", layer, w.total)
		}
		w.reset()
	}
}

func TestTrainingWorkspacePrecision(t *testing.T) {
	checkTrainingWorkspace[uint16](t, tensor.F16)
	checkTrainingWorkspace[uint16](t, tensor.BF16)
	checkTrainingWorkspace[float64](t, tensor.F64)
	checkTrainingWorkspace[float32](t, tensor.F32)
}

func checkTrainingWorkspace[T uint16 | float32 | float64](t *testing.T, dt tensor.Dtype) {
	t.Helper()
	w := &trainingWorkspace[T]{blockSize: 8, views: make([]any, 3)}
	for pass := range 3 {
		for _, n := range []int{3, 5, 11, 8} {
			x := w.Alloc(dt, n).([]T)
			if len(x) != n || cap(x) != n {
				t.Fatal("unexpected buffer extent")
			}
			for i, v := range x {
				if v != 0 {
					t.Fatalf("%v pass %d retained value", dt, pass)
				}
				x[i] = T(n)
			}
		}
		if w.total != 27 {
			t.Fatal("workspace did not reuse storage")
		}
		w.reset()
	}
}

func TestTrainingWorkspaceVariableSizes(t *testing.T) {
	w := &trainingWorkspace[uint16]{blockSize: 32, views: make([]any, 4)}
	for _, first := range []int{5, 3, 7, 5, 5} {
		a := w.Alloc(tensor.BF16, first).([]uint16)
		b := w.Alloc(tensor.BF16, 8).([]uint16)
		if len(a) != first || len(b) != 8 || &b[0] != &w.blocks[0][first] {
			t.Fatal("stale workspace view")
		}
		for i := range a {
			a[i] = 1
		}
		for _, v := range b {
			if v != 0 {
				t.Fatal("overlapping or stale allocation")
			}
		}
		w.reset()
	}
}
