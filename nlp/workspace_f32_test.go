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
