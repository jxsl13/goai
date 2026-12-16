//go:build darwin && cgo

package vision_test

import (
	"fmt"
	"image"
	"math"
	"path/filepath"
	"sync"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/vision"
)

type visionTestDevice struct {
	metal.Backend
	maps   int
	failAt int
}

func (d *visionTestDevice) MapDecodeWeight(model *gguf.RawFileHandle, name string) (gpudecode.Weight, error) {
	d.maps++
	if d.maps == d.failAt {
		return nil, backend.ErrQuantUnsupported
	}
	return d.Backend.MapDecodeWeight(model, name)
}

func TestQwenVisionRecordedBlocks(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	for _, dim := range []int{64, 72} {
		t.Run(fmt.Sprint(dim), func(t *testing.T) { checkQwenRecorded(t, dim) })
	}
}

func checkQwenRecorded(t *testing.T, dim int) {
	path := filepath.Join(t.TempDir(), "vision.gguf")
	if err := writeQwenProjector(path, 2*dim, 2, 4*dim, gguf.F16); err != nil {
		t.Fatal(err)
	}
	m, err := vision.OpenQwenVisionProjector(path)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Close()
	img := image.NewNRGBA(image.Rect(0, 0, 16, 12))
	for i := range img.Pix {
		img.Pix[i] = byte(i * 17)
	}
	want, grid, err := m.Project(backend.NewContext().WithBackend(backend.Reference()), img)
	if err != nil {
		t.Fatal(err)
	}
	check := func(d *visionTestDevice) {
		t.Helper()
		got, size, err := m.Project(backend.NewContext().WithBackend(d), img)
		if err != nil {
			t.Error(err)
			return
		}
		if size != grid || !got.Shape().Equal(want.Shape()) {
			t.Errorf("grid=%v shape=%v", size, got.Shape())
			return
		}
		for i, v := range got.Storage().F32() {
			ref := want.Storage().F32()[i]
			if !(math.Abs(float64(v-ref)) < 1e-4) {
				t.Errorf("feature %d: Metal=%g reference=%g", i, v, ref)
				return
			}
		}
	}
	// A partially mapped block must fall back without publishing incomplete weights.
	partial := &visionTestDevice{failAt: 3}
	check(partial)
	if partial.maps != 3 {
		t.Fatalf("fallback mapped %d matrices, want 3 attempts", partial.maps)
	}
	check(partial)
	if partial.maps != 7 {
		t.Fatalf("retry reached %d attempts, want 7", partial.maps)
	}

	// Share immutable weights while allocating each image its own scratch space.
	d := &visionTestDevice{}
	var wg sync.WaitGroup
	for range 4 {
		wg.Go(func() { check(d) })
	}
	wg.Wait()
	if d.maps != 4 {
		t.Fatalf("mapped %d matrices, want 4", d.maps)
	}
	if err := m.Close(); err != nil {
		t.Fatal(err)
	}
	if _, _, err := m.Project(backend.NewContext().WithBackend(d), img); err == nil {
		t.Fatal("closed projector accepted an image")
	}
}
