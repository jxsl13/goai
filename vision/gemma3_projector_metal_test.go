//go:build darwin && cgo

package vision_test

import (
	"fmt"
	"image"
	"math"
	"path/filepath"
	"testing"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/vision"
)

func TestGemma3VisionRecordedBlocks(t *testing.T) {
	if !metal.Available() {
		t.Skip("requires Metal")
	}
	// Two 72-wide heads, with complete and partial query and key tiles.
	for _, side := range []int{12, 16, 20} {
		t.Run(fmt.Sprint(side), func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "vision.gguf")
			if err := writeGemma3Projector(path, side != 16, side, 144, gguf.F16); err != nil {
				t.Fatal(err)
			}
			m, err := vision.OpenGemma3VisionProjector(path)
			if err != nil {
				t.Fatal(err)
			}
			defer m.Close()
			img := image.NewNRGBA(image.Rect(0, 0, 17, 11))
			for i := range img.Pix {
				img.Pix[i] = byte(i * 17)
			}
			want, err := m.Project(backend.NewContext().WithBackend(backend.Reference()), img)
			if err != nil {
				t.Fatal(err)
			}
			device := &visionTestDevice{failAt: 4}
			ctx := backend.NewContext().WithBackend(device)
			// The first attempt must release partial mappings and run eagerly.
			// The second maps all six matrices and the third reuses them.
			for _, maps := range []int{4, 10, 10} {
				got, err := m.Project(ctx, img)
				if err != nil {
					t.Fatal(err)
				}
				if device.maps != maps || !got.Shape().Equal(want.Shape()) {
					t.Fatalf("maps=%d want %d, shape=%v want %v", device.maps, maps, got.Shape(), want.Shape())
				}
				for i, x := range got.Storage().F32() {
					y := want.Storage().F32()[i]
					if !(math.Abs(float64(x-y)) < 1e-4) {
						t.Fatalf("feature %d: Metal=%g reference=%g", i, x, y)
					}
				}
			}
		})
	}
}
