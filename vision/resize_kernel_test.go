package vision

import (
	"bytes"
	"image"
	"math/rand/v2"
	"testing"
)

func TestResampleAgainstScalar(t *testing.T) {
	rng := rand.New(rand.NewPCG(123, 456))
	fill := func(p []byte) {
		for i := range p {
			p[i] = byte(rng.Uint32())
		}
	}
	for _, w := range []int{1, 15, 16, 17, 31, 32, 33, 64, 131, 256, 721} {
		bounds := image.Rect(1, 3, w+1, 36)
		gray := image.NewGray(bounds)
		rgba := image.NewRGBA(bounds)
		nrgba := image.NewNRGBA(bounds)
		fill(gray.Pix)
		fill(rgba.Pix)
		fill(nrgba.Pix)
		for i := 0; i < len(rgba.Pix); i += 4 {
			for c := range 3 {
				rgba.Pix[i+c] = min(rgba.Pix[i+c], rgba.Pix[i+3])
			}
		}
		for _, im := range []image.Image{gray, rgba, nrgba} {
			for _, filter := range []resampleFilter{bilinearFilter, bicubicFilter} {
				for _, width := range []int{1, 5, 6, 7, 8, 9, 15, 16, 17, 19, 31, 32, 33, max(1, w/2), w, w + 5} {
					size := image.Pt(width, 1+rng.IntN(42))
					got, err := resizeRGB(im, size, filter)
					if err != nil {
						t.Fatal(err)
					}
					want, err := resizeWithKernels(im, size, filter, resampleKernels{})
					if err != nil {
						t.Fatal(err)
					}
					if !bytes.Equal(got, want) {
						t.Fatalf("%T %v to %v radius %v", im, bounds, size, filter.radius)
					}
				}
			}
		}
	}
}

// The assembly kernels read the full padded window, including zero weights.
// Verify the source bounds and the alignment at both image edges.
func TestResamplePaddedWindows(t *testing.T) {
	for dst := 8; dst <= 73; dst++ {
		for _, src := range []int{2 * dst, 2*dst + 1, 3*dst + 7, 7*dst - 1, 15*dst + 5} {
			for _, filter := range []resampleFilter{bilinearFilter, bicubicFilter} {
				base := resampleTaps(src, dst, filter, 1)
				for x, tap := range resampleTaps(src, dst, filter, 8) {
					ref := base[x]
					if tap.start < 0 || tap.start+len(tap.weights) > src || len(tap.weights) == 0 || len(tap.weights)%8 != 0 || tap.start > ref.start || tap.start+len(tap.weights) < ref.start+len(ref.weights) {
						t.Fatalf("invalid padded window %d to %d at %d", src, dst, x)
					}
					for i, v := range tap.weights {
						var want int32
						if j := tap.start + i - ref.start; j >= 0 && j < len(ref.weights) {
							want = ref.weights[j]
						}
						if v != want {
							t.Fatalf("coefficient changed %d to %d at %d[%d]", src, dst, x, i)
						}
					}
				}
			}
		}
	}
}
