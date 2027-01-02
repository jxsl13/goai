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

func TestHorizontalFilterExact(t *testing.T) {
	rng := rand.New(rand.NewPCG(1234, 88))
	for _, step := range []int{1, 3, 4} {
		for _, width := range []int{7, 8, 11, 16, 19, 32, 63, 64, 65, 191, 224, 225, 467, 721, 1280, 1920, 3840, 8191} {
			in := make([]byte, width*step)
			for i := range in {
				in[i] = byte(rng.Uint32())
			}
			for _, filter := range []resampleFilter{bicubicFilter, bilinearFilter} {
				for _, dst := range []int{8, 17, 53, 224} {
					if width == dst {
						continue
					}
					channels := min(step, 3)
					want := make([]byte, channels*dst)
					for x, tap := range resampleTaps(width, dst, filter, 1) {
						for c := range channels {
							sum := int64(1 << 21)
							for j, w := range tap.weights {
								sum += int64(w) * int64(in[(tap.start+j)*step+c])
							}
							want[x*channels+c] = byte(max(0, min(255, sum>>22)))
						}
					}
					for _, align := range []int{1, 8} {
						run := horizontalFilter(filterRGBRow)
						if align == 8 && (width < 2*dst || step == 1 || nativeResample.horizontal == nil) {
							continue
						}
						taps := resampleTaps(width, dst, filter, align)
						if align == 8 {
							run = nativeResample.horizontal
							if nativeResample.prepare != nil {
								run = nativeResample.prepare(taps, 64)
							}
						}
						buf := make([]byte, len(want)+2)
						buf[0], buf[len(buf)-1] = 11, 13
						run(buf[1:len(buf)-1], in, step, taps)
						if !bytes.Equal(buf[1:len(buf)-1], want) || buf[0] != 11 || buf[len(buf)-1] != 13 {
							t.Fatalf("step %d width %d dst %d align %d radius %g", step, width, dst, align, filter.radius)
						}
					}
				}
			}
		}
	}
}

func TestRGBResizerReleasesImages(t *testing.T) {
	var r RGBResizer
	for _, img := range []image.Image{
		image.NewRGBA(image.Rect(3, 5, 723, 486)),
		image.NewYCbCr(image.Rect(3, 5, 723, 486), image.YCbCrSubsampleRatio420),
		image.NewNRGBA(image.Rect(0, 0, 720, 481)),
		image.NewGray(image.Rect(0, 0, 720, 481)),
	} {
		if _, err := r.ResizeInto(nil, img, image.Pt(225, 223)); err != nil {
			t.Fatal(err)
		}
		j := r.job
		if j.pix != nil || j.stage != nil || j.out != nil || j.jpeg != nil || j.rgba != nil {
			t.Fatal("image retained after resize")
		}
	}
}
