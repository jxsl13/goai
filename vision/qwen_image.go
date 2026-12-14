package vision

import (
	"fmt"
	"image"
	"image/color"
	"math"

	"github.com/jxsl13/goai/tensor"
)

// qwenImageSize rounds dimensions to whole 2×2 patch groups before applying
// pixel budgets. The tie-to-even rule matches the Qwen image processor.
func qwenImageSize(src image.Point, unit, minPixels, maxPixels int) (image.Point, error) {
	if src.X <= 0 || src.Y <= 0 || src.X > math.MaxInt/3/src.Y ||
		float64(max(src.X, src.Y)) > 200*float64(min(src.X, src.Y)) {
		return image.Point{}, fmt.Errorf("vision: invalid Qwen image dimensions %v", src)
	}
	w, h, tile := float64(src.X), float64(src.Y), float64(unit)
	rw, rh := math.RoundToEven(w/tile)*tile, math.RoundToEven(h/tile)*tile
	switch pixels := rw * rh; {
	case pixels > float64(maxPixels):
		ratio := math.Sqrt(w * h / float64(maxPixels))
		rw, rh = math.Floor(w/ratio/tile)*tile, math.Floor(h/ratio/tile)*tile
	case pixels < float64(minPixels):
		ratio := math.Sqrt(float64(minPixels) / (w * h))
		rw, rh = math.Ceil(w*ratio/tile)*tile, math.Ceil(h*ratio/tile)*tile
	}
	return image.Pt(max(unit, int(rw)), max(unit, int(rh))), nil
}

type qwenResizeTap struct {
	start   int
	weights []int32
}

// qwenResizeTaps converts normalized bicubic coefficients to 22-bit fixed
// point. Downsampling widens the kernel for anti-aliasing.
func qwenResizeTaps(src, dst int) []qwenResizeTap {
	ratio := float64(src) / float64(dst)
	filter := max(1, ratio)
	taps := make([]qwenResizeTap, dst)
	for i := range dst {
		center := (float64(i) + .5) * ratio
		start := max(0, int(center-2*filter+.5))
		stop := min(src, int(center+2*filter+.5))
		weight := make([]float64, stop-start)
		var total float64
		for j := range weight {
			u := math.Abs((float64(start+j) + .5 - center) / filter)
			var value float64
			switch {
			case u < 1:
				value = ((1.5*u-2.5)*u)*u + 1
			case u < 2:
				value = ((-.5*u+2.5)*u-4)*u + 2
			}
			weight[j], total = value, total+value
		}
		fixed := make([]int32, len(weight))
		for j, w := range weight {
			fixed[j] = int32(math.Round(w / total * (1 << 22)))
		}
		taps[i] = qwenResizeTap{start: start, weights: fixed}
	}
	return taps
}

func resizeQwenRGB(img image.Image, dst image.Point) ([]uint8, error) {
	bounds := img.Bounds()
	src := bounds.Size()
	if dst.X > math.MaxInt/3/max(dst.Y, src.Y) {
		return nil, fmt.Errorf("vision: Qwen image resize exceeds addressable size")
	}
	if src == dst {
		rgb := make([]uint8, 3*src.X*src.Y)
		for y := range src.Y {
			for x := range src.X {
				c := color.NRGBAModel.Convert(img.At(bounds.Min.X+x, bounds.Min.Y+y)).(color.NRGBA)
				i := 3 * (y*src.X + x)
				rgb[i], rgb[i+1], rgb[i+2] = c.R, c.G, c.B
			}
		}
		return rgb, nil
	}
	horizontal, vertical := qwenResizeTaps(src.X, dst.X), qwenResizeTaps(src.Y, dst.Y)
	stage := make([]uint8, 3*dst.X*src.Y)
	for y := range src.Y {
		for x, tap := range horizontal {
			sum := [3]int32{1 << 21, 1 << 21, 1 << 21}
			for j, w := range tap.weights {
				c := color.NRGBAModel.Convert(img.At(bounds.Min.X+tap.start+j, bounds.Min.Y+y)).(color.NRGBA)
				sum[0] += w * int32(c.R)
				sum[1] += w * int32(c.G)
				sum[2] += w * int32(c.B)
			}
			i := 3 * (y*dst.X + x)
			for ch, v := range sum {
				stage[i+ch] = uint8(max(0, min(255, v>>22)))
			}
		}
	}
	rgb := make([]uint8, 3*dst.X*dst.Y)
	stride := 3 * dst.X
	for y, tap := range vertical {
		for x := range stride {
			sum := int32(1 << 21)
			for j, w := range tap.weights {
				sum += w * int32(stage[(tap.start+j)*stride+x])
			}
			rgb[y*stride+x] = uint8(max(0, min(255, sum>>22)))
		}
	}
	return rgb, nil
}

// qwenPatches emits [patch, C·P·P] in spatial-merger order. The four
// patches of each 2×2 tile are already adjacent, so the merger is a reshape.
func qwenPatches(rgb []uint8, size image.Point, patch int, mean, std [3]float32) (*tensor.Tensor, []image.Point) {
	grid := image.Pt(size.X/patch, size.Y/patch)
	area := patch * patch
	count := grid.X * grid.Y
	out := tensor.New(tensor.F32, tensor.Shape{count, 3 * area})
	data := out.Storage().F32()
	coords := make([]image.Point, 0, count)
	for by := 0; by < grid.Y; by += 2 {
		for bx := 0; bx < grid.X; bx += 2 {
			for dy := range 2 {
				for dx := range 2 {
					px, py := bx+dx, by+dy
					dst := data[len(coords)*3*area:][:3*area]
					coords = append(coords, image.Pt(px, py))
					for y := range patch {
						i := 3 * ((py*patch+y)*size.X + px*patch)
						for x := range patch {
							pixel := rgb[i+3*x:][:3]
							for ch, value := range pixel {
								dst[ch*area+y*patch+x] = (float32(value)*(1.0/255) - mean[ch]) / std[ch]
							}
						}
					}
				}
			}
		}
	}
	return out, coords
}
