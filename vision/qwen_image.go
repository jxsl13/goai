package vision

import (
	"fmt"
	"image"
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
	rw, rh := roundImageSize(w, h, tile, minPixels, maxPixels)
	return image.Pt(max(unit, int(rw)), max(unit, int(rh))), nil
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
								dst[ch*area+y*patch+x] = normalizeImageValue(float32(value)*(1.0/255), mean[ch], std[ch])
							}
						}
					}
				}
			}
		}
	}
	return out, coords
}
