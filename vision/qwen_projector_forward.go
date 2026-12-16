package vision

import (
	"image"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

func (m *QwenVisionProjector) forward(ctx *backend.Context, patches *tensor.Tensor, coords []image.Point, grid image.Point) (*tensor.Tensor, error) {
	a, err := m.patches[0].forward(ctx, patches)
	if err != nil {
		return nil, err
	}
	b, err := m.patches[1].forward(ctx, patches)
	if err != nil {
		return nil, err
	}
	x, err := visionOp(ctx, backend.OpAdd, nil, a, b)
	if err != nil {
		return nil, err
	}
	addQwenPosition(x.Storage().F32(), m.position.Storage().F32(), coords, grid, m.cfg.grid, m.cfg.width)
	if m.preNorm != nil {
		x, err = m.preNorm.Forward(ctx, x)
		if err != nil {
			return nil, err
		}
	}
	rotary := qwenVisionRotary(coords, m.cfg.width/m.cfg.heads)
	x, err = m.encoder.forward(ctx, m.raw, x, rotary, m.cfg.heads, m.cfg.hidden)
	if err != nil {
		return nil, err
	}
	x, err = m.postNorm.Forward(ctx, x)
	if err != nil {
		return nil, err
	}
	tiles, err := x.Reshape(tensor.Shape{len(coords) / 4, 4 * m.cfg.width})
	if err != nil {
		return nil, err
	}
	features, err := m.mergeUp.forward(ctx, tiles)
	if err != nil {
		return nil, err
	}
	visionGELU(features.Storage().F32())
	return m.mergeOut.forward(ctx, features)
}

func addQwenPosition(dst, position []float32, coords []image.Point, grid image.Point, size, width int) {
	sx := float64(size-1) / float64(grid.X-1)
	sy := float64(size-1) / float64(grid.Y-1)
	for i, coordinate := range coords {
		x, y := float64(coordinate.X)*sx, float64(coordinate.Y)*sy
		x0, y0 := int(x), int(y)
		x1, y1 := min(x0+1, size-1), min(y0+1, size-1)
		dx, dy := float32(x-float64(x0)), float32(y-float64(y0))
		a, b := (y0*size+x0)*width, (y0*size+x1)*width
		c, d := (y1*size+x0)*width, (y1*size+x1)*width
		row := dst[i*width:][:width]
		for j := range row {
			top := position[a+j]*(1-dx) + position[b+j]*dx
			bottom := position[c+j]*(1-dx) + position[d+j]*dx
			row[j] += top*(1-dy) + bottom*dy
		}
	}
}

// A vision head pairs its two halves. The first quarter of each half
// rotates by the patch y coordinate and the second by x, restarting the
// frequency schedule for each axis.
func qwenVisionRotary(coords []image.Point, headDim int) []float32 {
	quarter := headDim / 4
	inverse := make([]float64, quarter)
	for i := range inverse {
		inverse[i] = math.Pow(10000, -float64(4*i)/float64(headDim))
	}
	table := make([]float32, len(coords)*headDim)
	for pos, p := range coords {
		angles := table[pos*headDim:][:headDim]
		for i, freq := range inverse {
			sy, cy := math.Sincos(float64(p.Y) * freq)
			sx, cx := math.Sincos(float64(p.X) * freq)
			angles[2*i], angles[2*i+1] = float32(cy), float32(sy)
			angles[2*(quarter+i)], angles[2*(quarter+i)+1] = float32(cx), float32(sx)
		}
	}
	return table
}

func rotateQwenVision(query, key, table []float32, heads, dim int) {
	half := dim / 2
	width := heads * dim
	for row := range len(table) / dim {
		angles := table[row*dim:][:dim]
		for h := range heads {
			off := row*width + h*dim
			q, k := query[off:][:dim], key[off:][:dim]
			for i := range half {
				cos, sin := angles[2*i], angles[2*i+1]
				qa, qb, ka, kb := q[i], q[i+half], k[i], k[i+half]
				q[i], q[i+half] = qa*cos-qb*sin, qa*sin+qb*cos
				k[i], k[i+half] = ka*cos-kb*sin, ka*sin+kb*cos
			}
		}
	}
}
