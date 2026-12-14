package transposeconv

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

type tap struct {
	kernel, offset int
}

type phase struct {
	start int
	taps  []tap
}

// phases groups the taps contributing to each output position modulo stride.
// Within one phase, advancing one output step advances one input step.
func phases(kernel, dilation, pad, stride, output int) []phase {
	var result []phase
	slots := make(map[int]int)
	for i := range kernel {
		delta := i*dilation - pad
		start, offset := delta%stride, -(delta / stride)
		if start < 0 {
			start += stride
			offset++
		}
		if start >= output {
			continue
		}
		slot, ok := slots[start]
		if !ok {
			slot = len(result)
			slots[start] = slot
			result = append(result, phase{start: start})
		}
		result[slot].taps = append(result[slot].taps, tap{kernel: i, offset: offset})
	}
	return result
}

// Lowered computes one dense product per group and output phase, in bounded
// input tiles. It reuses the selected backend's matrix kernel and does not
// materialize a zero-inserted image or perform overlapping output writes.
func Lowered(ctx *backend.Context, g Geometry) (*tensor.Tensor, error) {
	out := tensor.NewOn(ctx.Device(), g.Input.Dtype(), g.Output)
	if out.Numel() == 0 {
		return out, nil
	}
	g.Input, g.Weights, g.Bias = g.Input.Contiguous(), g.Weights.Contiguous(), contiguous(g.Bias)
	if out.Dtype() == tensor.F32 {
		return lower(ctx, g, out, func(t *tensor.Tensor) []float32 { return t.Storage().F32() }, valuesF32(g.Bias))
	}
	return lower(ctx, g, out, func(t *tensor.Tensor) []float64 { return t.Storage().F64() }, valuesF64(g.Bias))
}

func lower[T float32 | float64](ctx *backend.Context, g Geometry, out *tensor.Tensor, data func(*tensor.Tensor) []T, bias []T) (*tensor.Tensor, error) {
	input, weights, output := data(g.Input), data(g.Weights), data(out)
	for _, v := range weights {
		// The scalar reference skips out-of-image taps, including those
		// with nonfinite weights. Multiplying a padded zero by them would
		// change the result.
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return Reference(ctx.Device(), g), nil
		}
	}

	n, ci, h, w := g.Input.Shape()[0], g.Input.Shape()[1], g.Input.Shape()[2], g.Input.Shape()[3]
	co, oh, ow := g.Output[1], g.Output[2], g.Output[3]
	og, kh, kw := g.Weights.Shape()[1], g.Weights.Shape()[2], g.Weights.Shape()[3]
	a := g.Attrs
	ig := ci / a.Groups
	if bias != nil {
		runRows(n*co, oh*ow, func(lo, hi int) {
			for plane := lo; plane < hi; plane++ {
				dst := output[plane*oh*ow:][:oh*ow]
				for i := range dst {
					dst[i] = bias[plane%co]
				}
			}
		})
	}
	yPhases := phases(kh, a.DilationH, a.PadH, a.StrideH, oh)
	xPhases := phases(kw, a.DilationW, a.PadW, a.StrideW, ow)
	packedInput := make([]T, n*h*w*ig)
	for group := range a.Groups {
		packInputGroup(packedInput, input, n, ci, h, w, group*ig, ig)
		for _, py := range yPhases {
			ny := 1 + (oh-1-py.start)/a.StrideH
			for _, px := range xPhases {
				nx := 1 + (ow-1-px.start)/a.StrideW
				features := len(py.taps) * len(px.taps) * ig
				positions := n * ny * nx
				// Target 16 MiB for the packed input and product, with at least one matrix row.
				const tileBytes = 16 << 20
				tile := min(positions, max(1, tileBytes/out.Dtype().Size()/(features+og)))
				columns := tensor.NewOn(ctx.Device(), out.Dtype(), tensor.Shape{tile, features})
				filters := tensor.NewOn(ctx.Device(), out.Dtype(), tensor.Shape{features, og})
				packed := data(columns)
				coefficients := data(filters)
				feature := 0
				for _, ty := range py.taps {
					for _, tx := range px.taps {
						for c := group * ig; c < (group+1)*ig; c++ {
							for f := range og {
								coefficients[feature*og+f] = weights[((c*og+f)*kh+ty.kernel)*kw+tx.kernel]
							}
							feature++
						}
					}
				}
				for start := 0; start < positions; start += tile {
					count := min(tile, positions-start)
					runRows(count, features, func(lo, hi int) {
						for i := lo; i < hi; i++ {
							at := start + i
							batch, y, x := at/(ny*nx), at/nx%ny, at%nx
							row := packed[i*features:][:features]
							at = 0
							for _, ty := range py.taps {
								iy := y + ty.offset
								for _, tx := range px.taps {
									ix := x + tx.offset
									if iy < 0 || iy >= h || ix < 0 || ix >= w {
										clear(row[at:][:ig])
									} else {
										base := ((batch*h+iy)*w + ix) * ig
										copy(row[at:][:ig], packedInput[base:][:ig])
									}
									at += ig
								}
							}
						}
					})
					columnTile := columns
					if count != tile {
						var err error
						columnTile, err = columns.Slice(0, 0, count)
						if err != nil {
							return nil, err
						}
					}
					product, err := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{columnTile, filters}, nil)
					if err != nil {
						return nil, fmt.Errorf("conv_transpose2d matrix product: %w", err)
					}
					values := data(product[0])
					runRows(og, count, func(lo, hi int) {
						for f := lo; f < hi; f++ {
							channel := group*og + f
							var b T
							if bias != nil {
								b = bias[channel]
							}
							for i := range count {
								at := start + i
								batch, y, x := at/(ny*nx), at/nx%ny, at%nx
								oy, ox := py.start+y*a.StrideH, px.start+x*a.StrideW
								output[((batch*co+channel)*oh+oy)*ow+ox] = values[i*og+f] + b
							}
						}
					})
				}
			}
		}
	}
	return out, nil
}

// Pack once per input group so every phase can copy full channel
// vectors contiguously from the same spatial-major activation buffer.
func packInputGroup[T float32 | float64](packed, input []T, n, channels, h, w, first, count int) {
	runRows(n*h, w*count, func(lo, hi int) {
		for row := lo; row < hi; row++ {
			batch, y := row/h, row%h
			base := ((batch*channels+first)*h + y) * w
			dst := packed[row*w*count:][:w*count]
			for column := 0; column < w; column += 16 {
				last := min(w, column+16)
				for c := range count {
					src := input[base+c*h*w:][:w]
					for x := column; x < last; x++ {
						dst[x*count+c] = src[x]
					}
				}
			}
		}
	})
}

func runRows(rows, work int, body func(lo, hi int)) {
	if rows*work < 32768 {
		body(0, rows)
		return
	}
	parallel.Rows(rows, body)
}
