package transposeconv

import "github.com/jxsl13/goai/tensor"

// Reference scatters each input value through its filter taps. Each plane is
// accumulated in float64 and rounded once into the output dtype.
func Reference(dev tensor.Device, g Geometry) *tensor.Tensor {
	out := tensor.NewOn(dev, g.Input.Dtype(), g.Output)
	if out.Numel() == 0 {
		return out
	}
	x, w := g.Input.Contiguous(), g.Weights.Contiguous()
	bias := contiguous(g.Bias)
	if x.Dtype() == tensor.F32 {
		scatter(g, x.Storage().F32(), w.Storage().F32(), valuesF32(bias), out.Storage().F32())
	} else {
		scatter(g, x.Storage().F64(), w.Storage().F64(), valuesF64(bias), out.Storage().F64())
	}
	return out
}

func contiguous(t *tensor.Tensor) *tensor.Tensor {
	if t == nil {
		return nil
	}
	return t.Contiguous()
}

func valuesF32(t *tensor.Tensor) []float32 {
	if t == nil {
		return nil
	}
	return t.Storage().F32()
}

func valuesF64(t *tensor.Tensor) []float64 {
	if t == nil {
		return nil
	}
	return t.Storage().F64()
}

func scatter[T float32 | float64](g Geometry, input, weights, bias, output []T) {
	n, ci, h, w := g.Input.Shape()[0], g.Input.Shape()[1], g.Input.Shape()[2], g.Input.Shape()[3]
	co, oh, ow := g.Output[1], g.Output[2], g.Output[3]
	og, kh, kw := g.Weights.Shape()[1], g.Weights.Shape()[2], g.Weights.Shape()[3]
	a := g.Attrs
	ig := ci / a.Groups
	plane := make([]float64, oh*ow)
	for batch := range n {
		for oc := range co {
			clear(plane)
			group := oc / og
			for c := group * ig; c < (group+1)*ig; c++ {
				img := input[(batch*ci+c)*h*w:][:h*w]
				filter := weights[(c*og+oc%og)*kh*kw:][:kh*kw]
				for y := range h {
					for ky := range kh {
						oy := y*a.StrideH - a.PadH + ky*a.DilationH
						if oy < 0 || oy >= oh {
							continue
						}
						for x := range w {
							v := float64(img[y*w+x])
							for kx := range kw {
								ox := x*a.StrideW - a.PadW + kx*a.DilationW
								if ox >= 0 && ox < ow {
									plane[oy*ow+ox] += v * float64(filter[ky*kw+kx])
								}
							}
						}
					}
				}
			}
			b := float64(0)
			if bias != nil {
				b = float64(bias[oc])
			}
			dst := output[(batch*co+oc)*oh*ow:][:oh*ow]
			for i, v := range plane {
				dst[i] = T(v + b)
			}
		}
	}
}
