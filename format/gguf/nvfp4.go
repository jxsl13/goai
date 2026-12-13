package gguf

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/tensor"
)

const (
	tNVFP4         = 40
	nvfp4Block     = 64
	nvfp4Group     = 16
	nvfp4Groups    = nvfp4Block / nvfp4Group
	nvfp4BlockSize = nvfp4Groups + nvfp4Block/2
)

// Four UE4M3 scales lead the block. Each scale serves eight bytes of
// E2M1 nibbles, with eight low elements followed by eight high elements.
// Halve the scale to use the doubled E2M1 codebook shared with MXFP4.
var nvfp4HalfScale = func() (table [256]float32) {
	for code := range table {
		if code == 0x7f {
			continue
		}
		exponent, mantissa := code>>3&15, code&7
		if exponent == 0 {
			table[code] = float32(math.Ldexp(float64(mantissa), -10))
		} else {
			table[code] = float32(math.Ldexp(float64(8+mantissa), exponent-11))
		}
	}
	return table
}()

func dequantNVFP4(shape tensor.Shape, data []byte) (*tensor.Tensor, error) {
	size, err := byteSize(tNVFP4, shape.Numel())
	if err != nil {
		return nil, err
	}
	if len(data) != size {
		return nil, fmt.Errorf("gguf: NVFP4 data has %d bytes, want %d", len(data), size)
	}
	out := tensor.New(tensor.F32, shape)
	dequantNVFP4Into(out.Storage().F32(), data)
	return out, nil
}

func dequantNVFP4Into(dst []float32, data []byte) {
	for block := range len(dst) / nvfp4Block {
		raw := data[block*nvfp4BlockSize:][:nvfp4BlockSize]
		for group := range nvfp4Groups {
			scale := nvfp4HalfScale[raw[group]]
			codes := raw[nvfp4Groups+group*(nvfp4Group/2):][:nvfp4Group/2]
			values := dst[block*nvfp4Block+group*nvfp4Group:][:nvfp4Group]
			for i, code := range codes {
				values[i] = scale * mxfp4KValues[code&15]
				values[i+nvfp4Group/2] = scale * mxfp4KValues[code>>4]
			}
		}
	}
}

// dotNVFP4Row keeps the accumulation in logical row order without expanding
// compressed experts into temporary float buffers for single-token decode.
func dotNVFP4Row(x []float32, data []byte, width int) float64 {
	var sum float64
	for block := range width / nvfp4Block {
		raw := data[block*nvfp4BlockSize:][:nvfp4BlockSize]
		for group := range nvfp4Groups {
			scale := nvfp4HalfScale[raw[group]]
			codes := raw[nvfp4Groups+group*(nvfp4Group/2):][:nvfp4Group/2]
			values := x[block*nvfp4Block+group*nvfp4Group:][:nvfp4Group]
			for i, code := range codes {
				sum += float64(values[i]) * float64(scale*mxfp4KValues[code&15])
			}
			for i, code := range codes {
				sum += float64(values[i+nvfp4Group/2]) * float64(scale*mxfp4KValues[code>>4])
			}
		}
	}
	return sum
}
