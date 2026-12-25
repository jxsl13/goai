package gguf

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/jxsl13/goai/tensor"
)

// MLX4 holds MLX's affine 4-bit weights with groups of 64 in goai's block
// layout. Each 36-byte block stores a bfloat16 scale, a bfloat16 bias and 32
// bytes of codes, two per byte with the even element in the low nibble. A
// weight is scale*q + bias. This is how MLX stores 4-bit checkpoints, with the
// separate scale and bias arrays moved next to their codes.
//
// MLX4 is not a ggml type. Its code lies outside ggml's range, GGUF files
// that declare it are rejected and the writer refuses to store it.
const (
	tMLX4          = 1000
	mlx4BlockElems = 64
	mlx4BlockSize  = 36
)

func bf16Value(raw []byte) float32 {
	return math.Float32frombits(uint32(binary.LittleEndian.Uint16(raw)) << 16)
}

// dequantMLX4Into decodes complete MLX4 blocks into caller-owned storage.
func dequantMLX4Into(dst []float32, raw []byte) {
	for b := 0; b*mlx4BlockSize < len(raw); b++ {
		blk := raw[b*mlx4BlockSize : (b+1)*mlx4BlockSize]
		//perfscan:ignore PS4001 MLX4 scale and bias are strided every 36 bytes
		scale, bias := bf16Value(blk[0:2]), bf16Value(blk[2:4])
		out := dst[b*mlx4BlockElems : (b+1)*mlx4BlockElems]
		for i, q := range blk[4:mlx4BlockSize] {
			out[2*i] = scale*float32(q&0x0f) + bias
			out[2*i+1] = scale*float32(q>>4) + bias
		}
	}
}

func dequantMLX4(shape tensor.Shape, raw []byte) (*tensor.Tensor, error) {
	n := shape.Numel()
	if n%mlx4BlockElems != 0 {
		return nil, fmt.Errorf("gguf: MLX4 numel %d not multiple of %d", n, mlx4BlockElems)
	}
	if want := n / mlx4BlockElems * mlx4BlockSize; len(raw) != want {
		return nil, fmt.Errorf("gguf: MLX4 data %dB, want %d", len(raw), want)
	}
	t := tensor.New(tensor.F32, shape)
	dequantMLX4Into(t.Storage().F32(), raw)
	return t, nil
}

// dotMLX4Row is the dot product of row and one MLX4 weight row of k columns.
// The bias term is applied once per block to the sum of its inputs.
func dotMLX4Row(row []float32, raw []byte, k int) float64 {
	var acc float64
	for b := 0; b*mlx4BlockElems < k; b++ {
		blk := raw[b*mlx4BlockSize : (b+1)*mlx4BlockSize]
		//perfscan:ignore PS4001 fused row dot consumes one strided scale/bias pair per block
		scale, bias := bf16Value(blk[0:2]), bf16Value(blk[2:4])
		x := row[b*mlx4BlockElems : (b+1)*mlx4BlockElems]
		var codes, sum float32
		for i, q := range blk[4:mlx4BlockSize] {
			codes += x[2*i]*float32(q&0x0f) + x[2*i+1]*float32(q>>4)
			sum += x[2*i] + x[2*i+1]
		}
		acc += float64(scale)*float64(codes) + float64(bias)*float64(sum)
	}
	return acc
}

func bf16Bits(v float32) uint16 {
	bits := math.Float32bits(v)
	// Round to nearest even, as MLX converts float32 to bfloat16.
	return uint16((bits + 0x7fff + (bits>>16)&1) >> 16)
}

// quantizeMLX4 encodes each group of 64 with its minimum as bias and
// (max-min)/15 as scale. MLX picks scale and bias slightly differently, so
// re-encoding an MLX checkpoint does not reproduce its bytes; reading one does.
func quantizeMLX4(x []float32) []byte {
	out := make([]byte, len(x)/mlx4BlockElems*mlx4BlockSize)
	for b := 0; b*mlx4BlockElems < len(x); b++ {
		group := x[b*mlx4BlockElems : (b+1)*mlx4BlockElems]
		lo, hi := group[0], group[0]
		for _, v := range group[1:] {
			lo, hi = min(lo, v), max(hi, v)
		}
		blk := out[b*mlx4BlockSize : (b+1)*mlx4BlockSize]
		scaleBits, biasBits := bf16Bits((hi-lo)/15), bf16Bits(lo)
		binary.LittleEndian.PutUint16(blk[0:2], scaleBits)
		binary.LittleEndian.PutUint16(blk[2:4], biasBits)
		scale := math.Float32frombits(uint32(scaleBits) << 16)
		bias := math.Float32frombits(uint32(biasBits) << 16)
		code := func(v float32) byte {
			if scale == 0 {
				return 0
			}
			return byte(min(15, max(0, math.Round(float64((v-bias)/scale)))))
		}
		for i := range blk[4:] {
			blk[4+i] = code(group[2*i]) | code(group[2*i+1])<<4
		}
	}
	return out
}
