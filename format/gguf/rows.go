package gguf

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"unsafe"

	"github.com/jxsl13/goai/internal/half"
)

// GatherRowsF32 decodes rows of a two-dimensional GGUF tensor into dst, in
// the order given by indices. Each row must consist of complete ggml blocks.
// Only the selected rows are read, so this also works with memory-mapped
// embedding tables larger than RAM. An error leaves dst untouched.
func (q QuantTensor) GatherRowsF32(dst []float32, indices []int) error {
	if len(q.Shape) != 2 || q.Shape[0] < 0 || q.Shape[1] <= 0 {
		return fmt.Errorf("gguf: expected a matrix with positive row width, got %v", q.Shape)
	}
	rows, width := q.Shape[0], q.Shape[1]
	if len(dst)%width != 0 || len(dst)/width != len(indices) {
		return fmt.Errorf("gguf: destination length %d for %d rows of width %d", len(dst), len(indices), width)
	}
	if width > math.MaxInt/4 {
		return fmt.Errorf("gguf: row width %d exceeds the float32 address space", width)
	}
	stride, err := byteSize(q.GGType, width)
	if err != nil {
		return err
	}
	if len(q.Data)%stride != 0 || len(q.Data)/stride != rows {
		return fmt.Errorf("gguf: encoded size %d does not match %d rows of %d bytes", len(q.Data), rows, stride)
	}
	for _, row := range indices {
		if row < 0 || row >= rows {
			return fmt.Errorf("gguf: row %d outside matrix with %d rows", row, rows)
		}
	}
	overlap := gatherSourceOverlaps(dst, q.Data)
	var decode func([]float32, []byte)
	switch q.GGType {
	case tF32:
		decode = decodeF32Into
	case tF16:
		decode = half.WidenF16LE
		if overlap {
			decode = decodeOverlappingF16
		}
	default:
		decode = quantRowDecoder(QuantType(q.GGType))
		if decode == nil {
			return fmt.Errorf("gguf: unsupported row type %d", q.GGType)
		}
	}
	// Amortize worker startup over at least one MiB of decoded output.
	// Preserve serial read/write order if the caller supplied shared storage.
	if len(dst) >= 1<<18 && len(indices) > 1 && !overlap {
		// Dense projections request adjacent rows. Their starting row and
		// count suffice, so workers need no private copy of the indices.
		first := indices[0]
		sequential := true
		for i, row := range indices[1:] {
			if row-first != i+1 {
				sequential = false
				break
			}
		}
		if sequential {
			raw := q.Data[first*stride : (first+len(indices))*stride]
			qmatmulParallelChunks(len(indices), width, func(lo, hi int) {
				for i := lo; i < hi; i++ {
					decode(dst[i*width:(i+1)*width], raw[i*stride:(i+1)*stride])
				}
			})
			return nil
		}
		// Keep short caller-owned index arrays on the stack. Only the large
		// path needs a slice whose lifetime escapes into worker closures.
		workerRows := slices.Clone(indices)
		qmatmulParallelChunks(len(indices), width, func(lo, hi int) {
			decodeGatherRows(dst[lo*width:hi*width], q.Data, workerRows[lo:hi], width, stride, decode)
		})
	} else {
		decodeGatherRows(dst, q.Data, indices, width, stride, decode)
	}
	return nil
}

func gatherSourceOverlaps(dst []float32, raw []byte) bool {
	start := uintptr(unsafe.Pointer(unsafe.SliceData(dst)))
	source := uintptr(unsafe.Pointer(unsafe.SliceData(raw)))
	return start < source+uintptr(len(raw)) && source < start+uintptr(len(dst))*4
}

func decodeGatherRows(dst []float32, data []byte, indices []int, width, stride int, decode func([]float32, []byte)) {
	for i, row := range indices {
		decode(dst[i*width:(i+1)*width], data[row*stride:(row+1)*stride])
	}
}

func decodeF32Into(dst []float32, raw []byte) {
	if !rawCopyLE(dst, raw, 4) {
		for i := range dst {
			dst[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
		}
	}
}

// Read each halfword immediately before writing its result when storage overlaps.
func decodeOverlappingF16(dst []float32, raw []byte) {
	for i := range dst {
		dst[i] = half.WidenF16(binary.LittleEndian.Uint16(raw[i*2:]))
	}
}

func quantRowDecoder(qt QuantType) func([]float32, []byte) {
	switch qt {
	case F32:
		return decodeF32Into
	case F16:
		return half.WidenF16LE
	case BF16:
		return dequantBF16Into
	case TQ1_0:
		return dequantTQ1_0Into
	case TQ2_0:
		return dequantTQ2_0Into
	case Q1_0:
		return dequantQ1_0Into
	case MLX4:
		return dequantMLX4Into
	case Q8_0:
		return dequantQ8_0Into
	case Q4_0:
		return dequantQ4_0Into
	case Q4_1:
		return dequantQ4_1Into
	case Q5_0:
		return dequantQ5_0Into
	case Q5_1:
		return dequantQ5_1Into
	case Q2_K:
		return dequantQ2_KInto
	case Q3_K:
		return dequantQ3_KInto
	case Q4_K:
		return dequantQ4_KInto
	case Q5_K:
		return dequantQ5_KInto
	case Q6_K:
		return dequantQ6_KInto
	case IQ4_NL:
		return dequantIQ4_NLInto
	case IQ4_XS:
		return dequantIQ4_XSInto
	case IQ3_S:
		return dequantIQ3_SInto
	case IQ3_XXS:
		return dequantIQ3_XXSInto
	case IQ2_XXS:
		return dequantIQ2_XXSInto
	case IQ2_XS:
		return dequantIQ2_XSInto
	case IQ2_S:
		return dequantIQ2_SInto
	case IQ1_S:
		return dequantIQ1_SInto
	case IQ1_M:
		return dequantIQ1_MInto
	case MXFP4:
		return dequantMXFP4Into
	case NVFP4:
		return dequantNVFP4Into
	default:
		return nil
	}
}
