package gpu

import (
	"runtime"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/strided"
	"github.com/jxsl13/goai/tensor"
)

// fusedProjectionData concatenates projection columns in each input row.
func fusedProjectionData(parts ...*tensor.Tensor) ([]float32, int) {
	rows := parts[0].Shape()[0]
	stride := 0
	for _, part := range parts {
		cols := part.Shape()[1]
		if cols > 0 && part.Shape()[0] < rows {
			panic("gpu: projection has too few input rows")
		}
		stride += cols
	}
	data := make([]float32, rows*stride)
	if len(data) == 0 {
		return data, stride
	}
	copyRows := func(first, end int) {
		column := 0
		for _, part := range parts {
			cols := part.Shape()[1]
			if cols != 0 {
				dst := data[first*stride+column:]
				copyProjectionBand(dst, stride, part, first, end)
				column += cols
			}
		}
	}
	// Aim for 256 KiB of output per task to amortize worker scheduling.
	const minElements = 64 * 1024
	tasks := min(rows, runtime.GOMAXPROCS(0), (len(data)-1)/minElements+1)
	if tasks == 1 {
		copyRows(0, rows)
	} else {
		whole, extra := rows/tasks, rows%tasks
		parallel.Rows(tasks, func(lo, hi int) {
			copyRows(lo*whole+min(lo, extra), hi*whole+min(hi, extra))
		})
	}
	return data, stride
}

// copyProjectionBand writes [first,end) into the matching columns of dst.
func copyProjectionBand(dst []float32, stride int, part *tensor.Tensor, first, end int) {
	cols := part.Shape()[1]
	s0, s1 := part.Strides()[0], part.Strides()[1]
	off := part.Offset() + first*s0
	rows := end - first
	switch part.Dtype() {
	case tensor.F32:
		src := part.Storage().F32()
		if s1 != 1 {
			strided.GatherMatrix(dst, src, rows, cols, stride, s0, s1, off)
			return
		}
		for row := range rows {
			start := off + row*s0
			copy(dst[row*stride:][:cols], src[start:start+cols])
		}
	case tensor.F64:
		strided.GatherMatrix(dst, part.Storage().F64(), rows, cols, stride, s0, s1, off)
	default:
		forEachRowBlockF32(part, first, end, func(row int, block []float32) {
			offset := (row - first) * stride
			for len(block) > 0 {
				copy(dst[offset:][:cols], block[:cols])
				offset += stride
				block = block[cols:]
			}
		})
	}
}
