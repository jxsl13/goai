//go:build q8k && cgo && (darwin || linux)

package cpuq8k

/*
#include "kernels.h"
int q8k_has_i8mm(void);
void q8k_matmat(int q6, const uint8_t *weights, const q8k_activation *x,
                 float *dst, int tiles, int blocks, int rows, int stride);
*/
import "C"

import (
	"os"
	"runtime"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

var enableBatch = os.Getenv("GOAI_Q8K_EXPERIMENT_BATCH") == "1" && C.q8k_has_i8mm() != 0

func (w *weight) tryBatch(x *tensor.Tensor) *tensor.Tensor {
	rows := x.Shape()[0]
	if !enableBatch || rows > 512 {
		return nil
	}
	x = x.Contiguous()
	data := x.Storage().F32()[x.Offset():]
	blocks := w.cols / 256
	holder := activations.Get().(*activationRow)
	defer activations.Put(holder)
	if cap(*holder) < rows*blocks {
		*holder = make(activationRow, rows*blocks)
	}
	act := (*holder)[:rows*blocks]
	for row := range rows {
		if C.q8k_quantize((*C.float)(&data[row*w.cols]), &act[row*blocks], C.int(blocks)) == 0 {
			return nil
		}
	}
	out := tensor.New(tensor.F32, tensor.Shape{rows, w.rows})
	dst := out.Storage().F32()
	tiles := w.rows / 4
	workers := min(tiles, runtime.GOMAXPROCS(0), parallel.Workers())
	parallel.Rows(workers, func(lo, hi int) {
		begin, end := lo*tiles/workers, hi*tiles/workers
		C.q8k_matmat(w.six, (*C.uint8_t)(&w.packed[begin*w.tileBytes]), &act[0],
			(*C.float)(&dst[begin*4]), C.int(end-begin), C.int(blocks), C.int(rows), C.int(w.rows))
	})
	return out
}
