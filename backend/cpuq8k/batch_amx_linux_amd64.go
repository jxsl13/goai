//go:build q8k && q8kamx && cgo

package cpuq8k

/*
#include "kernels.h"
int q8k_prepare_int8_amx(void);
void q8k_matmat_amx(int q6, const uint8_t *weights, const q8k_activation *x,
                   float *dst, int tiles, int blocks, int rows, int stride);
*/
import "C"

import (
	"runtime"
	"sync"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

var intelBatchAvailable = sync.OnceValue(func() bool {
	return C.q8k_compact_weights() != 0 && C.q8k_prepare_int8_amx() != 0
})

func (w *weight) tryIntelBatch(x *tensor.Tensor) *tensor.Tensor {
	const tileSize = 16
	rows := x.Shape()[0]
	if rows < tileSize || rows > 512 || w.rows%tileSize != 0 || !intelBatchAvailable() {
		return nil
	}
	x = x.Contiguous()
	data := x.Storage().F32()[x.Offset():]
	blocks := w.cols / 256
	holder := activations.Get().(*activationRow)
	defer activations.Put(holder)
	packedRows := (rows + tileSize - 1) / tileSize * tileSize
	if cap(*holder) < packedRows*blocks {
		*holder = make(activationRow, packedRows*blocks)
	}
	act := (*holder)[:packedRows*blocks]
	clear(act[rows*blocks:])
	for row := range rows {
		if C.q8k_quantize((*C.float)(&data[row*w.cols]), &act[row*blocks], C.int(blocks)) == 0 {
			return nil
		}
	}
	out := tensor.New(tensor.F32, tensor.Shape{rows, w.rows})
	dst := out.Storage().F32()
	tiles := w.rows / 16
	workers := min(tiles, runtime.GOMAXPROCS(0), parallel.Workers())
	parallel.Rows(workers, func(lo, hi int) {
		begin, end := lo*tiles/workers, hi*tiles/workers
		C.q8k_matmat_amx(w.six, (*C.uint8_t)(&w.packed[begin*4*w.tileBytes]), &act[0],
			(*C.float)(&dst[begin*16]), C.int(end-begin), C.int(blocks), C.int(rows), C.int(w.rows))
	})
	return out
}
