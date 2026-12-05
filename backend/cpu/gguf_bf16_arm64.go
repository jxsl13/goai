//go:build goexperiment.simd

package cpu

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"sync"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

const checkpointBF16Columns = 16

//go:noescape
func checkpointBF16Tile2x16(x *float32, weights *uint16, dst *float32, k, lda, ldc, rows int)

//go:noescape
func checkpointBF16Tile4x16(x *float32, weights *uint16, dst *float32, k, lda, ldc int)

//go:noescape
func widenCheckpointBF16Panel(dst *float32, weights *uint16, features int)

type residentBF16Weight struct {
	mu     sync.RWMutex
	packed []uint16
	n, k   int
}

// UploadQuant prepares a compact BF16 checkpoint matrix for repeated CPU products.
func (*Backend) UploadQuant(raw []byte, code uint32, n, k int) (backend.ResidentWeight, error) {
	if gguf.QuantType(code) != gguf.BF16 {
		return nil, backend.ErrQuantUnsupported
	}
	if n <= 0 || k <= 0 || n > (math.MaxInt/2)/k || len(raw) != 2*n*k {
		return nil, fmt.Errorf("cpu: BF16 weight length %d does not match %d by %d", len(raw), n, k)
	}
	if n%checkpointBF16Columns != 0 {
		return nil, backend.ErrQuantUnsupported
	}
	const tile = checkpointBF16Columns
	packed := make([]uint16, n*k)
	parallelWork(n/tile, k*tile, func(lo, hi int) {
		for t := lo; t < hi; t++ {
			panel := packed[t*k*tile:][:k*tile]
			for j := range tile {
				row := raw[(t*tile+j)*k*2:][:k*2]
				for i := range k {
					panel[i*tile+j] = binary.LittleEndian.Uint16(row[2*i:])
				}
			}
		}
	})
	return &residentBF16Weight{packed: packed, n: n, k: k}, nil
}

func (w *residentBF16Weight) Close() error {
	w.mu.Lock()
	defer w.mu.Unlock()
	w.packed = nil
	return nil
}

func (w *residentBF16Weight) QMatMul(x *tensor.Tensor) (*tensor.Tensor, error) {
	if x == nil || x.Ndim() != 2 || x.Shape()[1] != w.k || x.Dtype() != tensor.F32 {
		return nil, fmt.Errorf("cpu: BF16 weight requires an F32 input shaped [M,%d]", w.k)
	}
	w.mu.RLock()
	defer w.mu.RUnlock()
	if w.packed == nil {
		return nil, errors.New("cpu: BF16 weight is closed")
	}

	m, k, n := x.Shape()[0], w.k, w.n
	out := tensor.New(tensor.F32, tensor.Shape{m, n})
	if m == 0 {
		return out, nil
	}

	input, dst := x.Contiguous().Storage().F32(), out.Storage().F32()
	if m >= 128 {
		w.denseMatMul(input, dst, m)
		return out, nil
	}
	const tile = checkpointBF16Columns
	parallelWork(n/tile, m*k*tile, func(lo, hi int) {
		var panel []float32
		if m > 8 {
			scratch := getF32Raw(k * tile)
			defer putF32(scratch)
			panel = *scratch
		}
		for t := lo; t < hi; t++ {
			weights, col := &w.packed[t*k*tile], t*tile
			if panel != nil {
				widenCheckpointBF16Panel(&panel[0], weights, k)
			}
			row := 0
			for ; row+4 <= m; row += 4 {
				if panel != nil {
					gemmF32Tile4x16Neon(&input[row*k], &panel[0], &dst[row*n+col], k, k, tile, n)
				} else {
					checkpointBF16Tile4x16(&input[row*k], weights, &dst[row*n+col], k, k, n)
				}
			}
			for ; row+2 <= m; row += 2 {
				checkpointBF16Tile2x16(&input[row*k], weights, &dst[row*n+col], k, k, n, 2)
			}
			if row < m {
				checkpointBF16Tile2x16(&input[row*k], weights, &dst[row*n+col], k, k, n, 1)
			}
		}
	})
	return out, nil
}

// denseMatMul widens the packed weights in temporary storage for larger batches.
func (w *residentBF16Weight) denseMatMul(input, dst []float32, m int) {
	k, n := w.k, w.n
	scratch := getF32Raw(k * n)
	defer putF32(scratch)
	dense := *scratch
	const tile = checkpointBF16Columns
	parallelWork(k, n, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			row := dense[i*n:][:n]
			for t := range n / tile {
				block := w.packed[(t*k+i)*tile:][:tile]
				for j, bits := range block {
					row[t*tile+j] = math.Float32frombits(uint32(bits) << 16)
				}
			}
		}
	})
	gemmF32(input, dense, dst, m, k, n)
}
