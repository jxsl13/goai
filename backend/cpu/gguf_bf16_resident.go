//go:build (goexperiment.simd && (arm64 || amd64)) || ((arm64 || amd64) && bf16resident)

package cpu

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"runtime"
	"sync"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

type residentBF16Weight struct {
	mu        sync.RWMutex
	packed    []uint16
	n, k      int
	boundOnce sync.Once
	maxWeight float64
}

// PreferStatelessBF16Value reports whether single-token attention benefits
// from using the value projection directly on this CPU configuration.
func (*Backend) PreferStatelessBF16Value() bool {
	return runtime.GOARCH == "arm64" ||
		bf16DecodeShortPollPlatform && runtime.GOMAXPROCS(0) == bf16DecodeShortPollWorkers
}

// UploadQuant prepares a compact BF16 checkpoint matrix for repeated CPU products.
func (*Backend) UploadQuant(raw []byte, code uint32, n, k int) (backend.ResidentWeight, error) {
	if gguf.QuantType(code) != gguf.BF16 || !bf16CheckpointSupported {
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
	if w.matmul(input, dst, m) {
		return out, nil
	}
	return gguf.QMatMul(x, w.rawSnapshot(), gguf.BF16, n, k)
}

// CanBoundF32Projection checks the dimensions and proves the finite F32
// accumulation cannot overflow for an input bounded by maxInput.
func (w *residentBF16Weight) CanBoundF32Projection(maxInput float64, inputs, outputs int) bool {
	if w.k != inputs || w.n != outputs || inputs > 1<<20 || !(maxInput >= 0 && maxInput <= math.MaxFloat32) {
		return false
	}
	w.mu.RLock()
	defer w.mu.RUnlock()
	if w.packed == nil {
		return false
	}
	w.boundOnce.Do(func() {
		var maxBits uint16
		for _, bits := range w.packed {
			maxBits = max(maxBits, bits&0x7fff)
		}
		w.maxWeight = float64(math.Float32frombits(uint32(maxBits) << 16))
	})
	// At most 2²⁰ f32 updates have less than a factor of two total
	// rounding amplification. This also bounds each individual product.
	return maxInput*w.maxWeight*float64(inputs) <= math.MaxFloat32/2
}

func (w *residentBF16Weight) rawSnapshot() []byte {
	const columns = checkpointBF16Columns
	raw := make([]byte, w.n*w.k*2)
	for tile := range w.n / columns {
		panel := w.packed[tile*w.k*columns:][:w.k*columns]
		for col := range columns {
			row := raw[(tile*columns+col)*w.k*2:][:w.k*2]
			for i := range w.k {
				binary.LittleEndian.PutUint16(row[i*2:], panel[i*columns+col])
			}
		}
	}
	return raw
}
