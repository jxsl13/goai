//go:build cgo && (arm64 || amd64) && (darwin || linux)

package cpuq8k

import (
	"runtime"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

type groupedProvider struct{ *provider }

func (p groupedProvider) QMatMulResidentGroup(x *tensor.Tensor, handles []backend.ResidentWeight) ([3]*tensor.Tensor, bool, error) {
	return p.qMatMulResidentGroup(x, handles, [3]*tensor.Tensor{})
}

func (p groupedProvider) QMatMulResidentGroupInto(x *tensor.Tensor, handles []backend.ResidentWeight, out [3]*tensor.Tensor) (bool, error) {
	if x == nil || x.Ndim() != 2 || x.Shape()[0] != 1 || x.Device().Kind() != tensor.KindCPU || out[0] == nil {
		return false, nil
	}
	_, used, err := p.qMatMulResidentGroup(x, handles, out)
	return used, err
}

func (p groupedProvider) qMatMulResidentGroup(x *tensor.Tensor, handles []backend.ResidentWeight, out [3]*tensor.Tensor) ([3]*tensor.Tensor, bool, error) {
	if x == nil || x.Ndim() != 2 || x.Shape()[0] <= 0 || x.Dtype() != tensor.F32 ||
		len(handles) < 2 || len(handles) > len(out) {
		return out, false, nil
	}
	if rows := x.Shape()[0]; rows > 1 && !p.SupportsResidentQuantGroupRows(rows) {
		return out, false, nil
	}
	into := out[0] != nil
	var weights [3]*weight
	for i, handle := range handles {
		w, ok := handle.(*weight)
		if !ok || w == nil || w.cols != x.Shape()[1] {
			return out, false, nil
		}
		for _, previous := range weights[:i] {
			if previous == w {
				return out, false, nil
			}
		}
		if into {
			if !validProjectionDestination(out[i], x, w.rows) {
				return out, false, nil
			}
			for _, previous := range out[:i] {
				if previous.Storage() == out[i].Storage() {
					return out, false, nil
				}
			}
		}
		weights[i] = w
	}
	var ends [4]int
	var packedBytes uint64
	for i, w := range weights[:len(handles)] {
		// A pending Close must not block this group while it holds
		// other weights whose groups may lock them in a different order.
		if !w.mu.TryRLock() {
			return out, false, nil
		}
		defer w.mu.RUnlock()
		if w.packed == nil || w.pool != p.pool {
			return out, false, nil
		}
		ends[i+1] = ends[i] + w.rows/4
		packedBytes += uint64(len(w.packed))
	}
	if x.Shape()[0] > 1 {
		if useAMXHalfPrefill && x.Shape()[0] > shortI8MMPrefillRows {
			projected, ok := amxHalfGroup(x, weights[:len(handles)])
			return projected, ok, nil
		}
		return p.tryI8MMGroup(x, weights, len(handles))
	}
	input := x.Contiguous()
	row := activations.Get().(*activationRow)
	defer activations.Put(row)
	if !row.quantize(input.Storage().F32()[input.Offset():][:weights[0].cols]) {
		return out, false, nil
	}
	var dst [3][]float32
	for i, w := range weights[:len(handles)] {
		if !into {
			out[i] = tensor.New(tensor.F32, tensor.Shape{1, w.rows})
		}
		dst[i] = out[i].Storage().F32()
	}
	tiles := ends[len(handles)]
	limit := runtime.GOMAXPROCS(0)
	useGroup := false
	if p.pool != nil {
		limit = min(limit, p.pool.limit)
		if limit > 1 {
			useGroup = p.pool.enter(limit)
			defer p.pool.leave()
		}
	}
	width := limit
	if useGroup {
		width = p.pool.decodeWidth(limit, packedBytes)
	}
	workers := min(tiles, width, max(1, tiles*len(*row)/32))
	if useGroup && workers >= 2 && workers == width && p.pool.runGroup(weights, *row, dst, limit, width) {
		return out, true, nil
	}
	parallel.Rows(workers, func(lo, hi int) {
		begin, end := lo*tiles/workers, hi*tiles/workers
		for i, w := range weights[:len(handles)] {
			from := max(begin, ends[i])
			to := min(end, ends[i+1])
			if from < to {
				first, last := from-ends[i], to-ends[i]
				w.matvec(*row, dst[i], first, last)
			}
		}
	})
	return out, true, nil
}

func amxHalfGroup(x *tensor.Tensor, weights []*weight) ([3]*tensor.Tensor, bool) {
	for _, w := range weights {
		if !amxHalfPrefillEligible(x.Shape()[0], w.rows, w.cols) {
			return [3]*tensor.Tensor{}, false
		}
	}
	var inputs [3]gguf.QuantTensor
	var shapes [3][2]int
	for i, w := range weights {
		shapes[i] = [2]int{w.rows, w.cols}
		inputs[i] = gguf.QuantTensor{Data: w.original(), GGType: uint32(w.qt), Shape: shapes[i][:]}
	}
	return gguf.QMatMulF32Group(x, inputs[:len(weights)])
}
