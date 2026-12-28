//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	_ "embed"
	"errors"
	"fmt"
	"math"
	"runtime"
	"slices"
	"sync"
	"unsafe"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
)

//go:embed kernels/iq_experts.metal
var iqExpertSource string

//go:embed kernels/iq_tiles.metal
var iqTileSource string

var iqTileLibrary = m2CommonSource + iqTileSource

type iqBanks struct {
	tiled                bool
	raw                  *gguf.RawFileHandle
	dim, hidden, experts int
	handles              [3]unsafe.Pointer
	offsets              [3]C.size_t
}

func (b *iqBanks) Close() error {
	for i, h := range b.handles {
		if h != nil {
			C.mtl_devbuf_free(h)
			b.handles[i] = nil
		}
	}
	b.raw = nil
	return nil
}

// MapIQExperts borrows gate and up IQ1_S banks and an IQ3_XXS down
// projection. Keep raw open until Close. Unsupported layouts return
// backend.ErrQuantUnsupported.
func (Backend) MapIQExperts(raw *gguf.RawFileHandle, names [3]string) (backend.RoutedIQExperts, error) {
	if raw == nil || raw.RawFile == nil || !Available() {
		return nil, backend.ErrQuantUnsupported
	}
	g := raw.Tensors[names[0]]
	if len(g.Shape) != 3 {
		return nil, backend.ErrQuantUnsupported
	}
	experts, dim, hidden := g.Shape[0], g.Shape[2], g.Shape[1]
	if experts <= 0 || experts > math.MaxInt32 || dim <= 0 || hidden <= 0 || dim%256 != 0 || hidden%256 != 0 || dim > math.MaxInt32/hidden {
		return nil, backend.ErrQuantUnsupported
	}
	bank := &iqBanks{raw: raw, dim: dim, hidden: hidden, experts: experts}
	success := false
	defer func() {
		if !success {
			bank.Close()
		}
	}()
	limit, used, _, ok := MemoryBudget()
	if !ok {
		return nil, backend.ErrQuantUnsupported
	}
	for i, name := range names {
		w := raw.Tensors[name]
		qt, block, n, k := gguf.IQ1_S, 50, hidden, dim
		if i == 2 {
			qt, block, n, k = gguf.IQ3_XXS, 98, dim, hidden
		}
		if w.GGType != uint32(qt) || !slices.Equal(w.Shape, []int{experts, n, k}) || len(w.Data) != experts*(dim*hidden/256*block) {
			return nil, backend.ErrQuantUnsupported
		}
		pages, off, ok := raw.MappedTensorPages(name)
		if !ok || off%4 != 0 || int64(len(pages)) > limit-used {
			return nil, backend.ErrQuantUnsupported
		}
		used += int64(len(pages))
		handle := C.mtl_map_weight_pages(unsafe.Pointer(&pages[0]), C.size_t(len(pages)))
		if handle == nil {
			return nil, backend.ErrQuantUnsupported
		}
		bank.handles[i], bank.offsets[i] = handle, C.size_t(off)
	}

	if err := ensureIQ1Grid(); err != nil {
		return nil, err
	}
	if err := ensureIQ3Grid(qtIQ3_XXS); err != nil {
		return nil, err
	}
	if C.mtl_prepare_iq_experts((*C.char)(unsafe.Pointer(unsafe.StringData(iqExpertSource))), C.size_t(len(iqExpertSource))) == 0 {
		return nil, backend.ErrQuantUnsupported
	}
	bank.tiled = C.mtl_prepare_iq_tiles((*C.char)(unsafe.Pointer(unsafe.StringData(iqTileLibrary))), C.size_t(len(iqTileLibrary))) != 0
	success = true
	return bank, nil
}

func (b *iqBanks) Add(dst, x []float32, routes [][]backend.ExpertToken, limit float32) error {
	if len(dst) != len(x) {
		return fmt.Errorf("metal: invalid IQ expert destination")
	}
	result, err := b.project(x, routes, limit)
	if err != nil {
		return err
	}
	b.combine(dst, routes, result)
	return nil
}

// AddWithShared overlaps the device submission with the CPU projection.
// Accumulate into the shared result in the original expert order.
func (b *iqBanks) AddWithShared(x []float32, routes [][]backend.ExpertToken, limit float32, shared func() ([]float32, error)) ([]float32, error) {
	var result []float32
	var gpuErr error
	var wg sync.WaitGroup
	wg.Go(func() { result, gpuErr = b.project(x, routes, limit) })
	// Join even if the host projection panics. The caller may release
	// the input and mapped weights as soon as this method returns.
	dst, err := func() ([]float32, error) {
		defer wg.Wait()
		return shared()
	}()
	if err != nil || gpuErr != nil {
		return nil, errors.Join(err, gpuErr)
	}
	if len(dst) != len(x) {
		return nil, fmt.Errorf("metal: invalid IQ expert destination")
	}
	b.combine(dst, routes, result)
	return dst, nil
}

func (b *iqBanks) project(x []float32, routes [][]backend.ExpertToken, limit float32) ([]float32, error) {
	dim, hidden := b.dim, b.hidden
	if b.raw == nil || len(routes) != b.experts || len(x) == 0 || len(x)%dim != 0 || len(x) > math.MaxInt32 {
		return nil, fmt.Errorf("metal: invalid IQ expert inputs")
	}
	rows := len(x) / dim
	handles, offsets := b.handles, b.offsets
	defer runtime.KeepAlive(b)
	count := 0
	for _, group := range routes {
		if len(group) > math.MaxInt32/max(dim, hidden)-count {
			return nil, fmt.Errorf("metal: too many IQ expert routes")
		}
		count += len(group)
	}
	if count == 0 {
		return nil, nil
	}
	indices, tiles, err := iqRouteTable(routes, rows, count, b.tiled)
	if err != nil {
		return nil, err
	}
	result := make([]float32, count*dim)
	if limit <= 1e-6 {
		limit = math.MaxFloat32
	}
	rc := C.mtl_iq_experts((*C.float)(&x[0]), (*C.uint32_t)(&indices[0]), (*C.float)(&result[0]),
		C.uint32_t(rows), C.uint32_t(count), C.uint32_t(tiles), C.uint32_t(dim), C.uint32_t(hidden), C.float(limit),
		handles[0], offsets[0], handles[1], offsets[1], handles[2], offsets[2])
	if rc != 0 {
		return nil, fmt.Errorf("metal: IQ expert projection failed (%d)", rc)
	}
	return result, nil
}

func (b *iqBanks) combine(dst []float32, routes [][]backend.ExpertToken, result []float32) {
	dim := b.dim
	for _, group := range routes {
		for _, r := range group {
			y := dst[r.Row*dim:][:dim]
			for j, v := range result[:dim] {
				y[j] += r.Weight * v
			}
			result = result[dim:]
		}
	}
}

// ExpertPromptRows gives the largest measured prompt chunk that keeps
// activation and routing storage bounded on the M2 Pro.
func (b *iqBanks) ExpertPromptRows() int {
	if b.tiled {
		return 256
	}
	return 0
}

// iqRouteTable keeps result slots consecutive in expert order. A tile
// with fewer than eight rows duplicates its last input for masked lanes.
func iqRouteTable(routes [][]backend.ExpertToken, rows, count int, tiled bool) ([]uint32, int, error) {
	tiles := 0
	if tiled && rows >= 96 {
		for _, group := range routes {
			tiles += (len(group) + 7) / 8
		}
		// A sparse tile still pays for all eight lanes.
		if tiles*2 > count {
			tiles = 0
		}
	}
	size := count * 2
	if tiles > 0 {
		size = tiles * 11
	}
	indices := make([]uint32, 0, size)
	start := 0
	for expert, group := range routes {
		for _, r := range group {
			if r.Row < 0 || r.Row >= rows {
				return nil, 0, fmt.Errorf("metal: invalid IQ expert route")
			}
			if tiles == 0 {
				indices = append(indices, uint32(expert), uint32(r.Row))
			}
		}
		if tiles == 0 {
			continue
		}
		for chunk := range slices.Chunk(group, 8) {
			indices = append(indices, uint32(expert), uint32(start), uint32(len(chunk)))
			for j := range 8 {
				indices = append(indices, uint32(chunk[min(j, len(chunk)-1)].Row))
			}
			start += len(chunk)
		}
	}
	return indices, tiles, nil
}
