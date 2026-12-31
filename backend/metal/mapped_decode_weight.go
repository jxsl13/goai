//go:build darwin && cgo

package metal

/*
#include "metal_bridge.h"
*/
import "C"

import (
	"math"
	"unsafe"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
)

type mappedDecodeWeight struct {
	handle unsafe.Pointer
	offset C.size_t
	k, n   int
	qt     uint32
	model  *gguf.RawFileHandle
}

func (w *mappedDecodeWeight) Close() error {
	if w.handle != nil {
		C.mtl_qweight_free(w.handle)
		w.handle = nil
		w.model = nil
	}
	return nil
}

// MapDecodeWeight maps supported dense and quantized projections from GGUF.
// Keep model open until the weight and its recorded work are released.
func (Backend) MapDecodeWeight(model *gguf.RawFileHandle, name string) (gpudecode.Weight, error) {
	if model == nil || model.RawFile == nil {
		return nil, backend.ErrQuantUnsupported
	}
	w := model.Tensors[name]
	switch w.GGType {
	case qtF32, qtF16, qtBF16, qtQ4_1, qtIQ4_NL, qtIQ4_XS, qtQ2_K, qtQ3_K, qtQ4_K, qtQ5_K, qtQ6_K, qtQ5_0, qtQ5_1, qtQ8_0,
		qtIQ1_S, qtIQ1_M, qtIQ2_XXS, qtIQ2_XS, qtIQ2_S, qtIQ3_XXS, qtIQ3_S, qtNVFP4:
	default:
		return nil, backend.ErrQuantUnsupported
	}
	if len(w.Shape) != 2 || w.Shape[0] <= 0 || w.Shape[1] <= 0 || w.Shape[0] > math.MaxInt32 || w.Shape[1] > math.MaxInt32 ||
		w.GatherRowsF32(nil, nil) != nil {
		return nil, backend.ErrQuantUnsupported
	}
	pages, offset, ok := model.MappedTensorPages(name)
	if !ok || offset%16 != 0 {
		return nil, backend.ErrQuantUnsupported
	}
	if err := ensureIQGrid(w.GGType); err != nil {
		return nil, err
	}
	handle := C.mtl_map_weight_pages(unsafe.Pointer(&pages[0]), C.size_t(len(pages)))
	if handle == nil {
		return nil, backend.ErrQuantUnsupported
	}
	return &mappedDecodeWeight{handle: handle, offset: C.size_t(offset), k: w.Shape[1], n: w.Shape[0], qt: w.GGType, model: model}, nil
}

// CanReducePrefillRows keeps the last dense tile on the same MPS route.
func (w *mappedDecodeWeight) CanReducePrefillRows(rows, tile int) bool {
	return w != nil && w.handle != nil && (w.qt == qtF32 || w.qt == qtF16 || w.qt == qtBF16) &&
		rows <= math.MaxInt32 && rows > tile && tile > 0 &&
		C.mtl_can_reduce_prefill_rows(C.int(rows), C.int(tile), C.int(w.k), C.int(w.n), C.int(w.qt)) != 0
}

// FirstPageForkRows reports the minimum shared rows and two copy limits.
// Below the full limit, a nonzero short limit caps the partial copy.
func (w *mappedDecodeWeight) FirstPageForkRows() (minShared, shortLimit, copyLimit int) {
	if w.qt != qtQ6_K || DeviceName() != "Apple M2 Pro" {
		return 0, 0, 0
	}
	arch, _ := w.model.Metadata["general.architecture"].(string)
	switch {
	case arch == "qwen3" && w.n == 4096 && w.k == 12288:
		// Full copies changed greedy decisions on the 16- and 27-row
		// probes. Keep the independently verified splits for both.
		return 8, 13, 17
	case arch == "qwen3" && w.n == 2560 && w.k == 9728, w.shortDenseDown(arch):
		return 8, 0, 31
	}
	return 0, 0, 0
}

// Identify the measured dense models from the intact down projection.
// Phi stores gate and up together.
func (w *mappedDecodeWeight) shortDenseDown(arch string) bool {
	return arch == "granite" && w.n == 2560 && w.k == 8192 ||
		arch == "qwen2" && w.n == 3584 && w.k == 18944 ||
		arch == "phi3" && w.n == 3072 && w.k == 8192
}

// DensePromptSampleRows caps joint scoring at the last single-grid
// projection. Row 65 can cost more than a separate decode.
func (w *mappedDecodeWeight) DensePromptSampleRows() int {
	if w.qt == qtQ6_K && DeviceName() == "Apple M2 Pro" {
		arch, _ := w.model.Metadata["general.architecture"].(string)
		if w.shortDenseDown(arch) {
			return 64
		}
	}
	return 0
}

// ShortPrefillTile reports the row count that can project this mapped
// weight directly when a partial batch would need a transposed expansion.
func (w *mappedDecodeWeight) ShortPrefillTile() int {
	if w.qt == qtQ4_K && w.k >= 2048 && w.n >= 4096 && DeviceName() == "Apple M2 Pro" {
		return 64
	}
	return 0
}

// LlamaPromptMinRows is the smallest fresh prompt that amortizes
// scoring the last row with the rest of this mapped gate projection.
func (w *mappedDecodeWeight) LlamaPromptMinRows() int {
	if w.k != 2048 || w.n != 5632 || DeviceName() != "Apple M2 Pro" {
		return 0
	}
	switch w.qt {
	case qtQ2_K, qtQ3_K, qtIQ2_XS, qtIQ3_S:
		return 3
	case qtIQ4_NL, qtIQ4_XS:
		return 5
	case qtQ4_1:
		return 6
	case qtIQ1_M:
		return 8
	}
	return 0
}

// ShortPromptSampleRows limits combined scoring for dense Qwen3.5 prompt
// rows. The next row starts another tile and erases the measured saving.
func (w *mappedDecodeWeight) ShortPromptSampleRows() int {
	if DeviceName() != "Apple M2 Pro" {
		return 0
	}
	switch w.qt {
	case qtIQ4_XS:
		if w.k == 4096 && w.n == 12288 {
			return 64
		}
	case qtQ4_K:
		if (w.k == 1024 && w.n == 3584) || (w.k == 2560 && w.n == 9216) || ((w.k == 2048 || w.k == 4096) && w.n == 3*w.k) {
			return 64
		}
	}
	return 0
}
