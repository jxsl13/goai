//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	_ "embed"
	"fmt"
	"math"
	"runtime"
	"unsafe"

	"github.com/jxsl13/goai/backend/gpudecode"
)

//go:embed kernels/sample_nucleus.metal
var nucleusSource string

// SampleNucleusRowsInto performs pure top-p draws without downloading the
// logits. An ambiguous threshold or draw returns Token -1 for that row.
func (b *DeviceBuffer) SampleNucleusRowsInto(width int, masks []uint32, draws []gpudecode.NucleusDraw, out []gpudecode.NucleusResult) error {
	if b.handle == nil || b.bytes != 4 || width <= 0 || width > math.MaxInt32 ||
		len(draws) == 0 || len(draws) != len(out) {
		return fmt.Errorf("metal: invalid nucleus draw buffers")
	}
	rows := b.n / width
	stride := (width + 31) / 32
	// A reusable logits buffer can have room for more rows than this draw.
	if len(masks)%stride != 0 || len(masks)/stride > rows || len(masks)/stride > math.MaxUint32/width {
		return fmt.Errorf("metal: invalid nucleus mask")
	}
	rows = len(masks) / stride
	if rows > math.MaxInt32 || len(draws) > rows {
		return fmt.Errorf("metal: too many nucleus draws")
	}
	params := make([]C.mtl_nucleus_draw, 0, len(draws))
	index := make([]int, 0, len(draws))
	for i, draw := range draws {
		out[i] = gpudecode.NucleusResult{Token: -1}
		inv := 1 / draw.Temperature
		if uint(draw.Row) >= uint(rows) || !(0 < draw.TopP && draw.TopP < 1) || !(0 <= draw.Uniform && draw.Uniform < 1) {
			return fmt.Errorf("metal: invalid nucleus draw at index %d", i)
		}
		if !(inv >= 0x1p-126 && inv <= math.MaxFloat32) {
			continue
		}
		params = append(params, C.mtl_nucleus_draw{
			inv_temperature: C.float(inv), top_p: C.float(draw.TopP),
			uniform: C.float(draw.Uniform), row: C.uint32_t(draw.Row),
		})
		index = append(index, i)
	}
	if len(params) == 0 {
		return nil
	}
	results := make([]C.mtl_nucleus_result, len(params))
	rc := C.mtl_devbuf_sample_nucleus(b.handle, (*C.char)(unsafe.Pointer(unsafe.StringData(nucleusSource))),
		C.size_t(len(nucleusSource)), (*C.uint32_t)(&masks[0]), C.int(width), C.int(rows),
		&params[0], C.int(len(params)), &results[0])
	runtime.KeepAlive(b)
	if rc == -6 {
		return nil
	}
	if rc != 0 {
		return fmt.Errorf("metal: nucleus sampling failed (%d)", int(rc))
	}
	for i, r := range results {
		j := index[i]
		if uint32(r.token) < uint32(width) && certifiedNucleus(width, draws[j], r) {
			out[j] = gpudecode.NucleusResult{Token: int32(r.token), Logit: float32(r.logit), Peak: float32(r.peak)}
		}
	}
	return nil
}

func certifiedNucleus(width int, draw gpudecode.NucleusDraw, r C.mtl_nucleus_result) bool {
	// Weights use Q40. Allow a fixed-point unit per vocabulary entry and
	// room for inverse-temperature rounding and binary32 exponential error.
	// An interval that crosses either boundary needs the float64 oracle.
	margin := func(mass float64) float64 { return mass*1e-5 + float64(width+1) }
	all := float64(r.weight_total)
	before := float64(r.cutoff_before)
	kept := float64(r.cutoff_through)
	prefix := float64(r.draw_before)
	through := float64(r.draw_through)
	return draw.TopP*(all-margin(all)) > before+margin(before) &&
		draw.TopP*(all+margin(all)) <= kept-margin(kept) &&
		draw.Uniform*(kept-margin(kept)) > prefix+margin(prefix) &&
		draw.Uniform*(kept+margin(kept)) <= through-margin(through)
}

// DownloadF32Range copies a contiguous part of this buffer.
func (b *DeviceBuffer) DownloadF32Range(offset int, dst []float32) error {
	if b.handle == nil || b.bytes != 4 || offset < 0 || offset > b.n || len(dst) > b.n-offset {
		return fmt.Errorf("metal: invalid float32 download range")
	}
	if len(dst) == 0 {
		return nil
	}
	rc := C.mtl_devbuf_download_range(b.handle, unsafe.Pointer(&dst[0]), C.size_t(offset)*4, C.size_t(len(dst))*4)
	runtime.KeepAlive(b)
	if rc != 0 {
		return fmt.Errorf("metal: range download failed (%d)", int(rc))
	}
	return nil
}
