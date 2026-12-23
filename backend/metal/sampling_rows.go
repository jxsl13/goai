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

//go:embed kernels/sample_rows.metal
var maskedSampleSource string

// SampleMaskedRowsInto applies top-k, top-p and min-p without downloading the
// logits. An ambiguous threshold or draw returns Token -1 for that row.
func (b *DeviceBuffer) SampleMaskedRowsInto(width int, masks []uint32, draws []gpudecode.MaskedSampleDraw, out []gpudecode.MaskedSampleResult) error {
	if b.handle == nil || b.bytes != 4 || width <= 0 || width > math.MaxInt32 ||
		len(draws) == 0 || len(draws) != len(out) {
		return fmt.Errorf("metal: invalid sampling buffers")
	}
	rows := b.n / width
	stride := (width + 31) / 32
	// A reusable logits buffer can have room for more rows than this draw.
	if len(masks)%stride != 0 || len(masks)/stride > rows || len(masks)/stride > math.MaxUint32/width {
		return fmt.Errorf("metal: invalid sampling mask")
	}
	rows = len(masks) / stride
	if rows > math.MaxInt32 || len(draws) > rows {
		return fmt.Errorf("metal: too many sampling rows")
	}
	params := make([]C.mtl_sample_draw, 0, len(draws))
	index := make([]int, 0, len(draws))
	rounding := make([]float64, 0, len(draws))
	var offsets []uint32
	var patches []float32
	adjustedRows := 0
	for i, draw := range draws {
		out[i] = gpudecode.MaskedSampleResult{Token: -1}
		inv := 1 / draw.Temperature
		if uint(draw.Row) >= uint(rows) || !(0 <= draw.TopP && draw.TopP <= 1) ||
			!(0 <= draw.MinP && draw.MinP <= 1) || draw.TopK < 0 || !(0 <= draw.Uniform && draw.Uniform < 1) {
			return fmt.Errorf("metal: invalid sampling draw at index %d", i)
		}
		// Q40 weights fit in uint64 only below 2^24 vocabulary entries.
		if draw.Temperature <= 0 {
			inv = 0
		}
		filterInv := inv
		if draw.TemperatureLast && inv != 0 {
			filterInv = 1 // the filters see the unscaled distribution
		}
		if width >= 1<<24 || inv != 0 && !(inv >= 0x1p-126 && inv <= math.MaxFloat32) {
			continue
		}
		var errBound float64
		patchStart := len(patches)
		last := -1
		for _, patch := range draw.Patches {
			if patch.ID <= last || patch.ID >= width {
				return fmt.Errorf("metal: invalid sampling patch ID %d at draw %d", patch.ID, i)
			}
			last = patch.ID
			if math.IsNaN(patch.Score) || math.IsInf(patch.Score, 0) || math.Abs(patch.Score) > 0x1p120 {
				errBound = math.Inf(1)
				break
			}
			rounded := float32(patch.Score)
			errBound = max(errBound, math.Abs(float64(rounded)-patch.Score))
			offsets = append(offsets, uint32(adjustedRows*width+patch.ID))
			patches = append(patches, rounded)
		}
		if math.IsInf(errBound, 1) || errBound*max(inv, filterInv) > 0.01 {
			offsets, patches = offsets[:patchStart], patches[:patchStart]
			continue
		}
		var adjusted C.uint32_t
		var radius float32
		if len(draw.Patches) > 0 {
			adjustedRows++
			adjusted = C.uint32_t(adjustedRows)
			if errBound > 0 {
				radius = math.Nextafter32(float32(2*errBound), float32(math.Inf(1)))
			}
		}
		params = append(params, C.mtl_sample_draw{
			inv_temperature: C.float(filterInv), top_p: C.float(draw.TopP),
			uniform: C.float(draw.Uniform), row: C.uint32_t(draw.Row),
			top_k: C.uint32_t(min(draw.TopK, width)), min_p: C.float(draw.MinP),
			radius: C.float(radius), adjusted: adjusted, draw_inv_temperature: C.float(inv),
		})
		index = append(index, i)
		rounding = append(rounding, math.Expm1(2*errBound*max(inv, filterInv)))
	}
	if len(params) == 0 {
		return nil
	}
	results := make([]C.mtl_sample_result, len(params))
	rc := C.mtl_devbuf_sample_masked_rows(b.handle, (*C.char)(unsafe.Pointer(unsafe.StringData(maskedSampleSource))),
		C.size_t(len(maskedSampleSource)), (*C.uint32_t)(&masks[0]), C.int(width), C.int(rows),
		&params[0], C.int(len(params)), &results[0],
		(*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(offsets))),
		(*C.float)(unsafe.Pointer(unsafe.SliceData(patches))), C.int(len(patches)))
	runtime.KeepAlive(b)
	if rc == -6 {
		return nil
	}
	if rc != 0 {
		return fmt.Errorf("metal: masked sampling failed (%d)", int(rc))
	}
	for i, r := range results {
		j := index[i]
		if uint32(r.token) < uint32(width) && stableSampleOrdering(draws[j].Patches, float64(params[i].radius), r) &&
			(draws[j].Temperature <= 0 || certifiedSample(width, draws[j], r, rounding[i])) {
			out[j] = gpudecode.MaskedSampleResult{Token: int32(r.token), Logit: float32(r.logit), Peak: float32(r.peak)}
		}
	}
	return nil
}

func stableSampleOrdering(patches []gpudecode.LogitPatch, radius float64, r C.mtl_sample_result) bool {
	if radius == 0 || r.near_k <= 1 && r.near_p <= 1 {
		return true
	}
	// Unchanged logits retain their exact float32 order. A cutoff can only
	// change order if a rounded patch is close enough to an adjacent score.
	for _, patch := range patches {
		rounded := float64(float32(patch.Score))
		if rounded != patch.Score &&
			(r.near_k > 1 && math.Abs(rounded-float64(r.k_boundary)) <= radius ||
				r.near_p > 1 && math.Abs(rounded-float64(r.p_boundary)) <= radius) {
			return false
		}
	}
	return true
}

func certifiedSample(width int, draw gpudecode.MaskedSampleDraw, r C.mtl_sample_result, rounding float64) bool {
	// Weights use Q40. Allow a fixed-point unit per vocabulary entry and
	// room for inverse-temperature rounding and binary32 exponential error.
	// An interval that crosses either boundary needs the float64 oracle.
	relative := 1e-5 + rounding
	margin := func(mass float64) float64 { return mass*relative + float64(width+1) }
	if 0 < draw.TopP && draw.TopP < 1 {
		all := float64(r.weight_total)
		before := float64(r.cutoff_before)
		through := float64(r.cutoff_through)
		if !(draw.TopP*(all-margin(all)) > before+margin(before) &&
			draw.TopP*(all+margin(all)) <= through-margin(through)) {
			return false
		}
	}
	if draw.MinP > 0 {
		threshold := draw.MinP * (1 << 40)
		below, above := float64(r.min_p_discarded), float64(r.min_p_kept)
		// Compare the closest weight on each side. Each is a single
		// exponential, so its fixed-point rounding error is one unit.
		if !(threshold > below*(1+relative)+1 && threshold <= above*(1-relative)-1) {
			return false
		}
	}
	kept := float64(r.kept)
	prefix := float64(r.draw_before)
	through := float64(r.draw_through)
	return draw.Uniform*(kept-margin(kept)) > prefix+margin(prefix) &&
		draw.Uniform*(kept+margin(kept)) <= through-margin(through)
}

// GatherF32Into reads only the requested float32 positions.
func (b *DeviceBuffer) GatherF32Into(positions []uint32, dst []float32) error {
	if b.handle == nil || b.bytes != 4 || len(dst) != len(positions) || len(dst) > math.MaxInt32 {
		return fmt.Errorf("metal: invalid float32 gather")
	}
	if len(dst) == 0 {
		return nil
	}
	for i, offset := range positions {
		if uint64(offset) >= uint64(b.n) {
			return fmt.Errorf("metal: invalid gather position %d at index %d", offset, i)
		}
	}
	rc := C.mtl_devbuf_gather_f32(b.handle, (*C.char)(unsafe.Pointer(unsafe.StringData(maskedSampleSource))),
		C.size_t(len(maskedSampleSource)), (*C.uint32_t)(&positions[0]), C.int(len(dst)), (*C.float)(unsafe.Pointer(&dst[0])))
	runtime.KeepAlive(b)
	if rc != 0 {
		return fmt.Errorf("metal: float32 gather failed (%d)", int(rc))
	}
	return nil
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

// DownloadBytesRange copies length(dst) bytes starting at byte offset from
// the buffer's shared storage, whatever its element type. The caller must
// ensure no in-flight command writes the range.
func (b *DeviceBuffer) DownloadBytesRange(offset int, dst []byte) error {
	if b.handle == nil || offset < 0 || offset > b.ByteLen() || len(dst) > b.ByteLen()-offset {
		return fmt.Errorf("metal: invalid byte download range")
	}
	if len(dst) == 0 {
		return nil
	}
	rc := C.mtl_devbuf_download_range(b.handle, unsafe.Pointer(&dst[0]), C.size_t(offset), C.size_t(len(dst)))
	runtime.KeepAlive(b)
	if rc != 0 {
		return fmt.Errorf("metal: byte range download failed (%d)", int(rc))
	}
	return nil
}

// UploadBytesRange copies src into the buffer's shared storage at byte
// offset, whatever its element type. The caller must ensure no in-flight
// command reads or writes the range.
func (b *DeviceBuffer) UploadBytesRange(offset int, src []byte) error {
	if b.handle == nil || offset < 0 || offset > b.ByteLen() || len(src) > b.ByteLen()-offset {
		return fmt.Errorf("metal: invalid byte upload range")
	}
	if len(src) == 0 {
		return nil
	}
	rc := C.mtl_devbuf_upload_range(b.handle, unsafe.Pointer(&src[0]), C.size_t(offset), C.size_t(len(src)))
	runtime.KeepAlive(b)
	if rc != 0 {
		return fmt.Errorf("metal: byte range upload failed (%d)", int(rc))
	}
	return nil
}
