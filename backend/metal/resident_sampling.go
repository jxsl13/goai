//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	"fmt"
	"math"
	"runtime"
	"slices"
	"unsafe"

	"github.com/jxsl13/goai/internal/simd"
)

const samplingCandidateLimit = 1024

// AdjustedTopKRowInto selects logits from zero-based row of width n.
// Bias IDs must be strictly increasing. Add the biases before applying
// history penalties using the vocabulary-indexed counts, all in float64.
func (b *DeviceBuffer) AdjustedTopKRowInto(row, n int, counts []int32, biasIDs []uint32, bias []float32, repetition, frequency, presence float64, indices []int32, values []float64) (bool, error) {
	k := len(indices)
	if !b.samplingBounds(n, k, len(values)) || len(counts) != n || row < 0 || row >= min(b.n, math.MaxInt32)/n {
		return false, fmt.Errorf("metal: invalid resident adjusted top-k buffers")
	}
	if len(biasIDs) != len(bias) {
		return false, fmt.Errorf("metal: mismatched top-k bias buffers")
	}
	for i, id := range biasIDs {
		if id >= uint32(n) || i > 0 && id <= biasIDs[i-1] {
			return false, fmt.Errorf("metal: invalid top-k bias ID %d", id)
		}
	}
	rc := C.mtl_devbuf_adjusted_topk(b.handle, C.int(row), C.int(n), C.int(k), (*C.int)(unsafe.Pointer(&counts[0])),
		(*C.uint32_t)(unsafe.Pointer(unsafe.SliceData(biasIDs))), (*C.float)(unsafe.Pointer(unsafe.SliceData(bias))), C.int(len(bias)),
		C.double(repetition), C.double(frequency), C.double(presence), (*C.int)(unsafe.Pointer(&indices[0])), (*C.double)(unsafe.Pointer(&values[0])))
	runtime.KeepAlive(b)
	if rc < 0 {
		return false, fmt.Errorf("metal: resident adjusted top-k failed (code %d)", rc)
	}
	return rc == 0, nil
}

// MinPInto returns resident logits whose probability meets a peak-relative
// floor, in token-ID order. It returns zero when the destination is too small
// or a cutoff is numerically ambiguous.
func (b *DeviceBuffer) MinPInto(n int, temperature, minP float64, indices []int32, values []float32) (int, error) {
	if !b.samplingBounds(n, len(indices), len(values)) || !(temperature > 0) || !(minP > 0 && minP < 1) {
		return 0, fmt.Errorf("metal: invalid resident min-p bounds")
	}
	count := int(C.mtl_devbuf_minp(b.handle, C.int(n), C.int(len(indices)), C.double(1/temperature), C.double(minP), (*C.int)(unsafe.Pointer(&indices[0])), (*C.float)(unsafe.Pointer(&values[0]))))
	runtime.KeepAlive(b)
	if count < 0 {
		return 0, fmt.Errorf("metal: resident min-p failed (code %d)", count)
	}
	return count, nil
}

// TopPInto returns a resident shortlist containing the whole nucleus. The
// normalizer is exact or bounded tightly enough to certify the same cutoff.
// A zero count selects the reference sampler. The decoder must have waited
// for GPU completion.
func (b *DeviceBuffer) TopPInto(n int, temperature, topP float64, indices []int32, values []float32) (int, float64, float64, error) {
	if !b.samplingBounds(n, len(indices), len(values)) || !(temperature > 0) || !(topP > 0 && topP < 1) {
		return 0, 0, 0, fmt.Errorf("metal: invalid resident top-p bounds")
	}
	p := C.mtl_devbuf_sampling_data(b.handle, C.int(n))
	if p == nil {
		return 0, 0, 0, fmt.Errorf("metal: resident sampling buffer unavailable")
	}
	defer runtime.KeepAlive(b)
	logits := unsafe.Slice((*float32)(unsafe.Pointer(p)), n)
	peakIndex, err := b.ArgmaxN(n)
	if err != nil {
		return 0, 0, 0, err
	}
	peak := float64(logits[peakIndex])
	if math.IsInf(peak, 0) || math.IsNaN(peak) {
		return 0, 0, 0, nil
	}

	invT := 1 / temperature
	maximum := peak * invT
	if n, sum := b.boundedNucleus(n, invT, topP, maximum, indices, values); n > 0 {
		return n, peak, sum, nil
	}
	sum := simd.ExpSumScaledF32Exact(logits, invT, maximum)
	if !(sum >= 1) || math.IsInf(sum, 0) || float64(len(indices))/sum < topP {
		return 0, 0, 0, nil
	}
	target := topP * sum
	for _, depth := range [...]float64{6, 9} {
		cut := (maximum - depth) / invT
		count := 0
		mass := 0.0
		for i, value := range logits {
			score := float64(value)
			if score < cut {
				continue
			}
			if count == len(indices) {
				count = 0
				break
			}
			indices[count], values[count] = int32(i), value
			count++
			mass += math.Exp(score*invT - maximum)
		}
		if mass >= target && count != 0 {
			return count, peak, sum, nil
		}
		if count == 0 {
			break // a lower cutoff cannot fit the destination either
		}
	}

	// A broader nucleus may fit even when the logit floor admitted too many
	// tokens. Select a bounded prefix and reject ties that could cross it.
	rc := C.mtl_devbuf_topk_rows(b.handle, 0, C.int(n), 1, C.int(len(indices)), nil, (*C.int)(unsafe.Pointer(&indices[0])), (*C.float)(unsafe.Pointer(&values[0])))
	if rc != 0 {
		return 0, 0, 0, fmt.Errorf("metal: resident top-p selection failed (code %d)", rc)
	}
	tail := math.Inf(-1)
	if len(values) < n {
		tail = float64(values[len(values)-1]) * invT
	}
	mass := 0.0
	for i, value := range values {
		score := float64(value) * invT
		mass += math.Exp(score - maximum)
		if mass >= target && score > tail {
			count := i + 1
			for count < len(values) && float64(values[count])*invT == score {
				count++
			}
			return count, peak, sum, nil
		}
	}
	return 0, 0, 0, nil
}

func (b *DeviceBuffer) boundedNucleus(n int, invT, topP, peak float64, indices []int32, values []float32) (int, float64) {
	const tailBins = C.MTL_NUCLEUS_TAIL_BINS
	const width = 1.0 / C.MTL_NUCLEUS_BINS_PER_LOGIT
	var tail [tailBins]int32
	count := int(C.mtl_devbuf_nucleus_prefix(b.handle, C.int(n), C.int(len(indices)), C.double(invT), C.double(peak),
		(*C.int)(unsafe.Pointer(&indices[0])), (*C.float)(unsafe.Pointer(&values[0])),
		(*C.int)(unsafe.Pointer(&tail[0])), tailBins))
	if count <= 0 {
		return 0, 0
	}
	var storage [samplingCandidateLimit]float32
	ranked := storage[:count]
	copy(ranked, values[:count])
	slices.Sort(ranked)

	var lower, upper float64
	for _, v := range values[:count] {
		lower += math.Exp(float64(v)*invT - peak)
	}
	upper = lower
	for i, count := range tail[:len(tail)-1] {
		if count != 0 {
			lo := C.MTL_NUCLEUS_HEAD_DEPTH + float64(i)*width
			lower += float64(count) * math.Exp(-lo-width)
			upper += float64(count) * math.Exp(-lo)
		}
	}
	upper += float64(tail[len(tail)-1]) * math.Exp(-C.MTL_NUCLEUS_TAIL_DEPTH)

	// Enlarge the interval for rounding in the ordered reference sum and
	// the candidate prefix. Ambiguous boundaries take the exact path.
	guard := float64(n+count+1) * 0x1p-49 * upper
	lo, hi := topP*(lower-guard), topP*(upper+guard)
	var mass float64
	for i := count - 1; i >= 0; i-- {
		before := mass
		mass += math.Exp(float64(ranked[i])*invT - peak)
		if mass >= hi && before < lo {
			return count, (lower + upper) * 0.5
		}
		if mass >= lo {
			break
		}
	}
	return 0, 0
}

func (b *DeviceBuffer) samplingBounds(n, indices, values int) bool {
	return b.handle != nil && b.bytes == 4 && n > 0 && n <= b.n && n <= math.MaxInt32 && indices > 0 && indices == values && indices <= n && indices <= samplingCandidateLimit
}
