//go:build darwin && cgo

package metal

// #include "metal_bridge.h"
import "C"

import (
	_ "embed"
	"errors"
	"fmt"
	"io"
	"math"
	"runtime"
	"unsafe"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/internal/parallel"
)

//go:embed kernels/output_head.metal
var outputHeadSource string

const (
	q6kBlockBytes = 210
	// headDeviations is the error, in standard deviations, that a screened
	// logit may have. Five already kept every winner of 20,480 recorded states.
	headDeviations = 8
	// headScreenInputs is the widest pass that is faster with a screen. A full
	// projection reads its weights once for up to eight rows, but the screen of
	// three rows no longer fits in registers.
	headScreenInputs = 2
)

// headScreen holds the high bits of a Q6_K output projection. They select the
// few rows that can hold the largest logit.
type headScreen struct {
	weight       tokenTable
	source       gpudecode.Weight // keeps the full projection alive
	plane        unsafe.Pointer
	vocab        int
	step, margin float32
	cleanup      runtime.Cleanup
}

// headPlaneBytes returns the size of the codes, scales and units of the plane.
// The kernel reads whole groups of eight rows.
func headPlaneBytes(vocab, width int) (codes, scales, units int) {
	vocab = (vocab + 7) &^ 7
	return vocab * width / 4, vocab * width / 16, vocab * width / 256 * 2
}

// HeadScreenBytes returns the memory that [Backend.NewHeadScreen] takes for a
// projection, or zero if it does not support the format or the shape.
func (Backend) HeadScreenBytes(format uint32, vocab, width int) int64 {
	if format != qtQ6_K || vocab < 1 || width < 256 || width%256 != 0 || vocab > math.MaxInt32/(width/256*q6kBlockBytes) {
		return 0
	}
	codes, scales, units := headPlaneBytes(vocab, width)
	return int64(codes) + int64(scales) + int64(units)
}

// NewHeadScreen copies the high bits of a mapped or resident Q6_K output
// projection. data holds its file bytes. [decodeRecorder.GreedyLogits] then
// reads the full rows only for tokens that can win. Close the result before
// the weight.
func (b Backend) NewHeadScreen(weight gpudecode.Weight, data []byte, vocab, width int) (io.Closer, error) {
	table, ok := tokenTableOf(weight)
	size := b.HeadScreenBytes(uint32(table.format), vocab, width)
	if !ok || size == 0 || table.width != width || len(data) != vocab*(width/256)*q6kBlockBytes {
		return nil, errors.New("metal: output projection cannot be screened")
	}
	var contents unsafe.Pointer
	plane := C.mtl_shared_weight_new(C.size_t(size), &contents)
	if plane == nil {
		return nil, fmt.Errorf("metal: no memory for %d bytes of output bits", size)
	}
	s := &headScreen{weight: table, source: weight, plane: plane, vocab: vocab}
	s.cleanup = runtime.AddCleanup(s, func(p unsafe.Pointer) { C.mtl_qweight_free(p) }, plane)
	codes, scales, units := headPlaneBytes(vocab, width)
	raw := unsafe.Slice((*byte)(contents), size)
	fillHeadPlane(unsafe.Slice((*uint32)(contents), codes/4), raw[codes:codes+scales], raw[codes+scales:codes+scales+units], data)
	var deviation float64
	s.step, deviation = headCenters(data)
	s.margin = float32(headDeviations * deviation)
	return s, nil
}

// Close releases the high bits.
func (s *headScreen) Close() error {
	if s.plane != nil {
		s.cleanup.Stop()
		C.mtl_qweight_free(s.plane)
		s.plane, s.source = nil, nil
	}
	return nil
}

// fillHeadPlane writes, for each group of 16 weights, a word with their two
// high bits. Weight 2j+k has them at bit 16k+2j.
func fillHeadPlane(codes []uint32, scales, units, data []byte) {
	parallel.Rows(len(data)/q6kBlockBytes, func(first, end int) {
		for b := first; b < end; b++ {
			block := data[b*q6kBlockBytes : (b+1)*q6kBlockBytes]
			copy(scales[16*b:16*b+16], block[192:208])
			copy(units[2*b:2*b+2], block[208:210])
			for s := range 16 {
				high := (*[16]byte)(block[128+32*(s/8)+16*(s%2):])
				shift := s % 8 / 2 * 2
				var word uint32
				for j := range 8 {
					pair := uint32(high[2*j]>>shift&3) | uint32(high[2*j+1]>>shift&3)<<16
					word |= pair << (2 * j)
				}
				codes[16*b+s] = word
			}
		}
	})
}

// headCenters fits the center of each range of weights that share their high
// bits. It returns the distance of the centers and the remaining standard
// deviation of one weight, both in units of the scale.
func headCenters(data []byte) (step float32, deviation float64) {
	var count [4]float64
	var sum, square [4]float64
	blocks := len(data) / q6kBlockBytes
	for b := 0; b < blocks; b += max(1, blocks/65536) {
		block := data[b*q6kBlockBytes:]
		for i := range 256 {
			half, band, l := i/128, i%128/32, i%32
			low := block[64*half+32*(band%2)+l] >> (band / 2 * 4) & 15
			high := block[128+32*half+l] >> (2 * band) & 3
			q := float64(int(low)|int(high)<<4) - 32
			count[high]++
			sum[high] += q
			square[high] += q * q
		}
	}
	var product, norm, total, energy float64
	for c := range 4 {
		center := float64(c) - 1.5
		product += center * sum[c]
		norm += center * center * count[c]
		energy += square[c]
		total += count[c]
	}
	best := product / norm
	return float32(best), math.Sqrt(max(0, energy-best*product) / total)
}

// CanScreenLogits reports whether GreedyLogits is faster than a full
// projection for this number of input rows.
func (decodeRecorder) CanScreenLogits(screen io.Closer, rows int) bool {
	s, ok := screen.(*headScreen)
	return ok && s.plane != nil && rows >= 1 && rows <= headScreenInputs
}

// GreedyLogits records output logits of which only the largest per row is
// used. Tokens that cannot win get negative infinity. The others get the
// logit of a full single-row projection. The bound is statistical: it allows
// for an error of eight standard deviations in each screened logit.
func (m decodeRecorder) GreedyLogits(x gpudecode.Buffer, screen io.Closer, out gpudecode.Buffer, rows int) error {
	s, ok := screen.(*headScreen)
	r, in, o := m.r, decodeBuffer(x), decodeBuffer(out)
	if !ok || s.plane == nil || r == nil || r.handle == nil || in == nil || o == nil || in.handle == nil || o.handle == nil ||
		in.bytes != 4 || o.bytes != 4 || rows < 1 || rows > headScreenInputs || in.n < rows*s.weight.width || o.n < rows*s.vocab {
		return errors.New("metal: invalid greedy logits buffers")
	}
	codes, scales, _ := headPlaneBytes(s.vocab, s.weight.width)
	head := C.HeadScreen{weights: s.weight.handle, offset: s.weight.offset, plane: s.plane,
		scales: C.size_t(codes), units: C.size_t(codes + scales),
		vocab: C.uint32_t(s.vocab), blocks: C.uint32_t(s.weight.width / 256), step: C.float(s.step), margin: C.float(s.margin)}
	rc := C.mtl_recorder_greedy_logits(r.handle, (*C.char)(unsafe.Pointer(unsafe.StringData(outputHeadSource))), C.size_t(len(outputHeadSource)),
		&head, in.handle, o.handle, C.int(rows), r.takeBarrier())
	runtime.KeepAlive(s)
	if rc != 0 {
		return fmt.Errorf("metal: greedy logits failed (%d)", int(rc))
	}
	return nil
}
