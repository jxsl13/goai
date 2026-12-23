//go:build darwin && cgo

package metal

/*
#include "metal_bridge.h"
*/
import "C"

import (
	_ "embed"
	"errors"
	"fmt"
	"math"
	"runtime"
	"sync"
	"unsafe"

	"github.com/jxsl13/goai/backend/gpudecode"
)

//go:embed kernels/qwen4.metal
var qwen4Source string

var initQwen4 = sync.OnceValue(func() error {
	rc := C.mtl_init_qwen4((*C.char)(unsafe.Pointer(unsafe.StringData(qwen4Source))), C.size_t(len(qwen4Source)))
	if rc != 0 {
		return fmt.Errorf("metal: initialize Qwen4 kernels (%d)", int(rc))
	}
	return nil
})

var _ gpudecode.HybridStreamRecorder = decodeRecorder{}

type qwen4Kernel int

// The order matches qwen4Names in metal_bridge.m.
const (
	qwen4StreamAdd qwen4Kernel = iota
	qwen4StreamNorm
	qwen4StreamAddNorm
	qwen4GateInput
	qwen4StreamMix
	qwen4NGramGate
	qwen4NGramConv
	qwen4IndexAppend
	qwen4IndexPool
	qwen4IndexSelect
	qwen4SparseAttention1
	qwen4SparseAttention4
)

const (
	qwen4SelectBytes  = 8*32*16 + 256*4 + 256*8 + 16 // SelectScratch
	qwen4SparseBytes  = 4*64*16 + 2*8*16             // SparseScratch
	qwen4GroupThreads = 256
)

// qwen4Arg is a buffer and the number of elements that a kernel uses.
type qwen4Arg struct {
	b gpudecode.Buffer
	n int
}

type qwen4Dispatch struct {
	kernel        qwen4Kernel
	args          []qwen4Arg
	slabs         []gpudecode.Buffer
	slabRow       int // binary16 values per position in a slab
	writes        bool
	states        []uint32
	params        unsafe.Pointer
	paramBytes    uintptr
	groupMemory   [2]int
	width, height int
	groupThreads  int
}

func (m decodeRecorder) recordQwen4(d qwen4Dispatch) error {
	r := m.r
	if r == nil || r.handle == nil || d.width < 1 || d.height < 1 {
		return errors.New("metal: invalid Qwen4 dispatch")
	}
	if err := initQwen4(); err != nil {
		return err
	}
	var pin runtime.Pinner
	defer pin.Unpin()
	var c C.Qwen4Dispatch
	for i, arg := range d.args {
		b, ok := arg.b.(*DeviceBuffer)
		if !ok || b == nil || b.handle == nil || b.bytes != 4 || arg.n < 1 || b.n < arg.n {
			return fmt.Errorf("metal: %v needs %d values in buffer %d", d.kernel, arg.n, i)
		}
		c.buffers[i] = b.handle
	}
	if len(d.slabs) > 0 {
		r.slabHandles = r.slabHandles[:0]
		for _, slab := range d.slabs {
			b, ok := slab.(*DeviceBuffer)
			if !ok || b == nil || b.handle == nil || b.bytes != 2 || b.n == 0 || b.n%(32*d.slabRow) != 0 {
				return fmt.Errorf("metal: %v has an invalid slab", d.kernel)
			}
			r.slabHandles = append(r.slabHandles, C.uintptr_t(uintptr(b.handle)))
		}
		pin.Pin(&r.slabHandles[0])
		c.slabs, c.slabCount, c.writesSlabs = &r.slabHandles[0], C.int(len(d.slabs)), boolToCInt(d.writes)
	}
	if len(d.states) > 0 {
		pin.Pin(&d.states[0])
		c.states, c.stateBytes = (*C.uint32_t)(unsafe.Pointer(&d.states[0])), C.size_t(4*len(d.states))
	}
	pin.Pin(d.params)
	c.kernel, c.bufferCount = C.int(d.kernel), C.int(len(d.args))
	c.params, c.paramBytes = d.params, C.size_t(d.paramBytes)
	c.groupMemory[0], c.groupMemory[1] = C.size_t(d.groupMemory[0]), C.size_t(d.groupMemory[1])
	c.width, c.height, c.groupThreads = C.size_t(d.width), C.size_t(d.height), C.size_t(d.groupThreads)
	rc := C.mtl_record_qwen4(r.handle, &c, r.takeBarrier())
	runtime.KeepAlive(d)
	if rc != 0 {
		return fmt.Errorf("metal: %v failed (%d)", d.kernel, int(rc))
	}
	return nil
}

func (k qwen4Kernel) String() string { return fmt.Sprintf("Qwen4 kernel %d", int(k)) }

func validStreams(s gpudecode.StreamShape) bool {
	return s.Rows > 0 && s.Streams > 0 && s.Dim > 0 && s.Dim%4 == 0 &&
		s.Streams <= math.MaxInt32/s.Dim && s.Rows <= math.MaxInt32/(s.Streams*s.Dim)
}

type qwen4StreamParams struct {
	streams, vectors, stride, offset uint32
	epsilon                          float32
}

func (m decodeRecorder) StreamStep(x, block, weights, gain, normed gpudecode.Buffer, s gpudecode.StreamShape, stride, offset int, eps float32) error {
	add, norm := block != nil, normed != nil
	if !validStreams(s) || !add && !norm || add && (offset < 0 || stride < offset+s.Streams || s.Rows > math.MaxInt32/stride) {
		return errors.New("metal: invalid residual stream step")
	}
	wide := s.Streams * s.Dim
	args := []qwen4Arg{{x, s.Rows * wide}, {x, 1}, {x, 1}, {x, 1}, {x, 1}} // unused arguments still need a buffer
	kernel := qwen4StreamNorm
	if add {
		kernel = qwen4StreamAdd
		args[1], args[2] = qwen4Arg{block, s.Rows * s.Dim}, qwen4Arg{weights, (s.Rows-1)*stride + offset + s.Streams}
	}
	if norm {
		if add {
			kernel = qwen4StreamAddNorm
		}
		args[3], args[4] = qwen4Arg{gain, wide}, qwen4Arg{normed, s.Rows * wide}
	}
	p := &qwen4StreamParams{uint32(s.Streams), uint32(s.Dim / 4), uint32(stride), uint32(offset), eps}
	return m.recordQwen4(qwen4Dispatch{kernel: kernel, args: args, params: unsafe.Pointer(p), paramBytes: unsafe.Sizeof(*p),
		width: s.Streams, height: s.Rows, groupThreads: 32})
}

func (m decodeRecorder) StreamGateInput(down, low gpudecode.Buffer, rows, streams, rank, stride int) error {
	if rows < 1 || streams < 1 || rank < 1 || stride < rank || rows > math.MaxInt32/stride {
		return errors.New("metal: invalid residual gate input")
	}
	p := &[4]uint32{uint32(streams), uint32(rank), uint32(stride)}
	return m.recordQwen4(qwen4Dispatch{kernel: qwen4GateInput,
		args:   []qwen4Arg{{down, (rows-1)*stride + rank}, {low, rows * rank}},
		params: unsafe.Pointer(p), paramBytes: unsafe.Sizeof(*p), width: rank, height: rows})
}

func (m decodeRecorder) StreamMix(normed, gate, mixed, block gpudecode.Buffer, s gpudecode.StreamShape) error {
	if !validStreams(s) {
		return errors.New("metal: invalid residual stream mix")
	}
	wide := s.Rows * s.Streams * s.Dim
	p := &[4]uint32{uint32(s.Streams), uint32(s.Dim / 4)}
	return m.recordQwen4(qwen4Dispatch{kernel: qwen4StreamMix,
		args:   []qwen4Arg{{normed, wide}, {gate, wide}, {mixed, s.Rows * s.Dim}, {block, s.Rows * s.Dim}},
		params: unsafe.Pointer(p), paramBytes: unsafe.Sizeof(*p), width: s.Dim / 4, height: s.Rows})
}

func (m decodeRecorder) NGramGate(x, key, value, queryGain, keyGain, convGain, gated, normed gpudecode.Buffer, s gpudecode.StreamShape, eps float32) error {
	if !validStreams(s) {
		return errors.New("metal: invalid n-gram gate")
	}
	wide := s.Streams * s.Dim
	all := s.Rows * wide
	p := &qwen4StreamParams{streams: uint32(s.Streams), vectors: uint32(s.Dim / 4), epsilon: eps}
	return m.recordQwen4(qwen4Dispatch{kernel: qwen4NGramGate,
		args: []qwen4Arg{{x, all}, {key, all}, {value, s.Rows * s.Dim}, {queryGain, wide}, {keyGain, wide}, {convGain, wide},
			{gated, all}, {normed, all}},
		params: unsafe.Pointer(p), paramBytes: unsafe.Sizeof(*p), width: s.Streams, height: s.Rows, groupThreads: 32})
}

func (m decodeRecorder) NGramConv(x, gated, normed, history, filter gpudecode.Buffer, rows []uint32, width, taps, dilation int) error {
	n := len(rows) / 2
	if n < 1 || len(rows)%2 != 0 || width < 4 || width%4 != 0 || taps < 1 || dilation < 1 || n > math.MaxInt32/width {
		return errors.New("metal: invalid n-gram convolution")
	}
	slots := 1
	for i := range n {
		if int(rows[2*i]) > i {
			return errors.New("metal: invalid n-gram convolution row")
		}
		slots = max(slots, int(rows[2*i+1]&math.MaxInt32)+1)
	}
	p := &[4]uint32{uint32(width / 4), uint32(taps), uint32(dilation)}
	all := n * width
	return m.recordQwen4(qwen4Dispatch{kernel: qwen4NGramConv,
		args: []qwen4Arg{{x, all}, {gated, all}, {normed, all}, {history, max(1, slots*(taps-1)*dilation*width)}, {filter, taps * width}},
		// setBytes copies the rows, so the caller can reuse them.
		states: rows, params: unsafe.Pointer(p), paramBytes: unsafe.Sizeof(*p), width: width / 4, height: n})
}

type qwen4IndexParams struct {
	vectors, tableStride, block, rotaryHalf uint32
	posDiv, epsilon                         float32
}

// checkPagedStates returns the number of rows and the longest prefix.
func checkPagedStates(table gpudecode.Buffer, stride int, states []uint32) (rows, keys int, err error) {
	t, ok := table.(*DeviceBuffer)
	if !ok || t == nil || t.bytes != 4 || stride < 1 || stride > math.MaxInt32 || len(states) < 2 || len(states)%2 != 0 {
		return 0, 0, errors.New("metal: invalid page table or states")
	}
	rows = len(states) / 2
	for i := range rows {
		slot, pos := int(states[2*i]), int(states[2*i+1])
		if slot >= t.n/stride || pos/32 >= stride {
			return 0, 0, errors.New("metal: a sequence exceeds its page table")
		}
		keys = max(keys, pos+1)
	}
	return rows, keys, nil
}

func blockIndexParams(ix gpudecode.BlockIndex) (qwen4IndexParams, error) {
	if ix.Dim < 4 || ix.Dim > 128 || ix.Dim%4 != 0 || ix.Block < 1 || 32%ix.Block != 0 || len(ix.Slabs) == 0 ||
		ix.RotaryDim < 0 || ix.RotaryDim > ix.Dim || ix.RotaryDim%2 != 0 || !(ix.PosDiv > 0) {
		return qwen4IndexParams{}, errors.New("metal: invalid block index")
	}
	return qwen4IndexParams{uint32(ix.Dim / 4), uint32(ix.TableStride), uint32(ix.Block), uint32(ix.RotaryDim / 2), ix.PosDiv, ix.Eps}, nil
}

func (m decodeRecorder) AppendBlockIndex(ix gpudecode.BlockIndex, keys, gain, inv gpudecode.Buffer, states []uint32) error {
	p, err := blockIndexParams(ix)
	if err != nil {
		return err
	}
	rows, _, err := checkPagedStates(ix.Table, ix.TableStride, states)
	if err != nil {
		return err
	}
	d := qwen4Dispatch{kernel: qwen4IndexAppend, args: []qwen4Arg{{keys, rows * ix.Dim}, {ix.Table, ix.TableStride}},
		slabs: ix.Slabs, slabRow: ix.Dim, writes: true, states: states, params: unsafe.Pointer(&p), paramBytes: unsafe.Sizeof(p),
		width: ix.Dim / 4, height: rows}
	if err := m.recordQwen4(d); err != nil {
		return err
	}
	// Only rows that end a block have more to do.
	ends := make([]uint32, 0, len(states)/ix.Block+2)
	for i := range rows {
		if (int(states[2*i+1])+1)%ix.Block == 0 {
			ends = append(ends, states[2*i], states[2*i+1])
		}
	}
	if len(ends) == 0 {
		return nil
	}
	if err := m.Barrier(); err != nil {
		return err
	}
	d.kernel, d.args, d.states = qwen4IndexPool, []qwen4Arg{{gain, ix.Dim}, {inv, max(1, ix.RotaryDim/2)}, {ix.Table, ix.TableStride}}, ends
	d.groupMemory[0], d.width, d.height, d.groupThreads = 4*ix.Dim, len(ends)/2, 1, 32
	return m.recordQwen4(d)
}

func (m decodeRecorder) SelectBlocks(ix gpudecode.BlockIndex, queries, gain, inv, scores, selected gpudecode.Buffer, states []uint32, heads, budget int) error {
	index, err := blockIndexParams(ix)
	if err != nil {
		return err
	}
	rows, keys, err := checkPagedStates(ix.Table, ix.TableStride, states)
	if err != nil {
		return err
	}
	if heads < 1 || heads > 8 || budget < 1 || rows > math.MaxInt32/budget {
		return errors.New("metal: invalid block selection")
	}
	type params struct {
		index                          qwen4IndexParams
		heads, budget, first, capacity uint32
	}
	p := &params{index: index, heads: uint32(heads), budget: uint32(budget), capacity: uint32(max(1, keys/ix.Block))}
	return m.splitRows(scores, int(p.capacity), rows, func(first, n int) error {
		p.first = uint32(first)
		return m.recordQwen4(qwen4Dispatch{kernel: qwen4IndexSelect,
			args: []qwen4Arg{{queries, rows * heads * ix.Dim}, {gain, ix.Dim}, {inv, max(1, ix.RotaryDim/2)},
				{scores, n * int(p.capacity)}, {selected, rows * budget}, {ix.Table, ix.TableStride}},
			slabs: ix.Slabs, slabRow: ix.Dim, states: states, params: unsafe.Pointer(p), paramBytes: unsafe.Sizeof(*p),
			groupMemory: [2]int{qwen4SelectBytes}, width: n, height: 1, groupThreads: qwen4GroupThreads})
	})
}

func (m decodeRecorder) PagedBlockAttention(q, inv, selected, scores, out, table gpudecode.Buffer, slabs []gpudecode.Buffer, states []uint32, tableStride int, s gpudecode.BlockAttention) error {
	if s.Rows < 1 || 2*s.Rows > len(states) || s.HeadDim < 4 || s.HeadDim > 256 || s.HeadDim%4 != 0 || s.KVHeads < 1 || s.Heads < 1 ||
		s.Heads%s.KVHeads != 0 || s.Heads > math.MaxInt32/s.HeadDim/s.Rows || s.Block < 1 || 32%s.Block != 0 ||
		s.Budget < 1 || s.RotaryDim < 0 || s.RotaryDim > s.HeadDim || s.RotaryDim%2 != 0 || len(slabs) == 0 || len(slabs)%2 != 0 {
		return errors.New("metal: invalid block attention")
	}
	states = states[:2*s.Rows]
	if _, _, err := checkPagedStates(table, tableStride, states); err != nil {
		return err
	}
	type params struct {
		heads, kvHeads, vectors, tableStride, block, budget, rotaryHalf, first uint32
		posDiv, scale                                                          float32
	}
	p := &params{heads: uint32(s.Heads), kvHeads: uint32(s.KVHeads), vectors: uint32(s.HeadDim / 4), tableStride: uint32(tableStride),
		block: uint32(s.Block), budget: uint32(s.Budget), rotaryHalf: uint32(s.RotaryDim / 2), posDiv: s.PosDiv, scale: s.Scale}
	n, weights := s.Rows*s.Heads*s.HeadDim, s.ScoreFloats()
	kernel, together := qwen4SparseAttention1, 1
	if s.Rows >= 4 && s.Heads/s.KVHeads%4 == 0 {
		kernel, together = qwen4SparseAttention4, 4
	}
	return m.splitRows(scores, weights, s.Rows, func(first, rows int) error {
		p.first = uint32(first)
		return m.recordQwen4(qwen4Dispatch{kernel: kernel,
			args: []qwen4Arg{{q, n}, {inv, max(1, s.RotaryDim/2)}, {selected, s.Rows * s.Budget}, {scores, rows * weights}, {out, n},
				{table, tableStride}},
			slabs: slabs, slabRow: s.KVHeads * s.HeadDim, states: states, params: unsafe.Pointer(p), paramBytes: unsafe.Sizeof(*p),
			groupMemory: [2]int{qwen4SparseBytes}, width: s.Heads / together, height: rows, groupThreads: qwen4GroupThreads})
	})
}

// splitRows records consecutive parts of the rows that fit into the score
// buffer, which each part overwrites.
func (m decodeRecorder) splitRows(scores gpudecode.Buffer, perRow, rows int, record func(first, rows int) error) error {
	room := 0
	if b, ok := scores.(*DeviceBuffer); ok && b != nil {
		room = b.n / perRow
	}
	if room < 1 {
		return errors.New("metal: the block score buffer cannot hold one row")
	}
	for first := 0; first < rows; first += room {
		if first > 0 {
			if err := m.Barrier(); err != nil {
				return err
			}
		}
		if err := record(first, min(room, rows-first)); err != nil {
			return err
		}
	}
	return nil
}
