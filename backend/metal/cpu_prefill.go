//go:build cgo && darwin

package metal

/*
#include "metal_bridge.h"
*/
import "C"

import (
	"fmt"
	"runtime"
	"sync/atomic"
	"unsafe"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

// cpuPrefillRows is the smallest batch that the CPU shares.
const cpuPrefillRows = 512

// cpuPrefill lets the CPU compute the last quarter of the gate and up
// channels of wide gated FFNs while the GPU computes the others.
type cpuPrefill struct {
	spare chan [2]*DeviceBuffer // CPU results, reused between recorders
	run   func(cpuFFNJob) error
}

// cpuShare is the CPU's part of one command buffer. The jobs run in
// recording order. Each one waits for its input on the GPU's timeline
// and raises the same event when the GPU may read the result.
type cpuShare struct {
	pool    *cpuPrefill
	event   unsafe.Pointer
	outputs [2]*DeviceBuffer
	jobs    []cpuFFNJob
	ended   atomic.Bool // the command buffer has completed or failed
	done    chan struct{}
	err     error
}

type cpuFFNJob struct {
	x       *tensor.Tensor
	weights []gguf.QuantTensor
	outputs [][]float32
}

// NewCPUPrefill returns a function that prepares a decode recorder to share
// long dense prompt batches with the CPU's matrix units. Recorders prepared
// by the same function reuse its result buffers. It returns nil on devices
// without a measured benefit.
func (Backend) NewCPUPrefill() func(gpudecode.Recorder) {
	if runtime.GOARCH != "arm64" || DeviceName() != "Apple M2 Pro" {
		return nil
	}
	p := &cpuPrefill{spare: make(chan [2]*DeviceBuffer, 2), run: cpuFFNJob.run}
	return func(r gpudecode.Recorder) {
		if m, ok := r.(interface{ shareWithCPU(*cpuPrefill) }); ok {
			m.shareWithCPU(p)
		}
	}
}

func (m decodeRecorder) shareWithCPU(p *cpuPrefill) { m.r.cpu = p }

func (p *cpuPrefill) newShare() (*cpuShare, error) {
	s := &cpuShare{pool: p, event: C.mtl_shared_event_new()}
	if s.event == nil {
		return nil, fmt.Errorf("metal: no shared event for CPU prefill")
	}
	select {
	case s.outputs = <-p.spare:
	default:
	}
	return s, nil
}

// reserve makes room for n results per projection. Recorded commands keep
// the buffers they were given, so it cannot grow them after the first job.
func (s *cpuShare) reserve(n int) (bool, error) {
	if s.outputs[0] != nil && s.outputs[0].n >= n {
		return true, nil
	}
	if len(s.jobs) > 0 {
		return false, nil
	}
	for i, old := range s.outputs {
		if old != nil {
			old.Release()
			s.outputs[i] = nil
		}
	}
	for i := range s.outputs {
		b, err := newZeroDeviceBuffer(n, 4)
		if err != nil {
			return false, err
		}
		s.outputs[i] = b
	}
	return true, nil
}

func (b *DeviceBuffer) hostF32(n int) []float32 {
	return unsafe.Slice((*float32)(C.mtl_buffer_contents(b.handle)), n)
}

// lastRows returns the encoded weights of the last n output channels.
func (w *mappedDecodeWeight) lastRows(n int) gguf.QuantTensor {
	stride := w.k / 256 * 144 // Q4_K
	first := unsafe.Add(C.mtl_buffer_contents(w.handle), uintptr(w.offset)+uintptr(w.n-n)*uintptr(stride))
	return gguf.QuantTensor{Shape: []int{n, w.k}, GGType: w.qt, Data: unsafe.Slice((*byte)(first), n*stride)}
}

// sharedGatedFFNAdd records a gated FFN whose last gate and up channels
// come from the CPU. It reports false if the GPU should compute all of it.
func (r *Recorder) sharedGatedFFNAdd(x *DeviceBuffer, gate, up, down *mappedDecodeWeight, residual *DeviceBuffer, rows int) (bool, error) {
	if r.cpu == nil || rows < cpuPrefillRows || rows%32 != 0 || gate.qt != qtQ4_K || up.qt != qtQ4_K || gate.k%256 != 0 || gate.n%256 != 0 {
		return false, nil
	}
	if r.share == nil {
		s, err := r.cpu.newShare()
		if err != nil {
			return false, err
		}
		r.share = s
	}
	s, tail := r.share, gate.n/4
	if ok, err := s.reserve(rows * tail); err != nil || !ok {
		return false, err
	}
	rc := C.mtl_recorder_shared_gated_ffn(r.handle, x.handle, gate.handle, gate.offset, up.handle, up.offset,
		down.handle, down.offset, residual.handle, C.int(rows), C.int(gate.k), C.int(gate.n), C.int(tail),
		C.int(gate.qt), C.int(up.qt), C.int(down.qt), boolToCInt(r.batchWeightCache),
		s.outputs[0].handle, s.outputs[1].handle, s.event, C.uint64_t(s.ready(len(s.jobs))))
	if rc != 0 {
		return false, nil
	}
	s.jobs = append(s.jobs, cpuFFNJob{
		x:       tensor.WrapFloat32(tensor.Shape{rows, gate.k}, x.hostF32(rows*gate.k)),
		weights: []gguf.QuantTensor{gate.lastRows(tail), up.lastRows(tail)},
		outputs: [][]float32{s.outputs[0].hostF32(rows * tail), s.outputs[1].hostF32(rows * tail)},
	})
	return true, nil
}

// ready is the event value at which the input of a job is complete. The
// next value announces its results.
func (s *cpuShare) ready(job int) uint64 { return uint64(2*job + 1) }

// startShare runs the CPU's jobs for the command buffer about to be committed.
func (r *Recorder) startShare() {
	s := r.share
	if s == nil || s.done != nil {
		return
	}
	s.done = make(chan struct{})
	go func() {
		defer close(s.done)
		for i, job := range s.jobs {
			for C.mtl_shared_event_wait(s.event, C.uint64_t(s.ready(i)), 100) == 0 {
				// A failed command buffer never signals.
				if s.ended.Load() {
					return
				}
			}
			if err := s.pool.run(job); err != nil && s.err == nil {
				s.err = err
			}
			C.mtl_shared_event_signal(s.event, C.uint64_t(s.ready(i)+1))
		}
	}()
}

func (j cpuFFNJob) run() error {
	if gguf.QMatMulF32GroupInto(j.outputs, j.x, j.weights) {
		return nil
	}
	// Half operands can overflow. The slower product keeps full precision.
	for i, w := range j.weights {
		y, err := gguf.QMatMul(j.x, w.Data, gguf.QuantType(w.GGType), w.Shape[0], w.Shape[1])
		if err != nil {
			return fmt.Errorf("metal: CPU part of a prompt batch: %w", err)
		}
		copy(j.outputs[i], y.Contiguous().Storage().F32())
	}
	return nil
}

// finishShare joins the CPU after the command buffer has ended.
func (r *Recorder) finishShare() error {
	s := r.share
	if s == nil || s.done == nil {
		return nil
	}
	s.ended.Store(true)
	<-s.done
	return s.err
}

func (r *Recorder) freeShare() {
	s := r.share
	if s == nil {
		return
	}
	r.share = nil
	if s.done != nil {
		if !s.ended.Load() {
			C.mtl_recorder_wait(r.handle)
			s.ended.Store(true)
		}
		<-s.done
	}
	C.mtl_shared_event_free(s.event)
	if s.outputs[1] == nil {
		return
	}
	select {
	case s.pool.spare <- s.outputs:
	default:
		s.outputs[0].Release()
		s.outputs[1].Release()
	}
}
