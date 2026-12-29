//go:build darwin && cgo

package metal

/*
#include "metal_bridge.h"
*/
import "C"

import (
	"fmt"
	"math"
	"runtime"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
)

var _ gpudecode.MetalFactory = Backend{}

// NewDecodeBuffer uploads one float32 buffer for a resident decode session.
func (Backend) NewDecodeBuffer(data []float32) (gpudecode.Buffer, error) {
	b, err := NewDeviceBufferF32(data)
	if err != nil {
		return nil, err
	}
	return b, nil
}

// NewDecodeF16KVBuffer allocates zeroed half-precision cache storage.
func (Backend) NewDecodeF16KVBuffer(n int) (gpudecode.Buffer, error) {
	b, err := NewDeviceBufferF16Zeros(n)
	if err != nil {
		return nil, err
	}
	return b, nil
}

// SupportsF32Q8Prefill reports whether large Q8_0 prompt projections can use FP32 tiles.
func (Backend) SupportsF32Q8Prefill() bool { return C.mtl_q8_prefill_f32_available() != 0 }

// SupportsWideMLAPrefill reports support for the larger M2 Pro score tile.
func (Backend) SupportsWideMLAPrefill() bool { return DeviceName() == "Apple M2 Pro" }

// NewDecodeF32Zeros allocates float32 scratch without staging zeros on the Go heap.
func (Backend) NewDecodeF32Zeros(n int) (gpudecode.Buffer, error) {
	b, err := newZeroDeviceBuffer(n, 4)
	if err != nil {
		return nil, err
	}
	return b, nil
}

// NewDecodeRecorder creates a one-shot recorder with an independently owned command buffer.
func (Backend) NewDecodeRecorder() (gpudecode.Recorder, error) {
	r, err := NewRecorder()
	if err != nil {
		return nil, err
	}
	return decodeRecorder{r}, nil
}

// NewDecodeRecorderPool returns the recorder factory for one serially driven decoder.
func (Backend) NewDecodeRecorderPool() func(concurrent bool) (gpudecode.Recorder, error) {
	return new(decodeRecorderPool).acquire
}

// SupportsPackedSwiGLU reports whether the decoder can combine gate and up projections.
func (Backend) SupportsPackedSwiGLU() bool { return SupportsPackedSwiGLU() }

// NewDecodeProfilingRecorder fills dst after completion of the recorded work.
func (Backend) NewDecodeProfilingRecorder(maxEvents int, dst *backend.RecorderProfile) (gpudecode.Recorder, error) {
	if dst == nil {
		return nil, fmt.Errorf("metal: nil decode profile destination")
	}
	r, err := NewProfilingRecorder(maxEvents)
	if err != nil {
		return nil, err
	}
	return profileDecodeRecorder{decodeRecorder{r}, dst}, nil
}

type decodeRecorder struct{ r *Recorder }

func (d decodeRecorder) DisableExpandedWeightCache() {
	d.r.noWeightCache = true
}

// UseRowWeightCache keeps Q4_0 expansions in their original row order.
// Packed gate/up projections need the default transposed cache instead.
func (d decodeRecorder) UseRowWeightCache() { d.r.rowWeightCache = true }

// UseFloat32ShortProjections keeps the small projection reductions in float32.
func (d decodeRecorder) UseFloat32ShortProjections() {
	d.r.fullPrecisionShort = true
}

// SetBatchWeightCache selects scratch or cached expansions for batch projections.
func (d decodeRecorder) SetBatchWeightCache(enabled bool) {
	d.r.noWeightCache = true
	d.r.batchWeightCache = enabled
}

// pooledDecodeRecorder keeps the two Go recorder wrappers used by Decoder's current/next command-buffer
// overlap resident. Metal command buffers remain one-shot; only their allocation-free Go shells
// alternate. Decoder is not safe for concurrent use, so this deliberately tiny pool needs no lock.
type pooledDecodeRecorder struct {
	decodeRecorder
	pool   *decodeRecorderPool
	active bool
}

type decodeRecorderPool struct {
	spare [2]*pooledDecodeRecorder
	n     int
}

func (p *decodeRecorderPool) acquire(concurrent bool) (gpudecode.Recorder, error) {
	var m *pooledDecodeRecorder
	if p.n != 0 {
		p.n--
		m, p.spare[p.n] = p.spare[p.n], nil
		var err error
		if concurrent {
			err = m.r.ResetConcurrent()
		} else {
			err = m.r.Reset()
		}
		if err != nil {
			p.release(m)
			return nil, err
		}
	} else {
		var r *Recorder
		var err error
		if concurrent {
			r, err = NewConcurrentRecorder()
		} else {
			r, err = NewRecorder()
		}
		if err != nil {
			return nil, err
		}
		m = &pooledDecodeRecorder{decodeRecorder: decodeRecorder{r: r}, pool: p}
	}
	m.active = true
	return m, nil
}

func (p *decodeRecorderPool) release(m *pooledDecodeRecorder) {
	if p.n == len(p.spare) {
		return
	}
	p.spare[p.n] = m
	p.n++
}

func (m *pooledDecodeRecorder) Free() {
	if !m.active {
		return
	}
	m.r.Free()
	m.active = false
	m.pool.release(m)
}

// FlushForHost completes the producer before a host operation and
// reopens the same wrapper without returning it to its recorder pool.
func (m decodeRecorder) FlushForHost() error {
	if err := m.r.Finish(); err != nil {
		return err
	}
	concurrent := m.r.concurrent
	m.r.Free()
	return m.r.reset(concurrent)
}

func (m decodeRecorder) Barrier() error { return m.r.Barrier() }

// profileDecodeRecorder captures a completed profile before the decoder
// frees the recorder. Embedding keeps the production operation set.
type profileDecodeRecorder struct {
	decodeRecorder
	profile *backend.RecorderProfile
}

func (m decodeRecorder) QKHeadNorm(q, k, qGain, kGain gpudecode.Buffer, seq, strideQ, strideK, offsetK, headsQ, headsK, dim int, qEps, kEps float32) error {
	return m.r.QKHeadNorm(decodeBuffer(q), decodeBuffer(k), decodeBuffer(qGain), decodeBuffer(kGain), seq,
		strideQ, strideK, offsetK, headsQ, headsK, dim, qEps, kEps)
}

func (m decodeRecorder) GatedQKHeadNorm(qg, q, k, qGain, kGain gpudecode.Buffer, rows, headsQ, headsK, dim int, qEps, kEps float32) error {
	return m.r.qkHeadNorm(decodeBuffer(qg), decodeBuffer(q), decodeBuffer(k), decodeBuffer(qGain), decodeBuffer(kGain), rows, headsQ*dim, headsK*dim, 0, headsQ, headsK, dim, qEps, kEps)
}

func (m decodeRecorder) RMSNorm(x, g, o gpudecode.Buffer, rows, dim int, eps float32) error {
	return m.r.RMSNorm(decodeBuffer(x), decodeBuffer(g), decodeBuffer(o), rows, dim, eps)
}

func (m decodeRecorder) RMSNormRows(x, g, o gpudecode.Buffer, rows, dim, stride int, eps float32) error {
	return m.r.rmsNormRows(decodeBuffer(x), decodeBuffer(g), decodeBuffer(o), rows, dim, stride, eps)
}

func (m decodeRecorder) RMSNormProjection(x, gain gpudecode.Buffer, w gpudecode.Weight, norm, out gpudecode.Buffer, eps float32) (bool, error) {
	return m.r.RMSNormProjection(decodeBuffer(x), decodeBuffer(gain), w, decodeBuffer(norm), decodeBuffer(out), eps)
}

func (m decodeRecorder) RMSNormMatVec(x, gain, weights, norm, out gpudecode.Buffer, k, n int, eps float32) (bool, error) {
	return m.r.RMSNormMatVec(decodeBuffer(x), decodeBuffer(gain), decodeBuffer(weights), decodeBuffer(norm), decodeBuffer(out), k, n, eps)
}

// ResidualRMSNorm updates residual rows and writes their normalized values.
func (m decodeRecorder) ResidualRMSNorm(residual, update, gain, out gpudecode.Buffer, rows, dim int, eps float32) (bool, error) {
	return m.r.ResidualRMSNorm(decodeBuffer(residual), decodeBuffer(update), decodeBuffer(gain), decodeBuffer(out), rows, dim, eps)
}

func (m decodeRecorder) LayerNorm(x, g, bb, o gpudecode.Buffer, rows, dim int, eps float32) error {
	return m.r.LayerNorm(decodeBuffer(x), decodeBuffer(g), decodeBuffer(bb), decodeBuffer(o), rows, dim, eps)
}
func (m decodeRecorder) AddBias(x, bb, o gpudecode.Buffer, rows, n int) error {
	return m.r.AddBias(decodeBuffer(x), decodeBuffer(bb), decodeBuffer(o), rows, n)
}
func (m decodeRecorder) BiasGELUTanh(x, bb, o gpudecode.Buffer, rows, n int) error {
	return m.r.biasGELU(decodeBuffer(x), decodeBuffer(bb), decodeBuffer(o), rows, n, true)
}
func (m decodeRecorder) BiasGELU(x, bb, o gpudecode.Buffer, rows, n int) error {
	return m.r.BiasGELU(decodeBuffer(x), decodeBuffer(bb), decodeBuffer(o), rows, n)
}
func (m decodeRecorder) MatMul(a, b, c gpudecode.Buffer, mm, k, n int) error {
	return m.r.MatMul(decodeBuffer(a), decodeBuffer(b), decodeBuffer(c), mm, k, n)
}
func (m decodeRecorder) MatMulAcc(a, b, c gpudecode.Buffer, mm, k, n int) error {
	return m.r.MatMulAcc(decodeBuffer(a), decodeBuffer(b), decodeBuffer(c), mm, k, n)
}
func (m decodeRecorder) MatMulAccStridedB(a, b, c gpudecode.Buffer, rows, k, n, stride, offset int) error {
	return m.r.matmulRec(decodeBuffer(a), decodeBuffer(b), decodeBuffer(c), rows, k, n, stride, offset, 1)
}
func (m decodeRecorder) MaskedF32Projection(input gpudecode.Buffer, weight gpudecode.Weight, mask, out gpudecode.Buffer, rows int) (bool, error) {
	return m.r.maskedF32Projection(decodeBuffer(input), weight, decodeBuffer(mask), decodeBuffer(out), rows)
}
func (m decodeRecorder) F32QKVBands(x, w, q, k, v gpudecode.Buffer, rows, dim int) error {
	stride := 3 * dim
	for _, err := range [...]error{
		m.r.MatMulStridedB(decodeBuffer(x), decodeBuffer(w), decodeBuffer(q), rows, dim, dim, stride, 0),
		m.r.MatMulStridedB(decodeBuffer(x), decodeBuffer(w), decodeBuffer(k), rows, dim, dim, stride, dim),
		m.r.MatMulStridedB(decodeBuffer(x), decodeBuffer(w), decodeBuffer(v), rows, dim, dim, stride, 2*dim),
	} {
		if err != nil {
			return err
		}
	}
	return nil
}
func (m decodeRecorder) RoPE(q, inv, o gpudecode.Buffer, seq, width, heads, hd, half, pos int, posDiv float32) error {
	return m.r.RoPE(decodeBuffer(q), decodeBuffer(inv), decodeBuffer(o), seq, width, heads, hd, half, pos, posDiv)
}
func (m decodeRecorder) RoPEAt(q, inv, o gpudecode.Buffer, off, seq, width, heads, hd, half, pos int, posDiv float32) error {
	return m.r.RoPEAt(decodeBuffer(q), decodeBuffer(inv), decodeBuffer(o), off, seq, width, heads, hd, half, pos, posDiv)
}
func (m decodeRecorder) RoPEInterleavedQK(q, k, inv gpudecode.Buffer, start, rows, heads, kvHeads, dk, pos int, posDiv float32) error {
	return m.r.ropeInterleavedQK(decodeBuffer(q), decodeBuffer(k), decodeBuffer(inv), start, rows, heads, kvHeads, dk, pos, posDiv)
}
func (m decodeRecorder) RoPEPair(qkv, inv gpudecode.Buffer, seq, stride, headsQ, offQ, headsK, offK, hd, half, pos int, posDiv float32) error {
	return m.r.RoPEPair(decodeBuffer(qkv), decodeBuffer(inv), seq, stride, headsQ, offQ, headsK, offK, hd, half, pos, posDiv)
}
func (m decodeRecorder) RotaryPair(q, k, inv gpudecode.Buffer, seq, qStride, kStride, headsQ, offQ, headsK, offK, headDim, rotaryDim, pos int, posDiv, gain float32) error {
	return m.r.recordRotaryPair(decodeBuffer(q), decodeBuffer(k), decodeBuffer(inv), seq, qStride, kStride,
		headsQ, offQ, headsK, offK, headDim, rotaryDim/2, pos, posDiv, gain)
}
func (m decodeRecorder) RoPEPairSplitF32KV(qkv, inv, q, k, v gpudecode.Buffer,
	seq, stride, headsQ, offQ, headsK, offK, hd, half, vOff, vDim, pos, cacheOff int, posDiv float32,
) error {
	return m.r.RoPEPairSplitF32KV(decodeBuffer(qkv), decodeBuffer(inv), decodeBuffer(q), decodeBuffer(k), decodeBuffer(v),
		seq, stride, headsQ, offQ, headsK, offK, hd, half, vOff, vDim, pos, cacheOff, posDiv)
}
func (m decodeRecorder) RoPEPairSplitF16KV(qkv, inv, q, k, v, kCache, vCache gpudecode.Buffer,
	seq, stride, headsQ, offQ, headsK, offK, hd, half, vOff, vDim, pos, cacheOff int, posDiv float32,
) error {
	return m.r.RoPEPairSplitF16KV(decodeBuffer(qkv), decodeBuffer(inv), decodeBuffer(q), decodeBuffer(k), decodeBuffer(v), decodeBuffer(kCache), decodeBuffer(vCache),
		seq, stride, headsQ, offQ, headsK, offK, hd, half, vOff, vDim, pos, cacheOff, posDiv)
}
func (m decodeRecorder) Blit(src gpudecode.Buffer, srcOff int, dst gpudecode.Buffer, dstOff, n int) error {
	return m.r.Blit(decodeBuffer(src), srcOff, decodeBuffer(dst), dstOff, n)
}
func (m decodeRecorder) Copy2D(src gpudecode.Buffer, srcOff, srcStride int, dst gpudecode.Buffer, dstOff, dstStride, rows, rowFloats int) error {
	return m.r.Copy2D(decodeBuffer(src), srcOff, srcStride, decodeBuffer(dst), dstOff, dstStride, rows, rowFloats)
}
func (m decodeRecorder) Copy2DF32ToF16(src gpudecode.Buffer, srcOff, srcStride int, dst gpudecode.Buffer, dstOff, dstStride, rows, width int) error {
	return m.r.Copy2DF32ToF16(decodeBuffer(src), srcOff, srcStride, decodeBuffer(dst), dstOff, dstStride, rows, width)
}
func (m decodeRecorder) Copy2DF32ToF16Pair(
	kSrc gpudecode.Buffer, kSrcOff, kSrcStride int,
	vSrc gpudecode.Buffer, vSrcOff, vSrcStride int,
	kDst gpudecode.Buffer, kDstOff, kDstStride int,
	vDst gpudecode.Buffer, vDstOff, vDstStride int,
	rows, rowFloats int,
) error {
	return m.r.Copy2DF32ToF16Pair(
		decodeBuffer(kSrc), kSrcOff, kSrcStride,
		decodeBuffer(vSrc), vSrcOff, vSrcStride,
		decodeBuffer(kDst), kDstOff, kDstStride,
		decodeBuffer(vDst), vDstOff, vDstStride,
		rows, rowFloats,
	)
}

// MappedQKVAppend records interleaved K-quant QKV projection and the F16 cache append.
func (m decodeRecorder) MappedQKVAppend(x gpudecode.Buffer, q, k, v gpudecode.Weight,
	query, inv, kc, vc gpudecode.Buffer, dk, pos, cacheOffset int, posDiv float32,
) (bool, error) {
	weights := [3]*mappedDecodeWeight{}
	for i, w := range [3]gpudecode.Weight{q, k, v} {
		mapped, ok := w.(*mappedDecodeWeight)
		if !ok || mapped == nil || (mapped.qt != qtQ4_K && mapped.qt != qtQ6_K) {
			return false, nil
		}
		weights[i] = mapped
	}
	wq, wk, wv := weights[0], weights[1], weights[2]
	if wq.k != wk.k || wq.k != wv.k || wk.n != wv.n || wq.n > math.MaxInt32-2*wk.n {
		return false, nil
	}
	r := m.r
	qb, ib, kb, vb := decodeBuffer(query), decodeBuffer(inv), decodeBuffer(kc), decodeBuffer(vc)
	xb := decodeBuffer(x)
	if r == nil || r.handle == nil || wq.handle == nil || wk.handle == nil || wv.handle == nil ||
		!compactKVHead(dk) || wq.n%dk != 0 || wk.n%dk != 0 || pos < 0 || pos > math.MaxInt32 ||
		cacheOffset < 0 || cacheOffset > math.MaxInt32-wk.n || posDiv == 0 {
		return false, fmt.Errorf("metal: invalid mapped QKV cache geometry")
	}
	for i, b := range [...]*DeviceBuffer{xb, qb, ib, kb, vb} {
		bytes, elements := 4, [...]int{wq.k, wq.n, dk / 2, cacheOffset + wk.n, cacheOffset + wk.n}[i]
		if i >= 3 {
			bytes = 2
		}
		if b == nil || b.handle == nil || int(b.bytes) != bytes || b.n < elements {
			return false, fmt.Errorf("metal: invalid mapped QKV cache buffer %d", i)
		}
	}

	barrier := r.takeBarrier()
	rc := C.mtl_recorder_mapped_qkv_append(r.handle, xb.handle,
		wq.handle, wq.offset, wk.handle, wk.offset, wv.handle, wv.offset, qb.handle, ib.handle, kb.handle, vb.handle,
		C.int(wq.k), C.int(wq.n), C.int(wk.n), C.int(dk), C.int(wq.qt), C.int(wk.qt), C.int(wv.qt),
		C.int(pos), C.int(cacheOffset), C.float(posDiv), barrier)
	runtime.KeepAlive(weights)
	if rc == 1 {
		r.pendingBarrier = barrier != 0
		return false, nil
	}
	if rc != 0 {
		return false, fmt.Errorf("metal: mapped QKV append failed (%d)", int(rc))
	}
	return true, nil
}

func (m decodeRecorder) RoPEF16KVAppend(q, k, v, inv, kCache, vCache gpudecode.Buffer,
	headsQ, headsK, hd, half, pos, cacheOff int, posDiv float32, interleaved bool,
) error {
	return m.r.RoPEF16KVAppend(
		decodeBuffer(q), decodeBuffer(k), decodeBuffer(v), decodeBuffer(inv), decodeBuffer(kCache), decodeBuffer(vCache),
		headsQ, headsK, hd, half, pos, cacheOff, posDiv, interleaved,
	)
}
func (m decodeRecorder) RoPEPairF16KVAppend(qkv, inv, kCache, vCache gpudecode.Buffer,
	stride, headsQ, offQ, headsK, offK, hd, half, vOff, vDim, pos, cacheOff int, posDiv float32,
) error {
	return m.r.RoPEPairF16KVAppend(
		decodeBuffer(qkv), decodeBuffer(inv), decodeBuffer(kCache), decodeBuffer(vCache),
		stride, headsQ, offQ, headsK, offK, hd, half, vOff, vDim, pos, cacheOff, posDiv,
	)
}

// MHASymmetric attends to at most radius keys on each side of the query.
// A zero radius selects global bidirectional attention.
func (m decodeRecorder) MHASymmetric(q, k, v, o gpudecode.Buffer, rows, heads, kvHeads, dim, radius int, scale float32) error {
	return m.r.mhaRect(decodeBuffer(q), decodeBuffer(k), decodeBuffer(v), decodeBuffer(o), rows, rows, heads, kvHeads, dim, dim, 0, 0, radius, scale, true, false, nil)
}

// MHASequence records bidirectional attention on one sequence in a packed batch.
func (m decodeRecorder) MHASequence(q, k, v, o gpudecode.Buffer, offset, rows, heads, dim int, scale float32) error {
	return m.r.mhaWithOffsets(decodeBuffer(q), decodeBuffer(k), decodeBuffer(v), decodeBuffer(o),
		offset, offset, offset, rows, rows, heads*dim, heads, heads, dim, 0, 0, scale)
}

func (m decodeRecorder) MHA(q, k, v, o gpudecode.Buffer, sq, sk, dm, heads, kvHeads, dk, causal, window int, scale float32) error {
	return m.r.MHA(decodeBuffer(q), decodeBuffer(k), decodeBuffer(v), decodeBuffer(o), sq, sk, dm, heads, kvHeads, dk, causal, window, scale)
}
func (m decodeRecorder) FastCachedAttentionF16KV(q, k, v, out gpudecode.Buffer, queries, keys, heads, kvHeads, dk int, scale float32) error {
	return m.r.FastCachedAttentionF16KV(decodeBuffer(q), decodeBuffer(k), decodeBuffer(v), decodeBuffer(out), queries, keys, heads, kvHeads, dk, scale)
}
func (m decodeRecorder) PrepareMLACache(q, compressed, kv, inv, kCache, vCache gpudecode.Buffer,
	rows, heads, nope, rope, value, rank, pos int, posDiv float32,
) error {
	return m.r.prepareMLACache(decodeBuffer(q), decodeBuffer(compressed), decodeBuffer(kv),
		decodeBuffer(inv), decodeBuffer(kCache), decodeBuffer(vCache), rows, heads, nope, rope, value, rank, pos, posDiv)
}
func (m decodeRecorder) PrepareMLALatents(q, compressed, latent, weights, inv, queries, cache gpudecode.Buffer,
	rows, heads, nope, rope, rank, pos int, posDiv float32,
) error {
	return m.r.prepareMLALatents(decodeBuffer(q), decodeBuffer(compressed), decodeBuffer(latent), decodeBuffer(weights),
		decodeBuffer(inv), decodeBuffer(queries), decodeBuffer(cache), rows, heads, nope, rope, rank, pos, posDiv)
}

func (m decodeRecorder) AttendMLALatents(queries, cache, out gpudecode.Buffer, sq, sk, heads, rank, rope int, scale float32) error {
	return m.AttendMLALatentsWithOptions(queries, cache, out, sq, sk, heads, rank, rope, scale, false, nil)
}

func (m decodeRecorder) AttendMLALatentsWithOptions(queries, cache, out gpudecode.Buffer, sq, sk, heads, rank, rope int, scale float32, fast bool, scores gpudecode.Buffer) error {
	var workspace *DeviceBuffer
	if scores != nil {
		workspace = decodeBuffer(scores)
	}
	shared := decodeBuffer(cache)
	return m.r.mhaRect(decodeBuffer(queries), shared, shared, decodeBuffer(out), sq, sk, heads, 1,
		rank+rope, rank, rank+rope, 1, 0, scale, false, fast, workspace)
}

func (m decodeRecorder) ProjectMLALatents(latent, weights, out gpudecode.Buffer, rows, heads, rank, width int) error {
	return m.r.projectMLALatents(decodeBuffer(latent), decodeBuffer(weights), decodeBuffer(out), rows, heads, rank, width)
}

func (m decodeRecorder) MHARect(q, k, v, out gpudecode.Buffer, sq, sk, heads, kvHeads, dqk, dv, causal, window int, scale float32) error {
	return m.r.MHARect(decodeBuffer(q), decodeBuffer(k), decodeBuffer(v), decodeBuffer(out), sq, sk, heads, kvHeads, dqk, dv, causal, window, scale)
}
func (m decodeRecorder) FastMHARect(q, k, v, out gpudecode.Buffer, sq, sk, heads, kvHeads, dqk, dv, causal, window int, scale float32) error {
	return m.r.FastMHARect(decodeBuffer(q), decodeBuffer(k), decodeBuffer(v), decodeBuffer(out), sq, sk, heads, kvHeads, dqk, dv, causal, window, scale)
}
func (m decodeRecorder) MHAF16KV(q, k, v, o gpudecode.Buffer, sq, sk, dm, heads, kvHeads, dk, causal, window int, scale float32) error {
	return m.r.MHAF16KV(decodeBuffer(q), decodeBuffer(k), decodeBuffer(v), decodeBuffer(o), sq, sk, dm, heads, kvHeads, dk, causal, window, scale)
}

func (m decodeRecorder) MHAF16KVSlot(q, k, v, out gpudecode.Buffer, row, kvOff, sq, sk, heads, kvHeads, dk int, scale float32) error {
	off := row * heads * dk
	return m.r.mhaF16KV(decodeBuffer(q), decodeBuffer(k), decodeBuffer(v), decodeBuffer(out),
		off, kvOff, off, sq, sk, heads*dk, heads, kvHeads, dk, 1, 0, scale, false)
}

func (m decodeRecorder) RecordBatchedAttentionF16KV(q, k, v, inv, kc, vc, out gpudecode.Buffer, states []uint32,
	heads, kvHeads, dk, rotaryDim, qStride, kvStride, kOff, vOff, window int, posDiv, scale, rotaryGain float32, interleaved, tiledPrefill bool) error {
	return m.r.recordBatchedAttentionF16KV(decodeBuffer(q), decodeBuffer(k), decodeBuffer(v), decodeBuffer(inv),
		decodeBuffer(kc), decodeBuffer(vc), decodeBuffer(out), states, heads, kvHeads, dk, rotaryDim, qStride, kvStride, kOff, vOff, window, posDiv, scale, rotaryGain, interleaved, tiledPrefill)
}
func (m decodeRecorder) Unary(x, o gpudecode.Buffer, op int) error {
	if op == gpudecode.UnarySigmoid {
		op = unarySigmoid
	}
	return m.r.Unary(decodeBuffer(x), decodeBuffer(o), op)
}
func (m decodeRecorder) Binary(a, b, o gpudecode.Buffer, op int) error {
	return m.r.Binary(decodeBuffer(a), decodeBuffer(b), decodeBuffer(o), op)
}
func (m decodeRecorder) BinaryN(a, b, o gpudecode.Buffer, op, n int) error {
	return m.r.BinaryN(decodeBuffer(a), decodeBuffer(b), decodeBuffer(o), op, n)
}
func (m decodeRecorder) GatedFFNAdd(x gpudecode.Buffer, gu, down gpudecode.Weight, residual gpudecode.Buffer, rows int) (bool, error) {
	g, ok := gu.(*ResidentQWeight)
	if !ok {
		return false, nil
	}
	d, ok := down.(*ResidentQWeight)
	if !ok {
		return false, nil
	}
	return m.r.GatedFFNAdd(decodeBuffer(x), g, d, decodeBuffer(residual), rows)
}

// MappedGatedFFNAdd combines three mapped SwiGLU projections while retaining
// their intermediates in half precision.
func (m decodeRecorder) MappedGatedFFNAdd(x gpudecode.Buffer, gate, up, down gpudecode.Weight, residual gpudecode.Buffer, rows int) (bool, error) {
	g, gateMapped := gate.(*mappedDecodeWeight)
	u, upMapped := up.(*mappedDecodeWeight)
	d, downMapped := down.(*mappedDecodeWeight)
	if !gateMapped || !upMapped || !downMapped {
		return false, nil
	}
	return m.r.mappedGatedFFNAdd(decodeBuffer(x), g, u, d, decodeBuffer(residual), rows)
}

func (m decodeRecorder) SwiGLUHalves(gu, out gpudecode.Buffer, rows, hidden int) error {
	return m.r.SwiGLUHalves(decodeBuffer(gu), decodeBuffer(out), rows, hidden)
}
func (m decodeRecorder) QMatMulResident(x gpudecode.Buffer, w gpudecode.Weight, o gpudecode.Buffer, mm int) error {
	return m.r.QMatMulResident(decodeBuffer(x), w, decodeBuffer(o), mm)
}

// QMatMulResidentFloat32 keeps quantized attention projections out of the half prefill paths.
func (m decodeRecorder) QMatMulResidentFloat32(x gpudecode.Buffer, w gpudecode.Weight, o gpudecode.Buffer, mm int) error {
	return m.r.recordResidentProjection(decodeBuffer(x), w, decodeBuffer(o), mm, false, false)
}

func (m decodeRecorder) QMatMulResidentAcc(x gpudecode.Buffer, w gpudecode.Weight, o gpudecode.Buffer, mm int) error {
	return m.r.recordResidentProjection(decodeBuffer(x), w, decodeBuffer(o), mm, true, true)
}
func (m decodeRecorder) Commit() error { return m.r.Commit() }
func (m decodeRecorder) Wait() error   { return m.r.Wait() }
func (m decodeRecorder) Finish() error { return m.r.Finish() }
func (m decodeRecorder) Free()         { m.r.Free() }

func (m profileDecodeRecorder) Finish() error {
	if err := m.r.Finish(); err != nil {
		return err
	}
	p, err := m.r.Profile()
	if err == nil {
		*m.profile = p
	}
	return err
}

func (m profileDecodeRecorder) Wait() error {
	if err := m.r.Wait(); err != nil {
		return err
	}
	p, err := m.r.Profile()
	if err == nil {
		*m.profile = p
	}
	return err
}

func decodeBuffer(b gpudecode.Buffer) *DeviceBuffer { return b.(*DeviceBuffer) }

// DecodeWeightRows returns rows [first, first+n) of an uploaded weight
// without copying them. The result borrows the weight's buffer, so it must
// not be used after the weight is closed, and closing it frees nothing.
func (Backend) DecodeWeightRows(weight gpudecode.Weight, first, n int) (gpudecode.Weight, error) {
	w, ok := weight.(*ResidentQWeight)
	if !ok || w == nil || w.handle == nil || first < 0 || n <= 0 || first > w.n-n {
		return nil, backend.ErrQuantUnsupported
	}
	rowBytes, _, ok := residentRowBytes(w.qt, w.k)
	offset := int(w.offset) + first*rowBytes
	if !ok || offset%16 != 0 {
		return nil, backend.ErrQuantUnsupported
	}
	return &ResidentQWeight{handle: w.handle, offset: C.size_t(offset), mapped: w.mapped, view: true, n: n, k: w.k, qt: w.qt}, nil
}

// ShortPromptSampleRows reports the measured limit for including the
// sampling row in a dense Qwen3.5 prompt or suffix with this gate projection.
func (w *ResidentQWeight) ShortPromptSampleRows() int {
	if w.qt == qtMLX4 && w.k == 4096 && w.n == 12288 && DeviceName() == "Apple M2 Pro" {
		return 64
	}
	return 0
}

// UploadDecodeWeight uploads the recorder-compatible representation of a quantized matrix.
func (Backend) UploadDecodeWeight(weight []byte, qt uint32, n, k int) (gpudecode.Weight, error) {
	if qt == qtF32 || qt == qtF16 || qt == qtBF16 {
		resident, err := uploadResident(weight, qt, n, k)
		if err != nil {
			return nil, err
		}
		return resident, nil
	}
	if qt == 3 { // GGUF Q4_1: recorder-only residency; host QuantLinear stays on faster ARM64.
		return UploadQWeightQ4_1(weight, n, k)
	}
	if qt == 16 { // GGUF IQ2_XXS: exact eight-value grids, recorder-only after the M2 host-route gate.
		return UploadQWeightIQ2_XXS(weight, n, k)
	}
	if qt == 17 { // GGUF IQ2_XS: exact 9-bit grid blocks, recorder-only after the M2 host-route gate.
		return UploadQWeightIQ2_XS(weight, n, k)
	}
	if qt == 18 { // GGUF IQ3_XXS: exact grid blocks, recorder-only after the M2 host-route gate.
		return UploadQWeightIQ3_XXS(weight, n, k)
	}
	if qt == 19 { // GGUF IQ1_S: shared exact packed ternary grid, recorder-only on M2.
		return UploadQWeightIQ1_S(weight, n, k)
	}
	if qt == 20 { // GGUF IQ4_NL: same recorder-only boundary after the M2 host-route gate.
		return UploadQWeightIQ4_NL(weight, n, k)
	}
	if qt == 21 { // GGUF IQ3_S: exact 9-bit grid blocks, recorder-only after the M2 host-route gate.
		return UploadQWeightIQ3_S(weight, n, k)
	}
	if qt == 22 { // GGUF IQ2_S: exact packed 10-bit grid blocks, recorder-only after the M2 host-route gate.
		return UploadQWeightIQ2_S(weight, n, k)
	}
	if qt == 23 { // GGUF IQ4_XS: exact 256-value nonlinear super-blocks, recorder-only on M2.
		return UploadQWeightIQ4_XS(weight, n, k)
	}
	if qt == 29 { // GGUF IQ1_M: split-f16 ternary blocks, recorder-only on M2.
		return UploadQWeightIQ1_M(weight, n, k)
	}
	if qt == 34 { // GGUF TQ1_0: base-243 ternary blocks, recorder-only on M2.
		return UploadQWeightTQ1_0(weight, n, k)
	}
	if qt == 35 { // GGUF TQ2_0: two-bit ternary blocks, recorder-only on M2.
		return UploadQWeightTQ2_0(weight, n, k)
	}
	if qt == 39 { // GGUF MXFP4: OCP E8M0/E2M1 blocks, recorder-only on M2.
		return UploadQWeightMXFP4(weight, n, k)
	}
	if qt == 41 { // GGUF Q1_0: packed binary blocks, recorder-only on M2.
		return UploadQWeightQ1_0(weight, n, k)
	}
	rw, err := Backend{}.UploadQuant(weight, qt, n, k)
	if err != nil {
		return nil, err
	}
	return rw.(*ResidentQWeight), nil
}

// GroupDecodeWeights groups three compatible QKV projections for one prefill dispatch.
func (Backend) GroupDecodeWeights(weights []gpudecode.Weight) (gpudecode.Weight, error) {
	group, err := NewResidentQGroup(weights...)
	if err != nil {
		return nil, err
	}
	return group, nil
}

// PrepareGatedDelta128 records the Gated DeltaNet input stage for tokens rows:
// causal convolution over history and qkv, SiLU, query/key normalization and
// the decay and beta gates. See [GatedDeltaPreparation128] for the layouts.
func (m decodeRecorder) PrepareGatedDelta128(qkv, betaAlpha, filters, history, timeBias, rate, q, k, v, decay, beta gpudecode.Buffer, tokens, keyHeads, valueHeads, taps, qkvStride int) error {
	return m.prepareGatedDelta(qkv, betaAlpha, filters, history, timeBias, rate, q, k, v, decay, beta,
		tokens, keyHeads, valueHeads, taps, qkvStride, nil, nil, 0, 0)
}

func (m decodeRecorder) PrepareBatchedGatedDelta128(qkv, betaAlpha, filters, history, timeBias, rate, q, k, v, decay, beta gpudecode.Buffer,
	tokens, keyHeads, valueHeads, taps, qkvStride int, states []uint32) error {
	return m.prepareGatedDelta(qkv, betaAlpha, filters, history, timeBias, rate, q, k, v, decay, beta,
		tokens, keyHeads, valueHeads, taps, qkvStride, states, nil, 0, 0)
}

func (m decodeRecorder) GatedDeltaHistory(qkv, history gpudecode.Buffer, keep, width, stride int, spans [][4]uint32) error {
	return m.r.gatedDeltaHistory(decodeBuffer(qkv), decodeBuffer(history), keep, width, stride, spans)
}

func (m decodeRecorder) PrepareGatedDeltaSlot128(qkv, betaAlpha, filters, history, timeBias, rate, q, k, v, decay, beta gpudecode.Buffer,
	tokens, keyHeads, valueHeads, taps, qkvStride, slot, start int) error {
	return m.prepareGatedDelta(qkv, betaAlpha, filters, history, timeBias, rate, q, k, v, decay, beta,
		tokens, keyHeads, valueHeads, taps, qkvStride, nil, nil, slot, start)
}

func (m decodeRecorder) PrepareGatedDeltaSpans128(qkv, betaAlpha, filters, history, timeBias, rate, q, k, v, decay, beta gpudecode.Buffer,
	tokens, keyHeads, valueHeads, taps, qkvStride int, spans [][4]uint32) error {
	return m.prepareGatedDelta(qkv, betaAlpha, filters, history, timeBias, rate, q, k, v, decay, beta,
		tokens, keyHeads, valueHeads, taps, qkvStride, nil, spans, 0, 0)
}

func (m decodeRecorder) prepareGatedDelta(qkv, betaAlpha, filters, history, timeBias, rate, q, k, v, decay, beta gpudecode.Buffer,
	tokens, keyHeads, valueHeads, taps, qkvStride int, states []uint32, spans [][4]uint32, slot, start int) error {
	return m.r.prepareGatedDelta128(GatedDeltaPreparation128{
		QKV: decodeBuffer(qkv), BetaAlpha: decodeBuffer(betaAlpha), Filters: decodeBuffer(filters),
		History: decodeBuffer(history), TimeBias: decodeBuffer(timeBias), Rate: decodeBuffer(rate),
		Query: decodeBuffer(q), Key: decodeBuffer(k), Value: decodeBuffer(v), Decay: decodeBuffer(decay), Beta: decodeBuffer(beta),
		Tokens: tokens, KeyHeads: keyHeads, ValueHeads: valueHeads, Taps: taps, QKVStride: qkvStride,
	}, states, spans, slot, start)
}

// GatedDelta128 advances the [valueHeads,128,128] state through tokens rows.
func (m decodeRecorder) GatedDelta128(q, k, v, decay, beta, state, out gpudecode.Buffer, tokens, keyHeads, valueHeads int) error {
	return m.r.GatedDelta128(decodeBuffer(q), decodeBuffer(k), decodeBuffer(v), decodeBuffer(decay), decodeBuffer(beta),
		decodeBuffer(state), decodeBuffer(out), 0, tokens, keyHeads, valueHeads)
}

func (m decodeRecorder) GatedDeltaPair128(q, k, v, decay, beta, parent, first, next, out gpudecode.Buffer, keyHeads, valueHeads int) error {
	return m.r.GatedDeltaPair128(decodeBuffer(q), decodeBuffer(k), decodeBuffer(v), decodeBuffer(decay), decodeBuffer(beta),
		decodeBuffer(parent), decodeBuffer(first), decodeBuffer(next), decodeBuffer(out), 0, keyHeads, valueHeads)
}

func (m decodeRecorder) GatedDeltaSlot128(q, k, v, decay, beta, state, out gpudecode.Buffer,
	tokens, keyHeads, valueHeads, slot, start int, reset bool) error {
	mem := decodeBuffer(state)
	return m.r.recordGatedDelta128(decodeBuffer(q), decodeBuffer(k), decodeBuffer(v), decodeBuffer(decay),
		decodeBuffer(beta), mem, nil, mem, decodeBuffer(out), start, tokens, keyHeads, valueHeads, nil, nil, slot, reset)
}

func (m decodeRecorder) BatchedGatedDelta128(q, k, v, decay, beta, state, out gpudecode.Buffer,
	tokens, keyHeads, valueHeads int, states []uint32) error {
	mem := decodeBuffer(state)
	return m.r.recordGatedDelta128(decodeBuffer(q), decodeBuffer(k), decodeBuffer(v), decodeBuffer(decay),
		decodeBuffer(beta), mem, nil, mem, decodeBuffer(out), 0, tokens, keyHeads, valueHeads, states, nil, 0, false)
}

func (m decodeRecorder) GatedDeltaSpans128(q, k, v, decay, beta, state, out gpudecode.Buffer,
	tokens, keyHeads, valueHeads int, spans [][4]uint32) error {
	mem := decodeBuffer(state)
	return m.r.recordGatedDelta128(decodeBuffer(q), decodeBuffer(k), decodeBuffer(v), decodeBuffer(decay),
		decodeBuffer(beta), mem, nil, mem, decodeBuffer(out), 0, tokens, keyHeads, valueHeads, nil, spans, 0, false)
}

// VerifyGatedDeltaSpans128 is GatedDeltaSpans128 without the state update.
// Pass the accepted rows of the same inputs to GatedDeltaSpans128 later.
func (m decodeRecorder) VerifyGatedDeltaSpans128(q, k, v, decay, beta, state, out gpudecode.Buffer,
	tokens, keyHeads, valueHeads int, spans [][4]uint32) error {
	return m.r.recordGatedDelta128(decodeBuffer(q), decodeBuffer(k), decodeBuffer(v), decodeBuffer(decay),
		decodeBuffer(beta), decodeBuffer(state), nil, nil, decodeBuffer(out), 0, tokens, keyHeads, valueHeads, nil, spans, 0, false)
}

// GatedDeltaOutputSiLU128 normalizes each 128-wide head of tokens rows and
// gates it with SiLU(gate).
func (m decodeRecorder) GatedDeltaOutputSiLU128(input, gate, gain, out gpudecode.Buffer, tokens, heads, gateStride, gateOffset int, eps float32) error {
	return m.r.GatedDeltaOutputSiLU128(decodeBuffer(input), decodeBuffer(gate), decodeBuffer(gain), decodeBuffer(out),
		tokens, heads, gateStride, gateOffset, eps)
}

// GatedDeltaOutput128 is GatedDeltaOutputSiLU128 with a sigmoid gate.
func (m decodeRecorder) GatedDeltaOutput128(input, gate, gain, out gpudecode.Buffer, tokens, heads, gateStride, gateOffset int, eps float32) error {
	return m.r.GatedDeltaOutput128(decodeBuffer(input), decodeBuffer(gate), decodeBuffer(gain), decodeBuffer(out),
		tokens, heads, gateStride, gateOffset, eps)
}
