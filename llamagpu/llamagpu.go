//go:build darwin && cgo

// Further reading: Pope et al. 2022, "Efficiently Scaling Transformer Inference", for the batched-decode systems view; Dao et al. 2022, "FlashAttention", for the memory-aware attention lineage behind the cooperative kernels.
//
// In plain terms: the fast lane for text generation — whole decode steps run as single pre-recorded GPU programs over weights that stay resident on the device, instead of shuttling tensors back and forth per operation.
package llamagpu

import (
	"fmt"
	"math"
	"os"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
)

// metal adapter (§T409): thin assertions from the backend-agnostic buffer/recorder interfaces to
// the concrete metal.DeviceBuffer/metal.Recorder (whose API vulkan mirrors method-for-method).

type mBuf struct{ *metal.DeviceBuffer }

type mRec struct{ r *metal.Recorder }

// pooledMRec keeps the two Go recorder wrappers used by Decoder's current/next command-buffer
// overlap resident. Metal command buffers remain one-shot; only their allocation-free Go shells
// alternate. Decoder is not safe for concurrent use, so this deliberately tiny pool needs no lock.
type pooledMRec struct {
	mRec
	pool   *mRecPool
	active bool
}

type mRecPool struct {
	spare [2]*pooledMRec
	n     int
}

func (p *mRecPool) acquire(concurrent bool) (recorder, error) {
	var m *pooledMRec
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
		var r *metal.Recorder
		var err error
		if concurrent {
			r, err = metal.NewConcurrentRecorder()
		} else {
			r, err = metal.NewRecorder()
		}
		if err != nil {
			return nil, err
		}
		m = &pooledMRec{mRec: mRec{r: r}, pool: p}
	}
	m.active = true
	return m, nil
}

func (p *mRecPool) release(m *pooledMRec) {
	if p.n == len(p.spare) {
		return
	}
	p.spare[p.n] = m
	p.n++
}

func (m *pooledMRec) Free() {
	if !m.active {
		return
	}
	m.r.Free()
	m.active = false
	m.pool.release(m)
}

func (m mRec) Barrier() error { return m.r.Barrier() }

// mProfileRec is used only by ProfileMetalStep. It captures the completed recorder before the
// normal Step lifecycle frees it; embedding mRec keeps the production adapter and operation set
// identical.
type mProfileRec struct {
	mRec
	profile *metal.RecorderProfile
}

func (m mRec) RMSNorm(x, g, o buffer, rows, dim int, eps float32) error {
	return m.r.RMSNorm(mb(x), mb(g), mb(o), rows, dim, eps)
}
func (m mRec) LayerNorm(x, g, bb, o buffer, rows, dim int, eps float32) error {
	return m.r.LayerNorm(mb(x), mb(g), mb(bb), mb(o), rows, dim, eps)
}
func (m mRec) AddBias(x, bb, o buffer, rows, n int) error {
	return m.r.AddBias(mb(x), mb(bb), mb(o), rows, n)
}
func (m mRec) BiasGELU(x, bb, o buffer, rows, n int) error {
	return m.r.BiasGELU(mb(x), mb(bb), mb(o), rows, n)
}
func (m mRec) MatMul(a, b, c buffer, mm, k, n int) error {
	return m.r.MatMul(mb(a), mb(b), mb(c), mm, k, n)
}
func (m mRec) MatMulAcc(a, b, c buffer, mm, k, n int) error {
	return m.r.MatMulAcc(mb(a), mb(b), mb(c), mm, k, n)
}
func (m mRec) F32QKVBands(x, w, q, k, v buffer, rows, dim int) error {
	stride := 3 * dim
	return firstErr(
		m.r.MatMulStridedB(mb(x), mb(w), mb(q), rows, dim, dim, stride, 0),
		m.r.MatMulStridedB(mb(x), mb(w), mb(k), rows, dim, dim, stride, dim),
		m.r.MatMulStridedB(mb(x), mb(w), mb(v), rows, dim, dim, stride, 2*dim),
	)
}
func (m mRec) RoPE(q, inv, o buffer, seq, width, heads, hd, half, pos int, posDiv float32) error {
	return m.r.RoPE(mb(q), mb(inv), mb(o), seq, width, heads, hd, half, pos, posDiv)
}
func (m mRec) RoPEAt(q, inv, o buffer, off, seq, width, heads, hd, half, pos int, posDiv float32) error {
	return m.r.RoPEAt(mb(q), mb(inv), mb(o), off, seq, width, heads, hd, half, pos, posDiv)
}
func (m mRec) RoPEPair(qkv, inv buffer, seq, stride, headsQ, offQ, headsK, offK, hd, half, pos int, posDiv float32) error {
	return m.r.RoPEPair(mb(qkv), mb(inv), seq, stride, headsQ, offQ, headsK, offK, hd, half, pos, posDiv)
}
func (m mRec) RoPEPairSplitF32KV(qkv, inv, q, k, v buffer,
	seq, stride, headsQ, offQ, headsK, offK, hd, half, vOff, vDim, pos, cacheOff int, posDiv float32,
) error {
	return m.r.RoPEPairSplitF32KV(mb(qkv), mb(inv), mb(q), mb(k), mb(v),
		seq, stride, headsQ, offQ, headsK, offK, hd, half, vOff, vDim, pos, cacheOff, posDiv)
}
func (m mRec) RoPEPairSplitF16KV(qkv, inv, q, k, v, kCache, vCache buffer,
	seq, stride, headsQ, offQ, headsK, offK, hd, half, vOff, vDim, pos, cacheOff int, posDiv float32,
) error {
	return m.r.RoPEPairSplitF16KV(mb(qkv), mb(inv), mb(q), mb(k), mb(v), mb(kCache), mb(vCache),
		seq, stride, headsQ, offQ, headsK, offK, hd, half, vOff, vDim, pos, cacheOff, posDiv)
}
func (mRec) RoPEPartialPair(qkv, inv buffer, seq, stride, headsQ, offQ, headsK, offK, hd, rotaryDim, pos int, posDiv float32) error {
	return fmt.Errorf("llamagpu(metal): partial-rotary RoPE not implemented (partial-rotary decoders are cuda-only for now)")
}
func (m mRec) Blit(src buffer, srcOff int, dst buffer, dstOff, n int) error {
	return m.r.Blit(mb(src), srcOff, mb(dst), dstOff, n)
}
func (m mRec) Copy2D(src buffer, srcOff, srcStride int, dst buffer, dstOff, dstStride, rows, rowFloats int) error {
	return m.r.Copy2D(mb(src), srcOff, srcStride, mb(dst), dstOff, dstStride, rows, rowFloats)
}
func (m mRec) Copy2DF32ToF16Pair(
	kSrc buffer, kSrcOff, kSrcStride int,
	vSrc buffer, vSrcOff, vSrcStride int,
	kDst buffer, kDstOff, kDstStride int,
	vDst buffer, vDstOff, vDstStride int,
	rows, rowFloats int,
) error {
	return m.r.Copy2DF32ToF16Pair(
		mb(kSrc), kSrcOff, kSrcStride,
		mb(vSrc), vSrcOff, vSrcStride,
		mb(kDst), kDstOff, kDstStride,
		mb(vDst), vDstOff, vDstStride,
		rows, rowFloats,
	)
}
func (m mRec) RoPEF16KVAppend(q, k, v, inv, kCache, vCache buffer,
	headsQ, headsK, hd, half, pos, cacheOff int, posDiv float32,
) error {
	return m.r.RoPEF16KVAppend(
		mb(q), mb(k), mb(v), mb(inv), mb(kCache), mb(vCache),
		headsQ, headsK, hd, half, pos, cacheOff, posDiv,
	)
}
func (m mRec) RoPEPairF16KVAppend(qkv, inv, kCache, vCache buffer,
	stride, headsQ, offQ, headsK, offK, hd, half, vOff, vDim, pos, cacheOff int, posDiv float32,
) error {
	return m.r.RoPEPairF16KVAppend(
		mb(qkv), mb(inv), mb(kCache), mb(vCache),
		stride, headsQ, offQ, headsK, offK, hd, half, vOff, vDim, pos, cacheOff, posDiv,
	)
}
func (m mRec) MHA(q, k, v, o buffer, sq, sk, dm, heads, kvHeads, dk, causal, window int, scale float32) error {
	return m.r.MHA(mb(q), mb(k), mb(v), mb(o), sq, sk, dm, heads, kvHeads, dk, causal, window, scale)
}
func (m mRec) FastCachedAttentionF16KV(q, k, v, out buffer, queries, keys, heads, kvHeads int, scale float32) error {
	return m.r.FastCachedAttentionF16KV(mb(q), mb(k), mb(v), mb(out), queries, keys, heads, kvHeads, scale)
}
func (m mRec) MHAF16KV(q, k, v, o buffer, sq, sk, dm, heads, kvHeads, dk, causal, window int, scale float32) error {
	return m.r.MHAF16KV(mb(q), mb(k), mb(v), mb(o), sq, sk, dm, heads, kvHeads, dk, causal, window, scale)
}
func (mRec) MHACap(q, k, v, o buffer, sq, sk, dm, heads, kvHeads, dk, causal, window int, scale, cap float32) error {
	return fmt.Errorf("llamagpu(metal): attention-logit soft-cap not implemented (Gemma-2-class softcap decoders are cuda-only for now)")
}
func (mRec) MHAALiBi(q, k, v, o, slopes buffer, sq, sk, dm, heads, kvHeads, dk, causal, window int, scale float32) error {
	return fmt.Errorf("llamagpu(metal): ALiBi attention not implemented (ALiBi decoders are cuda-only for now)")
}
func (mRec) MHABias(q, k, v, o, bias buffer, sq, sk, dm, heads, kvHeads, dk, causal, window int, scale float32) error {
	return fmt.Errorf("llamagpu(metal): per-head bias attention not implemented (T5 encoder is cuda-only for now)")
}
func (mRec) MoEGate(logits, weights buffer, rows, e, k, raw int, scale float32) error {
	return fmt.Errorf("llamagpu(metal): MoE routing not implemented (sparse-MoE decoders are cuda-only for now)")
}
func (mRec) RowAxpy(dst, src, arow buffer, rows, cols int) error {
	return fmt.Errorf("llamagpu(metal): MoE combine not implemented (sparse-MoE decoders are cuda-only for now)")
}
func (mRec) MHARect(q, k, v, o buffer, sq, sk, heads, kvHeads, dqk, dv, causal, window int, scale float32) error {
	return fmt.Errorf("llamagpu(metal): rectangular MHA not implemented (MLA decoders are cuda-only for now)")
}
func (mRec) SSMStep(u, delta, a, b, c, dskip, h, y buffer, d, n int) error {
	return fmt.Errorf("llamagpu(metal): SSM step not implemented (Mamba decoders are cuda-only for now)")
}
func (mRec) Conv1DStep(x, w, b, state, out buffer, d, k int) error {
	return fmt.Errorf("llamagpu(metal): conv1d step not implemented (Mamba decoders are cuda-only for now)")
}
func (mRec) SSDStep(x, delta, a, b, c, dskip, state, y buffer, heads, headDim, groups, n int) error {
	return fmt.Errorf("llamagpu(metal): SSD step not implemented (Mamba-2 decoders are cuda-only for now)")
}
func (mRec) WKVStep(k, v, w, u, aa, bb, pp, out buffer, d int) error {
	return fmt.Errorf("llamagpu(metal): WKV step not implemented (RWKV decoders are cuda-only for now)")
}
func (m mRec) Unary(x, o buffer, op int) error { return m.r.Unary(mb(x), mb(o), op) }
func (m mRec) Binary(a, b, o buffer, op int) error {
	return m.r.Binary(mb(a), mb(b), mb(o), op)
}
func (m mRec) BinaryN(a, b, o buffer, op, n int) error {
	return m.r.BinaryN(mb(a), mb(b), mb(o), op, n)
}
func (m mRec) GatedFFNAdd(x buffer, gu, down qweight, residual buffer, rows int) (bool, error) {
	g, ok := gu.(*metal.ResidentQWeight)
	if !ok {
		return false, nil
	}
	d, ok := down.(*metal.ResidentQWeight)
	if !ok {
		return false, nil
	}
	return m.r.GatedFFNAdd(mb(x), g, d, mb(residual), rows)
}
func (m mRec) SwiGLUHalves(gu, out buffer, rows, hidden int) error {
	return m.r.SwiGLUHalves(mb(gu), mb(out), rows, hidden)
}
func (m mRec) QMatMulResident(x buffer, w qweight, o buffer, mm int) error {
	switch w := w.(type) {
	case *metal.ResidentQWeight:
		return m.r.QMatMulResident(mb(x), w, mb(o), mm)
	case *metal.ResidentQGroup:
		return m.r.QMatMulResidentGroup(mb(x), w, mb(o), mm)
	default:
		return fmt.Errorf("llamagpu(metal): unsupported resident quant weight %T", w)
	}
}
func (m mRec) Commit() error { return m.r.Commit() }
func (m mRec) Wait() error   { return m.r.Wait() }
func (m mRec) Finish() error { return m.r.Finish() }
func (m mRec) Free()         { m.r.Free() }

func (m mProfileRec) Finish() error {
	if err := m.r.Finish(); err != nil {
		return err
	}
	p, err := m.r.Profile()
	if err == nil {
		*m.profile = p
	}
	return err
}

func (m mProfileRec) Wait() error {
	if err := m.r.Wait(); err != nil {
		return err
	}
	p, err := m.r.Profile()
	if err == nil {
		*m.profile = p
	}
	return err
}

func mb(b buffer) *metal.DeviceBuffer { return b.(mBuf).DeviceBuffer }

// New uploads m's weights into metal device buffers and prepares a KV (key/value attention cache) cache up to m.Config.Ctx
// tokens (the 24× batched decode, §T404).
func New(m *nlp.Llama) (*Decoder, error) {
	if !metal.Available() {
		return nil, fmt.Errorf("llamagpu: no metal GPU")
	}
	return newDecoder(m, metalDecoderOps())
}

func metalDecoderOps() backendOps {
	pool := new(mRecPool)
	return backendOps{
		name:        string(backend.Metal),
		asyncEncode: true, // metal command buffers are independent objects (§T614)
		newBuffer: func(data []float32) (buffer, error) {
			b, err := metal.NewDeviceBufferF32(data)
			if err != nil {
				return nil, err
			}
			return mBuf{b}, nil
		},
		newRecorder:   func() (recorder, error) { return pool.acquire(false) },
		uploadQWeight: metalUploadQWeight,
	}
}

// NewGPT uploads an nlp.GPT's weights into metal device buffers for batched decoding — the
// GPT-2-style sibling of New (§T422).
func NewGPT(m *nlp.GPT) (*GPTDecoder, error) {
	if !metal.Available() {
		return nil, fmt.Errorf("llamagpu: no metal GPU")
	}
	return newGPTDecoder(m, metalGPTOps())
}

func metalGPTOps() backendOps {
	pool := new(mRecPool)
	return backendOps{
		name:          string(backend.Metal),
		fusedF32QKV:   true,
		fusedBiasGELU: os.Getenv("GOAI_METAL_GPT_BIAS_GELU") != "0",
		newBuffer: func(data []float32) (buffer, error) {
			b, err := metal.NewDeviceBufferF32(data)
			if err != nil {
				return nil, err
			}
			return mBuf{b}, nil
		},
		newRecorder: func() (recorder, error) { return pool.acquire(false) },
	}
}

func metalUploadQWeight(weight []byte, qt uint32, n, k int) (qweight, error) {
	if qt == 3 { // GGUF Q4_1: recorder-only residency; host QuantLinear stays on faster ARM64.
		return metal.UploadQWeightQ4_1(weight, n, k)
	}
	if qt == 16 { // GGUF IQ2_XXS: exact eight-value grids, recorder-only after the M2 host-route gate.
		return metal.UploadQWeightIQ2_XXS(weight, n, k)
	}
	if qt == 17 { // GGUF IQ2_XS: exact 9-bit grid blocks, recorder-only after the M2 host-route gate.
		return metal.UploadQWeightIQ2_XS(weight, n, k)
	}
	if qt == 18 { // GGUF IQ3_XXS: exact grid blocks, recorder-only after the M2 host-route gate.
		return metal.UploadQWeightIQ3_XXS(weight, n, k)
	}
	if qt == 19 { // GGUF IQ1_S: shared exact packed ternary grid, recorder-only on M2.
		return metal.UploadQWeightIQ1_S(weight, n, k)
	}
	if qt == 20 { // GGUF IQ4_NL: same recorder-only boundary after the M2 host-route gate.
		return metal.UploadQWeightIQ4_NL(weight, n, k)
	}
	if qt == 21 { // GGUF IQ3_S: exact 9-bit grid blocks, recorder-only after the M2 host-route gate.
		return metal.UploadQWeightIQ3_S(weight, n, k)
	}
	if qt == 22 { // GGUF IQ2_S: exact packed 10-bit grid blocks, recorder-only after the M2 host-route gate.
		return metal.UploadQWeightIQ2_S(weight, n, k)
	}
	if qt == 23 { // GGUF IQ4_XS: exact 256-value nonlinear super-blocks, recorder-only on M2.
		return metal.UploadQWeightIQ4_XS(weight, n, k)
	}
	if qt == 29 { // GGUF IQ1_M: split-f16 ternary blocks, recorder-only on M2.
		return metal.UploadQWeightIQ1_M(weight, n, k)
	}
	if qt == 34 { // GGUF TQ1_0: base-243 ternary blocks, recorder-only on M2.
		return metal.UploadQWeightTQ1_0(weight, n, k)
	}
	if qt == 35 { // GGUF TQ2_0: two-bit ternary blocks, recorder-only on M2.
		return metal.UploadQWeightTQ2_0(weight, n, k)
	}
	if qt == 39 { // GGUF MXFP4: OCP E8M0/E2M1 blocks, recorder-only on M2.
		return metal.UploadQWeightMXFP4(weight, n, k)
	}
	if qt == 41 { // GGUF Q1_0: packed binary blocks, recorder-only on M2.
		return metal.UploadQWeightQ1_0(weight, n, k)
	}
	rw, err := metal.Backend{}.UploadQuant(weight, qt, n, k)
	if err != nil {
		return nil, err
	}
	return rw.(*metal.ResidentQWeight), nil
}

func metalGroupQWeights(weights []qweight) (qweight, error) {
	if len(weights) != 3 {
		return nil, fmt.Errorf("llamagpu(metal): mixed QKV group needs 3 weights, got %d", len(weights))
	}
	concrete := make([]*metal.ResidentQWeight, 3)
	for i, w := range weights {
		var ok bool
		concrete[i], ok = w.(*metal.ResidentQWeight)
		if !ok {
			return nil, fmt.Errorf("llamagpu(metal): mixed QKV weight %d has type %T", i, w)
		}
	}
	return metal.NewResidentQGroup(concrete...)
}

// NewQuant uploads a quantized Llama (nlp.QuantizeLlama / nlp.QuantLlamaFromGGUF) with every
// projection as a device-resident quantized weight — the 4-8× smaller weights of quantization
// combined with the batched-decode speedup (§T415). Metal.
func NewQuant(m *nlp.QuantLlama) (*Decoder, error) {
	return newQuantMetal(m, false)
}

// NewQuantF16KV is NewQuant with an opt-in IEEE-binary16 K/V cache. It halves retained cache
// storage and uses half-reading Metal attention while Q/O and accumulation remain f32. The initial
// prompt still uses the established f32 FlashMM path as its K/V rows are converted into the cache.
// NewQuant and every non-Metal backend remain unchanged. The current M2-specialized path requires
// head dimension 64 and returns an explicit error for other geometries.
func NewQuantF16KV(m *nlp.QuantLlama) (*Decoder, error) {
	return newQuantMetal(m, true)
}

func newQuantMetal(m *nlp.QuantLlama, f16KV bool) (*Decoder, error) {
	return newQuantMetalWithMixedQKV(m, f16KV, true)
}

func packedMetalGateUp(m *nlp.QuantLlama) bool {
	if m == nil || len(m.Blocks) == 0 || !metal.SupportsPackedSwiGLU() {
		return false
	}
	for _, b := range m.Blocks {
		if b == nil || b.FFN == nil {
			return false
		}
		g, u := b.FFN.Gate, b.FFN.Up
		if g == nil || u == nil || g.QT != u.QT || (g.QT != gguf.Q4_K && g.QT != gguf.Q6_K) ||
			g.In != u.In || g.Out != u.Out || g.Out > math.MaxInt32/2 || len(g.Weight) > math.MaxInt32-len(u.Weight) || g.In%256 != 0 || g.Out < 512 || g.Out%8 != 0 {
			return false
		}
	}
	return true
}

// newQuantMetalWithMixedQKV is the production constructor plus a narrow control seam for the
// trained-model promotion campaign. Public constructors always enable the grouped path; tests can
// build the otherwise-identical established separate-projection arm without environment switches.
func newQuantMetalWithMixedQKV(m *nlp.QuantLlama, f16KV, mixedQKV bool) (*Decoder, error) {
	if !metal.Available() {
		return nil, fmt.Errorf("llamagpu: no metal GPU")
	}
	pool := new(mRecPool)
	ops := backendOps{
		name:        string(backend.Metal),
		fusedGateUp: packedMetalGateUp(m),
		asyncEncode: true, // metal command buffers are independent objects (§T614)
		newBuffer: func(data []float32) (buffer, error) {
			b, err := metal.NewDeviceBufferF32(data)
			if err != nil {
				return nil, err
			}
			return mBuf{b}, nil
		},
		newRecorder:   func() (recorder, error) { return pool.acquire(false) },
		uploadQWeight: metalUploadQWeight,
	}
	if mixedQKV {
		ops.groupQWeights = metalGroupQWeights
	}
	if f16KV {
		ops.newF16KVBuffer = func(n int) (buffer, error) {
			b, err := metal.NewDeviceBufferF16Zeros(n)
			if err != nil {
				return nil, err
			}
			return mBuf{b}, nil
		}
	}
	d, err := newQuantDecoder(m, ops)
	if err != nil {
		return nil, err
	}
	if concurrentMetalDecodeEligible(d) {
		d.ops.newDecodeRecorder = func() (recorder, error) { return pool.acquire(true) }
	}
	return d, nil
}

// concurrentMetalDecodeEligible deliberately starts with the dense pre-norm Llama graph whose
// dependencies are explicit in encodeStep. Architectures with biased, parallel, post-norm, MoE,
// state-space, partial-RoPE, or fused FFN projection graphs retain the established recorder.
func concurrentMetalDecodeEligible(d *Decoder) bool {
	if d == nil || !d.f16KV || d.rwkv || d.mamba || d.mamba2 || d.jamba || d.mla ||
		d.postNorm || d.sandwich || d.parallelRes || d.parallelTwoNorm || d.qkNorm || d.noRope ||
		d.lnBias || d.ffnGELU || d.ffnReLU2 || d.ffnGEGLU || d.rotaryDim != d.dk ||
		d.attnCap != 0 || d.aliBiSlopes != nil || d.outBias != nil {
		return false
	}
	for i := range d.blocks {
		b := &d.blocks[i]
		if b.moeRouter != nil || b.qkvBias != nil || b.qBias != nil || b.kBias != nil || b.vBias != nil ||
			b.oBias != nil || b.fcBias != nil || b.projBias != nil {
			return false
		}
	}
	return true
}

// ProfileMetalStep runs one ordinary Decoder.Step through an opt-in Metal timestamp recorder and
// returns both its logits and per-encoder GPU durations. It disables next-step pre-encoding for
// this diagnostic call so exactly one command buffer is attributed, then restores the decoder's
// production recorder factory. Any pending pre-encoded step is discarded; Decoder is already
// documented as not safe for concurrent use.
func (d *Decoder) ProfileMetalStep(token, pos, maxEvents int) ([]float32, metal.RecorderProfile, error) {
	if d.ops.name != string(backend.Metal) {
		return nil, metal.RecorderProfile{}, fmt.Errorf("llamagpu: ProfileMetalStep requires the Metal backend, got %s", d.ops.name)
	}
	if pos < 0 || pos >= d.maxLen {
		return nil, metal.RecorderProfile{}, fmt.Errorf("llamagpu(%s): pos %d out of [0,%d)", d.ops.name, pos, d.maxLen)
	}
	if token < 0 || token >= d.v {
		return nil, metal.RecorderProfile{}, fmt.Errorf("llamagpu(%s): token %d out of vocab %d", d.ops.name, token, d.v)
	}
	if maxEvents < 1 || maxEvents > 2048 {
		return nil, metal.RecorderProfile{}, fmt.Errorf("llamagpu: ProfileMetalStep maxEvents=%d outside [1,2048]", maxEvents)
	}
	d.dropPending()
	oldNewRecorder, oldNewDecodeRecorder, oldAsyncEncode := d.ops.newRecorder, d.ops.newDecodeRecorder, d.ops.asyncEncode
	defer func() {
		d.ops.newRecorder = oldNewRecorder
		d.ops.newDecodeRecorder = oldNewDecodeRecorder
		d.ops.asyncEncode = oldAsyncEncode
	}()
	var profile metal.RecorderProfile
	d.ops.newRecorder = func() (recorder, error) {
		r, err := metal.NewProfilingRecorder(maxEvents)
		if err != nil {
			return nil, err
		}
		return mProfileRec{mRec: mRec{r: r}, profile: &profile}, nil
	}
	d.ops.newDecodeRecorder = d.ops.newRecorder
	d.ops.asyncEncode = false
	logits, err := d.Step(token, pos)
	if err != nil {
		return nil, metal.RecorderProfile{}, err
	}
	return logits, profile, nil
}
