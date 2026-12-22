package gpu

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

const (
	unarySiLU     = gpudecode.UnarySiLU
	unaryGELU     = gpudecode.UnaryGELU
	unaryReLU2    = gpudecode.UnaryReLU2
	unarySigmoid  = gpudecode.UnarySigmoid
	unarySoftplus = gpudecode.UnarySoftplus
	unaryReLU     = gpudecode.UnaryReLU
	binaryAdd     = gpudecode.BinaryAdd
	binaryMul     = gpudecode.BinaryMul
	binarySwiGLU  = gpudecode.BinarySwiGLU
)

type buffer = gpudecode.Buffer
type qweight = gpudecode.Weight

// binaryNRecorder is an OPTIONAL recorder capability (same shape as quantAccRecorder): an
// elementwise op bounded to the first n elements. Decoder buffers are sized for the whole context,
// so an unbounded add over one decoded row touches ctx x width elements instead of width. Recorders
// that do not implement it keep the unbounded call and stay correct, just slower.
type binaryNRecorder interface {
	BinaryN(a, b, o buffer, op, n int) error
}

// f16KVRecorder is the optional narrow capability needed by an f16 KV cache: convert f32 projection
// rows into retained binary16 cache storage, then read that cache in attention while Q/O and all
// accumulators remain f32. Keeping it outside recorder preserves every existing backend and default
// decoder path with a binary16 cache.
type f16KVRecorder interface {
	Copy2DF32ToF16Pair(
		kSrc buffer, kSrcOff, kSrcStride int,
		vSrc buffer, vSrcOff, vSrcStride int,
		kDst buffer, kDstOff, kDstStride int,
		vDst buffer, vDstOff, vDstStride int,
		rows, rowFloats int,
	) error
	MHAF16KV(q, k, v, o buffer, sq, sk, dm, heads, kvHeads, dk, causal, window int, scale float32) error
}

type sinkF16KVRecorder interface {
	MHAWithSinksF16KV(q, k, v, sinks, out buffer, sq, sk, heads, kvHeads, dim, window int, scale float32) error
}

type kvStorage uint8

const (
	kvF32 kvStorage = iota
	kvF16
	kvQ8
)

func (s kvStorage) bytesFor(values int64) int64 {
	switch s {
	case kvQ8:
		return values + values/16 // signed bytes and one f16 scale per 32 values
	case kvF16:
		return 2 * values
	default:
		return 4 * values
	}
}

type q8KVRecorder interface {
	PackQ8KVPair(kSrc buffer, kOff, kStride int, vSrc buffer, vOff, vStride int,
		kDst, vDst buffer, dst, dstStride, rows, width int) error
	MHAQ8KV(q, k, v, out buffer, sq, sk, heads, kvHeads, dk int, scale float32) error
}

type fastCachedAttentionRecorder interface {
	FastCachedAttentionF16KV(q, k, v, out buffer, queries, keys, heads, kvHeads, dk int, scale float32) error
}

// ropeF16KVAppendRecorder is the optional Metal single-token capability that rotates contiguous
// Q/K projection rows while appending K/V directly to their binary16 cache row. Attention remains
// a separate dispatch because Metal provides no grid-wide barrier between the append and MHA work.
type ropeF16KVAppendRecorder interface {
	RoPEF16KVAppend(q, k, v, inv, kCache, vCache buffer,
		headsQ, headsK, hd, half, pos, cacheOff int, posDiv float32, interleaved bool,
	) error
}

// ropePairSplitRecorder is the Metal-only fused-QKV post-projection capability. It preserves the
// ordinary recorder interface for every other backend while allowing a grouped projection to
// rotate q/k and materialize contiguous q/k/v in one dispatch instead of rotate plus three copies.
type ropePairSplitRecorder interface {
	RoPEPairSplitF32KV(qkv, inv, q, k, v buffer,
		seq, stride, headsQ, offQ, headsK, offK, hd, half, vOff, vDim, pos, cacheOff int, posDiv float32,
	) error
	RoPEPairSplitF16KV(qkv, inv, q, k, v, kCache, vCache buffer,
		seq, stride, headsQ, offQ, headsK, offK, hd, half, vOff, vDim, pos, cacheOff int, posDiv float32,
	) error
}

// ropePairF16KVAppendRecorder is the grouped-QKV counterpart of ropeF16KVAppendRecorder. It keeps
// Q/K in the combined projection row while appending its K/V bands directly into half caches.
type ropePairF16KVAppendRecorder interface {
	RoPEPairF16KVAppend(qkv, inv, kCache, vCache buffer,
		stride, headsQ, offQ, headsK, offK, hd, half, vOff, vDim, pos, cacheOff int, posDiv float32,
	) error
}

// linear records o[m,N] = x[m,K]·W for one projection — either an f32 device weight (MatMul) or a
// resident quantized weight (QMatMulResident). This is what lets ONE Decoder core serve both the
// f32 and the quantized model (§T415).
type linear interface {
	record(r recorder, x, o buffer, m int) error
	// recordAdd records dst += x·W (the residual-add epilogue, §T613). The f32 weight fuses
	// the add into the matmul (one dispatch); the quantized weight has no accumulate path,
	// so it multiplies into scratch and adds — the pre-fusion two-dispatch shape.
	recordAdd(r recorder, x, scratch, dst buffer, m, width int) error
	// recordMoE is record() with per-token MoE expert gating: on a recorder that implements the gated
	// path (CUDA Q8), a token whose routing weight moeGate[row*gateStride+ex]==0 skips the weight-stream
	// (bit-identical to record + the RowAxpy weight-0 combine, ~E/K faster). Dense-falls-back otherwise.
	recordMoE(r recorder, x, o buffer, m int, moeGate buffer, gateStride, ex int) error
}

// moeGatedRecorder is the optional gated-expert-GEMV extension, implemented only by the CUDA recorder for
// Q8 experts; quantLinear.recordMoE type-asserts it and dense-falls-back when absent.
type moeGatedRecorder interface {
	QMatMulResidentMoE(x buffer, w qweight, o buffer, m int, moeGate buffer, gateStride, ex int) error
}

// quantAccRecorder is the optional residual-add-FUSED quant-GEMV extension: dst += x·dequant(w) in ONE
// kernel (beta=1), instead of GEMV→scratch (beta=0) plus a separate Binary add. Implemented by the CUDA
// recorder for the Q8 decode GEMV; quantLinear.recordAdd type-asserts it for m==1 and falls back to the
// two-op shape when absent or for a format without a fused path (gpudecode.ErrQuantAccUnsupported).
type quantAccRecorder interface {
	QMatMulResidentAcc(x buffer, w qweight, dst buffer, m int) error
}

// rmsNormProjectionRecorder writes a normalized row and its corresponding
// quantized projection in a single dispatch when the backend supports it.
type rmsNormProjectionRecorder interface {
	RMSNormProjection(x, gain buffer, w qweight, normalized, out buffer, eps float32) (bool, error)
}

type rmsNormMatVecRecorder interface {
	RMSNormMatVec(x, gain, weights, normalized, out buffer, k, n int, eps float32) (bool, error)
}

// dependencyBarrierRecorder is implemented by the Metal adapter. Ordinary/profiling Metal
// recorders make Barrier a no-op; the decode-only concurrent recorder emits a buffer-scope fence.
// Other backends preserve their established command ordering without implementing this extension.
type dependencyBarrierRecorder interface {
	Barrier() error
}

func recordBarrier(r recorder) error {
	if br, ok := r.(dependencyBarrierRecorder); ok {
		return br.Barrier()
	}
	return nil
}

// swiGLUHalvesRecorder is the optional column-fused gate|up SwiGLU extension: given a [rows, 2·hidden]
// gate|up GEMV output, compute out[r,i] = silu(gu[r,i])·gu[r,hidden+i] in ONE op — the launch-count
// twin of the residual fusion for the FFN. Implemented by CUDA and Metal; recordFFN uses it when a
// block carries the fused wGU weight (built only when ops.fusedGateUp), else the two-GEMV path.
type swiGLUHalvesRecorder interface {
	SwiGLUHalves(gu, out buffer, rows, hidden int) error
}

// gatedFFNRecorder can keep the intermediate gate and down projections on
// device in their native precision through the residual addition.
type gatedFFNRecorder interface {
	GatedFFNAdd(x buffer, gu, down qweight, residual buffer, rows int) (bool, error)
	MappedGatedFFNAdd(x buffer, gate, up, down qweight, residual buffer, rows int) (bool, error)
}

// geGLUHalvesRecorder is the GeGLU (Gemma) twin: out[r,i] = GELU(gu[r,i])·gu[r,hidden+i] over a
// column-fused gate|up buffer, one op replacing two GEMVs + Unary GELU + Binary mul.
type geGLUHalvesRecorder interface {
	GeGLUHalves(gu, out buffer, rows, hidden int) error
}

type f32Linear struct {
	w    buffer
	k, n int
}

func (l f32Linear) record(r recorder, x, o buffer, m int) error {
	return r.MatMul(x, l.w, o, m, l.k, l.n)
}

func (l f32Linear) recordAdd(r recorder, x, _, dst buffer, m, _ int) error {
	return r.MatMulAcc(x, l.w, dst, m, l.k, l.n)
}

type quantLinear struct {
	w                 qweight
	float32Projection bool
}

func (l quantLinear) record(r recorder, x, o buffer, m int) error {
	if l.float32Projection {
		precise, ok := r.(interface {
			QMatMulResidentFloat32(x buffer, w qweight, out buffer, rows int) error
		})
		if !ok {
			return fmt.Errorf("nlp/gpu: recorder lacks float32 quantized projection")
		}
		return precise.QMatMulResidentFloat32(x, l.w, o, m)
	}
	return r.QMatMulResident(x, l.w, o, m)
}

func (l quantLinear) accumulate(r recorder, x, dst buffer, m int) error {
	// At six or more rows the separate matmul can use faster batched kernels.
	if m < 6 {
		if acc, ok := r.(quantAccRecorder); ok {
			return acc.QMatMulResidentAcc(x, l.w, dst, m)
		}
	}
	return gpudecode.ErrQuantAccUnsupported
}

func (l quantLinear) recordAdd(r recorder, x, scratch, dst buffer, m, width int) error {
	if err := l.accumulate(r, x, dst, m); err != gpudecode.ErrQuantAccUnsupported {
		return err
	}
	// Bound the add to the m rows actually written. Without this it runs over the whole
	// context-sized buffer — 1024x the traffic at ctx=1024, and it dominated decode.
	if bn, ok := r.(binaryNRecorder); ok && width > 0 {
		e := l.record(r, x, scratch, m)
		e = firstErr(e, recordBarrier(r))
		return firstErr(e, bn.BinaryN(dst, scratch, dst, binaryAdd, m*width))
	}
	e := l.record(r, x, scratch, m)
	e = firstErr(e, recordBarrier(r))
	return firstErr(e, r.Binary(dst, scratch, dst, binaryAdd))
}

func (l f32Linear) recordMoE(r recorder, x, o buffer, m int, _ buffer, _, _ int) error {
	return l.record(r, x, o, m) // f32 MoE experts (rare) use the dense path
}

func (l quantLinear) recordMoE(r recorder, x, o buffer, m int, moeGate buffer, gateStride, ex int) error {
	if mg, ok := r.(moeGatedRecorder); ok {
		return mg.QMatMulResidentMoE(x, l.w, o, m, moeGate, gateStride, ex)
	}
	return l.record(r, x, o, m)
}

type recorder = gpudecode.Recorder

// backendOps is the per-backend constructor vtable the adapters fill in.
type backendOps struct {
	name                string
	newBuffer           func([]float32) (buffer, error)
	newZeroBuffer       func(int) (buffer, error)
	newKVBuffer         func(int) (buffer, error)
	kvStorage           kvStorage
	kvSlabTokens        int
	newRecorder         func() (recorder, error)
	withDecodeResources func(func() error) error
	// newDecodeRecorder optionally specializes only the single-token Step graph. Prefill and every
	// other recorder consumer retain newRecorder; nil falls back to newRecorder.
	newDecodeRecorder    func() (recorder, error)
	newProfilingRecorder func(int, *backend.RecorderProfile) (recorder, error)
	uploadQWeight        func(weight []byte, qt uint32, n, k int) (qweight, error) // resident quantized upload
	mapQWeight           func(weight *nn.QuantLinear) (qweight, error)
	mapOutputWeight      func() (qweight, error)
	uploadMoEExperts     func(int, []gpudecode.MoEExpert, int, int, uint32, uint32) (qweight, error)
	groupQWeights        func(weights []qweight) (qweight, error) // optional heterogeneous prefill group
	// quantizeF32 quantizes a host f32 weight [in,out] to a resident Q8_0 device weight in one call
	// (no pre-quantized ggml bytes needed). Set only by the cuda Q8 recurrent-decode constructors —
	// nil elsewhere, so the caller keeps the f32 path. Lets a decoder trade the f32 weight's bandwidth
	// (the bottleneck for the weight-bound recurrent decode) for a ~4× smaller Q8 GEMV.
	quantizeF32 func(w *tensor.Tensor) (qweight, error)
	// asyncEncode: the backend can encode a second recorder while one executes (§T614).
	// Metal command buffers are independent objects → true; the vulkan bridge keeps ONE
	// global recording context → false (pre-encoding there would clobber the in-flight one).
	asyncEncode bool
	// hostFFN lists zero-based dense blocks whose SwiGLU feed-forward runs
	// on the CPU instead of being uploaded. Only quantized Llama decoders read it.
	hostFFN map[int]bool
	// fusedGateUp: the backend's recorder implements swiGLUHalvesRecorder, so a SwiGLU FFN's
	// ffn_gate|ffn_up can be column-fused into ONE GEMV (into the gu buffer) + one SwiGLUHalves op,
	// instead of two GEMVs + a Binary SwiGLU. Used by CUDA and compatible quantized Metal decoders.
	fusedGateUp bool
	// fusedF32QKV opts a backend into GPT's single-resident-weight QKV path. The recorder must
	// implement f32QKVBandsRecorder so large prefills can address each output band without copies.
	fusedF32QKV bool
	// fusedBiasGELU opts GPT into the recorder's bounded bias-plus-exact-GELU epilogue. Recorders
	// without the optional capability retain the portable AddBias plus Unary chain.
	fusedBiasGELU bool
	// eagerFullLogits retains the historical Ctx×Vocab output scratch for same-binary benchmarks.
	// Production constructors leave it false and lazily materialize multi-row StepN output instead.
	eagerFullLogits bool
	// eagerFullGPTScratch retains the historical max-context GPT activation workspace for
	// same-binary benchmarks. Production constructors keep one row and grow prefill scratch lazily.
	eagerFullGPTScratch bool
	// eagerDecoderResidualScratch retains the historical Decoder ao/mo buffers for same-binary
	// benchmarks. Production F32 pre-norm paths omit buffers their recordAdd epilogues ignore.
	eagerDecoderResidualScratch bool
	// eagerFullDecoderScratch retains the historical max-context shared-Decoder activation
	// workspace for same-binary benchmarks. Production constructors retain one decode row and
	// lazily materialize one grouped high-water workspace for StepN/StepNLast.
	eagerFullDecoderScratch bool
	// eagerPrefillHostStaging allocates the historical k*Dim host embedding staging on every prefill
	// for same-binary benchmarks. Production constructors retain one exact high-water slice.
	eagerPrefillHostStaging bool
}

// moeFFN is one sparse-MoE expert: a SwiGLU FFN (gate/up/down) with its own weights.
type moeFFN struct {
	wG, wU, wD linear
	wGU        linear // column-fused ffn_gate|ffn_up (built only when ops.fusedGateUp); nil ⇒ wG/wU path
}

type block struct {
	hostMoE                    *nlp.QuantMoE
	hostFFN                    *nn.QuantSwiGLU
	ropeInterleaved            bool
	qkNormAfterRoPE            bool
	wq, wk, wv, wo, wG, wU, wD linear
	// wqkv is the fused QKV projection (§T613): one [in, D+2·kvDim] weight whose output row
	// is [q | k | v]. Non-nil = Step/StepN run the fused chain (one matmul instead of three);
	// nil = fall back to wq/wk/wv (quantized blocks whose projections mix quant types).
	wqkv linear
	// wqkvPrefill groups mixed quantized projections when the batch meets
	// allowed row range. Other batches use the individual wq/wk/wv weights.
	wqkvPrefill                      linear
	minMixedQKVRows, maxMixedQKVRows int
	// wGU is the column-fused ffn_gate|ffn_up projection: one [in, 2·hidden] weight whose output row
	// is [gate | up]. Non-nil (built when ops.fusedGateUp) = recordFFN runs one
	// GEMV into the gu buffer + one SwiGLUHalves; nil = the separate wG/wU two-GEMV SwiGLU path.
	wGU                 linear
	gAttn, gFFN, kC, vC buffer
	attentionSinks      buffer
	attentionWindow     int
	rotaryInverse       buffer
	routerBias          buffer
	expertBias          [3]buffer
	bAttn, bFFN         buffer // LayerNorm betas (nil ⇒ RMSNorm, the Llama default)
	// projection biases (nil ⇒ no bias): the fused-QKV bias [D+2·kvDim], the o-proj bias [D],
	// and the GELU-MLP fc [hidden] / proj [D] biases — GPT-NeoX/Phi/StarCoder2 carry them.
	qkvBias, oBias, fcBias, projBias                      buffer
	qBias, kBias, vBias                                   buffer // separate Q/K/V projections
	qN, kN                                                buffer // per-head query/key RMSNorm gains [dk] (Qwen3); nil ⇒ no QK-norm
	qNEps, kNEps                                          float32
	gAttn2, gFFN2                                         buffer // sandwich-norm OUTPUT gains (Gemma2 post_attention/post_feedforward); nil otherwise
	moeRouter                                             linear // sparse-MoE gate: dim → nExperts logits (Mixtral); nil unless d.moe
	moeSelectionBias                                      buffer
	moeBank                                               qweight
	moeExperts                                            []moeFFN // the per-expert SwiGLU FFNs (Mixtral); len == d.nExperts
	moeShared                                             moeFFN   // Qwen2-MoE shared expert (SwiGLU on every token); zero-value when absent
	moeSharedGate                                         linear   // Qwen2-MoE shared-expert gate: dim → 1 logit, sigmoid-scaled; nil when absent
	moeSharedWidth                                        int
	wqA, wqB, wkvA, wkvB                                  linear         // DeepSeek-V2 MLA low-rank projections (q_a/q_b/kv_a/kv_b); nil unless d.mla
	gQA, gKvA                                             buffer         // MLA latent RMSNorm gains (q_a_layernorm / kv_a_layernorm)
	mlaKeyWeights, mlaValueWeights                        buffer         // packed per-head weights for the compact MLA cache
	dnet                                                  *deltaNetBlock // Qwen3.5 Gated DeltaNet mixer; nil for attention layers
	mInX, mInZ, mDtLow, mDtProj, mBProj, mCProj, mOutProj linear         // Mamba block projections; nil unless d.mamba
	mConvW, mConvB, mA, mDskip, mDtBias                   buffer         // Mamba conv filters+bias, A=−exp(A_log) [dInner,N], D skip [dInner], Δ bias [dInner]
	mConvState, mSsmState                                 buffer         // per-block Mamba decode state: conv window [dInner,dConv-1], ssm state [dInner,N]
	mDtNorm, mBNorm, mCNorm                               buffer         // Jamba mixer RMSNorm gains on Δ_low [dtRank] / B [N] / C [N]; nil for plain Mamba (recordMambaBlock applies them only when set)
	jMamba                                                bool           // Jamba: this layer's mixer is Mamba (else NoPE attention); only meaningful when d.jamba
	m2InProj, m2OutProj                                   linear         // Mamba-2 fused in_proj [d,projSize] / out_proj [inter,d]; nil unless d.mamba2
	m2ConvW, m2ConvB, m2A, m2DtBias, m2Dskip, m2NormW     buffer         // Mamba-2 conv filters+bias [convDim,·], A/Δbias/D [numHeads], gated-RMSNorm gain [inter]
	m2ConvState, m2SsdState                               buffer         // Mamba-2 state: conv window [convDim,dConv-1], SSD state [numHeads·N·headDim]
	// RWKV-4 (nil unless d.rwkv): time-mix reuses wq/wk/wv/wo = Wr/Wk/Wv/Wo, channel-mix reuses
	// wG/wD = CWk/CWv; LN1 = gAttn/bAttn, LN2 = gFFN/bFFN. rwCWr is the channel-mix receptance.
	rwCWr                                linear // channel-mix receptance CWr [Dim,Dim]
	rwMuR, rwMuK, rwMuV, rwCMuR, rwCMuK  buffer // token-shift interpolators μ [Dim]
	rwOmR, rwOmK, rwOmV, rwOmCR, rwOmCK  buffer // (1−μ) precomputed [Dim]
	rwW, rwU                             buffer // WKV per-channel decay w=exp(WLog) [Dim], bonus u [Dim]
	rwPrevTM, rwPrevCM, rwAA, rwBB, rwPP buffer // per-block RWKV recurrent state [Dim] (token-shift + WKV aa/bb/pp)
}

// decoderScratch is one complete generation of transient activation storage. Keeping ownership at
// generation granularity makes growth atomic: a partial allocation can be released without exposing
// a decoder whose fields mix old and new capacities.
type decoderScratch struct {
	rows                                                   int
	dx, xn, xn2, q, k, v_, qkv, attn, ao, gate, up, mo, gu *bufSlot
	moeGate, moeW, moeCol                                  *bufSlot
	residualWeights                                        *bufSlot
	mlaCQ, mlaQ, mlaComp, mlaLatent, mlaKV, mlaAttn        *bufSlot
	mlaLatentQ, mlaLatentOut                               *bufSlot
}

// Decoder holds a Llama's weights + KV cache as device-resident buffers and runs one batched decode
// step per token. Not safe for concurrent use — one Decoder per goroutine. Release when done.
type Decoder struct {
	hostExperts                                   *hostExperts
	eager                                         *generation.EagerDecode
	hostLogits                                    []float32
	ops                                           backendOps
	recurrentPos                                  int // committed position for Mamba, Mamba-2, Jamba and RWKV
	d, h, kvH, dk, kvDim, half, hidden, v, maxLen int
	qDim                                          int // attention Q/O width = h·dk; == d (model dim) unless head_dim is decoupled (Gemma)
	rotaryGain                                    float32
	profiledRotary                                bool
	rotaryDim                                     int // rotated channels/head; == dk for full RoPE (Llama), < dk for partial rotary (GPT-NeoX/Phi/StableLM)
	normGroups                                    int
	lnBias                                        bool // true ⇒ LayerNorm-with-bias norms (StableLM/Phi/StarCoder2); false ⇒ RMSNorm (Llama)
	ffnGELU                                       bool // true ⇒ 2-layer GELU MLP (fc→GELU→proj: GPT-NeoX/Phi/StarCoder2); false ⇒ SwiGLU (Llama/StableLM)
	ffnReLU2                                      bool // true ⇒ 2-layer squared-ReLU MLP (fc→relu²→proj: Nemotron); mutually exclusive with ffnGELU
	ffnGEGLU                                      bool // true ⇒ GeGLU MLP: down(GELU(gate)⊙up) — Gemma's GELU-gated variant of SwiGLU
	ffnGeGLUTanh                                  bool
	parallelRes                                   bool    // true ⇒ parallel residual: attn+FFN both read norm(x0), sum onto x (GPT-NeoX/Phi/Cohere); false ⇒ sequential (Llama)
	parallelTwoNorm                               bool    // parallel residual with SEPARATE attn/FFN norms both over x0 (GPT-NeoX); needs the FFN norm computed pre-attn-add
	qkNorm                                        bool    // true ⇒ RMSNorm on Q and K before RoPE (Qwen3 per-head, OLMo2 full-width); false otherwise
	qkNormFull                                    bool    // with qkNorm: true ⇒ one RMSNorm over the whole q/k projection (OLMo2), false ⇒ per-head (Qwen3)
	postNorm                                      bool    // true ⇒ post-norm blocks (OLMo2): sublayer reads the raw residual, its OUTPUT is normed before the add
	gemma3Images                                  bool    // a Gemma 3 decoder that can take image embeddings (GenerateGemma3Image)
	sandwich                                      bool    // true ⇒ sandwich norms (Gemma2): pre-norm the input (gAttn/gFFN) AND post-norm the output (gAttn2/gFFN2)
	attnCap                                       float32 // >0 ⇒ Gemma2 attention-logit soft-cap magnitude (via MHACap); 0 ⇒ plain MHA
	noRope                                        bool    // true ⇒ no rotary position embedding (MPT: position enters via ALiBi only)
	aliBiSlopes                                   buffer  // non-nil ⇒ per-head ALiBi slopes [heads]; attention runs via MHAALiBi (MPT)
	moe                                           bool    // true ⇒ the FFN sublayer is a sparse Mixture-of-Experts (Mixtral): route → experts → combine
	nExperts, topK                                int     // MoE expert count and experts-per-token (when moe)
	moeRaw                                        bool    // true ⇒ DeepSeek-V2 raw-softmax·routedScale gating (no top-k renormalization); false ⇒ Mixtral renorm
	moeSigmoid                                    bool
	residentMoE                                   bool
	moeSharedWidth                                int
	routedScale                                   float32 // DeepSeek-V2 routed-expert weight multiplier (routed_scaling_factor); 1 otherwise
	mla                                           bool    // true ⇒ DeepSeek-V2 Multi-head Latent Attention (rectangular, low-rank latent KV, decoupled RoPE)
	mlaCompact                                    bool    // cache one shared normalized latent and rotary key per token
	mlaPrefix                                     *mlaPromptCache
	mlaStreamPrefill                              bool    // backend supports tiled reconstruction of the compact F16 cache
	mlaTileReconstructed                          bool    // bound reconstructed F16 prompt scratch on M2 Pro
	mlaLongPrefill                                bool    // preserve the dense stem and first routed layer when widening long batched appends
	mamba                                         bool    // true ⇒ Mamba selective-state-space blocks (no attention, no KV cache; linear-time recurrent decode)
	dInner, mambaN, dConv, dtRank                 int     // Mamba block dims: inner width (e·d), SSM state size, conv kernel, Δ low-rank
	mamba2                                        bool    // true ⇒ Mamba-2 SSD blocks (scalar-per-head decay, grouped B/C, fused in_proj, gated RMSNorm)
	m2H, m2P, m2G, m2N, m2Conv, m2Inter, m2CD     int     // Mamba-2 dims: num_heads, head_dim, n_groups, state_size, conv kernel, intermediate, conv_dim
	rwkv                                          bool    // true ⇒ RWKV-4 blocks (WKV time-mix + gated squared-ReLU channel-mix; no attention/KV cache; O(1) recurrent)
	rwHidden                                      int     // RWKV channel-mix hidden width (CWk: Dim→Hidden, CWv: Hidden→Dim)
	jamba                                         bool    // true ⇒ Jamba hybrid stack: each layer is Mamba-mixer (jMamba) OR NoPE GQA attention, then a per-block MoE/dense FFN; sequential like Mamba
	qkNope, qkRope, vHead, qkHead                 int     // MLA per-head dims: nope/rope query-key parts, value width, qkHead=qkNope+qkRope
	qLoRA, kvLoRA                                 int     // MLA query/kv latent compression ranks (q_lora_rank / kv_lora_rank)
	mlaScale, mlaPosDiv                           float32 // MLA pre-softmax scale (1/√qkHead default) and the QKRope rope posDiv
	eps, posDiv, scale                            float32
	embMult                                       float32 // gathered embeddings ×= embMult (IBM Granite EmbeddingMult); 1 for everything else
	residualMult                                  float32
	residualWeights                               *bufSlot
	fastCachedAttention                           bool
	kvStorage                                     kvStorage
	metalKVLayout                                 metalKVLayout

	blocks                                                         []block
	out                                                            linear
	gFinal, bFinal, outBias, dinv                                  *bufSlot
	dx, xn, xn2, q, k, v_, attn, ao, gate, up, mo, logits          *bufSlot
	logitsRows                                                     int
	fullLogits                                                     growBuffer
	scratchRows                                                    int
	mlaScoreBytes                                                  int64
	mlaScores                                                      buffer
	fullScratch                                                    decoderScratch
	gu                                                             *bufSlot // fused gate|up GEMV output [·, 2·hidden] (nil unless ops.fusedGateUp)
	moeGate, moeW, moeCol                                          *bufSlot // sparse-MoE scratch: router logits [·,E], routing weights [·,E], one weight column [·]
	mlaCQ, mlaQ, mlaComp, mlaLatent, mlaKV, mlaAttn, mlaInv        *bufSlot // MLA scratch: compressed query, fused Q, kv_a out, normed kv latent, kv_b out, attn out, QKRope freqs
	mlaLatentQ, mlaLatentOut                                       *bufSlot
	mbXin, mbZ, mbXc, mbDtLow, mbDelta, mbB, mbC, mbY              *bufSlot       // Mamba scratch (rows=1): in_x, gate branch, conv+SiLU out, Δ_low, Δ, B, C, scan out
	m2Proj, m2Z, m2XBC, m2Dt, m2Xc, m2X, m2B, m2C, m2Y             *bufSlot       // Mamba-2 scratch (rows=1): in_proj out, gate z, conv input xBC, Δ pre-act, conv+SiLU out, value x, B, C, SSD out
	rwPreLNg, rwPreLNb                                             *bufSlot       // RWKV ln0 (pre-block-0 LayerNorm) γ/β
	rwMix, rwR, rwK, rwV, rwWkv, rwO, rwT1, rwT2, rwCr, rwCk, rwCv *bufSlot       // RWKV scratch (rows=1): token-shift mix, r/k/v, WKV out, time-mix out, 2 mix temps, chan-mix cr, ck [Hidden], cv
	qkv                                                            *bufSlot       // fused QKV output rows [·, d+2·kvDim] (§T613)
	pending                                                        recorder       // pre-encoded next-step command buffer (§T614)
	pendingPos                                                     int            // position pending encodes; -1 = none
	pendingLogits                                                  bool           // whether the pending step writes vocabulary logits
	table                                                          *tensor.Tensor // token embedding, host-side gather source
	invHost                                                        []float32      // RoPE inverse freqs (uploaded by allocScratch)
	embedHost                                                      []float32      // reusable single-token embedding upload row [d]
	mappedEmbed                                                    gguf.QuantTensor
	qwen35                                                         *qwen35Decoder // Qwen3.5 hybrid scratch; nil for other models
	mropeSections                                                  [4]int         // multimodal rotary sections of a dense decoder (PaddleOCR-VL); zero otherwise
	separateQKVOnly                                                bool
	embedBatchHost                                                 []float32 // reusable batched embedding upload rows, retained at the high-water row count
	// eagerGenerateResultControl retains the historical per-token logits allocations for same-binary benchmarks.
	eagerGenerateResultControl bool
	// eagerGeneratePrefillReadbackControl retains the historical first-token host sampling boundary.
	eagerGeneratePrefillReadbackControl bool
	topKIndices                         [256]int32
	topKValues                          [256]float32
	topKLogits                          [256]float64
	all                                 []buffer
	qweights                            []qweight // resident quantized weights (quant decoder)
}

// bufSlot wraps a buffer so the struct fields read naturally while sharing the release list.
type bufSlot struct{ b buffer }

// maxF32AttentionHead is the widest head the float32 recorder attention
// kernels accept. Wider heads attend over the binary16 cache instead.
const maxF32AttentionHead = 128

// growBuffer owns one backend buffer whose capacity grows only when a caller requests more
// elements. It is deliberately kept outside Decoder.all: growth releases the old buffer before
// allocating its exact replacement, while decoder Release handles the final owner explicitly.
type growBuffer struct {
	b buffer
	n int
}

func (g *growBuffer) ensure(ops *backendOps, n int) (buffer, error) {
	if g.b != nil && g.n >= n {
		return g.b, nil
	}
	g.release()
	b, err := ops.scratchBuffer(n)
	if err != nil {
		return nil, err
	}
	g.b, g.n = b, n
	return b, nil
}

func (g *growBuffer) release() {
	if g.b != nil {
		g.b.Release()
	}
	g.b, g.n = nil, 0
}

func logitsForRows(ops backendOps, resident buffer, residentRows int, overflow *growBuffer, rows, vocab int) (buffer, error) {
	if rows <= residentRows {
		return resident, nil
	}
	return overflow.ensure(&ops, rows*vocab)
}

// newDecoderCommon sets the geometry, RoPE frequencies and scratch buffers shared by the f32 and
// quantized constructors.
func newDecoderCommon(cfg nlp.LlamaConfig, tokEmb *tensor.Tensor, ops backendOps) (*Decoder, error) {
	return newDecoderWithHeadDim(cfg, tokEmb, ops, 0)
}

func newDecoderWithHeadDim(cfg nlp.LlamaConfig, tokEmb *tensor.Tensor, ops backendOps, headDim int) (*Decoder, error) {
	d := &Decoder{
		ops: ops,
		d:   cfg.Dim, h: cfg.Heads, kvH: cfg.KVHeads, hidden: cfg.Hidden, v: cfg.Vocab,
		maxLen: cfg.Ctx, eps: float32(cfg.Eps), table: tokEmb,
		pendingPos: -1, embMult: 1, embedHost: make([]float32, cfg.Dim), mropeSections: cfg.MRoPESections,
	}
	if d.kvH <= 0 {
		d.kvH = d.h
	}
	if d.h <= 0 || (headDim == 0 && d.d%d.h != 0) {
		return nil, fmt.Errorf("nlp/gpu(%s): dim %d not divisible by heads %d", ops.name, d.d, d.h)
	}
	if headDim == 0 {
		headDim = d.d / d.h
	}
	d.dk = headDim
	d.qDim = d.h * d.dk
	d.kvDim = d.kvH * d.dk
	d.half = d.dk / 2
	d.rotaryDim = d.dk // full RoPE by default; partial-rotary constructors override before allocScratch
	// YaRN scales rotated queries and keys by m, so attention logits by m².
	ropeGain := cfg.RoPEMagnitude()
	d.scale = float32(ropeGain * ropeGain / math.Sqrt(float64(d.dk)))

	invF64, posDiv64 := backend.RoPEFreqs(d.dk, cfg.RoPE(d.h, 0))
	d.rotaryGain = 1
	if profile := cfg.RoPE(d.h, 0).Profile; profile != nil {
		if ops.name != string(backend.Metal) {
			return nil, fmt.Errorf("nlp/gpu(%s): backend lacks LongRoPE and partial split-half rotary", ops.name)
		}
		var gain float64
		var err error
		invF64, gain, err = profile.Frequencies(d.dk, cfg.RopeBase)
		if err != nil {
			return nil, err
		}
		d.rotaryGain, d.rotaryDim, d.profiledRotary = float32(gain), profile.Channels, true
	}
	d.invHost = make([]float32, len(invF64))
	for i := range d.invHost {
		d.invHost[i] = float32(invF64[i])
	}
	d.posDiv = float32(posDiv64)
	return d, nil
}

// ropeQK records RoPE over the q and k bands of the fused QKV buffer in one pass: full rotary
// (RoPEPair) when rotaryDim == dk (Llama), else partial rotary (RoPEPartialPair — only the first
// rotaryDim channels of each head rotate; GPT-NeoX/Phi/StableLM). inv (d.dinv) is sized to
// rotaryDim/2 so the same buffer feeds both.
// recordFFN records the feed-forward sublayer with the residual-add epilogue (dx += ffn(xn2)):
// a 2-layer GELU MLP (fc → GELU → proj, GPT-NeoX/Phi/StarCoder2) when ffnGELU, else the SwiGLU
// (silu(gate)·up → down, Llama/StableLM). wG/wU/wD are c_fc/·/c_proj or gate/up/down accordingly.
// recordQKVProj records the fused QKV projection (xn·Wqkv) plus its optional bias — the bias is
// added BEFORE RoPE, per the [q|k|v] band layout (GPT-NeoX/Phi/StarCoder2 have biased q/k/v).
// recordAttnNorm produces the attention sublayer's input in d.xn. Pre-norm (Llama & most): xn =
// norm(x0) (plus norm2(x0)→xn2 for two-norm parallel). Post-norm (OLMo2): attention reads the RAW
// residual, so xn is just a copy of x0 and the norm happens later on the attention output.
func (d *Decoder) recordAttnNorm(r recorder, b block, rows int) error {
	if d.postNorm {
		return r.Blit(d.dx.b, 0, d.xn.b, 0, rows*d.d)
	}
	e := d.norm(r, d.dx.b, b.gAttn, b.bAttn, d.xn.b, rows)
	if d.parallelTwoNorm { // norm2(x0) BEFORE the attn add, for the FFN branch
		e = firstErr(e, d.norm(r, d.dx.b, b.gFFN, b.bFFN, d.xn2.b, rows))
	}
	return e
}

func (d *Decoder) recordQKVProjWith(r recorder, w linear, bias buffer, rows int) error {
	e := w.record(r, d.xn.b, d.qkv.b, rows)
	if bias != nil {
		e = firstErr(e, recordBarrier(r), r.AddBias(d.qkv.b, bias, d.qkv.b, rows, d.qDim+2*d.kvDim))
	}
	return e
}

func (d *Decoder) recordSeparateProjections(r recorder, b block, rows int) error {
	e := firstErr(
		b.wq.record(r, d.xn.b, d.q.b, rows),
		b.wk.record(r, d.xn.b, d.k.b, rows),
		b.wv.record(r, d.xn.b, d.v_.b, rows),
	)
	if b.qBias != nil {
		e = firstErr(e, r.AddBias(d.q.b, b.qBias, d.q.b, rows, d.qDim))
	}
	if b.kBias != nil {
		e = firstErr(e, r.AddBias(d.k.b, b.kBias, d.k.b, rows, d.kvDim))
	}
	if b.vBias != nil {
		e = firstErr(e, r.AddBias(d.v_.b, b.vBias, d.v_.b, rows, d.kvDim))
	}
	return e
}

func (d *Decoder) recordSeparateQKV(r recorder, b block, rows int) error {
	e := d.recordSeparateProjections(r, b, rows)
	if e != nil || b.qkNormAfterRoPE {
		return e
	}
	return d.recordSeparateQKNorm(r, b, rows)
}

func (d *Decoder) recordSeparateQKNorm(r recorder, b block, rows int) error {
	if used, err := d.recordQKHeads(r, b, d.q.b, d.k.b, rows, d.qDim, d.kvDim, 0); used {
		return err
	}
	var e error
	if b.qN != nil {
		e = r.RMSNorm(d.q.b, b.qN, d.q.b, rows*d.h, d.dk, b.qNEps)
	}
	if b.kN != nil {
		e = firstErr(e, r.RMSNorm(d.k.b, b.kN, d.k.b, rows*d.kvH, d.dk, b.kNEps))
	}
	return e
}

func (d *Decoder) recordMappedQKVAppend(r recorder, b block, pos int) (bool, error) {
	if !b.ropeInterleaved || d.kvStorage != kvF16 || d.noRope || d.rotaryDim != d.dk ||
		b.qBias != nil || b.kBias != nil || b.vBias != nil || b.qN != nil || b.kN != nil {
		return false, nil
	}
	fused, ok := r.(interface {
		MappedQKVAppend(x buffer, q, k, v qweight, query, inv, kc, vc buffer, dk, pos, cacheOffset int, posDiv float32) (bool, error)
	})
	if !ok {
		return false, nil
	}
	q, qok := b.wq.(quantLinear)
	k, kok := b.wk.(quantLinear)
	v, vok := b.wv.(quantLinear)
	if !qok || !kok || !vok {
		return false, nil
	}
	return fused.MappedQKVAppend(d.xn.b, q.w, k.w, v.w, d.q.b, d.dinv.b, b.kC, b.vC,
		d.dk, pos, pos*d.kvDim, d.posDiv)
}

type rotaryPairRecorder interface {
	RotaryPair(q, k, inv buffer, seq, qStride, kStride, headsQ, offQ, headsK, offK, headDim, rotaryDim, pos int, posDiv, gain float32) error
}

func (d *Decoder) recordProfiledRotary(r recorder, q, k, inv buffer, rows, qStride, kStride, qOff, kOff, pos int) error {
	rotary, ok := r.(rotaryPairRecorder)
	if !ok {
		return fmt.Errorf("nlp/gpu(%s): recorder lacks profiled split-half rotary", d.ops.name)
	}
	return rotary.RotaryPair(q, k, inv, rows, qStride, kStride, d.h, qOff, d.kvH, kOff,
		d.dk, d.rotaryDim, pos, d.posDiv, d.rotaryGain)
}

func (d *Decoder) rotaryInverseFor(b block) buffer {
	if b.rotaryInverse != nil {
		return b.rotaryInverse
	}
	return d.dinv.b
}

func (d *Decoder) recordSeparateRotary(r recorder, b block, start, rows, pos int) error {
	if d.profiledRotary {
		return d.recordProfiledRotary(r, d.q.b, d.k.b, d.rotaryInverseFor(b), rows, d.qDim, d.kvDim, start*d.qDim, start*d.kvDim, pos)
	}
	if b.ropeInterleaved {
		rope, ok := r.(interface {
			RoPEInterleavedQK(q, k, inv buffer, start, rows, heads, kvHeads, dk, pos int, posDiv float32) error
		})
		if !ok {
			return fmt.Errorf("nlp/gpu(%s): recorder lacks interleaved rotary", d.ops.name)
		}
		return rope.RoPEInterleavedQK(d.q.b, d.k.b, d.dinv.b, start, rows, d.h, d.kvH, d.dk, pos, d.posDiv)
	}
	inv := d.rotaryInverseFor(b)
	err := firstErr(
		r.RoPEAt(d.q.b, inv, d.q.b, start*d.qDim, rows, d.qDim, d.h, d.dk, d.half, pos, d.posDiv),
		r.RoPEAt(d.k.b, inv, d.k.b, start*d.kvDim, rows, d.kvDim, d.kvH, d.dk, d.half, pos, d.posDiv),
	)
	if err != nil || !b.qkNormAfterRoPE {
		return err
	}
	return firstErr(recordBarrier(r), d.recordSeparateQKNorm(r, b, rows), recordBarrier(r))
}

func (d *Decoder) recordQKHeads(r recorder, b block, q, k buffer, seq, strideQ, strideK, offsetK int) (bool, error) {
	qk, ok := r.(interface {
		QKHeadNorm(q, k, qGain, kGain buffer, seq, strideQ, strideK, offsetK, headsQ, headsK, dim int, qEps, kEps float32) error
	})
	if !ok || d.qkNormFull || b.qN == nil || b.kN == nil {
		return false, nil
	}
	return true, firstErr(recordBarrier(r), qk.QKHeadNorm(q, k, b.qN, b.kN, seq, strideQ, strideK, offsetK,
		d.h, d.kvH, d.dk, b.qNEps, b.kNEps), recordBarrier(r))
}

// recordQKNorm records Qwen3's per-head RMSNorm on the Q and K bands of the fused QKV buffer,
// applied BEFORE RoPE. Each head's dk channels are normed independently with a shared gain — the
// reference reshapes [seq, heads·dk] → [seq·heads, dk], RMSNorms, reshapes back. The heads of one
// token are contiguous but tokens are stride-separated inside qkv, so we Copy2D the band out to a
// packed [seq, band] scratch (reusing d.q / d.k, unused in the fused path until after RoPE),
// RMSNorm it as seq·heads rows of dk, and Copy2D it back. No-op when qkNorm is unset.
func (d *Decoder) recordQKNorm(r recorder, b block, seq, stride int) error {
	if !d.qkNorm {
		return nil
	}
	if used, err := d.recordQKHeads(r, b, d.qkv.b, d.qkv.b, seq, stride, stride, d.qDim); used {
		return err
	}
	// rows×dim for the RMSNorm: OLMo2 norms the WHOLE q/k projection as one vector (rows=seq,
	// dim=qDim/kvDim, gain [qDim]/[kvDim]); Qwen3 norms each head (rows=seq·heads, dim=dk, gain [dk]).
	qRows, qCols, kRows, kCols := seq*d.h, d.dk, seq*d.kvH, d.dk
	if d.qkNormFull {
		qRows, qCols, kRows, kCols = seq, d.qDim, seq, d.kvDim
	}
	normalizeBand := func(gain, scratch buffer, offset, width, rows, cols int, eps float32) error {
		if gain == nil {
			return nil
		}
		return firstErr(
			r.Copy2D(d.qkv.b, offset, stride, scratch, 0, width, seq, width),
			r.RMSNorm(scratch, gain, scratch, rows, cols, eps),
			r.Copy2D(scratch, 0, width, d.qkv.b, offset, stride, seq, width),
		)
	}
	return firstErr(
		normalizeBand(b.qN, d.q.b, 0, d.qDim, qRows, qCols, b.qNEps),
		normalizeBand(b.kN, d.k.b, d.qDim, d.kvDim, kRows, kCols, b.kNEps),
	)
}

// SetFastCachedAttention enables a different float32 softmax reduction for
// multi-token appends to a binary16 KV cache on Apple M2. It can change
// logits and generated text. On M2 Pro, the compact DeepSeek-V2-Lite decoder
// can reconstruct per-head K/V in tiles at 2,048–32,768 visible keys and
// use key-blocked latent attention above that range. Direct generation and
// full-row scoring can split fresh and cached prompts into batches of up to
// 2,048 rows. On eligible resident models, complete 1,024- or
// 2,048-row tiles can extend streamed attention in later blocks through
// 65,536 keys. The batched decoder uses [WithMetalFastCachedAttentionRows].
// Set the mode before starting a sequence. Recompute the prefix at position
// zero to replay a sequence entirely under a different mode.
func (d *Decoder) SetFastCachedAttention(enabled bool) {
	if enabled != d.fastCachedAttention {
		d.mlaPrefix.truncate(0)
		if q := d.qwen35; q != nil && q.prefix != nil {
			q.prefix.clear()
		}
		d.fastCachedAttention = enabled
	}
}

// Initial prefill can pass kvF32 to consume its uncompressed K/V rows.
func (d *Decoder) recordMHAStorage(r recorder, features *modelRecorders, q, kC, vC, o, sinks buffer, sq, sk, window int, storage kvStorage) error {
	return d.recordMHAMasked(r, features, q, kC, vC, o, sinks, sq, sk, window, storage, true)
}

// recordMHAMasked records attention of sq query rows ending at key sk. A
// non-causal block also sees the keys after each row; a sliding window still
// trails each row's own position.
func (d *Decoder) recordMHAMasked(r recorder, features *modelRecorders, q, kC, vC, o, sinks buffer, sq, sk, window int, storage kvStorage, causal bool) error {
	mask := 1
	if !causal {
		if sinks != nil || d.aliBiSlopes != nil || d.attnCap > 0 || storage == kvQ8 {
			return fmt.Errorf("nlp/gpu(%s): bidirectional attention needs plain float16 or float32 keys", d.ops.name)
		}
		mask = 0
	}
	if sinks != nil {
		sr, ok := r.(sinkF16KVRecorder)
		if storage != kvF16 || !ok {
			return fmt.Errorf("nlp/gpu(%s): learned attention sinks require a binary16 KV recorder", d.ops.name)
		}
		if err := recordBarrier(r); err != nil {
			return err
		}
		return sr.MHAWithSinksF16KV(q, kC, vC, sinks, o, sq, sk, d.h, d.kvH, d.dk, window, d.scale)
	}
	if d.aliBiSlopes != nil {
		return features.alibi.MHAALiBi(q, kC, vC, o, d.aliBiSlopes, sq, sk, d.qDim, d.h, d.kvH, d.dk, 1, window, d.scale)
	}
	if d.attnCap > 0 {
		return features.capped.MHACap(q, kC, vC, o, sq, sk, d.qDim, d.h, d.kvH, d.dk, 1, window, d.scale, d.attnCap)
	}
	if storage == kvQ8 {
		qr, ok := r.(q8KVRecorder)
		if !ok {
			return fmt.Errorf("nlp/gpu(%s): Q8 KV cache requires recorder attention capability", d.ops.name)
		}
		if window != 0 {
			return fmt.Errorf("nlp/gpu(%s): Q8 KV attention does not support a sliding window", d.ops.name)
		}
		return qr.MHAQ8KV(q, kC, vC, o, sq, sk, d.h, d.kvH, d.dk, d.scale)
	}
	if storage == kvF16 {
		if window == 0 && causal && d.fastCachedAttention && sq > 1 && sk > sq {
			if fast, ok := r.(fastCachedAttentionRecorder); ok {
				return fast.FastCachedAttentionF16KV(q, kC, vC, o, sq, sk, d.h, d.kvH, d.dk, d.scale)
			}
		}
		fr, ok := r.(f16KVRecorder)
		if !ok {
			return fmt.Errorf("nlp/gpu(%s): f16 KV cache requires recorder conversion/attention capability", d.ops.name)
		}
		return fr.MHAF16KV(q, kC, vC, o, sq, sk, d.qDim, d.h, d.kvH, d.dk, mask, window, d.scale)
	}
	return r.MHA(q, kC, vC, o, sq, sk, d.qDim, d.h, d.kvH, d.dk, mask, window, d.scale)
}

func (d *Decoder) recordKVPairBlit(r recorder,
	kSrc buffer, kSrcOff int, vSrc buffer, vSrcOff int,
	kDst, vDst buffer, dstOff, n int,
) error {
	if d.kvStorage != kvF32 {
		return d.recordKVPairCopy2D(r, kSrc, kSrcOff, n, vSrc, vSrcOff, n, kDst, vDst, dstOff, n, 1, n)
	}
	return firstErr(
		r.Blit(kSrc, kSrcOff, kDst, dstOff, n),
		r.Blit(vSrc, vSrcOff, vDst, dstOff, n),
	)
}

func (d *Decoder) recordKVPairCopy2D(r recorder,
	kSrc buffer, kSrcOff, kSrcStride int,
	vSrc buffer, vSrcOff, vSrcStride int,
	kDst, vDst buffer, dstOff, dstStride, rows, rowFloats int,
) error {
	if d.kvStorage != kvF32 {
		// Compact cache writes read the rotated keys produced by the preceding RoPE.
		if err := recordBarrier(r); err != nil {
			return err
		}
	}
	if d.kvStorage == kvQ8 {
		qr, ok := r.(q8KVRecorder)
		if !ok {
			return fmt.Errorf("nlp/gpu(%s): Q8 KV cache requires recorder append capability", d.ops.name)
		}
		return qr.PackQ8KVPair(kSrc, kSrcOff, kSrcStride, vSrc, vSrcOff, vSrcStride,
			kDst, vDst, dstOff, dstStride, rows, rowFloats)
	}
	if d.kvStorage == kvF32 {
		return firstErr(
			r.Copy2D(kSrc, kSrcOff, kSrcStride, kDst, dstOff, dstStride, rows, rowFloats),
			r.Copy2D(vSrc, vSrcOff, vSrcStride, vDst, dstOff, dstStride, rows, rowFloats),
		)
	}
	fr, ok := r.(f16KVRecorder)
	if !ok {
		return fmt.Errorf("nlp/gpu(%s): f16 KV cache requires recorder conversion capability", d.ops.name)
	}
	return fr.Copy2DF32ToF16Pair(
		kSrc, kSrcOff, kSrcStride,
		vSrc, vSrcOff, vSrcStride,
		kDst, dstOff, dstStride,
		vDst, dstOff, dstStride,
		rows, rowFloats,
	)
}

// recordOProj records the attention output projection and the residual update,
// including any output bias.
func (d *Decoder) recordOProj(r recorder, b block, rows int) error {
	return d.recordOutputProjection(r, b, d.attn.b, rows)
}

func (d *Decoder) recordOutputProjection(r recorder, b block, input buffer, rows int) error {
	if d.postNorm || d.sandwich || b.gAttn2 != nil {
		// Output-normed residual: ao = attn·Wo → norm(ao) → dx += ao. OLMo2 post-norm reuses gAttn;
		// Gemma2 sandwich has a SEPARATE post_attention_layernorm gain (gAttn2), the input already
		// having been pre-normed with gAttn.
		g, bta := b.gAttn, b.bAttn
		if d.sandwich || b.gAttn2 != nil {
			g, bta = b.gAttn2, nil
		}
		return firstErr(
			b.wo.record(r, input, d.ao.b, rows),
			recordBarrier(r),
			d.norm(r, d.ao.b, g, bta, d.ao.b, rows),
			recordBarrier(r),
			d.binElem(r, d.dx.b, d.ao.b, d.dx.b, binaryAdd, rows, d.d),
		)
	}
	if d.residualWeights != nil {
		return d.recordScaledResidual(r, b.wo, input, d.ao.b, rows)
	}
	e := b.wo.recordAdd(r, input, d.ao.b, d.dx.b, rows, d.d)
	if b.oBias != nil {
		e = firstErr(e, r.AddBias(d.dx.b, b.oBias, d.dx.b, rows, d.d))
	}
	return e
}

// recordAttentionFFN keeps a fused projection epilogue when available.
// Otherwise the residual add and the FFN input norm can share one dispatch.
func (d *Decoder) recordAttentionFFN(r recorder, experts expertMixRecorder, b block, rows int) error {
	fused, ok := r.(interface {
		ResidualRMSNorm(residual, update, gain, out buffer, rows, dim int, eps float32) (bool, error)
	})
	if !ok || d.normGroups > 1 || d.lnBias || d.postNorm || d.sandwich || d.parallelRes || d.parallelTwoNorm ||
		b.oBias != nil || b.gAttn2 != nil || b.moeRouter != nil || d.residualWeights != nil {
		return firstErr(d.recordOProj(r, b, rows), recordBarrier(r), d.recordFFNSublayer(r, experts, b, rows))
	}
	if q, ok := b.wo.(quantLinear); ok {
		if err := q.accumulate(r, d.attn.b, d.dx.b, rows); err != gpudecode.ErrQuantAccUnsupported {
			if err != nil {
				return err
			}
			return firstErr(recordBarrier(r), d.recordFFNSublayer(r, experts, b, rows))
		}
	} else {
		return firstErr(d.recordOProj(r, b, rows), recordBarrier(r), d.recordFFNSublayer(r, experts, b, rows))
	}
	if err := firstErr(b.wo.record(r, d.attn.b, d.ao.b, rows), recordBarrier(r)); err != nil {
		return err
	}
	used, err := fused.ResidualRMSNorm(d.dx.b, d.ao.b, b.gFFN, d.xn2.b, rows, d.d, d.eps)
	if err != nil {
		return err
	}
	if used {
		return firstErr(recordBarrier(r), d.recordFFN(r, b, d.xn2.b, rows))
	}
	return firstErr(d.binElem(r, d.dx.b, d.ao.b, d.dx.b, binaryAdd, rows, d.d),
		recordBarrier(r), d.recordFFNSublayer(r, experts, b, rows))
}

// recordDownProj records the FFN down-projection's residual epilogue: dx += act·Wdown, either fused
// (pre-norm) or, for OLMo2 post-norm, as mo = act·Wdown → post_feedforward_layernorm(mo) → dx += mo.
func (d *Decoder) recordDownProj(r recorder, b block, rows int) error {
	if d.postNorm || d.sandwich || b.gFFN2 != nil {
		g, bta := b.gFFN, b.bFFN
		if d.sandwich || b.gFFN2 != nil {
			g, bta = b.gFFN2, nil // Gemma2 post_feedforward_layernorm (input pre-normed with gFFN)
		}
		return firstErr(
			b.wD.record(r, d.gate.b, d.mo.b, rows),
			recordBarrier(r),
			d.norm(r, d.mo.b, g, bta, d.mo.b, rows),
			recordBarrier(r),
			d.binElem(r, d.dx.b, d.mo.b, d.dx.b, binaryAdd, rows, d.d),
		)
	}
	if d.residualWeights != nil {
		return d.recordScaledResidual(r, b.wD, d.gate.b, d.mo.b, rows)
	}
	return b.wD.recordAdd(r, d.gate.b, d.mo.b, d.dx.b, rows, d.d)
}

func (d *Decoder) recordScaledResidual(r recorder, proj linear, in, update buffer, rows int) error {
	axpy, ok := r.(rowAxpyRecorder)
	if !ok {
		return fmt.Errorf("nlp/gpu(%s): recorder cannot apply the residual multiplier", d.ops.name)
	}
	return firstErr(proj.record(r, in, update, rows), recordBarrier(r),
		axpy.RowAxpy(d.dx.b, update, d.residualWeights.b, rows, d.d))
}

// recordLogits records the final projection to logits (xn·Out) plus the optional output bias
// (Phi's biased untied lm_head; nil ⇒ no bias, as for Llama/StableLM/StarCoder2).
func (d *Decoder) recordLogits(r recorder, logits buffer, rows int) error {
	return d.recordLogitsFrom(r, d.xn.b, logits, rows)
}

func (d *Decoder) recordLogitsFrom(r recorder, normalized, logits buffer, rows int) error {
	e := d.out.record(r, normalized, logits, rows)
	if d.outBias != nil {
		e = firstErr(e, r.AddBias(logits, d.outBias.b, logits, rows, d.v))
	}
	return e
}

// recordPrefillLogits normalizes residuals and projects their logits. The compact fast path
// uses its one-row projection for the sampling row, just as StepNLast does.
func (d *Decoder) recordPrefillLogits(r recorder, logits buffer, rows int) error {
	if err := firstErr(d.norm(r, d.dx.b, d.gFinal.b, d.bFinalBeta(), d.xn.b, rows),
		d.recordLogits(r, logits, rows)); err != nil {
		return err
	}
	if !d.fastCachedAttention || !d.mlaStreamPrefill || rows <= d.logitsRows {
		return nil
	}
	// The multirow destination is the overflow buffer. The resident
	// vocabulary row remains available for the same matvec as sampling.
	// Preserve every normalized row in xn for StepNHidden.
	return firstErr(recordBarrier(r),
		r.Blit(d.dx.b, (rows-1)*d.d, d.dx.b, 0, d.d), recordBarrier(r),
		d.norm(r, d.dx.b, d.gFinal.b, d.bFinalBeta(), d.xn2.b, 1),
		d.recordLogitsFrom(r, d.xn2.b, d.logits.b, 1), recordBarrier(r),
		r.Blit(d.logits.b, 0, logits, (rows-1)*d.v, d.v))
}

// recordFFNSublayer records the FFN norm + the FFN with its residual-add epilogue. Sequential
// (Llama/StableLM/StarCoder2): norm the post-attention residual, then FFN(that). PARALLEL residual
// (Phi/Cohere one-norm): the FFN reuses the SAME normed input as attention (d.xn = norm(x0), which
// survives attention since recordOProj writes dx, not xn) and adds onto the residual in parallel —
// no second norm. Both leave dx += FFN(·).
func (d *Decoder) recordFFNSublayer(r recorder, experts expertMixRecorder, b block, rows int) error {
	return d.recordFFNRows(r, experts, b, rows, nil)
}

// selected lists the only rows needed after this block. An empty slice
// means all rows. Keep dense products at their original batch size.
func (d *Decoder) recordFFNRows(r recorder, experts expertMixRecorder, b block, rows int, selected []int) error {
	if b.moeRouter != nil || b.hostMoE != nil {
		// sparse MoE — per BLOCK (DeepSeek-V2 mixes dense and MoE layers): pre-norm, then route →
		// per-expert SwiGLU → weighted combine (+ optional shared expert).
		if e := d.norm(r, d.dx.b, b.gFFN, b.bFFN, d.xn2.b, rows); e != nil {
			return e
		}
		return d.recordMoE(r, experts, b, d.xn2.b, rows, selected)
	}
	if d.postNorm {
		return d.recordFFN(r, b, d.dx.b, rows) // post-norm: FFN reads the raw residual; recordDownProj norms its output
	}
	if d.parallelRes {
		return d.recordFFN(r, b, d.xn.b, rows) // parallel: FFN(norm(x0)), same norm as attn
	}
	if d.parallelTwoNorm {
		return d.recordFFN(r, b, d.xn2.b, rows) // two-norm parallel: xn2 = norm2(x0), computed pre-attn-add
	}
	if e := d.norm(r, d.dx.b, b.gFFN, b.bFFN, d.xn2.b, rows); e != nil {
		return e
	}
	if e := recordBarrier(r); e != nil {
		return e
	}
	return d.recordFFN(r, b, d.xn2.b, rows)
}

// recordMoE computes router logits from the normalized input and adds the
// weighted expert outputs to the residual. Resident expert banks use indexed
// routing. Individual expert weights use the recorder's per-expert dispatch.
func (d *Decoder) recordMoE(r recorder, experts expertMixRecorder, b block, in buffer, rows int, selected []int) error {
	if err := d.recordRoutedMoE(r, experts, b, in, rows, selected); err != nil {
		return err
	}
	if b.moeShared.wG == nil {
		return nil
	}
	// Shared experts run on every token and can have their own hidden width.
	s := b.moeShared
	e := firstErr(
		s.wG.record(r, in, d.gate.b, rows),
		s.wU.record(r, in, d.up.b, rows),
		recordBarrier(r),
		d.binElem(r, d.gate.b, d.up.b, d.gate.b, binarySwiGLU, rows, b.moeSharedWidth),
		recordBarrier(r),
	)
	if b.moeSharedGate == nil {
		return firstErr(e, s.wD.recordAdd(r, d.gate.b, d.mo.b, d.dx.b, rows, d.d))
	}
	if err := firstErr(e, s.wD.record(r, d.gate.b, d.mo.b, rows)); err != nil {
		return err
	}
	// The fused operation reads the down projection and orders that
	// dependency itself. The separate gate can run alongside down.
	if fused, ok := r.(sharedExpertRecorder); ok {
		if gate, ok := b.moeSharedGate.(f32Linear); ok && gate.n == 1 && gate.k == d.d {
			if used, err := fused.SharedExpertAdd(in, gate.w, d.mo.b, d.dx.b, rows, d.d); used || err != nil {
				return err
			}
		}
	}
	return firstErr(
		b.moeSharedGate.record(r, in, d.moeCol.b, rows),
		recordBarrier(r),
		r.Unary(d.moeCol.b, d.moeCol.b, unarySigmoid),
		recordBarrier(r),
		r.(rowAxpyRecorder).RowAxpy(d.dx.b, d.mo.b, d.moeCol.b, rows, d.d),
	)
}

func (d *Decoder) recordRoutedMoE(r recorder, experts expertMixRecorder, b block, in buffer, rows int, selected []int) error {
	if b.hostMoE != nil {
		return d.recordHostExperts(r, b.hostMoE, in, rows)
	}
	if b.moeBank != nil {
		if err := recordBarrier(r); err != nil {
			return err
		}
		if err := b.moeRouter.record(r, in, d.moeGate.b, rows); err != nil {
			return err
		}
		if err := recordBarrier(r); err != nil {
			return err
		}
		if b.routerBias != nil {
			if err := r.AddBias(d.moeGate.b, b.routerBias, d.moeGate.b, rows, d.nExperts); err != nil {
				return err
			}
			if err := recordBarrier(r); err != nil {
				return err
			}
		}
		if b.expertBias[0] != nil {
			native, ok := r.(interface {
				MoEAddBiasedMXFP4(x, logits, residual, gateBias, upBias, downBias buffer,
					weights qweight, rows, topK int, scale float32) error
			})
			if !ok {
				return missingRecorderFeature(d.ops.name, "biased MXFP4 experts")
			}
			return native.MoEAddBiasedMXFP4(in, d.moeGate.b, d.dx.b,
				b.expertBias[0], b.expertBias[1], b.expertBias[2], b.moeBank, rows, d.topK, d.routedScale)
		}
		if len(selected) > 0 && len(selected) < rows {
			if partial, ok := r.(moeRowRecorder); ok {
				return partial.MoEAddSelected(in, d.moeGate.b, d.dx.b, b.moeSelectionBias, b.moeBank,
					rows, selected, d.topK, d.moeRaw, d.moeSigmoid, d.routedScale)
			}
		}
		native, ok := r.(gpudecode.MoERecorder)
		if !ok {
			return missingRecorderFeature(d.ops.name, "resident MoE")
		}
		return native.MoEAdd(in, d.moeGate.b, d.dx.b, b.moeSelectionBias, b.moeBank, rows,
			d.topK, d.moeRaw, d.moeSigmoid, d.routedScale)
	}
	e := b.moeRouter.record(r, in, d.moeGate.b, rows) // [rows, nExperts] router logits
	e = firstErr(e, experts.MoEGate(d.moeGate.b, d.moeW.b, rows, d.nExperts, d.topK, boolToInt(d.moeRaw), d.routedScale))
	sh, canFuse := r.(swiGLUHalvesRecorder)
	for ex := range b.moeExperts {
		xp := b.moeExperts[ex]
		if xp.wGU != nil && canFuse {
			// Column-fused expert gate|up: one gated GEMV into gu = [·, 2·hidden] then SwiGLU over its
			// halves — halves the per-expert projection launches (the loop launches every expert, most
			// gated-out but still launched). Gating zeros non-routed rows, so SwiGLUHalves(0)=0. Bit-exact.
			e = firstErr(e,
				xp.wGU.recordMoE(r, in, d.gu.b, rows, d.moeW.b, d.nExperts, ex),
				sh.SwiGLUHalves(d.gu.b, d.gate.b, rows, d.hidden),
				xp.wD.recordMoE(r, d.gate.b, d.mo.b, rows, d.moeW.b, d.nExperts, ex),
				r.Copy2D(d.moeW.b, ex, d.nExperts, d.moeCol.b, 0, 1, rows, 1),
				experts.RowAxpy(d.dx.b, d.mo.b, d.moeCol.b, rows, d.d),
			)
			continue
		}
		e = firstErr(e,
			xp.wG.recordMoE(r, in, d.gate.b, rows, d.moeW.b, d.nExperts, ex),
			xp.wU.recordMoE(r, in, d.up.b, rows, d.moeW.b, d.nExperts, ex),
			d.binElem(r, d.gate.b, d.up.b, d.gate.b, binarySwiGLU, rows, d.hidden), // silu(gate)·up
			xp.wD.recordMoE(r, d.gate.b, d.mo.b, rows, d.moeW.b, d.nExperts, ex),   // expert output → mo
			r.Copy2D(d.moeW.b, ex, d.nExperts, d.moeCol.b, 0, 1, rows, 1),          // extract weight column [rows]
			experts.RowAxpy(d.dx.b, d.mo.b, d.moeCol.b, rows, d.d),                 // dx += w_ex · expert_ex
		)
	}
	return e
}

func (d *Decoder) recordMLAInputs(r recorder, b block, residual buffer, pos, rows int, rotate bool) error {
	H, qkH, nope, rope := d.h, d.qkHead, d.qkNope, d.qkRope
	qDim := H * qkH
	e := d.norm(r, residual, b.gAttn, b.bAttn, d.xn.b, rows) // input_layernorm → xn

	if b.wq != nil {
		e = firstErr(e, b.wq.record(r, d.xn.b, d.mlaQ.b, rows))
	} else {
		e = firstErr(e,
			b.wqA.record(r, d.xn.b, d.mlaCQ.b, rows),
			r.RMSNorm(d.mlaCQ.b, b.gQA, d.mlaCQ.b, rows, d.qLoRA, d.eps),
			b.wqB.record(r, d.mlaCQ.b, d.mlaQ.b, rows),
		)
	}
	if rotate {
		for h := 0; h < H; h++ {
			e = firstErr(e, r.RoPEAt(d.mlaQ.b, d.mlaInv.b, d.mlaQ.b, h*qkH+nope, rows, qDim, 1, rope, rope/2, pos, d.mlaPosDiv))
		}
	}

	return firstErr(e, d.recordMLAKV(r, b, pos, rows, rotate))
}

func (d *Decoder) recordMLAKV(r recorder, b block, pos, rows int, rotate bool) error {
	rope, compW := d.qkRope, d.kvLoRA+d.qkRope
	e := b.wkvA.record(r, d.xn.b, d.mlaComp.b, rows)
	if rotate {
		e = firstErr(e, r.RoPEAt(d.mlaComp.b, d.mlaInv.b, d.mlaComp.b, d.kvLoRA, rows, compW, 1, rope, rope/2, pos, d.mlaPosDiv))
	}
	// The rotary suffix belongs to the cache, outside the normalized latent.
	if norm, ok := r.(interface {
		RMSNormRows(x, g, out buffer, rows, dim, stride int, eps float32) error
	}); ok {
		return firstErr(e, recordBarrier(r), norm.RMSNormRows(d.mlaComp.b, b.gKvA, d.mlaLatent.b, rows, d.kvLoRA, compW, d.eps))
	}
	e = firstErr(e,
		r.Copy2D(d.mlaComp.b, 0, compW, d.mlaLatent.b, 0, d.kvLoRA, rows, d.kvLoRA), // extract kv_latent
		r.RMSNorm(d.mlaLatent.b, b.gKvA, d.mlaLatent.b, rows, d.kvLoRA, d.eps),
	)
	return e
}

// A cache-only append stops after the last layer's KV projection. No
// later layer consumes its queries, attention output or expert activations.
func (d *Decoder) recordLatentCacheInputs(r recorder, b block, rows int) error {
	if err := d.norm(r, d.dx.b, b.gAttn, b.bAttn, d.xn.b, rows); err != nil {
		return err
	}
	return d.recordMLAKV(r, b, 0, rows, false)
}

// Rotate only this span's key suffix at its absolute positions. The latent
// and rotary bands occupy disjoint columns of each compact cache row.
func (d *Decoder) appendLatentCache(r recorder, dst buffer, offset, start, pos, rows int) error {
	rank, rope, stride := d.kvLoRA, d.qkRope, d.kvDim
	rotary := start*stride + rank
	if err := firstErr(
		recordBarrier(r),
		r.RoPEAt(d.mlaComp.b, d.mlaInv.b, d.mlaComp.b, rotary, rows, stride, 1, rope, rope/2, pos, d.mlaPosDiv),
		recordBarrier(r),
	); err != nil {
		return err
	}
	copyRows := r.Copy2D
	if d.kvStorage == kvF16 {
		mla, ok := r.(mlaLatentRecorder)
		if !ok {
			return missingRecorderFeature(d.ops.name, "compact MLA cache")
		}
		copyRows = mla.Copy2DF32ToF16
	}
	return firstErr(
		copyRows(d.mlaLatent.b, start*rank, rank, dst, offset, stride, rows, rank),
		copyRows(d.mlaComp.b, rotary, stride, dst, offset+rank, stride, rows, rope),
	)
}

// recordMLAAttention records DeepSeek-V2 Multi-head Latent Attention for `rows` new tokens at
// position pos, leaving dx += attn·Wo. It fuses the reference's head-by-head build: input_layernorm →
// low-rank q/kv latent projections (each with its own RMSNorm) → decoupled RoPE on the per-head q_pe
// and the SHARED k_pe → assemble the rectangular per-head Q [qkHead] / K [qkHead] (k_pe broadcast to
// every head) and the VHead-wide V straight into the KV cache → MHARect (rectangular) → o_proj.
func (d *Decoder) recordMLAAttention(r recorder, rect rectangularAttentionRecorder, b block, pos, rows, maxKeys int) error {
	if !d.mlaCompact {
		return d.recordReconstructedAttention(r, rect, b, d.dx.b, pos, rows, false)
	}
	if err := d.recordMLAInputs(r, b, d.dx.b, pos, rows, false); err != nil {
		return err
	}
	return d.recordCompactMLAAttention(r, b, pos, rows, maxKeys)
}

func (d *Decoder) recordReconstructedAttention(r recorder, rect rectangularAttentionRecorder, b block, residual buffer, pos, rows int, cacheOnly bool) error {
	H, qkH, nope, rope, vH := d.h, d.qkHead, d.qkNope, d.qkRope, d.vHead
	kvH := nope + vH
	qDim, vDim := H*qkH, H*vH
	compW := d.kvLoRA + rope
	cache, fused := r.(mlaCacheRecorder)
	e := d.recordMLAInputs(r, b, residual, pos, rows, !fused)
	e = firstErr(e, b.wkvB.record(r, d.mlaLatent.b, d.mlaKV.b, rows))

	// Assemble the new tokens' K/V into the cache at row pos: K[h] = [k_nope_h | k_pe(shared)],
	// V[h] = value_h. Copy2D writes rows-many rows at cache-row offset pos.
	if fused {
		e = firstErr(e, recordBarrier(r),
			cache.PrepareMLACache(d.mlaQ.b, d.mlaComp.b, d.mlaKV.b, d.mlaInv.b, b.kC, b.vC,
				rows, H, nope, rope, vH, d.kvLoRA, pos, d.mlaPosDiv),
			recordBarrier(r))
	} else {
		for h := 0; h < H; h++ {
			e = firstErr(e,
				r.Copy2D(d.mlaKV.b, h*kvH, H*kvH, b.kC, pos*qDim+h*qkH, qDim, rows, nope),           // k_nope
				r.Copy2D(d.mlaComp.b, d.kvLoRA, compW, b.kC, pos*qDim+h*qkH+nope, qDim, rows, rope), // shared k_pe → every head
				r.Copy2D(d.mlaKV.b, h*kvH+nope, H*kvH, b.vC, pos*vDim+h*vH, vDim, rows, vH),         // value
			)
		}
	}

	if cacheOnly {
		return e
	}
	// Rectangular attention over the cache [0 : pos+rows], then the output projection onto dx.
	attend := rect.MHARect
	if fast, ok := rect.(interface {
		FastMHARect(q, k, v, out buffer, sq, sk, heads, kvHeads, dqk, dv, causal, window int, scale float32) error
	}); d.mlaTileReconstructed && ok {
		attend = fast.FastMHARect
	}
	return firstErr(e,
		attend(d.mlaQ.b, b.kC, b.vC, d.mlaAttn.b, rows, pos+rows, H, H, qkH, vH, 1, 0, d.mlaScale),
		b.wo.recordAdd(r, d.mlaAttn.b, d.mo.b, residual, rows, d.d), // dx += attn·Wo
	)
}

func (d *Decoder) recordCompactMLAAttention(r recorder, b block, pos, rows, maxKeys int) error {
	cache, ok := r.(mlaLatentRecorder)
	if !ok {
		return missingRecorderFeature(d.ops.name, "compact MLA attention")
	}
	return firstErr(
		d.recordLatentSpan(r, cache, &b, d.mlaQ.b, d.mlaComp.b, d.mlaLatent.b, b.kC, pos, rows, 0, maxKeys),
		b.wo.recordAdd(r, d.mlaAttn.b, d.mo.b, d.dx.b, rows, d.d))
}

const (
	mlaDirectPrefillRows   = 2048
	mlaStreamMinKeys       = 2048
	mlaStreamMaxKeys       = 32768
	mlaLongMaxKeys         = 65536
	mlaLongStemBlocks      = 2
	mlaDirectCompactBlocks = 8
)

func (d *Decoder) hasLongMLAStem() bool {
	return d.maxLen > mlaStreamMaxKeys && d.d == 2048 && len(d.blocks) > mlaLongStemBlocks &&
		d.blocks[0].moeBank == nil && d.blocks[1].moeBank != nil
}

func (d *Decoder) canStreamLongDirectMLA() bool {
	return d.fastCachedAttention && d.mlaStreamPrefill && d.hostExperts == nil &&
		d.hasLongMLAStem() && len(d.blocks) > mlaDirectCompactBlocks
}

// Keep the direct caller's batch width and original attention in its
// first eight blocks. Later blocks reuse each projected tile across all
// live queries. The key count includes the append.
func (d *Decoder) directLongMLATile(pos, rows int) bool {
	return (rows == 1024 || rows == 2048) && pos+rows > mlaStreamMaxKeys &&
		pos+rows <= mlaLongMaxKeys && d.canStreamLongDirectMLA()
}

// prefillChunkRows returns the next physical row count, including the
// recurrent state's chunk boundaries and the compact MLA streaming limits.
func (d *Decoder) prefillChunkRows(pos, remaining int) int {
	if s := d.qwen35; s != nil && s.prefillRows > 0 && remaining > s.prefillRows {
		return s.prefillChunkRows(remaining)
	}
	if d.mlaTileReconstructed || (d.mlaStreamPrefill && !d.fastCachedAttention) {
		// Splitting off a small final batch changes the projection reductions.
		// Leave at least half a tile when a request spans multiple passes.
		const half = mlaDirectPrefillRows / 2
		if tail := remaining - mlaDirectPrefillRows; tail > 0 && tail < half {
			return half
		}
		return min(remaining, mlaDirectPrefillRows)
	}
	if !d.mlaStreamPrefill {
		return remaining
	}
	keys := pos + remaining
	limit, minRows := mlaStreamMaxKeys, metalBatchTile
	if keys > mlaStreamMaxKeys && d.canStreamLongDirectMLA() {
		limit, minRows = mlaLongMaxKeys, 1024
	}
	room := min(remaining, limit-pos)
	if room < minRows {
		return remaining
	}
	rows := mlaBatchTile(room)
	if limit == mlaStreamMaxKeys {
		if pos+rows < mlaStreamMinKeys || (isWideMLATile(remaining) && keys <= limit) {
			return remaining
		}
	}
	return rows
}

func isWideMLATile(rows int) bool {
	return rows == 1023 || rows == 1024 || rows == 2047 || rows == 2048
}

func (d *Decoder) recordLatentSpan(r recorder, mla mlaLatentRecorder, layer *block,
	q, compressed, latent, cache buffer, pos, rows, pad, maxKeys int) error {
	if d.fastCachedAttention && d.mlaStreamPrefill && rows > 320 && (rows <= 512 || isWideMLATile(rows)) &&
		pos+rows >= mlaStreamMinKeys && pos+rows <= maxKeys {
		if stream, ok := r.(mlaStreamRecorder); ok {
			used, err := stream.StreamMLAPrefill(q, compressed, latent, layer.mlaKeyWeights, layer.mlaValueWeights,
				d.mlaInv.b, cache, d.mlaLatentQ.b, d.mlaAttn.b, rows, pos, d.mlaPosDiv, d.mlaScale)
			if used || err != nil {
				return err
			}
		}
	}
	return firstErr(recordBarrier(r),
		mla.PrepareMLALatents(q, compressed, latent, layer.mlaKeyWeights, d.mlaInv.b,
			d.mlaLatentQ.b, cache, rows, d.h, d.qkNope, d.qkRope, d.kvLoRA, pos, d.mlaPosDiv),
		recordBarrier(r),
		d.attendMLALatents(mla, cache, rows+pad, pos+rows+pad),
		recordBarrier(r),
		mla.ProjectMLALatents(d.mlaLatentOut.b, layer.mlaValueWeights, d.mlaAttn.b, rows, d.h, d.kvLoRA, d.vHead),
		recordBarrier(r))
}

// recordMambaBlock records ONE Mamba selective-state-space block for a single decode token
// (rows==1), leaving dx += mixer(RMSNorm(dx)). It mirrors nn.MambaBlock.Forward exactly, but the
// full-sequence OpConv1D/OpSSM are replaced by their per-timestep decode kernels (Conv1DStep,
// SSMStep) that carry the block's conv-window and SSM state across Step calls — no attention, no KV
// cache, O(1) work per token. The per-token recurrence is why Mamba records rows==1 only (StepN
// loops it): each token's state update depends on the previous token's. Only DtProj and the conv
// carry a bias (the HF checkpoint's other projections are bias-free); the Δ bias lands inside
// softplus. A = −exp(A_log) is precomputed on the host (b.mA).
func (d *Decoder) recordMambaBlock(r recorder, scan mambaRecorder, b block) error {
	dI, N, K := d.dInner, d.mambaN, d.dConv
	// Jamba inserts an RMSNorm on Δ_low/B/C between the x_proj split and the scan; plain Mamba passes
	// nil gains, so jnorm is a no-op there (keeps this one recorder path serving both).
	jnorm := func(buf, g buffer, w int) error {
		if g == nil {
			return nil
		}
		return r.RMSNorm(buf, g, buf, 1, w, d.eps)
	}
	// pre-norm → xn = RMSNorm(dx); the up-projection splits into the x branch and the z gate.
	e := d.norm(r, d.dx.b, b.gAttn, nil, d.xn.b, 1) // RMSNorm (lnBias false for Mamba)
	e = firstErr(e,
		b.mInX.record(r, d.xn.b, d.mbXin.b, 1), // xin = xn·InX  [dInner]
		b.mInZ.record(r, d.xn.b, d.mbZ.b, 1),   // z   = xn·InZ  [dInner]
		// local mixing: one causal depthwise-conv step (state carried), then SiLU.
		scan.Conv1DStep(d.mbXin.b, b.mConvW, b.mConvB, b.mConvState, d.mbXc.b, dI, K),
		r.Unary(d.mbXc.b, d.mbXc.b, unarySiLU),
		// input-dependent Δ = softplus(dt_proj(RMSNorm?(dt_low_proj(xc))) + dt_bias).
		b.mDtLow.record(r, d.mbXc.b, d.mbDtLow.b, 1),     // Δ_low [dtRank]
		jnorm(d.mbDtLow.b, b.mDtNorm, d.dtRank),          // Jamba DtNorm
		b.mDtProj.record(r, d.mbDtLow.b, d.mbDelta.b, 1), // → [dInner]
		r.AddBias(d.mbDelta.b, b.mDtBias, d.mbDelta.b, 1, dI),
		r.Unary(d.mbDelta.b, d.mbDelta.b, unarySoftplus),
		// input-dependent SSM params B, C (Jamba RMSNorms each).
		b.mBProj.record(r, d.mbXc.b, d.mbB.b, 1), // B [N]
		jnorm(d.mbB.b, b.mBNorm, N),              // Jamba BNorm
		b.mCProj.record(r, d.mbXc.b, d.mbC.b, 1), // C [N]
		jnorm(d.mbC.b, b.mCNorm, N),              // Jamba CNorm
		// selective scan: one recurrent timestep (state carried), y[dInner].
		scan.SSMStep(d.mbXc.b, d.mbDelta.b, b.mA, d.mbB.b, d.mbC.b, b.mDskip, b.mSsmState, d.mbY.b, dI, N),
		// gate y ⊙ SiLU(z), then down-project onto the residual: dx += y·OutProj.
		r.Unary(d.mbZ.b, d.mbZ.b, unarySiLU),
		r.Binary(d.mbY.b, d.mbZ.b, d.mbY.b, binaryMul),
		b.mOutProj.recordAdd(r, d.mbY.b, d.mo.b, d.dx.b, 1, d.d),
	)
	return e
}

// resetMambaState zeroes every block's conv-window and SSM state — called at the start of a fresh
// sequence (pos==0), since the recurrence carries state across Step calls with no KV cache to reset.
func (d *Decoder) resetMambaState() error {
	zc := make([]float32, d.dInner*(d.dConv-1))
	zs := make([]float32, d.dInner*d.mambaN)
	for _, b := range d.blocks {
		if b.mConvState == nil { // Jamba: attention layers have no conv/SSM state
			continue
		}
		if e := b.mConvState.UploadF32(zc); e != nil {
			return e
		}
		if e := b.mSsmState.UploadF32(zs); e != nil {
			return e
		}
	}
	return nil
}

// recordJambaAttn records ONE Jamba attention mixer for a single decode token (rows==1), leaving
// dx += attn(RMSNorm(dx)). It is Llama-style grouped-query causal attention over the block's growing
// KV cache, but NoPE (no rotary): Jamba's Mamba layers carry position, so q/k are NEVER rotated —
// the only departure from the standard attention sublayer. Bias-free q/k/v/o.
func (d *Decoder) recordJambaAttn(r recorder, features *modelRecorders, b block, pos int) error {
	kvDim := d.kvDim
	return firstErr(
		d.recordAttnNorm(r, b, 1),        // xn = RMSNorm(dx) (input_layernorm)
		b.wq.record(r, d.xn.b, d.q.b, 1), // q/k/v = xn·Wq/Wk/Wv — NoPE, so no RoPE between here and the cache
		b.wk.record(r, d.xn.b, d.k.b, 1),
		b.wv.record(r, d.xn.b, d.v_.b, 1),
		r.Blit(d.k.b, 0, b.kC, pos*kvDim, kvDim), // append this token's K/V rows to the cache
		r.Blit(d.v_.b, 0, b.vC, pos*kvDim, kvDim),
		d.recordMHAStorage(r, features, d.q.b, b.kC, b.vC, d.attn.b, nil, 1, pos+1, 0, d.kvStorage),
		d.recordOProj(r, b, 1), // dx += attn·Wo
	)
}

// allocMambaScratch allocates the rows==1 Mamba decode scratch. Mamba has no attention or KV cache,
// so it skips the q/k/v/attn/qkv/gate/up buffers allocScratch would make; it keeps only the residual
// (dx), the pre-norm output (xn), the down-projection scratch (mo), the logits, and the per-block
// intermediates. Everything is one row wide — the sequential recurrence never batches.
func (d *Decoder) allocMambaScratch(mk func(data []float32) *bufSlot) {
	dI, N, dtR := d.dInner, d.mambaN, d.dtRank
	d.dx = mk(make([]float32, d.d))
	d.xn = mk(make([]float32, d.d))
	d.mo = mk(make([]float32, d.d))
	d.logits = mk(make([]float32, d.v))
	d.mbXin = mk(make([]float32, dI))
	d.mbZ = mk(make([]float32, dI))
	d.mbXc = mk(make([]float32, dI))
	d.mbDtLow = mk(make([]float32, dtR))
	d.mbDelta = mk(make([]float32, dI))
	d.mbB = mk(make([]float32, N))
	d.mbC = mk(make([]float32, N))
	d.mbY = mk(make([]float32, dI))
}

// recordMamba2Block records ONE Mamba-2 SSD block for a single decode token (rows==1), leaving
// dx += mixer(RMSNorm(dx)). It mirrors nlp.Mamba2Mixer.forward: fused in_proj → split [z | xBC | dt]
// → causal-conv step + SiLU over conv_dim → split [x | B | C] → Δ=softplus(dt+dt_bias) → the SSD scan
// (cu_ssd_step: scalar per-head decay a=exp(Δ·A), grouped B/C, +D·x skip) → gated RMSNorm norm(y·SiLU(z))
// → out_proj onto the residual. A=−exp(A_log) precomputed on the host. Like Mamba-1 it is rows==1
// (sequential recurrence). Splits are contiguous rows==1 sub-ranges, extracted with Blit.
func (d *Decoder) recordMamba2Block(r recorder, scan mamba2Recorder, b block) error {
	I, CD, H2 := d.m2Inter, d.m2CD, d.m2H
	gN := d.m2G * d.m2N
	// pre-norm → xn = RMSNorm(dx); fused in_proj → proj = [z(I) | xBC(CD) | dt(H2)].
	e := d.norm(r, d.dx.b, b.gAttn, nil, d.xn.b, 1) // RMSNorm (lnBias false)
	e = firstErr(e,
		b.m2InProj.record(r, d.xn.b, d.m2Proj.b, 1),
		r.Blit(d.m2Proj.b, 0, d.m2Z.b, 0, I),      // gate z
		r.Blit(d.m2Proj.b, I, d.m2XBC.b, 0, CD),   // conv input xBC
		r.Blit(d.m2Proj.b, I+CD, d.m2Dt.b, 0, H2), // Δ pre-activation
		// local mixing over conv_dim: causal depthwise-conv step (state carried) + SiLU.
		scan.Conv1DStep(d.m2XBC.b, b.m2ConvW, b.m2ConvB, b.m2ConvState, d.m2Xc.b, CD, d.m2Conv),
		r.Unary(d.m2Xc.b, d.m2Xc.b, unarySiLU),
		// split conv output → x(value, I) | B(gN) | C(gN).
		r.Blit(d.m2Xc.b, 0, d.m2X.b, 0, I),
		r.Blit(d.m2Xc.b, I, d.m2B.b, 0, gN),
		r.Blit(d.m2Xc.b, I+gN, d.m2C.b, 0, gN),
		// Δ = softplus(dt + dt_bias) [num_heads].
		r.AddBias(d.m2Dt.b, b.m2DtBias, d.m2Dt.b, 1, H2),
		r.Unary(d.m2Dt.b, d.m2Dt.b, unarySoftplus),
		// SSD scan: scalar per-head decay, grouped B/C, +D·x skip → y[I].
		scan.SSDStep(d.m2X.b, d.m2Dt.b, b.m2A, d.m2B.b, d.m2C.b, b.m2Dskip, b.m2SsdState, d.m2Y.b, H2, d.m2P, d.m2G, d.m2N),
		// gated RMSNorm: norm(y · SiLU(z)) · normW, over the intermediate width.
		r.Unary(d.m2Z.b, d.m2Z.b, unarySiLU),
		r.Binary(d.m2Y.b, d.m2Z.b, d.m2Y.b, binaryMul),
		r.RMSNorm(d.m2Y.b, b.m2NormW, d.m2Y.b, 1, I, d.eps),
		// out_proj onto the residual: dx += y · OutProj.
		b.m2OutProj.recordAdd(r, d.m2Y.b, d.mo.b, d.dx.b, 1, d.d),
	)
	return e
}

// resetMamba2State zeroes every block's conv-window and SSD state (fresh sequence, pos==0).
func (d *Decoder) resetMamba2State() error {
	zc := make([]float32, d.m2CD*(d.m2Conv-1))
	zs := make([]float32, d.m2H*d.m2N*d.m2P)
	for _, b := range d.blocks {
		if e := b.m2ConvState.UploadF32(zc); e != nil {
			return e
		}
		if e := b.m2SsdState.UploadF32(zs); e != nil {
			return e
		}
	}
	return nil
}

// allocMamba2Scratch allocates the rows==1 Mamba-2 decode scratch (no attention/KV buffers).
func (d *Decoder) allocMamba2Scratch(mk func(data []float32) *bufSlot) {
	I, CD, H2 := d.m2Inter, d.m2CD, d.m2H
	gN := d.m2G * d.m2N
	projSize := I + CD + H2
	d.dx = mk(make([]float32, d.d))
	d.xn = mk(make([]float32, d.d))
	d.mo = mk(make([]float32, d.d))
	d.logits = mk(make([]float32, d.v))
	d.m2Proj = mk(make([]float32, projSize))
	d.m2Z = mk(make([]float32, I))
	d.m2XBC = mk(make([]float32, CD))
	d.m2Dt = mk(make([]float32, H2))
	d.m2Xc = mk(make([]float32, CD))
	d.m2X = mk(make([]float32, I))
	d.m2B = mk(make([]float32, gN))
	d.m2C = mk(make([]float32, gN))
	d.m2Y = mk(make([]float32, I))
}

// rwMix records the RWKV token-shift interpolation μ⊙x + (1−μ)⊙shift into out (rows==1). The
// reference forms it as shift + μ⊙(x−shift); with only add/mul recorder ops we use the algebraically
// identical μ⊙x + (1−μ)⊙shift, so mu and its precomputed complement omu are both uploaded.
func (d *Decoder) rwMixInto(r recorder, x, shift, mu, omu, out buffer) error {
	return firstErr(
		r.Binary(x, mu, d.rwT1.b, binaryMul),      // μ⊙x
		r.Binary(shift, omu, d.rwT2.b, binaryMul), // (1−μ)⊙shift
		r.Binary(d.rwT1.b, d.rwT2.b, out, binaryAdd),
	)
}

// recordRWKVBlock records ONE RWKV-4 block for a single decode token (rows==1), updating dx in place
// through both residuals. It mirrors nn.RWKVBlock.Step: a WKV TIME-MIX sublayer (LN1 → token-shift →
// r/k/v projections → the stabilized WKV recurrence via cu_wkv_step → receptance gate σ(r)⊙wkv →
// output projection → residual) and a gated squared-ReLU CHANNEL-MIX (LN2 → token-shift → σ(CWr·)
// gate over relu(CWk·)²·CWv → residual). No attention, no KV cache — the per-block token-shift and
// WKV states (rwPrevTM/rwPrevCM/rwAA/rwBB/rwPP) carry the whole history in O(1). Time-mix uses
// wq/wk/wv/wo as Wr/Wk/Wv/Wo; channel-mix uses wG/wD as CWk/CWv.
func (d *Decoder) recordRWKVBlock(r recorder, wkv wkvRecorder, b block) error {
	// TIME-MIX: xn = LN1(dx); r=σ(Wr·mix_r), k=Wk·mix_k, v=Wv·mix_v.
	e := r.LayerNorm(d.dx.b, b.gAttn, b.bAttn, d.xn.b, 1, d.d, d.eps)
	e = firstErr(e,
		d.rwMixInto(r, d.xn.b, b.rwPrevTM, b.rwMuR, b.rwOmR, d.rwMix.b),
		b.wq.record(r, d.rwMix.b, d.rwR.b, 1),
		r.Unary(d.rwR.b, d.rwR.b, unarySigmoid),
		d.rwMixInto(r, d.xn.b, b.rwPrevTM, b.rwMuK, b.rwOmK, d.rwMix.b),
		b.wk.record(r, d.rwMix.b, d.rwK.b, 1),
		d.rwMixInto(r, d.xn.b, b.rwPrevTM, b.rwMuV, b.rwOmV, d.rwMix.b),
		b.wv.record(r, d.rwMix.b, d.rwV.b, 1),
		// WKV recurrence (state carried), then receptance gate and output projection onto the residual.
		wkv.WKVStep(d.rwK.b, d.rwV.b, b.rwW, b.rwU, b.rwAA, b.rwBB, b.rwPP, d.rwWkv.b, d.d),
		r.Binary(d.rwWkv.b, d.rwR.b, d.rwWkv.b, binaryMul), // σ(r)⊙wkv (o==a: Binary clobbers b, not a)
		b.wo.record(r, d.rwWkv.b, d.rwO.b, 1),
		r.Binary(d.dx.b, d.rwO.b, d.dx.b, binaryAdd), // residual
		r.Blit(d.xn.b, 0, b.rwPrevTM, 0, d.d),        // prevTM ← xn (token-shift state)
	)
	// CHANNEL-MIX: yn = LN2(dx); cr=σ(CWr·mix_r); ck=relu(CWk·mix_k)²; cv=CWv·ck; dx += cr⊙cv.
	e = firstErr(e,
		r.LayerNorm(d.dx.b, b.gFFN, b.bFFN, d.xn.b, 1, d.d, d.eps),
		d.rwMixInto(r, d.xn.b, b.rwPrevCM, b.rwCMuR, b.rwOmCR, d.rwMix.b),
		b.rwCWr.record(r, d.rwMix.b, d.rwCr.b, 1),
		r.Unary(d.rwCr.b, d.rwCr.b, unarySigmoid),
		d.rwMixInto(r, d.xn.b, b.rwPrevCM, b.rwCMuK, b.rwOmCK, d.rwMix.b),
		b.wG.record(r, d.rwMix.b, d.rwCk.b, 1),            // CWk: Dim→Hidden
		r.Unary(d.rwCk.b, d.rwCk.b, unaryReLU2),           // relu(·)²
		b.wD.record(r, d.rwCk.b, d.rwCv.b, 1),             // CWv: Hidden→Dim
		r.Binary(d.rwCv.b, d.rwCr.b, d.rwCv.b, binaryMul), // σ(CWr)⊙cv (o==a: Binary clobbers b, not a)
		r.Binary(d.dx.b, d.rwCv.b, d.dx.b, binaryAdd),     // residual
		r.Blit(d.xn.b, 0, b.rwPrevCM, 0, d.d),             // prevCM ← yn
	)
	return e
}

// resetRWKVState zeroes every block's token-shift + WKV state for a fresh sequence (pos==0): prevTM/
// prevCM/aa/bb start at 0 and pp at −1e38 (the pre-first-token WKV running-max, matching OpWKV).
func (d *Decoder) resetRWKVState() error {
	zero := make([]float32, d.d)
	ninf := make([]float32, d.d)
	for i := range ninf {
		ninf[i] = -1e38
	}
	for _, b := range d.blocks {
		for _, st := range []buffer{b.rwPrevTM, b.rwPrevCM, b.rwAA, b.rwBB} {
			if e := st.UploadF32(zero); e != nil {
				return e
			}
		}
		if e := b.rwPP.UploadF32(ninf); e != nil {
			return e
		}
	}
	return nil
}

// allocRWKVScratch allocates the rows==1 RWKV decode scratch (no attention/KV buffers).
func (d *Decoder) allocRWKVScratch(mk func(data []float32) *bufSlot) {
	d.dx = mk(make([]float32, d.d))
	d.xn = mk(make([]float32, d.d))
	d.logits = mk(make([]float32, d.v))
	d.rwMix = mk(make([]float32, d.d))
	d.rwR = mk(make([]float32, d.d))
	d.rwK = mk(make([]float32, d.d))
	d.rwV = mk(make([]float32, d.d))
	d.rwWkv = mk(make([]float32, d.d))
	d.rwO = mk(make([]float32, d.d))
	d.rwT1 = mk(make([]float32, d.d))
	d.rwT2 = mk(make([]float32, d.d))
	d.rwCr = mk(make([]float32, d.d))
	d.rwCk = mk(make([]float32, d.rwHidden))
	d.rwCv = mk(make([]float32, d.d))
}

func (d *Decoder) recordGeGLUTanh(r recorder, b block, in buffer, rows int) error {
	return firstErr(
		b.wG.record(r, in, d.gate.b, rows),
		b.wU.record(r, in, d.up.b, rows),
		recordBarrier(r),
		d.binElem(r, d.gate.b, d.up.b, d.gate.b, gpudecode.BinaryGeGLUTanh, rows, d.hidden),
		recordBarrier(r),
	)
}

func (d *Decoder) recordFFN(r recorder, b block, in buffer, rows int) error {
	if b.hostFFN != nil {
		return d.recordHostFFN(r, b, in, rows)
	}
	if d.ffnGELU || d.ffnReLU2 {
		act := unaryGELU // 2-layer MLP activation: GELU (GPT-NeoX/Phi/StarCoder2) or squared ReLU (Nemotron)
		if d.ffnReLU2 {
			act = unaryReLU2
		}
		e := b.wG.record(r, in, d.gate.b, rows) // fc = in·Wfc
		if b.fcBias != nil {
			e = firstErr(e, r.AddBias(d.gate.b, b.fcBias, d.gate.b, rows, d.hidden))
		}
		e = firstErr(e,
			r.Unary(d.gate.b, d.gate.b, act), // act(fc)
			d.recordDownProj(r, b, rows),     // dx += act(fc)·Wproj
		)
		if b.projBias != nil {
			e = firstErr(e, r.AddBias(d.dx.b, b.projBias, d.dx.b, rows, d.d))
		}
		return e
	}
	if d.ffnGeGLUTanh {
		return firstErr(d.recordGeGLUTanh(r, b, in, rows), d.recordDownProj(r, b, rows))
	}
	if d.ffnGEGLU {
		// GeGLU (Gemma): down(GELU(gate)⊙up). Same 3-matrix gated shape as SwiGLU, but the gate
		// activation is GELU and the elementwise product is a separate mul (no fused silu·b op).
		if b.wGU != nil {
			// Column-fused: one GEMV into gu = [·, 2·hidden], then GeGLU over its halves (GELU⊙up) into
			// gate — one launch instead of two GEMVs + Unary GELU + Binary mul. Bit-identical.
			e := b.wGU.record(r, in, d.gu.b, rows)
			if gh, ok := r.(geGLUHalvesRecorder); ok {
				e = firstErr(e, gh.GeGLUHalves(d.gu.b, d.gate.b, rows, d.hidden))
			} else {
				e = firstErr(e,
					r.Copy2D(d.gu.b, 0, 2*d.hidden, d.gate.b, 0, d.hidden, rows, d.hidden),
					r.Copy2D(d.gu.b, d.hidden, 2*d.hidden, d.up.b, 0, d.hidden, rows, d.hidden),
					r.Unary(d.gate.b, d.gate.b, unaryGELU),
					d.binElem(r, d.gate.b, d.up.b, d.gate.b, binaryMul, rows, d.hidden),
				)
			}
			return firstErr(e, d.recordDownProj(r, b, rows))
		}
		return firstErr(
			b.wG.record(r, in, d.gate.b, rows),                                  // gate = in·Wgate
			b.wU.record(r, in, d.up.b, rows),                                    // up = in·Wup
			r.Unary(d.gate.b, d.gate.b, unaryGELU),                              // GELU(gate)
			d.binElem(r, d.gate.b, d.up.b, d.gate.b, binaryMul, rows, d.hidden), // GELU(gate)⊙up
			d.recordDownProj(r, b, rows),                                        // dx += (·)·Wdown
		)
	}
	if b.wGU != nil {
		if f, ok := r.(gatedFFNRecorder); ok && rows > 32 && !d.postNorm && !d.sandwich && b.gFFN2 == nil && d.residualWeights == nil {
			gu, gateQuant := b.wGU.(quantLinear)
			down, downQuant := b.wD.(quantLinear)
			if gateQuant && downQuant {
				if done, err := f.GatedFFNAdd(in, gu.w, down.w, d.dx.b, rows); done || err != nil {
					return err
				}
			}
		}
		// Column-fused ffn_gate|ffn_up: one GEMV into gu = [·, 2·hidden], then SwiGLU over its halves
		// into gate — one launch instead of two GEMVs, bit-identical (each output column quantizes
		// independently, so the fused weight equals the two separate ones concatenated).
		e := b.wGU.record(r, in, d.gu.b, rows)
		e = firstErr(e, recordBarrier(r))
		if sh, ok := r.(swiGLUHalvesRecorder); ok {
			e = firstErr(e, sh.SwiGLUHalves(d.gu.b, d.gate.b, rows, d.hidden))
		} else {
			// Backend without the fused op: split the gu halves out (strided) and SwiGLU as usual.
			e = firstErr(e,
				r.Copy2D(d.gu.b, 0, 2*d.hidden, d.gate.b, 0, d.hidden, rows, d.hidden),
				r.Copy2D(d.gu.b, d.hidden, 2*d.hidden, d.up.b, 0, d.hidden, rows, d.hidden),
				d.binElem(r, d.gate.b, d.up.b, d.gate.b, binarySwiGLU, rows, d.hidden),
			)
		}
		return firstErr(e, recordBarrier(r), d.recordDownProj(r, b, rows)) // dx += swiglu·Wdown
	}
	// Complete prefill tiles can keep all three projections in half precision.
	if f, ok := r.(gatedFFNRecorder); ok && rows >= 512 && rows%32 == 0 && !d.postNorm && !d.sandwich && b.gFFN2 == nil && d.residualWeights == nil {
		gate, gateQuant := b.wG.(quantLinear)
		up, upQuant := b.wU.(quantLinear)
		down, downQuant := b.wD.(quantLinear)
		if gateQuant && upQuant && downQuant {
			if used, err := f.MappedGatedFFNAdd(in, gate.w, up.w, down.w, d.dx.b, rows); used || err != nil {
				return err
			}
		}
	}
	e := b.wG.record(r, in, d.gate.b, rows)
	e = firstErr(e, b.wU.record(r, in, d.up.b, rows))
	e = firstErr(e, recordBarrier(r))
	e = firstErr(e, d.binElem(r, d.gate.b, d.up.b, d.gate.b, binarySwiGLU, rows, d.hidden))
	e = firstErr(e, recordBarrier(r))
	return firstErr(e, d.recordDownProj(r, b, rows)) // dx += swiglu·Wdown
}

// binElem records an elementwise op bounded to the rows*width elements actually in play. Decoder
// buffers are allocated for the whole context, so the unbounded form touches ctx*width elements for
// a single decoded row. Recorders without the capability fall back to the unbounded call, which is
// correct — the tail of the buffer holds stale values that no consumer reads — just far slower.
func (d *Decoder) binElem(r recorder, a, b, o buffer, op, rows, width int) error {
	if bn, ok := r.(binaryNRecorder); ok && rows > 0 && width > 0 {
		return bn.BinaryN(a, b, o, op, rows*width)
	}
	return r.Binary(a, b, o, op)
}

// norm records the pre-sublayer normalization: LayerNorm-with-bias when lnBias (StableLM/Phi),
// else RMSNorm (Llama). gamma is the weight; beta is the LayerNorm bias (ignored under RMSNorm).
func (d *Decoder) norm(r recorder, x, gamma, beta, o buffer, rows int) error {
	if d.lnBias {
		return r.LayerNorm(x, gamma, beta, o, rows, d.d, d.eps)
	}
	if d.normGroups > 1 {
		grouped, ok := r.(interface {
			GroupedRMSNorm(x, gain, out buffer, rows, dim, groups int, eps float32) error
		})
		if !ok {
			return missingRecorderFeature(d.ops.name, "grouped RMSNorm")
		}
		return grouped.GroupedRMSNorm(x, gamma, o, rows, d.d, d.normGroups, d.eps)
	}
	return r.RMSNorm(x, gamma, o, rows, d.d, d.eps)
}

// bFinalBeta is the final-norm LayerNorm bias, or nil under RMSNorm (bFinal unset).
func (d *Decoder) bFinalBeta() buffer {
	if d.bFinal != nil {
		return d.bFinal.b
	}
	return nil
}

func (d *Decoder) ropeQK(r recorder, partial partialRotaryRecorder, qkv, inv buffer, seq, stride, pos int) error {
	if d.noRope { // MPT: position enters through the ALiBi attention bias, not rotary
		return nil
	}
	if d.profiledRotary {
		return d.recordProfiledRotary(r, qkv, qkv, inv, seq, stride, stride, 0, d.qDim, pos)
	}
	if d.rotaryDim < d.dk {
		return partial.RoPEPartialPair(qkv, inv, seq, stride, d.h, 0, d.kvH, d.qDim, d.dk, d.rotaryDim, pos, d.posDiv)
	}
	return r.RoPEPair(qkv, inv, seq, stride, d.h, 0, d.kvH, d.qDim, d.dk, d.half, pos, d.posDiv)
}

// release frees one lazily owned activation generation. Resident scratch is tracked in Decoder.all
// and therefore never released through this method.
func (s *decoderScratch) release() {
	for _, slot := range []*bufSlot{
		s.dx, s.xn, s.xn2, s.q, s.k, s.v_, s.qkv, s.attn, s.ao, s.gate, s.up, s.mo, s.gu,
		s.moeGate, s.moeW, s.moeCol, s.residualWeights,
		s.mlaCQ, s.mlaQ, s.mlaComp, s.mlaLatent, s.mlaKV, s.mlaAttn, s.mlaLatentQ, s.mlaLatentOut,
	} {
		if slot != nil && slot.b != nil {
			slot.b.Release()
		}
	}
	*s = decoderScratch{}
}

func (d *Decoder) residentScratch() decoderScratch {
	return decoderScratch{
		rows: d.scratchRows,
		dx:   d.dx, xn: d.xn, xn2: d.xn2,
		q: d.q, k: d.k, v_: d.v_, qkv: d.qkv, attn: d.attn,
		ao: d.ao, gate: d.gate, up: d.up, mo: d.mo, gu: d.gu,
		moeGate: d.moeGate, moeW: d.moeW, moeCol: d.moeCol, residualWeights: d.residualWeights,
		mlaCQ: d.mlaCQ, mlaQ: d.mlaQ, mlaComp: d.mlaComp,
		mlaLatent: d.mlaLatent, mlaKV: d.mlaKV, mlaAttn: d.mlaAttn,
		mlaLatentQ: d.mlaLatentQ, mlaLatentOut: d.mlaLatentOut,
	}
}

// selectScratch installs s and returns the previously selected generation. StepN uses this as a
// scoped swap so every existing recording helper continues to read the Decoder fields directly.
func (d *Decoder) selectScratch(s decoderScratch) decoderScratch {
	old := d.residentScratch()
	d.dx, d.xn, d.xn2 = s.dx, s.xn, s.xn2
	d.q, d.k, d.v_, d.qkv, d.attn = s.q, s.k, s.v_, s.qkv, s.attn
	d.ao, d.gate, d.up, d.mo, d.gu = s.ao, s.gate, s.up, s.mo, s.gu
	d.moeGate, d.moeW, d.moeCol = s.moeGate, s.moeW, s.moeCol
	d.residualWeights = s.residualWeights
	d.mlaCQ, d.mlaQ, d.mlaComp = s.mlaCQ, s.mlaQ, s.mlaComp
	d.mlaLatent, d.mlaKV, d.mlaAttn = s.mlaLatent, s.mlaKV, s.mlaAttn
	d.mlaLatentQ, d.mlaLatentOut = s.mlaLatentQ, s.mlaLatentOut
	return old
}

// residualScratch allocates projection-output storage only for paths that can read it. F32
// recordAdd writes directly into dx and ignores its scratch argument, so ordinary pre-norm dense
// decoders keep non-nil placeholder slots without retaining two device buffers.
func (d *Decoder) residualScratch(mk func(int) *bufSlot, rows int) (ao, mo *bufSlot) {
	ao, mo = &bufSlot{}, &bufSlot{}
	required := d.ops.eagerDecoderResidualScratch || len(d.qweights) > 0 || d.postNorm || d.sandwich
	if required {
		return mk(rows * d.d), mk(rows * d.d)
	}
	if d.moe {
		mo = mk(rows * d.d)
	}
	return ao, mo
}

func (d *Decoder) allocResidualScratch(mk func([]float32) *bufSlot, rows int) {
	d.ao, d.mo = d.residualScratch(func(n int) *bufSlot { return mk(make([]float32, n)) }, rows)
}

func (d *Decoder) makeScratch(mk func(int) *bufSlot, rows int) decoderScratch {
	s := decoderScratch{rows: rows}
	s.dx = mk(rows * d.d)
	s.xn = mk(rows * d.d)
	s.xn2 = mk(rows * d.d)
	s.q = mk(rows * d.qDim)
	s.k = mk(rows * d.kvDim)
	s.v_ = mk(rows * d.kvDim)
	if !d.separateQKVOnly {
		s.qkv = mk(rows * (d.qDim + 2*d.kvDim))
	}
	s.attn = mk(rows * d.qDim)
	s.ao, s.mo = d.residualScratch(mk, rows)
	width := max(d.hidden, d.moeSharedWidth)
	s.gate = mk(rows * width)
	s.up = mk(rows * width)
	if d.ops.fusedGateUp {
		s.gu = mk(rows * 2 * d.hidden)
	}
	if d.moe {
		s.moeGate = mk(rows * d.nExperts)
		if !d.residentMoE && d.hostExperts == nil {
			s.moeW = mk(rows * d.nExperts)
		}
		if !d.residentMoE || d.moeSharedWidth > 0 {
			s.moeCol = mk(rows)
		}
	}
	if d.mla {
		if d.qLoRA > 0 {
			s.mlaCQ = mk(rows * d.qLoRA)
		}
		s.mlaQ = mk(rows * d.h * d.qkHead)
		s.mlaComp = mk(rows * (d.kvLoRA + d.qkRope))
		s.mlaLatent = mk(rows * d.kvLoRA)
		if d.mlaCompact {
			attentionRows := rows
			if rows > 8 {
				attentionRows += mlaTailRows
			}
			s.mlaLatentQ = mk(attentionRows * d.h * (d.kvLoRA + d.qkRope))
			s.mlaLatentOut = mk(attentionRows * d.h * d.kvLoRA)
		} else {
			s.mlaKV = mk(rows * d.h * (d.qkNope + d.vHead))
		}
		s.mlaAttn = mk(rows * d.h * d.vHead)
	}
	return s
}

func (d *Decoder) residualRowWeights(rows int) []float32 {
	weights := make([]float32, rows)
	for i := range weights {
		weights[i] = d.residualMult
	}
	return weights
}

func (d *Decoder) newScratch(rows int) (decoderScratch, error) {
	var err error
	mk := func(n int) *bufSlot {
		if err != nil {
			return &bufSlot{}
		}
		var b buffer
		b, err = d.ops.scratchBuffer(n)
		if err != nil {
			return &bufSlot{}
		}
		return &bufSlot{b: b}
	}
	s := d.makeScratch(mk, rows)
	if err == nil && d.residualMult != 0 {
		var weights buffer
		weights, err = d.ops.newBuffer(d.residualRowWeights(rows))
		if err == nil {
			s.residualWeights = &bufSlot{b: weights}
		}
	}
	if err != nil {
		s.release()
		return decoderScratch{}, err
	}
	return s, nil
}

func (ops backendOps) scratchBuffer(n int) (buffer, error) {
	if ops.newZeroBuffer != nil {
		return ops.newZeroBuffer(n)
	}
	return ops.newBuffer(make([]float32, n))
}

func (d *Decoder) scratchForRows(rows int) (decoderScratch, error) {
	if rows <= d.scratchRows {
		return d.residentScratch(), nil
	}
	if d.fullScratch.rows >= rows {
		return d.fullScratch, nil
	}
	d.fullScratch.release()
	s, err := d.newScratch(rows)
	if err != nil {
		return decoderScratch{}, err
	}
	d.fullScratch = s
	return s, nil
}

// allocScratch uploads the RoPE frequencies and allocates the per-step scratch buffers. They are
// one-row resident for decode. StepN lazily selects a grouped high-water generation sized to the
// requested prompt/speculative window (§T418).
func (d *Decoder) allocScratch(mk func(data []float32) *bufSlot) {
	c := d.maxLen
	d.dinv = mk(d.invHost)
	d.scratchRows = 1
	if d.ops.eagerFullDecoderScratch {
		d.scratchRows = c
	}
	s := d.makeScratch(func(n int) *bufSlot { return mk(make([]float32, n)) }, d.scratchRows)
	if d.residualMult != 0 {
		s.residualWeights = mk(d.residualRowWeights(d.scratchRows))
	}
	d.selectScratch(s)
	d.logitsRows = 1
	if d.ops.eagerFullLogits {
		d.logitsRows = c
	}
	d.logits = mk(make([]float32, d.logitsRows*d.v))
}

// mkBuf returns a bufSlot allocator that records the first error and tracks buffers for Release.
func (d *Decoder) mkBuf(err *error) func(data []float32) *bufSlot {
	return func(data []float32) *bufSlot {
		if *err != nil {
			return &bufSlot{}
		}
		b, e := d.ops.newBuffer(data)
		if e != nil {
			*err = e
			return &bufSlot{}
		}
		d.all = append(d.all, b)
		return &bufSlot{b: b}
	}
}

func (d *Decoder) mkKVBuf(mk func([]float32) *bufSlot, errp *error) func(int) buffer {
	return func(n int) buffer {
		if d.kvStorage == kvF32 {
			return mk(make([]float32, n)).b
		}
		if *errp != nil {
			return nil
		}
		b, err := d.ops.newKVBuffer(n)
		if err != nil {
			*errp = err
			return nil
		}
		d.all = append(d.all, b)
		return b
	}
}

// mkLin is the shared quantize-aware projection builder for the per-arch constructors: resident Q8_0
// when the backend set ops.quantizeF32 (a NewXQ8CUDA entry point), else the f32 weight — byte-identical
// to the old inline `lin` closures when the hook is nil, so every existing f32 constructor is unchanged.
// One helper lets an arch gain Q8 decode by adding a hook-setting constructor, no per-arch code change.
func (d *Decoder) mkLin(mk func([]float32) *bufSlot, ops backendOps, errp *error) func(*tensor.Tensor) linear {
	return func(w *tensor.Tensor) linear {
		in, out := w.Shape()[0], w.Shape()[1]
		if ops.quantizeF32 == nil {
			return f32Linear{w: mk(flat2D(w)).b, k: in, n: out}
		}
		qw, qe := ops.quantizeF32(w)
		if qe != nil {
			if *errp == nil {
				*errp = qe
			}
			return f32Linear{k: in, n: out}
		}
		d.qweights = append(d.qweights, qw)
		return quantLinear{w: qw}
	}
}

// f32Lin is the always-f32 projection builder, ignoring any Q8 hook. Used for weights whose
// quantization would be incorrect even under a NewXQ8CUDA path — notably the MoE router: Q8 rounding in
// the [dim,E] router logits could flip a top-k expert selection and change the output discontinuously,
// so routing stays exact while the (bandwidth-dominant) expert matrices go Q8.
func (d *Decoder) f32Lin(mk func([]float32) *bufSlot) func(*tensor.Tensor) linear {
	return func(w *tensor.Tensor) linear {
		in, out := w.Shape()[0], w.Shape()[1]
		return f32Linear{w: mk(flat2D(w)).b, k: in, n: out}
	}
}

// mkLinS is mkLin for a weight pre-scaled by s (a per-element scalar folded into the upload — Granite's
// ResidualMult / logit-scale, Cohere's logit_scale). Q8_0 when ops.quantizeF32 is set (the scaled weight
// is quantized POST-scale), else f32 — byte-identical to the old inline f32-only linS when the hook is nil.
// Fixes a latent partial-Q8 bug: the per-arch f32-only linS left scaled lm_head / Wo / Wdown weights f32
// even under a NewXQ8CUDA hook.
func (d *Decoder) mkLinS(mk func([]float32) *bufSlot, ops backendOps, errp *error) func(*tensor.Tensor, float32) linear {
	return func(w *tensor.Tensor, s float32) linear {
		in, out := w.Shape()[0], w.Shape()[1]
		f := flat2D(w)
		if s != 1 {
			for i := range f {
				f[i] *= s
			}
		}
		if ops.quantizeF32 == nil {
			return f32Linear{w: mk(f).b, k: in, n: out}
		}
		t := tensor.WrapFloat32(tensor.Shape{in, out}, f)
		qw, qe := ops.quantizeF32(t)
		if qe != nil {
			if *errp == nil {
				*errp = qe
			}
			return f32Linear{k: in, n: out}
		}
		d.qweights = append(d.qweights, qw)
		return quantLinear{w: qw}
	}
}

// mkFused is mkLin for the fused QKV weight (§T613): the three [in,out] projections concatenated per
// input row into one [in, nq+nk+nv] matrix, then Q8_0-quantized whole (or f32). cu_qmatmul_q8 is a GEMM
// (rows>1), so batched-prefill StepN works; qkv bias / QK-norm / RoPE stay f32 and apply after.
func (d *Decoder) mkFused(mk func([]float32) *bufSlot, ops backendOps, errp *error) func(wq, wk, wv *tensor.Tensor) linear {
	return func(wq, wk, wv *tensor.Tensor) linear {
		in := wq.Shape()[0]
		w, nt := fusedProjectionData(wq, wk, wv)
		if ops.quantizeF32 == nil {
			return f32Linear{w: mk(w).b, k: in, n: nt}
		}
		t := tensor.WrapFloat32(tensor.Shape{in, nt}, w)
		qw, qe := ops.quantizeF32(t)
		if qe != nil {
			if *errp == nil {
				*errp = qe
			}
			return f32Linear{k: in, n: nt}
		}
		d.qweights = append(d.qweights, qw)
		return quantLinear{w: qw}
	}
}

// mkFused2 is mkFused for the fused gate|up weight: two [in,out] projections concatenated per input
// row into one [in, ng+nu] matrix, then quantized whole (or f32) — identical per-column quantization
// to the separate weights (each output column quantizes over its own K independently), so the fused
// GEMV output is bit-identical to two separate GEMVs. Used only when ops.fusedGateUp (CUDA SwiGLU).
func (d *Decoder) mkFused2(mk func([]float32) *bufSlot, ops backendOps, errp *error) func(wg, wu *tensor.Tensor) linear {
	return func(wg, wu *tensor.Tensor) linear {
		in := wg.Shape()[0]
		w, nt := fusedProjectionData(wg, wu)
		if ops.quantizeF32 == nil {
			return f32Linear{w: mk(w).b, k: in, n: nt}
		}
		t := tensor.WrapFloat32(tensor.Shape{in, nt}, w)
		qw, qe := ops.quantizeF32(t)
		if qe != nil {
			if *errp == nil {
				*errp = qe
			}
			return f32Linear{k: in, n: nt}
		}
		d.qweights = append(d.qweights, qw)
		return quantLinear{w: qw}
	}
}

// gateUpBuilder returns a helper that, per block, either column-fuses ffn_gate|ffn_up into one wGU
// weight (when ops.fusedGateUp — the CUDA SwiGLU/GeGLU path) or builds the separate wG/wU pair. Lets
// every SwiGLU/GeGLU builder opt into the fused FFN with one line, keeping non-CUDA backends identical.
func (d *Decoder) gateUpBuilder(mk func([]float32) *bufSlot, ops backendOps, errp *error) func(wg, wu *tensor.Tensor) (gu, g, u linear) {
	lin := d.mkLin(mk, ops, errp)
	fuseGU := d.mkFused2(mk, ops, errp)
	return func(wg, wu *tensor.Tensor) (gu, g, u linear) {
		if ops.fusedGateUp {
			return fuseGU(wg, wu), nil, nil
		}
		return nil, lin(wg), lin(wu)
	}
}

// newDecoder uploads m's f32 weights via ops into device buffers and prepares a KV cache up to Ctx.
func newDecoder(m *nlp.Llama, ops backendOps) (*Decoder, error) {
	cfg := m.Config
	// A blockless model is an ERROR, never a legitimate degenerate case. The upload loop below is
	// `for _, b := range m.Blocks`, so with no blocks it simply never runs and Step falls through
	// embedding → final norm → lm_head: plausible logits, a full Generate sequence, err == nil
	// everywhere, and the entire transformer stack silently skipped — the confident wrong answer
	// §V29 forbids. Same guard as newDeepSeekV2Decoder / newMambaDecoder / newRWKVDecoder and the
	// MoE builders; newDecoder (behind New, NewCUDA, NewVulkan, NewLlamaQ8CUDA, NewLlamaQ4KCUDA and
	// the Qwen2/Qwen3/Phi3/Granite constructors) was the only sibling missing it.
	if len(m.Blocks) == 0 {
		return nil, fmt.Errorf("nlp/gpu(%s): Llama has no blocks", ops.name)
	}
	// The same silence one step milder: a config claiming more (or fewer) layers than the checkpoint
	// carries decodes the blocks it has and says nothing about the ones it does not. Nothing here
	// reads cfg.Layers, so a config that leaves it unset (0) is not a claim and stays accepted —
	// only an explicit disagreement is rejected.
	if cfg.Layers > 0 && cfg.Layers != len(m.Blocks) {
		return nil, fmt.Errorf("nlp/gpu(%s): config claims %d layers but model has %d blocks", ops.name, cfg.Layers, len(m.Blocks))
	}
	d, derr := newDecoderCommon(cfg, m.TokEmb, ops)
	if derr != nil {
		return nil, derr
	}

	var err error
	mk := d.mkBuf(&err)
	// qOrF32 is the projection core: resident Q8_0 when the backend set ops.quantizeF32 (the
	// NewLlamaQ8CUDA path for Llama, Qwen2/3, Phi-3, and dense Granite), else the f32 weight.
	// EVERY projection — fused QKV, o_proj, gate/up/down, lm_head — flows through it, so an f32
	// checkpoint gets a direct Q8 decode path (~4× less projection weight bandwidth) without a ggml
	// conversion — and it reaches the Qwen2 (qkv-bias) / Qwen3 (QK-norm) variants that nlp.QuantLlama
	// (Llama-only) cannot represent. Biases and QK-norm gains stay f32 and apply after the Q8 matmul.
	qOrF32 := func(f []float32, in, out int) linear {
		if ops.quantizeF32 == nil {
			return f32Linear{w: mk(f).b, k: in, n: out}
		}
		t := tensor.WrapFloat32(tensor.Shape{in, out}, f)
		qw, qe := ops.quantizeF32(t)
		if qe != nil {
			if err == nil {
				err = qe
			}
			return f32Linear{k: in, n: out}
		}
		d.qweights = append(d.qweights, qw)
		return quantLinear{w: qw}
	}
	lin := func(w *tensor.Tensor) linear { // Q8_0 (quantized build) or f32 [in,out] device weight
		in, out := w.Shape()[0], w.Shape()[1]
		return qOrF32(flat2D(w), in, out)
	}
	// IBM Granite config scalars (all identity when 0 or 1, so no-ops for Llama/Qwen/Mistral). Each
	// folds into the upload rather than a runtime op: AttentionMult overrides the pre-softmax scale,
	// EmbeddingMult scales gathered embeddings (d.embMult), ResidualMult scales each sublayer output
	// (baked into Wo and Wdown, since their matmul IS the residual-add epilogue — Granite carries no
	// projection bias, so nothing else in the add needs scaling), and LogitsScale divides the logits
	// (baked as 1/LogitsScale into the untied lm_head). Separate uploads, so tied embed/lm_head is fine.
	if cfg.AttentionMult != 0 {
		d.scale = float32(cfg.AttentionMult * cfg.RoPEMagnitude() * cfg.RoPEMagnitude())
	}
	if cfg.EmbeddingMult != 0 && cfg.EmbeddingMult != 1 {
		d.embMult = float32(cfg.EmbeddingMult)
	}
	resMult := float32(1)
	if cfg.ResidualMult != 0 && cfg.ResidualMult != 1 {
		resMult = float32(cfg.ResidualMult)
	}
	outScale := float32(1)
	if cfg.LogitsScale != 0 && cfg.LogitsScale != 1 {
		outScale = float32(1 / cfg.LogitsScale)
	}
	linS := func(w *tensor.Tensor, s float32) linear { // weight with every element pre-scaled by s (then Q8 ∨ f32)
		in, out := w.Shape()[0], w.Shape()[1]
		f := flat2D(w)
		if s != 1 {
			for i := range f {
				f[i] *= s
			}
		}
		return qOrF32(f, in, out)
	}
	fused := d.mkFused(mk, ops, &err)
	// fused q/k/v bias [Bq | Bk | Bv] = [D+2·kvDim], for the Qwen2/Qwen2.5 family (q/k/v carry a
	// projection bias, o_proj does not); nil for Llama/Mistral, which leaves recordQKVProj's
	// AddBias unrecorded so those models stay byte-identical.
	fusedBias := func(bq, bk, bv *tensor.Tensor) buffer {
		if bq == nil && bk == nil && bv == nil {
			return nil
		}
		fb := append(append(append([]float32{}, flat1D(bq)...), flat1D(bk)...), flat1D(bv)...)
		return mk(fb).b
	}
	// per-head query/key RMSNorm gain [dk] (Qwen3); nil for Llama/Qwen2. Presence flips d.qkNorm,
	// which arms recordQKNorm between the QKV projection and RoPE.
	qkGain := func(n *nn.RMSNorm) buffer {
		if n == nil {
			return nil
		}
		d.qkNorm = true
		return mk(flat1D(n.Gamma)).b
	}
	// gateUp column-fuses ffn_gate|ffn_up into one wGU weight when the backend can SwiGLU-over-halves
	// (CUDA), else keeps the separate wG/wU pair. Same quantization path as the QKV fusion (qOrF32).
	fuseGU := d.mkFused2(mk, ops, &err)
	gateUp := func(wg, wu *tensor.Tensor) (gu, g, u linear) {
		if ops.fusedGateUp {
			return fuseGU(wg, wu), nil, nil
		}
		return nil, lin(wg), lin(wu)
	}
	//perfscan:ignore PS3032 model-build weight-upload loop over blocks, one-time
	for _, b := range m.Blocks {
		wgu, wg, wu := gateUp(b.FFN.Wgate, b.FFN.Wup)
		gb := block{
			wqkv: fused(b.Wq, b.Wk, b.Wv), qkvBias: fusedBias(b.Bq, b.Bk, b.Bv), wo: linS(b.Wo, resMult),
			gAttn: mk(flat1D(b.AttnNorm.Gamma)).b, gFFN: mk(flat1D(b.FFNNorm.Gamma)).b,
			qN: qkGain(b.QNorm), kN: qkGain(b.KNorm), qNEps: d.eps, kNEps: d.eps,
			wGU: wgu, wG: wg, wU: wu, wD: linS(b.FFN.Wdown, resMult),
			kC: mk(make([]float32, d.maxLen*d.kvDim)).b, vC: mk(make([]float32, d.maxLen*d.kvDim)).b,
		}
		d.blocks = append(d.blocks, gb)
	}
	d.gFinal = mk(flat1D(m.Norm.Gamma))
	d.out = linS(m.Out, outScale) // LogitsScale folded into the lm_head (1/LogitsScale)
	d.allocScratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

// newStableLMDecoder builds a device Decoder for an nlp.StableLM: the Llama-shaped SwiGLU/GQA
// core, but with LayerNorm-with-bias (lnBias) and PARTIAL rotary (rotaryDim < dk). StableLM has
// no attention bias and its rotary is split-half (matches OpRoPE), so weights upload directly —
// only the norms carry a bias and the rope is partial. Currently cuda-only (metal/vulkan
// RoPEPartialPair are unimplemented). §T757-class new-architecture GPU decode.
func newStableLMDecoder(m *nlp.StableLM, ops backendOps) (*Decoder, error) {
	cfg := m.Config
	// StableLMConfig's kvHeads()/headDim()/rotaryDim() are unexported, so replicate here.
	kvH := cfg.KVHeads
	if kvH <= 0 {
		kvH = cfg.Heads
	}
	headDim := cfg.HeadDim
	if headDim <= 0 {
		headDim = cfg.Dim / cfg.Heads
	}
	rotaryDim := cfg.RotaryDim
	if rotaryDim <= 0 {
		pct := cfg.RotaryPct
		if pct == 0 {
			pct = 0.25
		}
		rotaryDim = int(float64(headDim) * pct)
	}
	lc := nlp.LlamaConfig{
		Vocab: cfg.Vocab, Ctx: cfg.Ctx, Dim: cfg.Dim, Heads: cfg.Heads, KVHeads: kvH,
		Layers: cfg.Layers, Hidden: cfg.Hidden, Eps: cfg.Eps, RopeBase: cfg.RopeBase,
	}
	d, derr := newDecoderCommon(lc, m.TokEmb, ops)
	if derr != nil {
		return nil, derr
	}
	// LayerNorm-bias + partial rotary: rebuild the inverse-frequency table over rotaryDim
	// (newDecoderCommon sized it to dk for full rope).
	d.lnBias = true
	d.rotaryDim = rotaryDim
	if d.rotaryDim <= 0 || d.rotaryDim > d.dk || d.rotaryDim%2 != 0 {
		return nil, fmt.Errorf("nlp/gpu(%s): StableLM rotaryDim %d invalid for headDim %d", ops.name, d.rotaryDim, d.dk)
	}
	invF64, posDiv64 := backend.RoPEFreqs(d.rotaryDim, backend.RoPEAttrs{Base: cfg.RopeBase, Heads: d.h})
	d.invHost = make([]float32, d.rotaryDim/2)
	for i := range d.invHost {
		d.invHost[i] = float32(invF64[i])
	}
	d.posDiv = float32(posDiv64)

	var err error
	mk := d.mkBuf(&err)
	lin := d.mkLin(mk, ops, &err)
	fused := d.mkFused(mk, ops, &err)
	gateUp := d.gateUpBuilder(mk, ops, &err)
	//perfscan:ignore PS3032 newStableLMDecoder block-upload, one-time model build
	for _, b := range m.Blocks {
		wgu, wg, wu := gateUp(b.FFN.Wgate, b.FFN.Wup)
		gb := block{
			wqkv: fused(b.Wq, b.Wk, b.Wv), wo: lin(b.Wo),
			gAttn: mk(flat1D(b.InputNorm.Gamma)).b, bAttn: mk(flat1D(b.InputNorm.Beta)).b,
			gFFN: mk(flat1D(b.PostAttnNorm.Gamma)).b, bFFN: mk(flat1D(b.PostAttnNorm.Beta)).b,
			wGU: wgu, wG: wg, wU: wu, wD: lin(b.FFN.Wdown),
			kC: mk(make([]float32, d.maxLen*d.kvDim)).b, vC: mk(make([]float32, d.maxLen*d.kvDim)).b,
		}
		d.blocks = append(d.blocks, gb)
	}
	d.gFinal = mk(flat1D(m.Norm.Gamma))
	d.bFinal = mk(flat1D(m.Norm.Beta))
	d.out = lin(m.Out)
	d.allocScratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

// newCohereDecoder builds a device Decoder for an nlp.Cohere (Command-R). Cohere composes existing
// generalizations: ONE-norm parallel residual (parallelRes — input_layernorm feeds both attention
// and FFN, summed onto x0, exactly like Phi), weight-only mean-centered LayerNorm (lnBias with a
// zero β), SwiGLU, GQA and FULL rope. Its interleaved (GPT-J) rotary is already baked into a q/k
// weight-row permutation by CohereFromHF, so standard split-half RoPE reproduces it. The only extra
// is logit_scale: the tied lm_head's logits are multiplied by a constant, folded into the Out
// upload. cuda-only (parallel-residual + LayerNorm reuse the Phi plumbing).
func newCohereDecoder(m *nlp.Cohere, ops backendOps) (*Decoder, error) {
	cfg := m.Config
	kvH := cfg.KVHeads
	if kvH <= 0 {
		kvH = cfg.Heads
	}
	if cfg.HeadDim != 0 && cfg.HeadDim != cfg.Dim/cfg.Heads {
		return nil, fmt.Errorf("nlp/gpu(%s): Cohere decoupled head_dim %d (≠ dim/heads %d) not supported on the GPU decoder yet", ops.name, cfg.HeadDim, cfg.Dim/cfg.Heads)
	}
	lc := nlp.LlamaConfig{
		Vocab: cfg.Vocab, Ctx: cfg.Ctx, Dim: cfg.Dim, Heads: cfg.Heads, KVHeads: kvH,
		Layers: cfg.Layers, Hidden: cfg.Hidden, Eps: cfg.Eps, RopeBase: cfg.RopeBase,
	}
	d, derr := newDecoderCommon(lc, m.TokEmb, ops)
	if derr != nil {
		return nil, derr
	}
	d.lnBias = true      // weight-only mean-centered LayerNorm (β is a zero vector)
	d.parallelRes = true // one-norm parallel residual: input_layernorm feeds attn AND FFN

	var err error
	mk := d.mkBuf(&err)
	lin := d.mkLin(mk, ops, &err)
	fused := d.mkFused(mk, ops, &err)
	gateUp := d.gateUpBuilder(mk, ops, &err)
	logitScale := float32(1)
	if cfg.LogitScale != 0 && cfg.LogitScale != 1 {
		logitScale = float32(cfg.LogitScale)
	}
	linS := d.mkLinS(mk, ops, &err)
	//perfscan:ignore PS3032 newCohereDecoder block-upload, one-time model build
	for _, b := range m.Blocks {
		wgu, wg, wu := gateUp(b.FFN.Wgate, b.FFN.Wup)
		gb := block{
			wqkv: fused(b.Wq, b.Wk, b.Wv), wo: lin(b.Wo),
			gAttn: mk(flat1D(b.InputNorm.Gamma)).b, bAttn: mk(flat1D(b.InputNorm.Beta)).b,
			// gFFN/bFFN unused: parallel one-norm reuses the attn norm (d.xn) for the FFN.
			wGU: wgu, wG: wg, wU: wu, wD: lin(b.FFN.Wdown),
			kC: mk(make([]float32, d.maxLen*d.kvDim)).b, vC: mk(make([]float32, d.maxLen*d.kvDim)).b,
		}
		d.blocks = append(d.blocks, gb)
	}
	d.gFinal = mk(flat1D(m.Norm.Gamma))
	d.bFinal = mk(flat1D(m.Norm.Beta))
	d.out = linS(m.Out, logitScale) // logit_scale folded into the tied lm_head
	d.allocScratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

// newNemotronDecoder builds a device Decoder for an nlp.Nemotron. Nemotron is a SEQUENTIAL
// two-norm decoder (input_layernorm feeds attention, post_attention_layernorm feeds the MLP, each
// on its own residual add) with three departures from Llama, all reusing existing plumbing:
// LayerNorm1P (an ordinary mean-centered LayerNorm — lnBias — whose γ=w+1 and β are folded in by
// NemotronFromHF), a squared-ReLU 2-layer MLP (ffnReLU2: down(relu²(up(x))), no gate, no bias), and
// PARTIAL rotary. cuda-only (partial rotary + the relu² unary are cuda-only).
func newNemotronDecoder(m *nlp.Nemotron, ops backendOps) (*Decoder, error) {
	cfg := m.Config
	kvH := cfg.KVHeads
	if kvH <= 0 {
		kvH = cfg.Heads
	}
	headDim := cfg.HeadDim
	if headDim <= 0 {
		headDim = cfg.Dim / cfg.Heads
	}
	if headDim != cfg.Dim/cfg.Heads {
		return nil, fmt.Errorf("nlp/gpu(%s): Nemotron decoupled head_dim %d (≠ dim/heads %d) not supported on the GPU decoder yet", ops.name, headDim, cfg.Dim/cfg.Heads)
	}
	rotaryDim := cfg.RotaryDim
	if rotaryDim <= 0 {
		pct := cfg.RotaryPct
		if pct == 0 {
			pct = 0.5
		}
		rotaryDim = int(float64(headDim) * pct)
	}
	lc := nlp.LlamaConfig{
		Vocab: cfg.Vocab, Ctx: cfg.Ctx, Dim: cfg.Dim, Heads: cfg.Heads, KVHeads: kvH,
		Layers: cfg.Layers, Hidden: cfg.Hidden, Eps: cfg.Eps, RopeBase: cfg.RopeBase,
	}
	d, derr := newDecoderCommon(lc, m.TokEmb, ops)
	if derr != nil {
		return nil, derr
	}
	d.lnBias = true   // LayerNorm1P = mean-centered LayerNorm with a bias
	d.ffnReLU2 = true // squared-ReLU 2-layer MLP
	d.rotaryDim = rotaryDim
	if d.rotaryDim <= 0 || d.rotaryDim > d.dk || d.rotaryDim%2 != 0 {
		return nil, fmt.Errorf("nlp/gpu(%s): Nemotron rotaryDim %d invalid for headDim %d", ops.name, d.rotaryDim, d.dk)
	}
	invF64, posDiv64 := backend.RoPEFreqs(d.rotaryDim, backend.RoPEAttrs{Base: cfg.RopeBase, Heads: d.h})
	d.invHost = make([]float32, d.rotaryDim/2)
	for i := range d.invHost {
		d.invHost[i] = float32(invF64[i])
	}
	d.posDiv = float32(posDiv64)

	var err error
	mk := d.mkBuf(&err)
	lin := d.mkLin(mk, ops, &err)
	fused := d.mkFused(mk, ops, &err)
	//perfscan:ignore PS3032 newNemotronDecoder block-upload, one-time model build
	for _, b := range m.Blocks {
		gb := block{
			wqkv: fused(b.Wq, b.Wk, b.Wv), wo: lin(b.Wo),
			gAttn: mk(flat1D(b.InputNorm.Gamma)).b, bAttn: mk(flat1D(b.InputNorm.Beta)).b,
			gFFN: mk(flat1D(b.PostAttnNorm.Gamma)).b, bFFN: mk(flat1D(b.PostAttnNorm.Beta)).b,
			wG: lin(b.Wup), wD: lin(b.Wdown), // 2-layer relu² MLP: wG = up (fc), wD = down (proj); no gate
			kC: mk(make([]float32, d.maxLen*d.kvDim)).b, vC: mk(make([]float32, d.maxLen*d.kvDim)).b,
		}
		d.blocks = append(d.blocks, gb)
	}
	d.gFinal = mk(flat1D(m.Norm.Gamma))
	d.bFinal = mk(flat1D(m.Norm.Beta))
	d.out = lin(m.Out)
	d.allocScratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

// newGemmaDecoder builds a device Decoder for an nlp.Gemma (Gemma v1). Gemma is close to Llama —
// pre-norm RMSNorm, RoPE, GQA — with three departures, all reusing existing plumbing: the token
// embeddings are scaled by √dim right after lookup (d.embMult), RMSNorm uses (1+w) as the gain
// (folded in at load, so nn.RMSNorm applies directly), and the FFN is GeGLU rather than SwiGLU
// (ffnGEGLU — GELU gate + a plain elementwise product). The lm_head is tied to the embedding
// (Out = TokEmbᵀ). cuda-only for consistency with the rest of the new-arch family.
func newGemmaDecoder(m *nlp.Gemma, ops backendOps) (*Decoder, error) {
	cfg := m.Config
	kvH := cfg.KVHeads
	if kvH <= 0 {
		kvH = cfg.Heads
	}
	headDim := cfg.HeadDim
	if headDim <= 0 {
		headDim = cfg.Dim / cfg.Heads
	}
	// Gemma infers head_dim from q_proj (heads·head_dim rows) and it is DECOUPLED (head_dim need not
	// equal dim/heads), so read it back from the loaded weights rather than trusting the config —
	// GemmaFromHF may have left cfg.HeadDim at 0.
	if qOut := m.Blocks[0].Wq.Shape()[1]; qOut%cfg.Heads == 0 {
		headDim = qOut / cfg.Heads
	}
	lc := nlp.LlamaConfig{
		Vocab: cfg.Vocab, Ctx: cfg.Ctx, Dim: cfg.Dim, Heads: cfg.Heads, KVHeads: kvH,
		Layers: cfg.Layers, Hidden: cfg.FFN, Eps: cfg.Eps, RopeBase: cfg.RopeBase,
	}
	d, derr := newDecoderCommon(lc, m.TokEmb, ops)
	if derr != nil {
		return nil, derr
	}
	d.ffnGEGLU = true                                // GELU-gated FFN
	d.embMult = float32(math.Sqrt(float64(cfg.Dim))) // Gemma's √dim embedding normalizer
	// Decoupled head_dim: override the geometry newDecoderCommon derived as dim/heads. qDim (the
	// attention Q/O width) becomes h·head_dim, which for Gemma differs from the model dim d.
	if headDim != d.dk {
		d.dk = headDim
		d.qDim = d.h * headDim
		d.kvDim = d.kvH * headDim
		d.half = headDim / 2
		d.rotaryDim = headDim
		d.scale = float32(1.0 / math.Sqrt(float64(headDim)))
		invF64, posDiv64 := backend.RoPEFreqs(headDim, backend.RoPEAttrs{Base: cfg.RopeBase, Heads: d.h})
		d.invHost = make([]float32, headDim/2)
		for i := range d.invHost {
			d.invHost[i] = float32(invF64[i])
		}
		d.posDiv = float32(posDiv64)
	}

	var err error
	mk := d.mkBuf(&err)
	lin := d.mkLin(mk, ops, &err)
	fused := d.mkFused(mk, ops, &err)
	// Column-fuse ffn_gate|ffn_up into wGU when the backend can GeGLU-over-halves (CUDA), else keep
	// the separate wG/wU pair. GeGLU (Gemma) uses the same wGU layout as SwiGLU; only the halves op differs.
	fuseGU := d.mkFused2(mk, ops, &err)
	gateUp := func(wg, wu *tensor.Tensor) (gu, g, u linear) {
		if ops.fusedGateUp {
			return fuseGU(wg, wu), nil, nil
		}
		return nil, lin(wg), lin(wu)
	}
	//perfscan:ignore PS3032 newGemmaDecoder block-upload, one-time model build
	for _, b := range m.Blocks {
		wgu, wg, wu := gateUp(b.FFN.Wgate, b.FFN.Wup)
		gb := block{
			wqkv: fused(b.Wq, b.Wk, b.Wv), wo: lin(b.Wo),
			gAttn: mk(flat1D(b.AttnNorm.Gamma)).b, gFFN: mk(flat1D(b.FFNNorm.Gamma)).b,
			wGU: wgu, wG: wg, wU: wu, wD: lin(b.FFN.Wdown),
			kC: mk(make([]float32, d.maxLen*d.kvDim)).b, vC: mk(make([]float32, d.maxLen*d.kvDim)).b,
		}
		d.blocks = append(d.blocks, gb)
	}
	d.gFinal = mk(flat1D(m.FinalNorm.Gamma))
	// Tied lm_head: Out = TokEmbᵀ. TokEmb is [vocab, dim]; the projection wants [dim, vocab].
	vocab, dim := m.TokEmb.Shape()[0], m.TokEmb.Shape()[1]
	// Route the tied lm_head through the same quantize-aware builder so the Q8 constructors quantize it too
	// — Gemma's vocab is huge (256k), so an f32 lm_head would dominate decode bandwidth and dilute Q8. The
	// f32 path is byte-identical (mkLin with no hook == the old f32Linear{mk(outW)}).
	outT := tensor.New(tensor.F32, tensor.Shape{dim, vocab})
	flat2DTInto(outT.Storage().F32()[:dim*vocab], m.TokEmb)
	d.out = lin(outT)
	d.allocScratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

// newDeepSeekV2Decoder builds a device Decoder for an nlp.DeepSeekV2 — a stack of Multi-head Latent
// Attention blocks, each with a dense SwiGLU or a DeepSeekMoE sparse FFN (first_k_dense_replace
// split). MLA is the
// only new attention machinery (recordMLAAttention + rectangular MHARect); the FFN is a per-block
// dense SwiGLU or the DeepSeekMoE sparse FFN (raw-softmax·routedScale top-k routed experts + an
// ungated shared expert), dispatched by b.moeRouter.
func newDeepSeekV2Decoder(m *nlp.DeepSeekV2, ops backendOps) (*Decoder, error) {
	cfg := m.Config
	if len(m.Blocks) == 0 {
		return nil, fmt.Errorf("nlp/gpu(%s): DeepSeek-V2 has no blocks", ops.name)
	}
	// hidden must cover the widest SwiGLU across every block (dense, routed-expert, shared) since the
	// gate/up scratch is shared; nExperts/topK/routedScale come from the first MoE block if any.
	hidden, nExperts, topK := 0, 0, 0
	wider := func(sw *nn.SwiGLU) {
		if sw != nil {
			if h := sw.Wgate.Shape()[1]; h > hidden {
				hidden = h
			}
		}
	}
	for _, b := range m.Blocks {
		if b == nil {
			return nil, fmt.Errorf("nlp/gpu(%s): DeepSeek-V2 has a missing block", ops.name)
		}
		if cfg.QLoraRank == 0 && b.Wq == nil || cfg.QLoraRank > 0 && (b.WqA == nil || b.WqB == nil || b.QANorm == nil || b.Wq != nil) {
			return nil, fmt.Errorf("nlp/gpu(%s): DeepSeek-V2 query weights do not match q_lora_rank", ops.name)
		}
		wider(b.Dense)
		if b.MoE != nil {
			if b.MoE.Routed == nil || b.MoE.Routed.Router == nil {
				return nil, fmt.Errorf("nlp/gpu(%s): DeepSeek-V2 has a missing router", ops.name)
			}
			for _, e := range b.MoE.Routed.Experts {
				wider(e)
			}
			for _, s := range b.MoE.Shared {
				wider(s)
			}
			if nExperts == 0 {
				nExperts, topK = len(b.MoE.Routed.Experts), b.MoE.Routed.TopK
			}
			if ops.uploadMoEExperts != nil && (nExperts == 0 || len(b.MoE.Routed.Experts) != nExperts ||
				b.MoE.Routed.TopK != topK || topK < 1 || topK > nExperts || len(b.MoE.Shared) > 1) {
				return nil, fmt.Errorf("nlp/gpu(%s): unsupported DeepSeek-V2 resident expert geometry", ops.name)
			}
		}
	}
	d, err := newDeepSeekV2Common(cfg, m.TokEmb, hidden, nExperts, topK, ops)
	if err != nil {
		return nil, err
	}
	mk := d.mkBuf(&err)
	kv := d.mkKVBuf(mk, &err)
	lin := d.mkLin(mk, ops, &err)
	gateUp := d.gateUpBuilder(mk, ops, &err)

	//perfscan:ignore PS3032 newDeepSeekV2Decoder block-upload, one-time model build
	for layer, b := range m.Blocks {
		gb := d.newMLABlock(mk, kv, b.InputNorm, b.PostAttnNorm, b.KvANorm)
		gb.wkvA, gb.wkvB, gb.wo = lin(b.WkvA), lin(b.WkvB), lin(b.Wo)
		if b.Wq != nil {
			gb.wq = lin(b.Wq)
		} else {
			gb.wqA, gb.wqB = lin(b.WqA), lin(b.WqB)
			gb.gQA = mk(flat1D(b.QANorm.Gamma)).b
		}
		if b.Dense != nil { // dense SwiGLU FFN
			gb.wG, gb.wU, gb.wD = lin(b.Dense.Wgate), lin(b.Dense.Wup), lin(b.Dense.Wdown)
		} else { // DeepSeekMoE: routed top-k experts + ungated shared expert(s)
			gb.moeRouter = d.f32Lin(mk)(b.MoE.Routed.Router.W)
			if ops.uploadMoEExperts != nil {
				bank, uploadErr := d.uploadQ8Experts(layer, b.MoE.Routed.Experts)
				if uploadErr != nil {
					d.Release()
					return nil, uploadErr
				}
				gb.moeBank = bank
				d.residentMoE = true
			} else {
				gb.moeExperts = make([]moeFFN, len(b.MoE.Routed.Experts))
				for i, ex := range b.MoE.Routed.Experts {
					wgu, wg, wu := gateUp(ex.Wgate, ex.Wup)
					gb.moeExperts[i] = moeFFN{wGU: wgu, wG: wg, wU: wu, wD: lin(ex.Wdown)}
				}
			}
			if len(b.MoE.Shared) > 0 { // realized as a single fused SwiGLU; ungated (moeSharedGate nil)
				s := b.MoE.Shared[0]
				gb.moeShared = moeFFN{wG: lin(s.Wgate), wU: lin(s.Wup), wD: lin(s.Wdown)}
				gb.moeSharedWidth = s.Wgate.Shape()[1]
				d.moeSharedWidth = max(d.moeSharedWidth, gb.moeSharedWidth)
			}
		}
		d.blocks = append(d.blocks, gb)
	}
	d.gFinal = mk(flat1D(m.FinalNorm.Gamma))
	d.out = lin(m.LmHead)
	d.allocScratch(mk) // standard scratch (dx/xn/xn2/gate/up/mo/logits reused; Llama-shaped q/qkv unused)
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

func newDeepSeekV2Common(cfg nlp.DeepSeekV2Config, embedding *tensor.Tensor, hidden, nExperts, topK int, ops backendOps) (*Decoder, error) {
	if err := cfg.ValidateRoPE(); err != nil {
		return nil, err
	}
	if cfg.Ctx <= 0 || cfg.QLoraRank < 0 || cfg.KVLoraRank <= 0 || cfg.QKNope <= 0 || cfg.QKRope <= 0 ||
		cfg.QKRope%2 != 0 || cfg.VHead <= 0 || cfg.Heads <= 0 {
		return nil, fmt.Errorf("nlp/gpu(%s): invalid DeepSeek-V2 attention geometry", ops.name)
	}
	lc := nlp.LlamaConfig{
		Vocab: cfg.Vocab, Ctx: cfg.Ctx, Dim: cfg.Dim, Heads: cfg.Heads, KVHeads: cfg.Heads,
		Layers: cfg.Layers, Hidden: hidden, Eps: cfg.Eps, RopeBase: cfg.RopeBase,
	}
	d, err := newDecoderCommon(lc, embedding, ops)
	if err != nil {
		return nil, err
	}
	d.mla = true
	if nExperts > 0 {
		d.moe, d.moeRaw = true, true
		d.nExperts, d.topK = nExperts, topK
		d.routedScale = 1
		if cfg.RoutedScale > 0 {
			d.routedScale = float32(cfg.RoutedScale)
		}
	}
	d.qkNope, d.qkRope, d.vHead, d.qkHead = cfg.QKNope, cfg.QKRope, cfg.VHead, cfg.QKNope+cfg.QKRope
	d.qLoRA, d.kvLoRA = cfg.QLoraRank, cfg.KVLoraRank
	d.mlaScale = float32(cfg.AttentionScale())
	inv, divisor := backend.RoPEFreqs(cfg.QKRope, cfg.RoPEAttrs(0))
	d.mlaPosDiv = float32(divisor)
	frequencies := make([]float32, len(inv))
	for i, value := range inv {
		frequencies[i] = float32(value)
	}
	d.mlaInv = d.mkBuf(&err)(frequencies)
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

func (d *Decoder) newMLABlock(mk func([]float32) *bufSlot, kv func(int) buffer, attention, ffn, latent *nn.RMSNorm) block {
	b := block{
		gAttn: mk(flat1D(attention.Gamma)).b, gFFN: mk(flat1D(ffn.Gamma)).b,
		gKvA: mk(flat1D(latent.Gamma)).b,
	}
	if d.mlaCompact {
		b.kC = kv(d.maxLen * (d.kvLoRA + d.qkRope))
	} else {
		b.kC = kv(d.maxLen * d.h * d.qkHead)
		b.vC = kv(d.maxLen * d.h * d.vHead)
	}
	return b
}

// newMambaDecoder builds a device Decoder for an nlp.Mamba — the FIRST non-transformer GPU decoder.
// Each layer is a pre-RMSNorm + selective-state-space mixer (nn.MambaBlock): no attention, no KV
// cache, no FFN. Decode is a linear-time recurrence, so the block records the per-timestep conv/SSM
// decode kernels (Conv1DStep/SSMStep, cuda-only) carrying per-block state across Step calls. Only
// DtProj and the conv carry a bias (the HF checkpoint is otherwise bias-free); A = −exp(A_log) is
// precomputed on the host. The LM head is tied (logits = hidden · Embedᵀ). cuda-only.
func newMambaDecoder(m *nlp.Mamba, ops backendOps) (*Decoder, error) {
	cfg := m.Config
	if len(m.Layers) == 0 {
		return nil, fmt.Errorf("nlp/gpu(%s): Mamba has no layers", ops.name)
	}
	mix0 := m.Layers[0].Mixer
	// Mamba has no attention: Heads=1 satisfies newDecoderCommon's geometry (all attention/KV scratch
	// is skipped by allocMambaScratch). Hidden is unused (no FFN). Ctx is a pos bound only — the
	// recurrence has no cache, so allocMambaScratch never scales with it; pick a generous limit.
	lc := nlp.LlamaConfig{
		Vocab: cfg.Vocab, Ctx: 1 << 20, Dim: cfg.DModel, Heads: 1, KVHeads: 1,
		Layers: cfg.Layers, Hidden: 1, Eps: cfg.Eps,
	}
	d, derr := newDecoderCommon(lc, m.Embed, ops)
	if derr != nil {
		return nil, derr
	}
	d.mamba = true
	d.dInner, d.mambaN, d.dConv, d.dtRank = mix0.DInner, mix0.N, mix0.DConv, mix0.DtRank

	var err error
	mk := d.mkBuf(&err)
	// lin builds a projection: the f32 default, or (Q8 mode) a resident Q8_0 GEMV. Mamba decode is
	// weight-bandwidth-bound (~230 MB of f32 weights streamed per token), so quantizing the projections
	// to Q8_0 cuts that ~4× — the dominant decode lever. Only the matmul weights go Q8; the tiny
	// per-channel buffers (A, dt_bias, conv, dskip, norms) stay f32 (not GEMVs, negligible bandwidth).
	lin := func(w *tensor.Tensor) linear {
		in, out := w.Shape()[0], w.Shape()[1]
		if ops.quantizeF32 != nil {
			qw, qe := ops.quantizeF32(w)
			if qe != nil {
				if err == nil {
					err = qe
				}
				return f32Linear{k: in, n: out} // err set → constructor bails before use
			}
			d.qweights = append(d.qweights, qw)
			return quantLinear{w: qw}
		}
		return f32Linear{w: mk(flat2D(w)).b, k: in, n: out}
	}
	//perfscan:ignore PS3032 newMambaDecoder block-upload, one-time model build
	for _, ly := range m.Layers {
		mx := ly.Mixer
		// A = −exp(A_log), precomputed on the host (ALog is [dInner, N], row-major — the SSMStep layout).
		alog := flat2D(mx.ALog)
		A := make([]float32, len(alog))
		for i, v := range alog {
			A[i] = float32(-math.Exp(float64(v)))
		}
		gb := block{
			gAttn: mk(flat1D(ly.Norm.Gamma)).b, // pre-mixer RMSNorm γ (stored in gAttn; recordMambaBlock norms dx→xn)
			mInX:  lin(mx.InX.W), mInZ: lin(mx.InZ.W),
			mDtLow: lin(mx.DtLow.W), mDtProj: lin(mx.DtProj.W),
			mBProj: lin(mx.BProj.W), mCProj: lin(mx.CProj.W),
			mOutProj: lin(mx.OutProj.W),
			mConvW:   mk(flat2D(mx.ConvW)).b, mConvB: mk(flat1D(mx.ConvB)).b,
			mA: mk(A).b, mDskip: mk(flat1D(mx.Dskip)).b, mDtBias: mk(flat1D(mx.DtProj.B)).b,
			mConvState: mk(make([]float32, d.dInner*(d.dConv-1))).b,
			mSsmState:  mk(make([]float32, d.dInner*d.mambaN)).b,
		}
		d.blocks = append(d.blocks, gb)
	}
	d.gFinal = mk(flat1D(m.Norm.Gamma))
	d.out = lin(m.Head) // tied head [d_model, vocab]: logits = hidden · Embedᵀ
	d.allocMambaScratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

// newJambaDecoder builds a device Decoder for an nlp.Jamba — the hybrid stack that interleaves Mamba
// selective-scan mixers with NoPE grouped-query attention, and per layer runs either a sparse-MoE or a
// dense SwiGLU FFN. Each layer is pre-norm(input_layernorm) → mixer → pre-norm(pre_ff_layernorm) → FFN,
// residual-added. Because some layers are Mamba (state carried across tokens), the whole model decodes
// sequentially like Mamba (rows==1 Step; StepN loops Step). Attention layers keep a growing KV cache;
// Mamba layers keep conv/SSM state. The MoE router uses raw (non-renormalized) softmax weights.
func newJambaDecoder(m *nlp.Jamba, ops backendOps) (*Decoder, error) {
	cfg := m.Config
	if len(m.Layers) == 0 {
		return nil, fmt.Errorf("nlp/gpu(%s): Jamba has no layers", ops.name)
	}
	// Infer the shared dims from whichever layers carry them: a Mamba layer fixes the SSM geometry,
	// any FFN fixes the hidden width, a MoE layer fixes the expert count.
	var mix0 *nn.MambaBlock
	var hidden, nExperts int
	for _, ly := range m.Layers {
		if ly.Mamba != nil && mix0 == nil {
			mix0 = ly.Mamba.Block
		}
		if ly.Dense != nil && hidden == 0 {
			hidden = ly.Dense.Wgate.Shape()[1]
		}
		if ly.MoE != nil {
			if hidden == 0 {
				hidden = ly.MoE.Experts[0].Wgate.Shape()[1]
			}
			if nExperts == 0 {
				nExperts = len(ly.MoE.Experts)
			}
		}
	}
	if mix0 == nil {
		return nil, fmt.Errorf("nlp/gpu(%s): Jamba has no Mamba layer", ops.name)
	}
	kvH := cfg.KVHeads
	if kvH <= 0 {
		kvH = cfg.Heads
	}
	topK := cfg.TopK
	if topK <= 0 {
		topK = 2
	}
	lc := nlp.LlamaConfig{
		Vocab: cfg.Vocab, Ctx: 1 << 16, Dim: cfg.Dim, Heads: cfg.Heads, KVHeads: kvH,
		Layers: cfg.Layers, Hidden: hidden, Eps: cfg.Eps,
	}
	d, derr := newDecoderCommon(lc, m.TokEmb, ops)
	if derr != nil {
		return nil, derr
	}
	d.jamba = true
	d.noRope = true // NoPE attention; also skips the (unused) RoPE-frequency upload in allocScratch
	d.dInner, d.mambaN, d.dConv, d.dtRank = mix0.DInner, mix0.N, mix0.DConv, mix0.DtRank
	if nExperts > 0 {
		d.moe, d.moeRaw = true, true // Jamba routes raw softmax weights (no top-k renormalization)
		d.nExperts, d.topK, d.routedScale = nExperts, topK, 1
	}

	var err error
	mk := d.mkBuf(&err)
	lin := d.mkLin(mk, ops, &err) // Q8_0 when ops.quantizeF32 set (NewJambaQ8CUDA), else f32
	//perfscan:ignore PS3032 newJambaDecoder block-upload, one-time model build
	for _, ly := range m.Layers {
		gb := block{
			gAttn: mk(flat1D(ly.InputNorm.Gamma)).b, // input_layernorm (mixer pre-norm)
			gFFN:  mk(flat1D(ly.PreFFNorm.Gamma)).b, // pre_ff_layernorm (FFN pre-norm)
		}
		if ly.Mamba != nil { // Mamba mixer: the Mamba projections + Jamba's dt/b/c RMSNorms + carried state
			jm := ly.Mamba
			mx := jm.Block
			alog := flat2D(mx.ALog)
			A := make([]float32, len(alog))
			for i, v := range alog {
				A[i] = float32(-math.Exp(float64(v)))
			}
			gb.jMamba = true
			gb.mInX, gb.mInZ = lin(mx.InX.W), lin(mx.InZ.W)
			gb.mDtLow, gb.mDtProj = lin(mx.DtLow.W), lin(mx.DtProj.W)
			gb.mBProj, gb.mCProj = lin(mx.BProj.W), lin(mx.CProj.W)
			gb.mOutProj = lin(mx.OutProj.W)
			gb.mConvW, gb.mConvB = mk(flat2D(mx.ConvW)).b, mk(flat1D(mx.ConvB)).b
			gb.mA, gb.mDskip, gb.mDtBias = mk(A).b, mk(flat1D(mx.Dskip)).b, mk(flat1D(mx.DtProj.B)).b
			gb.mConvState = mk(make([]float32, d.dInner*(d.dConv-1))).b
			gb.mSsmState = mk(make([]float32, d.dInner*d.mambaN)).b
			gb.mDtNorm, gb.mBNorm, gb.mCNorm = mk(flat1D(jm.DtNorm.Gamma)).b, mk(flat1D(jm.BNorm.Gamma)).b, mk(flat1D(jm.CNorm.Gamma)).b
		} else { // NoPE grouped-query attention: bias-free q/k/v/o + a growing KV cache
			at := ly.Attn
			gb.wq, gb.wk, gb.wv, gb.wo = lin(at.Wq), lin(at.Wk), lin(at.Wv), lin(at.Wo)
			gb.kC = mk(make([]float32, d.maxLen*d.kvDim)).b
			gb.vC = mk(make([]float32, d.maxLen*d.kvDim)).b
		}
		if ly.MoE != nil { // sparse MoE FFN (raw-softmax top-k, no shared expert)
			experts := make([]moeFFN, len(ly.MoE.Experts))
			for i, ex := range ly.MoE.Experts {
				experts[i] = moeFFN{wG: lin(ex.Wgate), wU: lin(ex.Wup), wD: lin(ex.Wdown)}
			}
			gb.moeRouter, gb.moeExperts = d.f32Lin(mk)(ly.MoE.Router), experts // router stays f32 (routing is selection-sensitive)
		} else { // dense SwiGLU FFN
			gb.wG, gb.wU, gb.wD = lin(ly.Dense.Wgate), lin(ly.Dense.Wup), lin(ly.Dense.Wdown)
		}
		d.blocks = append(d.blocks, gb)
	}
	d.gFinal = mk(flat1D(m.Norm.Gamma))
	d.out = lin(m.Out) // untied lm_head [dim, vocab]
	d.allocScratch(mk) // attention + FFN + (d.moe) MoE scratch, all maxLen-sized
	// Mamba-mixer intermediates (rows==1): the only scratch allocScratch doesn't cover.
	dI, N, dtR := d.dInner, d.mambaN, d.dtRank
	d.mbXin, d.mbZ, d.mbXc = mk(make([]float32, dI)), mk(make([]float32, dI)), mk(make([]float32, dI))
	d.mbDtLow, d.mbDelta = mk(make([]float32, dtR)), mk(make([]float32, dI))
	d.mbB, d.mbC, d.mbY = mk(make([]float32, N)), mk(make([]float32, N)), mk(make([]float32, dI))
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

// newMamba2Decoder builds a device Decoder for an nlp.Mamba2 — the state-space-duality sibling of
// Mamba. Each layer is a pre-RMSNorm + SSD mixer: fused in_proj → [z | xBC | dt] → causal-conv + SiLU
// → [x | B | C] → Δ=softplus(dt+dt_bias) → the SSD scan (scalar per-head decay, B/C shared across a
// group, +D·x skip; via cu_ssd_step) → gated RMSNorm norm(y·SiLU(z)) → out_proj. No attention, no KV
// cache — decode is a linear-time recurrence, so it reuses the Mamba rows==1 sequential Step/StepN
// plumbing. in_proj/out_proj are torch [out,in] (transposed on upload); A=−exp(A_log); tied LM head.
func newMamba2Decoder(m *nlp.Mamba2, ops backendOps) (*Decoder, error) {
	cfg := m.Config
	if len(m.Layers) == 0 {
		return nil, fmt.Errorf("nlp/gpu(%s): Mamba2 has no layers", ops.name)
	}
	lc := nlp.LlamaConfig{
		Vocab: cfg.Vocab, Ctx: 1 << 20, Dim: cfg.DModel, Heads: 1, KVHeads: 1,
		Layers: cfg.Layers, Hidden: 1, Eps: cfg.Eps,
	}
	d, derr := newDecoderCommon(lc, m.Embed, ops)
	if derr != nil {
		return nil, derr
	}
	d.mamba2 = true
	d.m2H, d.m2P, d.m2G, d.m2N = cfg.NumHeads, cfg.HeadDim, cfg.NGroups, cfg.N
	d.m2Conv, d.m2Inter, d.m2CD = cfg.DConv, cfg.Intermediate, cfg.Intermediate+2*cfg.NGroups*cfg.N

	var err error
	mk := d.mkBuf(&err)
	// linT uploads a torch [out,in] weight transposed to the [in,out] the recorder matmul expects.
	linT := func(w *tensor.Tensor) linear {
		out, in := w.Shape()[0], w.Shape()[1]
		if ops.quantizeF32 != nil { // Q8 mode: transpose the [out,in] weight to [in,out], then quantize (§ weight-bandwidth lever)
			wT, te := w.Transpose(0, 1) // zero-copy view; NewResidentBQ8 materializes it via Contiguous()
			if te != nil {
				if err == nil {
					err = te
				}
				return f32Linear{k: in, n: out}
			}
			qw, qe := ops.quantizeF32(wT)
			if qe != nil {
				if err == nil {
					err = qe
				}
				return f32Linear{k: in, n: out}
			}
			d.qweights = append(d.qweights, qw)
			return quantLinear{w: qw}
		}
		return f32Linear{w: mk(flat2DT(w)).b, k: in, n: out}
	}
	//perfscan:ignore PS3032 newMamba2Decoder block-upload, one-time model build
	for _, ly := range m.Layers {
		mx := ly.Mixer
		aLog := flat1D(mx.ALog)
		A := make([]float32, len(aLog))
		for i, v := range aLog {
			A[i] = float32(-math.Exp(float64(v))) // A = −exp(A_log), per head
		}
		gb := block{
			gAttn:    mk(flat1D(ly.Norm.Gamma)).b, // pre-mixer RMSNorm γ
			m2InProj: linT(mx.InProj), m2OutProj: linT(mx.OutProj),
			m2ConvW: mk(flat2D(mx.ConvW)).b, m2ConvB: mk(flat1D(mx.ConvB)).b,
			m2A: mk(A).b, m2DtBias: mk(flat1D(mx.DtBias)).b, m2Dskip: mk(flat1D(mx.D)).b,
			m2NormW:     mk(flat1D(mx.NormW)).b,
			m2ConvState: mk(make([]float32, d.m2CD*(d.m2Conv-1))).b,
			m2SsdState:  mk(make([]float32, d.m2H*d.m2N*d.m2P)).b,
		}
		d.blocks = append(d.blocks, gb)
	}
	d.gFinal = mk(flat1D(m.Norm.Gamma))
	// tied head: m.Head is already [d_model, vocab] = Embedᵀ, my [in=d_model, out=vocab] orientation.
	if ops.quantizeF32 != nil {
		if qw, qe := ops.quantizeF32(m.Head); qe != nil {
			if err == nil {
				err = qe
			}
		} else {
			d.qweights = append(d.qweights, qw)
			d.out = quantLinear{w: qw}
		}
	} else {
		d.out = f32Linear{w: mk(flat2D(m.Head)).b, k: cfg.DModel, n: cfg.Vocab}
	}
	d.allocMamba2Scratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

// newRWKVDecoder builds a device Decoder for an nlp.RWKV — GoAI's third recurrent family (after the
// Mamba SSMs). Each layer is an nn.RWKVBlock: a WKV time-mixing sublayer (token-shift → r/k/v → the
// stabilized WKV recurrence via cu_wkv_step → receptance gate → output proj) and a gated squared-ReLU
// channel-mixing sublayer, each with its own LayerNorm + residual. No attention, no KV cache, no
// positional encoding — decode is O(1) recurrent, reusing the rows==1 sequential Step/StepN plumbing.
// An extra ln0 LayerNorm transforms the embedding before block 0; the head is UNTIED. cuda-only.
func newRWKVDecoder(m *nlp.RWKV, ops backendOps) (*Decoder, error) {
	cfg := m.Config
	if len(m.Blocks) == 0 {
		return nil, fmt.Errorf("nlp/gpu(%s): RWKV has no blocks", ops.name)
	}
	lc := nlp.LlamaConfig{
		Vocab: cfg.Vocab, Ctx: 1 << 20, Dim: cfg.Dim, Heads: 1, KVHeads: 1,
		Layers: cfg.Layers, Hidden: cfg.Hidden, Eps: cfg.Eps,
	}
	d, derr := newDecoderCommon(lc, m.Embed, ops)
	if derr != nil {
		return nil, derr
	}
	d.rwkv = true
	d.lnBias = true // final norm (ln_out) is a full LayerNorm
	d.rwHidden = cfg.Hidden

	var err error
	mk := d.mkBuf(&err)
	lin := func(w *tensor.Tensor) linear { // nn.Linear.W is already [in,out] (transposed at HF load)
		in, out := w.Shape()[0], w.Shape()[1]
		if ops.quantizeF32 != nil { // Q8 mode: same weight-bandwidth lever as Mamba (time-mix/channel-mix GEMVs)
			qw, qe := ops.quantizeF32(w)
			if qe != nil {
				if err == nil {
					err = qe
				}
				return f32Linear{k: in, n: out}
			}
			d.qweights = append(d.qweights, qw)
			return quantLinear{w: qw}
		}
		return f32Linear{w: mk(flat2D(w)).b, k: in, n: out}
	}
	// mu uploads the interpolator and its 1−μ complement (token-shift compose needs both).
	comp := func(mu *tensor.Tensor) buffer {
		v := flat1D(mu)
		o := make([]float32, len(v))
		for i, x := range v {
			o[i] = 1 - x
		}
		return mk(o).b
	}
	expv := func(t *tensor.Tensor) buffer { // per-channel decay w = exp(WLog)
		v := flat1D(t)
		o := make([]float32, len(v))
		for i, x := range v {
			o[i] = float32(math.Exp(float64(x)))
		}
		return mk(o).b
	}
	zeros := func() buffer { return mk(make([]float32, d.d)).b }
	//perfscan:ignore PS3032 newRWKVDecoder block-upload, one-time model build
	for _, bl := range m.Blocks {
		gb := block{
			gAttn: mk(flat1D(bl.LN1.Gamma)).b, bAttn: mk(flat1D(bl.LN1.Beta)).b, // LN1
			gFFN: mk(flat1D(bl.LN2.Gamma)).b, bFFN: mk(flat1D(bl.LN2.Beta)).b, // LN2
			wq: lin(bl.Wr.W), wk: lin(bl.Wk.W), wv: lin(bl.Wv.W), wo: lin(bl.Wo.W), // time-mix Wr/Wk/Wv/Wo
			wG: lin(bl.CWk.W), wD: lin(bl.CWv.W), rwCWr: lin(bl.CWr.W), // channel-mix CWk/CWv/CWr
			rwMuR: mk(flat1D(bl.MuR)).b, rwMuK: mk(flat1D(bl.MuK)).b, rwMuV: mk(flat1D(bl.MuV)).b,
			rwCMuR: mk(flat1D(bl.CMuR)).b, rwCMuK: mk(flat1D(bl.CMuK)).b,
			rwOmR: comp(bl.MuR), rwOmK: comp(bl.MuK), rwOmV: comp(bl.MuV),
			rwOmCR: comp(bl.CMuR), rwOmCK: comp(bl.CMuK),
			rwW: expv(bl.WLog), rwU: mk(flat1D(bl.U)).b,
			rwPrevTM: zeros(), rwPrevCM: zeros(), rwAA: zeros(), rwBB: zeros(), rwPP: zeros(),
		}
		d.blocks = append(d.blocks, gb)
	}
	d.rwPreLNg = mk(flat1D(m.PreLN.Gamma)) // ln0 (before block 0)
	d.rwPreLNb = mk(flat1D(m.PreLN.Beta))
	d.gFinal = mk(flat1D(m.LNOut.Gamma)) // final LayerNorm ln_out
	d.bFinal = mk(flat1D(m.LNOut.Beta))
	d.out = lin(m.Head) // untied head [dim, vocab]
	d.allocRWKVScratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

// newFalconDecoder builds a device Decoder for an nlp.Falcon (falcon-7b class: parallel_attn=True,
// multi_query=True, new_decoder_architecture=False). Every departure is an existing generalization:
// SINGLE-NORM parallel residual (parallelRes — one input_layernorm feeds attention AND the MLP, both
// summed onto x0, like Cohere), full LayerNorm WITH bias (lnBias), a 2-layer GELU MLP (ffnGELU), and
// multi-query attention (MQA = GQA with one KV head, kvH=1, from the fused query_key_value split).
// Full split-half rope, no linear biases, untied lm_head. cuda-only (parallel residual + LayerNorm).
func newFalconDecoder(m *nlp.Falcon, ops backendOps) (*Decoder, error) {
	cfg := m.Config
	kvH := cfg.KVHeads
	if kvH <= 0 {
		kvH = 1 // Falcon MQA
	}
	lc := nlp.LlamaConfig{
		Vocab: cfg.Vocab, Ctx: cfg.Ctx, Dim: cfg.Dim, Heads: cfg.Heads, KVHeads: kvH,
		Layers: cfg.Layers, Hidden: cfg.Hidden, Eps: cfg.Eps, RopeBase: cfg.RopeBase,
	}
	d, derr := newDecoderCommon(lc, m.TokEmb, ops)
	if derr != nil {
		return nil, derr
	}
	d.lnBias = true      // LayerNorm with bias
	d.ffnGELU = true     // 2-layer GELU MLP
	d.parallelRes = true // one-norm parallel residual: input_layernorm feeds attn AND MLP

	var err error
	mk := d.mkBuf(&err)
	lin := d.mkLin(mk, ops, &err)
	fused := d.mkFused(mk, ops, &err)
	//perfscan:ignore PS3032 newFalconDecoder block-upload, one-time model build
	for _, b := range m.Blocks {
		gb := block{
			wqkv: fused(b.Wq, b.Wk, b.Wv), wo: lin(b.Wo),
			gAttn: mk(flat1D(b.InputNorm.Gamma)).b, bAttn: mk(flat1D(b.InputNorm.Beta)).b,
			// gFFN/bFFN unused: parallel one-norm reuses the attn norm (d.xn) for the MLP.
			wG: lin(b.Wh), wD: lin(b.Wout), // 2-layer GELU MLP: wG = dense_h_to_4h, wD = dense_4h_to_h
			kC: mk(make([]float32, d.maxLen*d.kvDim)).b, vC: mk(make([]float32, d.maxLen*d.kvDim)).b,
		}
		d.blocks = append(d.blocks, gb)
	}
	d.gFinal = mk(flat1D(m.FinalNorm.Gamma))
	d.bFinal = mk(flat1D(m.FinalNorm.Beta))
	d.out = lin(m.Out)
	d.allocScratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

// newOLMo2Decoder builds a device Decoder for an nlp.OLMo2 (Allen AI). OLMo2 shares Llama's SwiGLU/
// GQA/RoPE core but reshuffles the residual structure in two ways, both new gated generalizations:
//   - POST-NORM (postNorm): there is no input_layernorm; each sublayer reads the RAW residual and
//     its OUTPUT is normed (post_attention_layernorm / post_feedforward_layernorm) before the add.
//   - FULL-WIDTH QK-norm (qkNorm+qkNormFull): an RMSNorm over the ENTIRE q_proj / k_proj output
//     (not per-head like Qwen3), applied before RoPE.
//
// The lm_head is untied. cuda-only.
func newOLMo2Decoder(m *nlp.OLMo2, ops backendOps) (*Decoder, error) {
	cfg := m.Config
	kvH := cfg.KVHeads
	if kvH <= 0 {
		kvH = cfg.Heads
	}
	lc := nlp.LlamaConfig{
		Vocab: cfg.Vocab, Ctx: cfg.Ctx, Dim: cfg.Dim, Heads: cfg.Heads, KVHeads: kvH,
		Layers: cfg.Layers, Hidden: cfg.Hidden, Eps: cfg.Eps, RopeBase: cfg.RopeBase,
	}
	d, derr := newDecoderCommon(lc, m.TokEmb, ops)
	if derr != nil {
		return nil, derr
	}
	d.postNorm = true   // sublayer output is normed before the residual add
	d.qkNorm = true     // RMSNorm on the q/k projections before RoPE...
	d.qkNormFull = true // ...over the full width, not per head
	// decoupled head_dim (read back from q_proj; harmless when head_dim == dim/heads)
	if qOut := m.Blocks[0].Wq.Shape()[1]; qOut%cfg.Heads == 0 && qOut/cfg.Heads != d.dk {
		hd := qOut / cfg.Heads
		d.dk, d.qDim, d.kvDim, d.half, d.rotaryDim = hd, d.h*hd, d.kvH*hd, hd/2, hd
		d.scale = float32(1.0 / math.Sqrt(float64(hd)))
		invF64, posDiv64 := backend.RoPEFreqs(hd, backend.RoPEAttrs{Base: cfg.RopeBase, Heads: d.h})
		d.invHost = make([]float32, hd/2)
		for i := range d.invHost {
			d.invHost[i] = float32(invF64[i])
		}
		d.posDiv = float32(posDiv64)
	}

	var err error
	mk := d.mkBuf(&err)
	lin := d.mkLin(mk, ops, &err)
	fused := d.mkFused(mk, ops, &err)
	gateUp := d.gateUpBuilder(mk, ops, &err)
	//perfscan:ignore PS3032 newOLMo2Decoder block-upload, one-time model build
	for _, b := range m.Blocks {
		wgu, wg, wu := gateUp(b.FFN.Wgate, b.FFN.Wup)
		gb := block{
			wqkv: fused(b.Wq, b.Wk, b.Wv), wo: lin(b.Wo),
			// post-norm: gAttn = post_attention_layernorm (on the attn output), gFFN = post_feedforward_layernorm.
			gAttn: mk(flat1D(b.PostAttnNorm.Gamma)).b, gFFN: mk(flat1D(b.PostFFNNorm.Gamma)).b,
			qN: mk(flat1D(b.QNorm.Gamma)).b, kN: mk(flat1D(b.KNorm.Gamma)).b, qNEps: d.eps, kNEps: d.eps,
			wGU: wgu, wG: wg, wU: wu, wD: lin(b.FFN.Wdown),
			kC: mk(make([]float32, d.maxLen*d.kvDim)).b, vC: mk(make([]float32, d.maxLen*d.kvDim)).b,
		}
		d.blocks = append(d.blocks, gb)
	}
	d.gFinal = mk(flat1D(m.Norm.Gamma))
	d.out = lin(m.Out)
	d.allocScratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

// newGemma2Decoder builds a device Decoder for an nlp.Gemma2. Gemma2 extends Gemma with three more
// departures, all reusing the generalizations added for its siblings:
//   - SANDWICH norms (sandwich): each sublayer is pre-normed AND its output post-normed — four
//     (1+w) RMSNorms per block (input/post_attention, pre_feedforward/post_feedforward).
//   - attention-logit SOFT-CAP (attnCap → MHACap): scaled scores pass through cap·tanh(·/cap)
//     before the mask+softmax.
//   - query_pre_attn_scalar: the pre-softmax scale is 1/√scalar (not 1/√head_dim in general).
//
// Plus Gemma's √dim embedding normalizer, (1+w) RMSNorm, GeGLU, decoupled head_dim and tied lm_head.
// The final-logit soft-cap is a MONOTONIC map, so it never changes the greedy argmax and is omitted
// (greedy generation is identical with or without it). cuda-only (the soft-cap kernel is cuda-only).
func newGemma2Decoder(m *nlp.Gemma2, ops backendOps) (*Decoder, error) {
	cfg := m.Config
	kvH := cfg.KVHeads
	if kvH <= 0 {
		kvH = cfg.Heads
	}
	headDim := cfg.HeadDim
	if headDim <= 0 {
		headDim = cfg.Dim / cfg.Heads
	}
	if qOut := m.Blocks[0].Wq.Shape()[1]; qOut%cfg.Heads == 0 {
		headDim = qOut / cfg.Heads
	}
	lc := nlp.LlamaConfig{
		Vocab: cfg.Vocab, Ctx: cfg.Ctx, Dim: cfg.Dim, Heads: cfg.Heads, KVHeads: kvH,
		Layers: cfg.Layers, Hidden: cfg.FFN, Eps: cfg.Eps, RopeBase: cfg.RopeBase,
	}
	d, derr := newDecoderCommon(lc, m.TokEmb, ops)
	if derr != nil {
		return nil, derr
	}
	d.ffnGEGLU = true
	d.sandwich = true
	d.embMult = float32(math.Sqrt(float64(cfg.Dim)))
	if cfg.AttnLogitCap > 0 {
		d.attnCap = float32(cfg.AttnLogitCap)
	}
	// decoupled head_dim geometry override (as Gemma)
	if headDim != d.dk {
		d.dk, d.qDim, d.kvDim, d.half, d.rotaryDim = headDim, d.h*headDim, d.kvH*headDim, headDim/2, headDim
		invF64, posDiv64 := backend.RoPEFreqs(headDim, backend.RoPEAttrs{Base: cfg.RopeBase, Heads: d.h})
		d.invHost = make([]float32, headDim/2)
		for i := range d.invHost {
			d.invHost[i] = float32(invF64[i])
		}
		d.posDiv = float32(posDiv64)
	}
	// query_pre_attn_scalar sets the pre-softmax scale to 1/√scalar (0 → head_dim = standard).
	qpa := cfg.QueryPreAttnScalar
	if qpa == 0 {
		qpa = float64(headDim)
	}
	d.scale = float32(1.0 / math.Sqrt(qpa))

	var err error
	mk := d.mkBuf(&err)
	fused := d.mkFused(mk, ops, &err)
	lin := d.mkLin(mk, ops, &err)
	//perfscan:ignore PS3032 newGemma2Decoder block-upload, one-time model build
	for _, b := range m.Blocks {
		gb := block{
			wqkv: fused(b.Wq, b.Wk, b.Wv), wo: lin(b.Wo),
			gAttn: mk(flat1D(b.InputNorm.Gamma)).b, gAttn2: mk(flat1D(b.PostAttnNorm.Gamma)).b,
			gFFN: mk(flat1D(b.PreFFNNorm.Gamma)).b, gFFN2: mk(flat1D(b.PostFFNNorm.Gamma)).b,
			wG: lin(b.FFN.Wgate), wU: lin(b.FFN.Wup), wD: lin(b.FFN.Wdown),
			kC: mk(make([]float32, d.maxLen*d.kvDim)).b, vC: mk(make([]float32, d.maxLen*d.kvDim)).b,
		}
		d.blocks = append(d.blocks, gb)
	}
	d.gFinal = mk(flat1D(m.FinalNorm.Gamma))
	// tied lm_head: Out = TokEmbᵀ [dim, vocab]
	vocab, dim := m.TokEmb.Shape()[0], m.TokEmb.Shape()[1]
	// Route the tied lm_head through the same quantize-aware builder so the Q8 constructors quantize it too
	// — Gemma's vocab is huge (256k), so an f32 lm_head would dominate decode bandwidth and dilute Q8. The
	// f32 path is byte-identical (mkLin with no hook == the old f32Linear{mk(outW)}).
	outT := tensor.New(tensor.F32, tensor.Shape{dim, vocab})
	flat2DTInto(outT.Storage().F32()[:dim*vocab], m.TokEmb)
	d.out = lin(outT)
	d.allocScratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

// newMPTDecoder builds a device Decoder for an nlp.MPT (MosaicML). MPT is the first ALiBi decoder:
// position enters ONLY through a per-head linear bias on the attention scores (no RoPE, no positional
// embedding), so newMPTDecoder sets noRope and uploads the backend.ALiBiSlopes so recordMHA routes
// attention through MHAALiBi. Otherwise it is a sequential-residual block with weight-only LayerNorm
// (lnBias, β=0), standard MHA (no GQA), a bias-free 2-layer GELU MLP (ffnGELU) and a tied lm_head.
// cuda-only (the ALiBi attention kernel is cuda-only).
func newMPTDecoder(m *nlp.MPT, ops backendOps) (*Decoder, error) {
	cfg := m.Config
	lc := nlp.LlamaConfig{
		Vocab: cfg.Vocab, Ctx: cfg.Ctx, Dim: cfg.Dim, Heads: cfg.Heads, KVHeads: cfg.Heads,
		Layers: cfg.Layers, Hidden: cfg.Hidden, Eps: cfg.Eps, RopeBase: 10000,
	}
	d, derr := newDecoderCommon(lc, m.TokEmb, ops)
	if derr != nil {
		return nil, derr
	}
	d.lnBias = true  // weight-only LayerNorm (β = 0)
	d.ffnGELU = true // bias-free 2-layer GELU MLP
	d.noRope = true  // ALiBi, no rotary

	var err error
	mk := d.mkBuf(&err)
	slopes := make([]float32, d.h)
	for i, s := range backend.ALiBiSlopes(d.h) {
		slopes[i] = float32(s)
	}
	d.aliBiSlopes = mk(slopes).b

	lin := d.mkLin(mk, ops, &err)
	fused := d.mkFused(mk, ops, &err)
	//perfscan:ignore PS3032 newMPTDecoder block-upload, one-time model build
	for _, b := range m.Blocks {
		gb := block{
			wqkv: fused(b.Wq, b.Wk, b.Wv), wo: lin(b.Wo),
			gAttn: mk(flat1D(b.Norm1.Gamma)).b, bAttn: mk(flat1D(b.Norm1.Beta)).b,
			gFFN: mk(flat1D(b.Norm2.Gamma)).b, bFFN: mk(flat1D(b.Norm2.Beta)).b,
			wG: lin(b.Wup), wD: lin(b.Wdown),
			kC: mk(make([]float32, d.maxLen*d.kvDim)).b, vC: mk(make([]float32, d.maxLen*d.kvDim)).b,
		}
		d.blocks = append(d.blocks, gb)
	}
	d.gFinal = mk(flat1D(m.FinalNorm.Gamma))
	d.bFinal = mk(flat1D(m.FinalNorm.Beta))
	d.out = lin(m.Out) // tied wteᵀ, provided [dim, vocab] by the loader
	d.allocScratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

// newMixtralDecoder builds a device Decoder for an nlp.Mixtral (sparse Mixture-of-Experts). The
// attention/norm stack is the plain Llama core (RMSNorm, fused QKV, full rope, GQA, and the optional
// per-head QK-norm shared with Qwen3-MoE); only the FFN sublayer becomes a sparse MoE: a router
// scores the experts, MoEGate picks the renormalized top-k weights, and every expert's SwiGLU is
// weighted-combined onto the residual (recordMoE). Dense expert eval — correct but not yet the sparse
// top-k gather. cuda-only (the MoE routing/combine kernels are cuda-only).
func newMixtralDecoder(m *nlp.Mixtral, ops backendOps) (*Decoder, error) {
	cfg := m.Config
	kvH := cfg.KVHeads
	if kvH <= 0 {
		kvH = cfg.Heads
	}
	if len(m.Blocks) == 0 || m.Blocks[0].MoE == nil || len(m.Blocks[0].MoE.Experts) == 0 {
		return nil, fmt.Errorf("nlp/gpu(%s): Mixtral has no MoE experts", ops.name)
	}
	// Derive the expert count / top-k from the loaded SparseMoE (MixtralFromHF infers Experts and
	// may not write it back into Config).
	nExperts := len(m.Blocks[0].MoE.Experts)
	topK := m.Blocks[0].MoE.TopK
	if topK <= 0 {
		topK = 2
	}
	hidden := cfg.Hidden
	if hidden <= 0 { // inferred, may not be written back to Config — read it from an expert's Wgate [dim, ffn]
		hidden = m.Blocks[0].MoE.Experts[0].Wgate.Shape()[1]
	}
	lc := nlp.LlamaConfig{
		Vocab: cfg.Vocab, Ctx: cfg.Ctx, Dim: cfg.Dim, Heads: cfg.Heads, KVHeads: kvH,
		Layers: cfg.Layers, Hidden: hidden, Eps: cfg.Eps, RopeBase: cfg.RopeBase,
	}
	d, derr := newDecoderCommon(lc, m.TokEmb, ops)
	if derr != nil {
		return nil, derr
	}
	d.moe = true
	d.nExperts = nExperts
	d.topK = topK

	var err error
	mk := d.mkBuf(&err)
	lin := d.mkLin(mk, ops, &err)
	gateUp := d.gateUpBuilder(mk, ops, &err)
	fused := d.mkFused(mk, ops, &err)
	qkGain := func(n *nn.RMSNorm) buffer { // optional per-head QK-norm (Qwen3-MoE); nil for Mixtral
		if n == nil {
			return nil
		}
		d.qkNorm = true
		return mk(flat1D(n.Gamma)).b
	}
	//perfscan:ignore PS3032 newMixtralDecoder block-upload, one-time model build
	for _, b := range m.Blocks {
		experts := make([]moeFFN, len(b.MoE.Experts))
		for i, ex := range b.MoE.Experts {
			wgu, wg, wu := gateUp(ex.Wgate, ex.Wup)
			experts[i] = moeFFN{wGU: wgu, wG: wg, wU: wu, wD: lin(ex.Wdown)}
		}
		gb := block{
			wqkv: fused(b.Wq, b.Wk, b.Wv), wo: lin(b.Wo),
			gAttn: mk(flat1D(b.AttnNorm.Gamma)).b, gFFN: mk(flat1D(b.FFNNorm.Gamma)).b,
			qN: qkGain(b.QNorm), kN: qkGain(b.KNorm), qNEps: d.eps, kNEps: d.eps,
			moeRouter: d.f32Lin(mk)(b.MoE.Router.W), moeExperts: experts, // router stays f32 (routing is selection-sensitive)
			kC: mk(make([]float32, d.maxLen*d.kvDim)).b, vC: mk(make([]float32, d.maxLen*d.kvDim)).b,
		}
		d.blocks = append(d.blocks, gb)
	}
	d.gFinal = mk(flat1D(m.Norm.Gamma))
	d.out = lin(m.Out)
	d.allocScratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

// newQwen2MoEDecoder builds a device Decoder for an nlp.Qwen2MoE. Qwen2-MoE is a routed sparse MoE
// PLUS a shared expert: the FFN output is sparse_moe(x) + sigmoid(x·gate)·shared_expert(x), a single
// SwiGLU run on every token and scaled by a per-token sigmoid gate (recordMoE's shared-expert tail).
// Attention is the Llama core with Qwen2's q/k/v projection biases.
func newQwen2MoEDecoder(m *nlp.Qwen2MoE, ops backendOps) (*Decoder, error) {
	cfg := m.Config
	kvH := cfg.KVHeads
	if kvH <= 0 {
		kvH = cfg.Heads
	}
	if len(m.Blocks) == 0 || m.Blocks[0] == nil || m.Blocks[0].MoE == nil || len(m.Blocks[0].MoE.Experts) == 0 {
		return nil, fmt.Errorf("nlp/gpu(%s): Qwen2MoE has no MoE experts", ops.name)
	}
	b0 := m.Blocks[0]
	nExperts := len(b0.MoE.Experts)
	topK := b0.MoE.TopK
	if topK <= 0 {
		topK = 2
	}
	first := b0.MoE.Experts[0]
	if first == nil || first.Wgate == nil || first.Wgate.Ndim() != 2 || topK > nExperts {
		return nil, fmt.Errorf("nlp/gpu(%s): invalid Qwen2-MoE expert geometry", ops.name)
	}
	hidden := first.Wgate.Shape()[1]
	lc := nlp.LlamaConfig{
		Vocab: cfg.Vocab, Ctx: cfg.Ctx, Dim: cfg.Dim, Heads: cfg.Heads, KVHeads: kvH,
		Layers: cfg.Layers, Hidden: hidden, Eps: cfg.Eps, RopeBase: cfg.RopeBase,
	}
	d, derr := newDecoderCommon(lc, m.TokEmb, ops)
	if derr != nil {
		return nil, derr
	}
	d.moe = true
	d.residentMoE = ops.uploadMoEExperts != nil
	d.routedScale = 1
	d.kvStorage = ops.kvStorage
	d.nExperts = nExperts
	d.topK = topK

	var err error
	mk := d.mkBuf(&err)
	mkCache := d.mkKVBuf(mk, &err)
	lin := d.mkLin(mk, ops, &err)
	gateUp := d.gateUpBuilder(mk, ops, &err)
	fused := d.mkFused(mk, ops, &err)
	fusedBias := func(bq, bk, bv *tensor.Tensor) buffer {
		if bq == nil && bk == nil && bv == nil {
			return nil
		}
		return mk(append(append(append([]float32{}, flat1D(bq)...), flat1D(bk)...), flat1D(bv)...)).b
	}
	//perfscan:ignore PS3032 newQwen2MoEDecoder block-upload, one-time model build
	for layer, b := range m.Blocks {
		if b == nil || b.Shared == nil || b.Shared.Wgate == nil || b.Shared.Wgate.Ndim() != 2 ||
			b.Shared.Wup == nil || b.Shared.Wdown == nil || b.SharedGate == nil || b.MoE == nil || b.MoE.Router == nil {
			err = fmt.Errorf("nlp/gpu(%s): Qwen2-MoE layer %d has missing experts", ops.name, layer)
			break
		}
		sharedWidth := b.Shared.Wgate.Shape()[1]
		d.moeSharedWidth = max(d.moeSharedWidth, sharedWidth)
		var experts []moeFFN
		var bank qweight
		if d.residentMoE {
			bank, err = d.uploadQ8Experts(layer, b.MoE.Experts)
			if err != nil {
				break
			}
		} else {
			experts = make([]moeFFN, len(b.MoE.Experts))
			for i, ex := range b.MoE.Experts {
				wgu, wg, wu := gateUp(ex.Wgate, ex.Wup)
				experts[i] = moeFFN{wGU: wgu, wG: wg, wU: wu, wD: lin(ex.Wdown)}
			}
		}
		gb := block{
			wqkv: fused(b.Wq, b.Wk, b.Wv), qkvBias: fusedBias(b.Bq, b.Bk, b.Bv), wo: lin(b.Wo),
			gAttn: mk(flat1D(b.AttnNorm.Gamma)).b, gFFN: mk(flat1D(b.FFNNorm.Gamma)).b,
			moeRouter: d.f32Lin(mk)(b.MoE.Router.W), moeExperts: experts, moeBank: bank,
			moeShared:      moeFFN{wG: lin(b.Shared.Wgate), wU: lin(b.Shared.Wup), wD: lin(b.Shared.Wdown)},
			moeSharedGate:  lin(b.SharedGate),
			moeSharedWidth: sharedWidth,
			kC:             mkCache(d.maxLen * d.kvDim), vC: mkCache(d.maxLen * d.kvDim),
		}
		d.blocks = append(d.blocks, gb)
		if err != nil {
			break
		}
	}
	d.gFinal = mk(flat1D(m.Norm.Gamma))
	d.out = lin(m.Out)
	d.allocScratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

// newGraniteMoEDecoder builds a device Decoder for an nlp.GraniteMoE — the MoE sibling of dense
// Granite: a plain Llama attention core + a sparse Mixture-of-Experts FFN, wrapped in the four
// Granite config scalars (all identity when 0/1, so this is newMixtralDecoder + the load-time folds
// from newDecoder's Granite handling). AttentionMult overrides the softmax scale; EmbeddingMult
// scales the gathered embedding; ResidualMult is baked into Wo AND every expert's Wdown (their
// matmul feeds the residual); LogitsScale is baked as 1/scale into the untied lm_head. cuda-only.
func newGraniteMoEDecoder(m *nlp.GraniteMoE, ops backendOps) (*Decoder, error) {
	cfg := m.Config
	kvH := cfg.KVHeads
	if kvH <= 0 {
		kvH = cfg.Heads
	}
	if len(m.Blocks) == 0 || m.Blocks[0].MoE == nil || len(m.Blocks[0].MoE.Experts) == 0 {
		return nil, fmt.Errorf("nlp/gpu(%s): GraniteMoE has no MoE experts", ops.name)
	}
	b0 := m.Blocks[0]
	nExperts := len(b0.MoE.Experts)
	topK := b0.MoE.TopK
	if topK <= 0 {
		topK = 2
	}
	hidden := b0.MoE.Experts[0].Wgate.Shape()[1]
	lc := nlp.LlamaConfig{
		Vocab: cfg.Vocab, Ctx: cfg.Ctx, Dim: cfg.Dim, Heads: cfg.Heads, KVHeads: kvH,
		Layers: cfg.Layers, Hidden: hidden, Eps: cfg.Eps, RopeBase: cfg.RopeBase,
	}
	d, derr := newDecoderCommon(lc, m.TokEmb, ops)
	if derr != nil {
		return nil, derr
	}
	d.moe = true
	d.nExperts = nExperts
	d.topK = topK
	if cfg.AttentionMult != 0 {
		d.scale = float32(cfg.AttentionMult)
	}
	if cfg.EmbeddingMult != 0 && cfg.EmbeddingMult != 1 {
		d.embMult = float32(cfg.EmbeddingMult)
	}
	resMult := float32(1)
	if cfg.ResidualMult != 0 && cfg.ResidualMult != 1 {
		resMult = float32(cfg.ResidualMult)
	}
	outScale := float32(1)
	if cfg.LogitsScale != 0 && cfg.LogitsScale != 1 {
		outScale = float32(1 / cfg.LogitsScale)
	}

	var err error
	mk := d.mkBuf(&err)
	gateUp := d.gateUpBuilder(mk, ops, &err)
	linS := d.mkLinS(mk, ops, &err) // ResidualMult / logit-scale fold — quantize-aware (Q8 under the hook)
	fused := d.mkFused(mk, ops, &err)
	//perfscan:ignore PS3032 newGraniteMoEDecoder block-upload, one-time model build
	for _, b := range m.Blocks {
		experts := make([]moeFFN, len(b.MoE.Experts))
		for i, ex := range b.MoE.Experts {
			wgu, wg, wu := gateUp(ex.Wgate, ex.Wup)
			experts[i] = moeFFN{wGU: wgu, wG: wg, wU: wu, wD: linS(ex.Wdown, resMult)}
		}
		gb := block{
			wqkv: fused(b.Wq, b.Wk, b.Wv), wo: linS(b.Wo, resMult),
			gAttn: mk(flat1D(b.AttnNorm.Gamma)).b, gFFN: mk(flat1D(b.FFNNorm.Gamma)).b,
			moeRouter: d.f32Lin(mk)(b.MoE.Router.W), moeExperts: experts, // router stays f32 (routing is selection-sensitive)
			kC: mk(make([]float32, d.maxLen*d.kvDim)).b, vC: mk(make([]float32, d.maxLen*d.kvDim)).b,
		}
		d.blocks = append(d.blocks, gb)
	}
	d.gFinal = mk(flat1D(m.Norm.Gamma))
	d.out = linS(m.Out, outScale)
	d.allocScratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

// newOLMoEDecoder builds a device Decoder for an nlp.OLMoE (Allen AI sparse-MoE). OLMoE is the
// pre-norm sparse-MoE composition: the plain Llama attention core with FULL-WIDTH q/k RMSNorm
// (qkNorm+qkNormFull, one RMSNorm over the whole q/k projection — same as OLMo2) plus a sparse
// Mixture-of-Experts FFN (recordMoE) and an untied lm_head. cuda-only (MoE + full-width QK-norm).
func newOLMoEDecoder(m *nlp.OLMoE, ops backendOps) (*Decoder, error) {
	cfg := m.Config
	kvH := cfg.KVHeads
	if kvH <= 0 {
		kvH = cfg.Heads
	}
	if len(m.Blocks) == 0 || m.Blocks[0].MoE == nil || len(m.Blocks[0].MoE.Experts) == 0 {
		return nil, fmt.Errorf("nlp/gpu(%s): OLMoE has no MoE experts", ops.name)
	}
	b0 := m.Blocks[0]
	nExperts := len(b0.MoE.Experts)
	topK := b0.MoE.TopK
	if topK <= 0 {
		topK = 2
	}
	hidden := cfg.Hidden
	if hidden <= 0 {
		hidden = b0.MoE.Experts[0].Wgate.Shape()[1]
	}
	lc := nlp.LlamaConfig{
		Vocab: cfg.Vocab, Ctx: cfg.Ctx, Dim: cfg.Dim, Heads: cfg.Heads, KVHeads: kvH,
		Layers: cfg.Layers, Hidden: hidden, Eps: cfg.Eps, RopeBase: cfg.RopeBase,
	}
	d, derr := newDecoderCommon(lc, m.TokEmb, ops)
	if derr != nil {
		return nil, derr
	}
	d.moe = true
	d.nExperts = nExperts
	d.topK = topK
	d.qkNorm = true     // full-width q/k RMSNorm before RoPE...
	d.qkNormFull = true // ...over the whole projection (OLMo2/OLMoE)

	var err error
	mk := d.mkBuf(&err)
	lin := d.mkLin(mk, ops, &err)
	gateUp := d.gateUpBuilder(mk, ops, &err)
	fused := d.mkFused(mk, ops, &err)
	//perfscan:ignore PS3032 newOLMoEDecoder block-upload, one-time model build
	for _, b := range m.Blocks {
		experts := make([]moeFFN, len(b.MoE.Experts))
		for i, ex := range b.MoE.Experts {
			wgu, wg, wu := gateUp(ex.Wgate, ex.Wup)
			experts[i] = moeFFN{wGU: wgu, wG: wg, wU: wu, wD: lin(ex.Wdown)}
		}
		gb := block{
			wqkv: fused(b.Wq, b.Wk, b.Wv), wo: lin(b.Wo),
			gAttn: mk(flat1D(b.AttnNorm.Gamma)).b, gFFN: mk(flat1D(b.FFNNorm.Gamma)).b,
			qN: mk(flat1D(b.QNorm.Gamma)).b, kN: mk(flat1D(b.KNorm.Gamma)).b, qNEps: d.eps, kNEps: d.eps,
			moeRouter: d.f32Lin(mk)(b.MoE.Router.W), moeExperts: experts, // router stays f32 (routing is selection-sensitive)
			kC: mk(make([]float32, d.maxLen*d.kvDim)).b, vC: mk(make([]float32, d.maxLen*d.kvDim)).b,
		}
		d.blocks = append(d.blocks, gb)
	}
	d.gFinal = mk(flat1D(m.Norm.Gamma))
	d.out = lin(m.Out)
	d.allocScratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

// newStarCoder2Decoder builds a device Decoder for an nlp.StarCoder2: LayerNorm-with-bias +
// biased q/k/v/o projections + a biased 2-layer GELU MLP (c_fc → GELU → c_proj) + FULL rope +
// GQA + untied head. Every one of those is a core generalization (lnBias, biased projections,
// ffnGELU); rotary stays full (rotaryDim == dk). cuda-only.
func newStarCoder2Decoder(m *nlp.StarCoder2, ops backendOps) (*Decoder, error) {
	cfg := m.Config
	kvH := cfg.KVHeads
	if kvH <= 0 {
		kvH = cfg.Heads
	}
	lc := nlp.LlamaConfig{
		Vocab: cfg.Vocab, Ctx: cfg.Ctx, Dim: cfg.Dim, Heads: cfg.Heads, KVHeads: kvH,
		Layers: cfg.Layers, Hidden: cfg.Hidden, Eps: cfg.Eps, RopeBase: cfg.RopeBase,
	}
	d, derr := newDecoderCommon(lc, m.TokEmb, ops)
	if derr != nil {
		return nil, derr
	}
	d.lnBias = true  // LayerNorm-with-bias
	d.ffnGELU = true // 2-layer GELU MLP
	// rotary stays full (rotaryDim == dk, the newDecoderCommon default) — no inv override.

	var err error
	mk := d.mkBuf(&err)
	lin := d.mkLin(mk, ops, &err)
	fused := d.mkFused(mk, ops, &err)
	fusedBias := func(bq, bk, bv *tensor.Tensor) buffer { // [Bq | Bk | Bv] = [D+2·kvDim]
		fb := append(append(append([]float32{}, flat1D(bq)...), flat1D(bk)...), flat1D(bv)...)
		return mk(fb).b
	}
	//perfscan:ignore PS3032 newStarCoder2Decoder block-upload, one-time model build
	for _, b := range m.Blocks {
		gb := block{
			wqkv: fused(b.Wq, b.Wk, b.Wv), qkvBias: fusedBias(b.Bq, b.Bk, b.Bv),
			wo: lin(b.Wo), oBias: mk(flat1D(b.Bo)).b,
			gAttn: mk(flat1D(b.InputNorm.Gamma)).b, bAttn: mk(flat1D(b.InputNorm.Beta)).b,
			gFFN: mk(flat1D(b.PostAttnNorm.Gamma)).b, bFFN: mk(flat1D(b.PostAttnNorm.Beta)).b,
			wG: lin(b.Wfc), fcBias: mk(flat1D(b.Bfc)).b,
			wD: lin(b.Wproj), projBias: mk(flat1D(b.Bproj)).b,
			kC: mk(make([]float32, d.maxLen*d.kvDim)).b, vC: mk(make([]float32, d.maxLen*d.kvDim)).b,
		}
		d.blocks = append(d.blocks, gb)
	}
	d.gFinal = mk(flat1D(m.Norm.Gamma))
	d.bFinal = mk(flat1D(m.Norm.Beta))
	d.out = lin(m.Out)
	d.allocScratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

// newPhiDecoder builds a device Decoder for an nlp.Phi: the hardest new-arch shape so far — ONE
// input LayerNorm feeding BOTH attention and the MLP (one-norm parallel residual), biased q/k/v/dense
// projections, a biased 2-layer GELU MLP (fc1 → GELU → fc2), PARTIAL rotary, MHA, a biased untied
// lm_head and a final LayerNorm. Every one of those is a core generalization (parallelRes, biased
// projections, ffnGELU, lnBias, rotaryDim, outBias). cuda-only.
func newPhiDecoder(m *nlp.Phi, ops backendOps) (*Decoder, error) {
	cfg := m.Config
	kvH := cfg.KVHeads
	if kvH <= 0 {
		kvH = cfg.Heads
	}
	headDim := cfg.HeadDim
	if headDim <= 0 {
		headDim = cfg.Dim / cfg.Heads
	}
	rotaryDim := cfg.RotaryDim
	if rotaryDim <= 0 {
		pct := cfg.RotaryPct
		if pct == 0 {
			pct = 0.25
		}
		rotaryDim = int(float64(headDim) * pct)
	}
	lc := nlp.LlamaConfig{
		Vocab: cfg.Vocab, Ctx: cfg.Ctx, Dim: cfg.Dim, Heads: cfg.Heads, KVHeads: kvH,
		Layers: cfg.Layers, Hidden: cfg.Hidden, Eps: cfg.Eps, RopeBase: cfg.RopeBase,
	}
	d, derr := newDecoderCommon(lc, m.TokEmb, ops)
	if derr != nil {
		return nil, derr
	}
	d.lnBias = true      // LayerNorm-with-bias
	d.ffnGELU = true     // 2-layer GELU MLP
	d.parallelRes = true // one-norm parallel residual (input_layernorm feeds attn AND mlp)
	d.rotaryDim = rotaryDim
	if d.rotaryDim <= 0 || d.rotaryDim > d.dk || d.rotaryDim%2 != 0 {
		return nil, fmt.Errorf("nlp/gpu(%s): Phi rotaryDim %d invalid for headDim %d", ops.name, d.rotaryDim, d.dk)
	}
	invF64, posDiv64 := backend.RoPEFreqs(d.rotaryDim, backend.RoPEAttrs{Base: cfg.RopeBase, Heads: d.h})
	d.invHost = make([]float32, d.rotaryDim/2)
	for i := range d.invHost {
		d.invHost[i] = float32(invF64[i])
	}
	d.posDiv = float32(posDiv64)

	var err error
	mk := d.mkBuf(&err)
	lin := d.mkLin(mk, ops, &err)
	fused := d.mkFused(mk, ops, &err)
	fusedBias := func(bq, bk, bv *tensor.Tensor) buffer {
		fb := append(append(append([]float32{}, flat1D(bq)...), flat1D(bk)...), flat1D(bv)...)
		return mk(fb).b
	}
	//perfscan:ignore PS3032 newPhiDecoder block-upload, one-time model build
	for _, b := range m.Blocks {
		gb := block{
			wqkv: fused(b.Wq, b.Wk, b.Wv), qkvBias: fusedBias(b.Bq, b.Bk, b.Bv),
			wo: lin(b.Wdense), oBias: mk(flat1D(b.Bdense)).b,
			gAttn: mk(flat1D(b.InputNorm.Gamma)).b, bAttn: mk(flat1D(b.InputNorm.Beta)).b,
			// gFFN/bFFN unused: parallel one-norm reuses the attn norm (d.xn) for the MLP.
			wG: lin(b.Wfc1), fcBias: mk(flat1D(b.Bfc1)).b,
			wD: lin(b.Wfc2), projBias: mk(flat1D(b.Bfc2)).b,
			kC: mk(make([]float32, d.maxLen*d.kvDim)).b, vC: mk(make([]float32, d.maxLen*d.kvDim)).b,
		}
		d.blocks = append(d.blocks, gb)
	}
	d.gFinal = mk(flat1D(m.FinalNorm.Gamma))
	d.bFinal = mk(flat1D(m.FinalNorm.Beta))
	d.out = lin(m.Out)
	d.outBias = mk(flat1D(m.OutBias))
	d.allocScratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

// newGPTNeoXDecoder uploads an nlp.GPTNeoX onto the batched Decoder core. GPT-NeoX is the TWO-norm
// parallel residual: a separate input_layernorm feeds attention and post_attention_layernorm feeds
// the MLP, but BOTH read the raw residual x0 and both outputs sum onto it. Beyond that it is
// LayerNorm-with-bias, biased q/k/v/dense, a biased GELU MLP, (partial or full) rotary and an
// untied lm_head with no bias. The fourth new-arch GPU graph decoder — and the one that exercises
// parallelTwoNorm (the FFN norm must be taken from x0 before the attention output is added back).
func newGPTNeoXDecoder(m *nlp.GPTNeoX, ops backendOps) (*Decoder, error) {
	cfg := m.Config
	kvH := cfg.KVHeads
	if kvH <= 0 {
		kvH = cfg.Heads
	}
	headDim := cfg.Dim / cfg.Heads
	rotaryDim := cfg.RotaryDim
	if rotaryDim <= 0 {
		pct := cfg.RotaryPct
		if pct == 0 {
			pct = 1 // GPT-NeoX default is full rope
		}
		rotaryDim = int(float64(headDim) * pct)
	}
	lc := nlp.LlamaConfig{
		Vocab: cfg.Vocab, Ctx: cfg.Ctx, Dim: cfg.Dim, Heads: cfg.Heads, KVHeads: kvH,
		Layers: cfg.Layers, Hidden: cfg.Hidden, Eps: cfg.Eps, RopeBase: cfg.RopeBase,
	}
	d, derr := newDecoderCommon(lc, m.TokEmb, ops)
	if derr != nil {
		return nil, derr
	}
	d.lnBias = true          // LayerNorm-with-bias
	d.ffnGELU = true         // 2-layer GELU MLP
	d.parallelTwoNorm = true // two-norm parallel residual (input_ln → attn, post_attn_ln → mlp, both over x0)
	d.rotaryDim = rotaryDim
	if d.rotaryDim <= 0 || d.rotaryDim > d.dk || d.rotaryDim%2 != 0 {
		return nil, fmt.Errorf("nlp/gpu(%s): GPT-NeoX rotaryDim %d invalid for headDim %d", ops.name, d.rotaryDim, d.dk)
	}
	invF64, posDiv64 := backend.RoPEFreqs(d.rotaryDim, backend.RoPEAttrs{Base: cfg.RopeBase, Heads: d.h})
	d.invHost = make([]float32, d.rotaryDim/2)
	for i := range d.invHost {
		d.invHost[i] = float32(invF64[i])
	}
	d.posDiv = float32(posDiv64)

	var err error
	mk := d.mkBuf(&err)
	lin := d.mkLin(mk, ops, &err)
	fused := d.mkFused(mk, ops, &err)
	fusedBias := func(bq, bk, bv *tensor.Tensor) buffer {
		fb := append(append(append([]float32{}, flat1D(bq)...), flat1D(bk)...), flat1D(bv)...)
		return mk(fb).b
	}
	//perfscan:ignore PS3032 newGPTNeoXDecoder block-upload, one-time model build
	for _, b := range m.Blocks {
		gb := block{
			wqkv: fused(b.Wq, b.Wk, b.Wv), qkvBias: fusedBias(b.Bq, b.Bk, b.Bv),
			wo: lin(b.Wo), oBias: mk(flat1D(b.Bo)).b,
			gAttn: mk(flat1D(b.InputNorm.Gamma)).b, bAttn: mk(flat1D(b.InputNorm.Beta)).b,
			gFFN: mk(flat1D(b.PostAttnNorm.Gamma)).b, bFFN: mk(flat1D(b.PostAttnNorm.Beta)).b,
			wG: lin(b.Wh), fcBias: mk(flat1D(b.Bh)).b,
			wD: lin(b.Wout), projBias: mk(flat1D(b.Bout)).b,
			kC: mk(make([]float32, d.maxLen*d.kvDim)).b, vC: mk(make([]float32, d.maxLen*d.kvDim)).b,
		}
		d.blocks = append(d.blocks, gb)
	}
	d.gFinal = mk(flat1D(m.FinalNorm.Gamma))
	d.bFinal = mk(flat1D(m.FinalNorm.Beta))
	d.out = lin(m.Out) // untied embed_out, no bias
	d.allocScratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

func quantHeadDim(m *nlp.QuantLlama) int {
	if len(m.Blocks) == 0 || m.Blocks[0] == nil || m.Blocks[0].Wq == nil || m.Config.Heads <= 0 {
		return 0
	}
	width := m.Blocks[0].Wq.Out
	if width <= 0 || width%m.Config.Heads != 0 {
		return 0
	}
	return width / m.Config.Heads
}

// newQuantDecoder uploads a quantized Llama: RMSNorm gains + device-resident KV caches, every
// projection as a RESIDENT quantized weight consumed by the record-mode QMatMulResident (§T415).
// The optional compact Metal cache layouts support specialized head widths.
func newQuantDecoder(m *nlp.QuantLlama, ops backendOps) (*Decoder, error) {
	if m != nil && m.RMSNormGroups > 1 && ops.name != string(backend.Metal) {
		return nil, missingRecorderFeature(ops.name, "grouped RMSNorm")
	}
	headDim := quantHeadDim(m)
	if headDim == 0 {
		return nil, fmt.Errorf("nlp/gpu(%s): invalid dense attention head geometry", ops.name)
	}
	heads, kvHeads := m.Config.Heads, m.Config.KVHeads
	if kvHeads <= 0 {
		kvHeads = heads
	}
	q, kv := heads*headDim, kvHeads*headDim
	for i, block := range m.Blocks {
		if block == nil || block.Wq == nil || block.Wk == nil || block.Wv == nil || block.Wo == nil ||
			block.Wq.Out != q || block.Wk.Out != kv || block.Wv.Out != kv || block.Wo.In != q {
			return nil, fmt.Errorf("nlp/gpu(%s): invalid dense attention projections in layer %d for head dimension %d", ops.name, i, headDim)
		}
		if block.RotaryInterleaved && ops.name != string(backend.Metal) {
			return nil, fmt.Errorf("nlp/gpu(%s): interleaved GGUF Q/K needs Metal", ops.name)
		}
	}
	d, err := newQuantizedTransformer(m.Config, m.TokEmb, m.Norm, m.Out, len(m.Blocks), headDim, ops,
		func(i int) (nlp.QuantBlock, *nlp.QuantMoE) { return *m.Blocks[i], nil })
	if err != nil {
		return nil, err
	}
	d.normGroups = m.RMSNormGroups
	if embedding, ok := m.MappedEmbedding(); ok {
		d.mappedEmbed = embedding
	}
	return d, nil
}

func newQuantizedTransformer(cfg nlp.LlamaConfig, embedding *tensor.Tensor, norm *nn.RMSNorm,
	out *nn.QuantLinear, layers, headDim int, ops backendOps, layer func(int) (nlp.QuantBlock, *nlp.QuantMoE),
) (*Decoder, error) {
	if ops.uploadQWeight == nil {
		return nil, fmt.Errorf("nlp/gpu(%s): backend has no resident quantized upload", ops.name)
	}
	d, derr := newDecoderWithHeadDim(cfg, embedding, ops, headDim)
	if derr != nil {
		return nil, derr
	}
	if ops.name == string(backend.Metal) {
		if cfg.EmbeddingMult != 0 {
			d.embMult = float32(cfg.EmbeddingMult)
		}
		if cfg.AttentionMult != 0 {
			d.scale = float32(cfg.AttentionMult * cfg.RoPEMagnitude() * cfg.RoPEMagnitude())
		}
		if cfg.ResidualMult != 0 && cfg.ResidualMult != 1 {
			d.residualMult = float32(cfg.ResidualMult)
		}
	}
	d.kvStorage = ops.kvStorage
	d.separateQKVOnly = ops.mapQWeight != nil
	if d.kvStorage != kvF32 && !compactKVHead(d.dk) {
		return nil, fmt.Errorf("nlp/gpu(%s): compact KV cache requires head dimension 64, 96, 128, or 256, got %d", ops.name, d.dk)
	}
	var err error
	mk := d.mkBuf(&err)
	mkCache := d.mkKVBuf(mk, &err)
	qlin := func(q *nn.QuantLinear) linear { // resident quantized [Out,In] weight
		if err != nil {
			return quantLinear{}
		}
		var w qweight
		var e error
		if ops.mapQWeight != nil {
			w, e = ops.mapQWeight(q)
		}
		if w == nil && (e == nil || e == backend.ErrQuantUnsupported) {
			w, e = ops.uploadQWeight(q.Weight, uint32(q.QT), q.Out, q.In)
		}
		if e != nil {
			err = e
			return quantLinear{}
		}
		d.qweights = append(d.qweights, w)
		return quantLinear{w: w}
	}
	// fused QKV for quantized blocks (§T613): ggml resident weights are [Out,In] ROW-major, so
	// fusing = appending the raw quantized bytes (out rows q‖k‖v) — valid only when all three
	// projections share one quant type; mixed-type blocks keep the unfused three-matmul chain.
	qfused := func(q1, q2, q3 *nn.QuantLinear) linear {
		if err != nil || ops.mapQWeight != nil || q1.QT != q2.QT || q2.QT != q3.QT {
			return nil
		}
		wb := make([]byte, 0, len(q1.Weight)+len(q2.Weight)+len(q3.Weight))
		wb = append(append(append(wb, q1.Weight...), q2.Weight...), q3.Weight...)
		w, e := ops.uploadQWeight(wb, uint32(q1.QT), q1.Out+q2.Out+q3.Out, q1.In)
		if e != nil {
			err = e
			return nil
		}
		d.qweights = append(d.qweights, w)
		return quantLinear{w: w}
	}
	qgroup := func(weights ...linear) linear {
		if err != nil || ops.groupQWeights == nil || len(weights) != 3 {
			return nil
		}
		qw := make([]qweight, 3)
		for i, w := range weights {
			ql, ok := w.(quantLinear)
			if !ok || ql.w == nil {
				return nil
			}
			qw[i] = ql.w
		}
		g, e := ops.groupQWeights(qw)
		if e == backend.ErrQuantUnsupported {
			return nil
		}
		if e != nil {
			err = e
			return nil
		}
		d.qweights = append(d.qweights, g)
		return quantLinear{w: g}
	}
	// Column-fused ffn_gate|ffn_up for quantized blocks (same trick as qfused: ggml resident weights are
	// [Out,In] row-major, so fusing = appending the raw quant bytes of gate‖up out-rows). Only when the
	// backend supports SwiGLUHalves (ops.fusedGateUp) and both share one quant type; else nil → the
	// unfused two-GEMV wG/wU path. Mirrors newDecoder's wGU so the raw-quant decode matches its speed.
	qfused2 := func(q1, q2 *nn.QuantLinear) linear {
		if err != nil || !ops.fusedGateUp || q1.QT != q2.QT {
			return nil
		}
		wb := make([]byte, 0, len(q1.Weight)+len(q2.Weight))
		wb = append(append(wb, q1.Weight...), q2.Weight...)
		w, e := ops.uploadQWeight(wb, uint32(q1.QT), q1.Out+q2.Out, q1.In)
		if e != nil {
			err = e
			return nil
		}
		d.qweights = append(d.qweights, w)
		return quantLinear{w: w}
	}
	optionalBias := func(bias *tensor.Tensor) buffer {
		if bias == nil {
			return nil
		}
		return mk(flat1D(bias)).b
	}
	//perfscan:ignore PS3032 newQuantDecoder block-upload, one-time model build
	for i := range layers {
		b, moe := layer(i)
		gb := block{
			ropeInterleaved: b.RotaryInterleaved, qkNormAfterRoPE: b.QKNormAfterRoPE, wo: qlin(b.Wo),
			gAttn: mk(flat1D(b.AttnNorm.Gamma)).b, gFFN: mk(flat1D(b.FFNNorm.Gamma)).b,
			kC: mkCache(d.maxLen * d.kvDim), vC: mkCache(d.maxLen * d.kvDim),
		}
		if !gb.ropeInterleaved && !gb.qkNormAfterRoPE {
			gb.wqkv = qfused(b.Wq, b.Wk, b.Wv)
		}
		if moe != nil {
			if err == nil {
				err = d.uploadResidentMoE(mk, i, &gb, moe)
			}
			if err == nil {
				d.uploadSharedExpert(mk, qlin, &gb, moe)
			}
		} else if ops.hostFFN[i] {
			gb.hostFFN = hostSwiGLU(b.FFN)
			d.qweights = append(d.qweights, gb.hostFFN)
		} else {
			gb.wGU, gb.wD = qfused2(b.FFN.Gate, b.FFN.Up), qlin(b.FFN.Down)
			if gb.wGU == nil {
				gb.wG, gb.wU = qlin(b.FFN.Gate), qlin(b.FFN.Up)
			}
		}
		if gb.wqkv == nil { // mixed quant types: keep exact raw projections for single-token decode
			gb.wq, gb.wk, gb.wv = qlin(b.Wq), qlin(b.Wk), qlin(b.Wv)
			if !gb.ropeInterleaved && !gb.qkNormAfterRoPE {
				gb.wqkvPrefill = qgroup(gb.wq, gb.wk, gb.wv)
			}
			gb.minMixedQKVRows = 24
			if q, ok := gb.wqkvPrefill.(quantLinear); ok {
				if group, ok := q.w.(interface{ MaxPrefillRows() int }); ok {
					gb.maxMixedQKVRows = group.MaxPrefillRows()
				}
				if group, ok := q.w.(interface{ SupportsShortPrefill() bool }); ok && group.SupportsShortPrefill() {
					gb.minMixedQKVRows = 2
					if tokenGroup, ok := q.w.(interface{ SupportsSingleToken() bool }); ok && tokenGroup.SupportsSingleToken() {
						gb.minMixedQKVRows = 1
					}
				}
			}
			gb.qBias, gb.kBias, gb.vBias = optionalBias(b.Bq), optionalBias(b.Bk), optionalBias(b.Bv)
		}
		if (gb.wqkv != nil || gb.wqkvPrefill != nil) && (b.Bq != nil || b.Bk != nil || b.Bv != nil) {
			bias := make([]float32, d.qDim+2*d.kvDim)
			if b.Bq != nil {
				copy(bias[:d.qDim], flat1D(b.Bq))
			}
			if b.Bk != nil {
				copy(bias[d.qDim:d.qDim+d.kvDim], flat1D(b.Bk))
			}
			if b.Bv != nil {
				copy(bias[d.qDim+d.kvDim:], flat1D(b.Bv))
			}
			gb.qkvBias = mk(bias).b
		}
		if b.QNorm != nil {
			gb.qN, gb.qNEps = mk(flat1D(b.QNorm.Gamma)).b, float32(b.QNorm.Eps)
			d.qkNorm = true
		}
		if b.KNorm != nil {
			gb.kN, gb.kNEps = mk(flat1D(b.KNorm.Gamma)).b, float32(b.KNorm.Eps)
			d.qkNorm = true
		}
		if gb.wqkv != nil || gb.wqkvPrefill != nil {
			d.separateQKVOnly = false
		}
		d.blocks = append(d.blocks, gb)
	}
	if err == nil {
		err = d.enableHostFFN(ops.hostFFN)
	}
	finalGain := flat1D(norm.Gamma)
	if ops.name == string(backend.Metal) && cfg.LogitsScale != 0 && cfg.LogitsScale != 1 {
		scale := float32(1 / cfg.LogitsScale)
		for i := range finalGain {
			finalGain[i] *= scale
		}
	}
	d.gFinal = mk(finalGain)
	if err == nil && ops.mapOutputWeight != nil {
		weight, mapErr := ops.mapOutputWeight()
		if mapErr == nil {
			d.qweights = append(d.qweights, weight)
			d.out = quantLinear{w: weight}
		} else if mapErr != backend.ErrQuantUnsupported {
			err = mapErr
		}
	}
	if d.out == nil {
		d.out = qlin(out)
	}
	d.allocScratch(mk)
	if err != nil {
		d.Release()
		return nil, err
	}
	return d, nil
}

// encodeStep records a single-token cache update and, when requested, vocabulary logits
// into a fresh command buffer without committing it. The recorded commands depend only
// on pos — not on the token, whose embedding is read from d.dx at execution time — which is
// what makes the §T614 encode-overlap legal: while the GPU executes step pos, the host
// pre-encodes step pos+1, and the next Step only uploads dx and commits.
func (d *Decoder) encodeStep(pos int, logits bool) (recorder, error) {
	newRecorder := d.ops.newRecorder
	if d.ops.newDecodeRecorder != nil {
		newRecorder = d.ops.newDecodeRecorder
	}
	r, err := newRecorder()
	if err != nil {
		return nil, err
	}
	features, err := d.modelRecorders(r)
	if err != nil {
		r.Free()
		return nil, err
	}
	// A fresh sequence starts with zero recurrent state. Check recorder support
	// before rewinding a state that might still hold the previous sequence.
	if pos == 0 {
		switch {
		case d.mamba || d.jamba:
			err = d.resetMambaState()
		case d.mamba2:
			err = d.resetMamba2State()
		case d.rwkv:
			err = d.resetRWKVState()
		case d.qwen35 != nil:
			err = d.resetQwen35State()
		}
		if err != nil {
			r.Free()
			return nil, err
		}
	}
	D, H, KVH, dk, kvDim := d.qDim, d.h, d.kvH, d.dk, d.kvDim // D = attention Q/O width (h·dk); = d.d unless head_dim decoupled
	if d.rwkv {                                               // RWKV: an extra LayerNorm (ln0) transforms the embedding once before block 0
		if e := r.LayerNorm(d.dx.b, d.rwPreLNg.b, d.rwPreLNb.b, d.dx.b, 1, d.d, d.eps); e != nil {
			r.Free()
			return nil, e
		}
	}
	for index, b := range d.blocks {
		if d.rwkv { // RWKV-4 block: WKV time-mix + gated squared-ReLU channel-mix, no attention/KV cache
			if e := d.recordRWKVBlock(r, features.wkv, b); e != nil {
				r.Free()
				return nil, e
			}
			continue
		}
		if d.mamba { // Mamba selective-scan block: no attention/FFN split — the mixer is the whole layer
			if e := d.recordMambaBlock(r, features.mamba, b); e != nil {
				r.Free()
				return nil, e
			}
			continue
		}
		if d.mamba2 { // Mamba-2 SSD block (scalar-decay, grouped B/C, gated RMSNorm)
			if e := d.recordMamba2Block(r, features.mamba2, b); e != nil {
				r.Free()
				return nil, e
			}
			continue
		}
		if d.jamba { // hybrid: per-block mixer (Mamba OR NoPE attention), then a per-block MoE/dense FFN
			var e error
			if b.jMamba {
				e = d.recordMambaBlock(r, features.mamba, b) // Mamba mixer w/ Jamba dt/b/c norms → dx += mixer(inputNorm(dx))
			} else {
				e = d.recordJambaAttn(r, &features, b, pos) // NoPE GQA attention → dx += attn(inputNorm(dx))
			}
			if e = firstErr(e, d.recordFFNSublayer(r, features.experts, b, 1)); e != nil { // MoE (raw softmax) or dense SwiGLU
				r.Free()
				return nil, e
			}
			continue
		}
		if d.qwen35 != nil { // Qwen3.5 hybrid: Gated DeltaNet or gated attention, then SwiGLU or MoE
			if e := d.recordQwen35Block(r, &features, d.qwen35.step, b, pos, 1, 1, false); e != nil {
				r.Free()
				return nil, e
			}
			continue
		}
		if d.mla { // DeepSeek-V2 Multi-head Latent Attention (rectangular, low-rank latent KV)
			if e := firstErr(d.recordMLAAttention(r, features.rectangular, b, pos, 1, mlaStreamMaxKeys), d.recordFFNSublayer(r, features.experts, b, 1)); e != nil {
				r.Free()
				return nil, e
			}
			continue
		}
		// attention projections: fused single QKV matmul when available (§T613 — the q/k
		// bands rotate IN PLACE inside the combined row, k/v append to the cache straight
		// from their bands, attention reads q at band offset 0), else the unfused three.
		// Recording order is execution order: norm FIRST, then the projection branch.
		e := d.recordAttnNorm(r, b, 1)
		e = firstErr(e, recordBarrier(r))
		qBuf := d.q.b
		projection := b.wqkv
		if projection == nil && b.minMixedQKVRows == 1 {
			projection = b.wqkvPrefill
		}
		mappedAppend := false
		if e == nil && projection == nil {
			mappedAppend, e = d.recordMappedQKVAppend(r, b, pos)
		}
		if e == nil && projection != nil {
			qBuf = d.qkv.b
			e = firstErr(
				d.recordQKVProjWith(r, projection, b.qkvBias, 1),
				d.recordQKNorm(r, b, 1, D+2*kvDim), // per-head QK-norm (Qwen3); no-op otherwise
			)
			e = firstErr(e, recordBarrier(r))
			if fr, ok := r.(ropePairF16KVAppendRecorder); e == nil && ok && d.kvStorage == kvF16 &&
				!d.noRope && !d.profiledRotary && d.rotaryDim == dk && compactKVHead(dk) {
				e = fr.RoPEPairF16KVAppend(
					d.qkv.b, d.dinv.b, b.kC, b.vC, D+2*kvDim,
					H, 0, KVH, D, dk, d.half, D+kvDim, kvDim, pos, pos*kvDim, d.posDiv,
				)
			} else if e == nil {
				e = firstErr(
					d.ropeQK(r, features.partial, d.qkv.b, d.rotaryInverseFor(b), 1, D+2*kvDim, pos), // q+k bands, ONE dispatch (§T613); full ∨ partial rotary
					d.recordKVPairBlit(r, d.qkv.b, D, d.qkv.b, D+kvDim, b.kC, b.vC, pos*kvDim, kvDim),
				)
			}
		} else if e == nil && !mappedAppend {
			e = d.recordSeparateQKV(r, b, 1)
			e = firstErr(e, recordBarrier(r))
			if fr, ok := r.(ropeF16KVAppendRecorder); e == nil && ok && d.kvStorage == kvF16 &&
				!b.qkNormAfterRoPE && !d.noRope && !d.profiledRotary && d.rotaryDim == dk && compactKVHead(dk) {
				e = fr.RoPEF16KVAppend(
					d.q.b, d.k.b, d.v_.b, d.rotaryInverseFor(b), b.kC, b.vC,
					H, KVH, dk, d.half, pos, pos*kvDim, d.posDiv, b.ropeInterleaved,
				)
			} else if e == nil {
				e = firstErr(
					d.recordSeparateRotary(r, b, 0, 1, pos),
					d.recordKVPairBlit(r, d.k.b, 0, d.v_.b, 0, b.kC, b.vC, pos*kvDim, kvDim),
				)
			}
		}
		e = firstErr(e, recordBarrier(r))
		if !logits && index == len(d.blocks)-1 {
			// With the final layer's KV rows written, only the unused output remains.
			if e != nil {
				r.Free()
				return nil, e
			}
			return r, nil
		}
		e = firstErr(e, d.recordMHAStorage(r, &features, qBuf, b.kC, b.vC, d.attn.b, b.attentionSinks, 1, pos+1, b.attentionWindow, d.kvStorage))
		e = firstErr(e, recordBarrier(r))
		e = firstErr(e, d.recordAttentionFFN(r, features.experts, b, 1))
		e = firstErr(e, recordBarrier(r))
		if e != nil {
			r.Free()
			return nil, e
		}
	}
	if !logits {
		return r, nil
	}
	e := d.norm(r, d.dx.b, d.gFinal.b, d.bFinalBeta(), d.xn.b, 1)
	e = firstErr(e, recordBarrier(r))
	e = firstErr(e, d.recordLogits(r, d.logits.b, 1))
	if e != nil {
		r.Free()
		return nil, e
	}
	return r, nil
}

// dropPending frees a pre-encoded next-step recorder that can no longer be used (the
// position moved unexpectedly, a prefill rewrote the cache, or the decoder is released).
func (d *Decoder) dropPending() {
	if d.pending != nil {
		d.pending.Free()
		d.pending = nil
	}
	d.pendingPos = -1
	d.pendingLogits = false
}

// Step advances the decoder by one token at absolute position pos (== cache length before the call),
// recording the whole layer stack + vocab head into one command buffer, and returns the [vocab]
// logits. pos must be < the model's Ctx. Sequential calls run the §T614 encode-overlap: while the
// GPU executes this step, the next position's command buffer is pre-encoded on the host.
func (d *Decoder) stepInto(token, pos int) error {
	return d.stepIntoWithLogits(token, pos, true, true)
}

func (d *Decoder) stepCache(token, pos int) error {
	return d.stepIntoWithLogits(token, pos, false, false)
}

func (d *Decoder) hasUncheckpointedRecurrentState() bool {
	return d.eager != nil || d.mamba || d.mamba2 || d.rwkv || d.jamba
}

func (d *Decoder) stepIntoWithLogits(token, pos int, logits, nextLogits bool) (err error) {
	if pos < 0 || pos >= d.maxLen {
		return fmt.Errorf("nlp/gpu(%s): pos %d out of [0,%d)", d.ops.name, pos, d.maxLen)
	}
	if token < 0 || token >= d.v {
		return fmt.Errorf("nlp/gpu(%s): token %d out of vocab %d", d.ops.name, token, d.v)
	}
	d.mlaPrefix.truncate(pos)
	if d.eager != nil {
		var out []float32
		if logits && d.logits.b == nil {
			if len(d.hostLogits) != d.v {
				d.hostLogits = make([]float32, d.v)
			}
			out = d.hostLogits
		}
		return d.eager.Step([]int{token}, pos, true, !logits, out)
	}
	if d.qwen35 != nil {
		if err := d.qwen35.beginStep(pos); err != nil {
			return err
		}
		defer func() {
			if err == nil {
				d.qwen35.nextPos = pos + 1
			}
		}()
	} else if d.hasUncheckpointedRecurrentState() {
		if pos != 0 && pos != d.recurrentPos {
			if d.recurrentPos < 0 {
				return fmt.Errorf("nlp/gpu: recurrent state requires a restart at position 0")
			}
			return fmt.Errorf("nlp/gpu: recurrent step at position %d needs position %d or a restart at 0", pos, d.recurrentPos)
		}
		d.recurrentPos = -1
		defer func() {
			if err == nil {
				d.recurrentPos = pos + 1
			}
		}()
	}
	// the token's embedding must be resident BEFORE commit — the recorded chain reads d.dx.
	if err := d.gatherEmbeddings(d.embedHost, []int{token}); err != nil {
		return err
	}
	if err := d.dx.b.UploadF32(d.embedHost); err != nil {
		return err
	}
	var r recorder
	if d.pending != nil && d.pendingPos == pos && d.pendingLogits == logits {
		r, d.pending, d.pendingPos, d.pendingLogits = d.pending, nil, -1, false
	} else {
		d.dropPending()
		var err error
		if r, err = d.encodeStep(pos, logits); err != nil {
			return err
		}
	}
	if err := r.Commit(); err != nil {
		r.Free()
		return err
	}
	// encode-overlap (§T614): pre-encode pos+1 while the GPU executes pos. Failure is not fatal — the
	// next Step simply encodes fresh. Disabled for Mamba: its blocks mutate resident conv/SSM state, so
	// a pre-encoded pos+1 must not be recorded until pos's state writes are committed.
	if logits && d.ops.asyncEncode && !d.hasUncheckpointedRecurrentState() && pos+1 < d.maxLen {
		if nr, err := d.encodeStep(pos+1, nextLogits); err == nil {
			d.pending, d.pendingPos, d.pendingLogits = nr, pos+1, nextLogits
		}
	}
	if err := r.Wait(); err != nil {
		r.Free()
		return err
	}
	r.Free()
	return nil
}

// StepInto records and executes one decode step for token at pos and writes exactly Vocab logits into
// out. The caller owns out and may reuse it across tokens. Its length is validated before any cache or
// recurrent-state mutation. The on-device sampling fast-path (Generate) avoids this host download.
func (d *Decoder) StepInto(token, pos int, out []float32) error {
	if len(out) != d.v {
		return fmt.Errorf("nlp/gpu(%s): StepInto output length %d != vocab %d", d.ops.name, len(out), d.v)
	}
	if d.eager != nil {
		return d.runPrefill([]int{token}, pos, true, false, out)
	}
	if err := d.stepInto(token, pos); err != nil {
		return err
	}
	if err := d.logits.b.DownloadF32(out); err != nil {
		return err
	}
	return nil
}

// Step is the allocation-compatible wrapper around StepInto.
func (d *Decoder) Step(token, pos int) ([]float32, error) {
	out := make([]float32, d.v)
	if err := d.StepInto(token, pos, out); err != nil {
		return nil, err
	}
	return out, nil
}

// StepN returns one vocabulary row per token and appends the corresponding
// KV rows at absolute positions pos through pos+len(tokens)-1. Supported
// decoders may split the input into physical batches.
func (d *Decoder) StepN(tokens []int, pos int) ([]float32, error) {
	out := make([]float32, len(tokens)*d.v)
	if err := d.StepNInto(tokens, pos, out); err != nil {
		return nil, err
	}
	return out, nil
}

// StepNInto is StepN with caller-owned output storage. out must contain exactly
// len(tokens)*Vocab elements. Its length is validated before any cache or recurrent-state mutation.
func (d *Decoder) StepNInto(tokens []int, pos int, out []float32) error {
	want := len(tokens) * d.v
	if len(out) != want {
		return fmt.Errorf("nlp/gpu(%s): StepNInto output length %d != tokens*vocab %d", d.ops.name, len(out), want)
	}
	return d.stepNInto(tokens, pos, false, out)
}

// StepNLast fills the KV cache for every prompt position and returns a single
// vocabulary row for the final position. Backend kernels can differ in rounding
// between single-row and matrix projections. Use StepNLast for generation and
// StepN when all rows are needed for verification or scoring.
func (d *Decoder) StepNLast(tokens []int, pos int) ([]float32, error) {
	out := make([]float32, d.v)
	if err := d.StepNLastInto(tokens, pos, out); err != nil {
		return nil, err
	}
	return out, nil
}

// StepNLastInto is StepNLast with caller-owned output storage. out must contain exactly Vocab
// elements. Its length is validated before any cache or recurrent-state mutation.
func (d *Decoder) StepNLastInto(tokens []int, pos int, out []float32) error {
	if len(out) != d.v {
		return fmt.Errorf("nlp/gpu(%s): StepNLastInto output length %d != vocab %d", d.ops.name, len(out), d.v)
	}
	if pos == 0 && d.qwen35 != nil && d.qwen35.canReusePrefixOnRestart() {
		_, err := d.prefillQwen35(tokens, out, nil, false)
		return err
	}
	return d.stepNInto(tokens, pos, true, out)
}

func (d *Decoder) batchEmbedHost(rows int) []float32 {
	need := rows * d.d
	if len(d.embedBatchHost) < need {
		d.embedBatchHost = make([]float32, need)
	}
	return d.embedBatchHost[:need]
}

// finalProjectionRows keeps a trailing matrix tile when the last dense block has
// already populated K/V for every prompt position. Each projection must retain
// its arithmetic at the smaller batch size. Parallel residual blocks also read
// the pre-attention normalization buffers, which cover the original rows.
func (d *Decoder) finalProjectionRows(b *block, rows int) int {
	if rows < 16 || d.parallelRes || d.parallelTwoNorm || b.moeRouter != nil {
		return rows
	}
	projections := []linear{b.wo, b.wG, b.wU, b.wD}
	if b.wGU != nil {
		projections = []linear{b.wo, b.wGU, b.wD}
	}
	for _, tile := range [...]int{8, 32, 64, 128} {
		if rows >= 2*tile && canReduceFinalProjections(projections, rows, tile) {
			return tile
		}
	}
	return rows
}

func canReduceFinalProjections(projections []linear, rows, tile int) bool {
	for _, projection := range projections {
		l, ok := projection.(quantLinear)
		if !ok {
			return false
		}
		w, ok := l.w.(interface{ CanReducePrefillRows(int, int) bool })
		if !ok || !w.CanReducePrefillRows(rows, tile) {
			return false
		}
	}
	return true
}

// stepNInto executes StepN with an optional last-row-only mode. When lastOnly, only the FINAL prompt row's
// logits are projected by the LM head. Every position contributes to the KV cache,
// but the [k-1] earlier rows' logits are never read by a caller
// that only samples the post-prompt token (Generate), so their lm_head GEMM is pure waste. A nil out
// is the private resident-generation boundary: execute without downloading the final row. Public Into
// methods validate non-nil exact-length destinations before calling here. Full-k mode writes every row
// for speculative/verify callers (Medusa, prompt-lookup).
func (d *Decoder) stepNInto(tokens []int, pos int, lastOnly bool, out []float32) error {
	if d.mlaPrefix != nil && lastOnly && pos == 0 {
		_, err := d.prefillMLAPrefix(tokens, out, false)
		return err
	}
	return d.runPrefill(tokens, pos, lastOnly, false, out)
}

func (d *Decoder) prefillCache(tokens []int) error {
	if d.qwen35 != nil && d.qwen35.canReusePrefixOnRestart() {
		_, err := d.prefillQwen35(tokens, nil, nil, true)
		return err
	}
	if d.mlaPrefix != nil {
		_, err := d.prefillMLAPrefix(tokens, nil, true)
		return err
	}
	return d.runPrefill(tokens, 0, true, true, nil)
}

func finishCachePrefill(r recorder, err error) error {
	defer r.Free()
	if err != nil {
		return err
	}
	return r.Finish()
}

func (d *Decoder) validatePrefill(tokens []int, pos int) error {
	k := len(tokens)
	if k == 0 {
		return fmt.Errorf("nlp/gpu(%s): StepN needs ≥1 token", d.ops.name)
	}
	if pos < 0 || k > d.maxLen || pos > d.maxLen-k {
		return fmt.Errorf("nlp/gpu(%s): StepN [%d,%d) out of [0,%d)", d.ops.name, pos, pos+k, d.maxLen)
	}
	for _, tok := range tokens {
		if tok < 0 || tok >= d.v {
			return fmt.Errorf("nlp/gpu(%s): token %d out of vocab %d", d.ops.name, tok, d.v)
		}
	}
	return nil
}

// runPrefill can finish at the final cache write when the next step supplies
// the row used for sampling.
func (d *Decoder) runPrefill(tokens []int, pos int, lastOnly, cacheOnly bool, out []float32) error {
	if err := d.validatePrefill(tokens, pos); err != nil {
		return err
	}
	if d.eager != nil {
		return d.eager.Step(tokens, pos, lastOnly, cacheOnly, out)
	}
	// Greedy verification with nil out consumes its resident scores one tile
	// at a time in stepGreedyWindow. A raw nil-output call owns one matrix.
	if lastOnly || out != nil {
		for {
			rows := d.prefillChunkRows(pos, len(tokens))
			if rows == len(tokens) {
				break
			}
			var scores []float32
			if !lastOnly {
				count := rows * d.v
				scores, out = out[:count], out[count:]
			}
			if err := d.runPrefillChunk(tokens[:rows], pos, lastOnly, cacheOnly || lastOnly, prefillResult{logits: scores}); err != nil {
				return err
			}
			tokens = tokens[rows:]
			pos += rows
		}
	}

	return d.runPrefillChunk(tokens, pos, lastOnly, cacheOnly, prefillResult{logits: out})
}

type prefillResult struct {
	logits, hidden           []float32
	capture                  *qwen35Capture
	embeddings, visionAngles []float32
	rotaryShift              int
	// bidirectional lets the chunk's rows attend to each other in both
	// directions, as Gemma 3 image tokens do.
	bidirectional bool
}

func (d *Decoder) runPrefillChunk(tokens []int, pos int, lastOnly, cacheOnly bool, result prefillResult) (err error) {
	d.mlaPrefix.truncate(pos)
	out, capture := result.logits, result.capture
	k := len(tokens)
	if result.embeddings != nil {
		k = len(result.embeddings) / d.d
	}
	verifyPair := capture != nil && capture.verifyPair
	if result.bidirectional && (d.qwen35 != nil || d.mla || d.eager != nil || d.hasUncheckpointedRecurrentState()) {
		return fmt.Errorf("nlp/gpu(%s): bidirectional prefill needs a dense attention decoder", d.ops.name)
	}
	if d.hasUncheckpointedRecurrentState() {
		// Carry recurrent state through each token and reset it at position zero.
		if cacheOnly {
			for i, tok := range tokens {
				if err := d.stepCache(tok, pos+i); err != nil {
					return err
				}
			}
			return nil
		}
		if lastOnly { // only the final token's logits are wanted; still step all tokens for the state
			if out == nil {
				for i, tok := range tokens {
					if err := d.stepInto(tok, pos+i); err != nil {
						return err
					}
				}
				return nil
			}
			for i, tok := range tokens {
				if err := d.StepInto(tok, pos+i, out); err != nil {
					return err
				}
			}
			return nil
		}
		for i, tok := range tokens {
			if err := d.StepInto(tok, pos+i, out[i*d.v:(i+1)*d.v]); err != nil {
				return err
			}
		}
		return nil
	}
	// A single append to a retained Metal half cache can use the decode
	// recorder, including its fused rotary/cache update and encode overlap.
	if k == 1 && pos > 0 && !cacheOnly && capture == nil && result.hidden == nil &&
		result.embeddings == nil && result.visionAngles == nil && result.rotaryShift == 0 && d.kvStorage == kvF16 && d.ops.name == string(backend.Metal) {
		if out == nil {
			return d.stepInto(tokens[0], pos)
		}
		return d.StepInto(tokens[0], pos, out)
	}
	if d.qwen35 != nil {
		if err := d.qwen35.beginStep(pos); err != nil {
			return err
		}
		defer func() {
			if err == nil && !verifyPair {
				d.qwen35.nextPos = pos + k
			}
		}()
	}
	logits := d.logits.b
	if !lastOnly && result.hidden == nil {
		var err error
		logits, err = logitsForRows(d.ops, d.logits.b, d.logitsRows, &d.fullLogits, k, d.v)
		if err != nil {
			return err
		}
	}
	// a batched step rewrites the cache and scratch — any single-step encode pre-staged for
	// the old position is now invalid (§T614).
	d.dropPending()
	scratch, err := d.scratchForRows(k)
	if err != nil {
		return err
	}
	resident := d.selectScratch(scratch)
	defer d.selectScratch(resident)
	host := result.embeddings
	if host == nil {
		if d.ops.eagerPrefillHostStaging {
			host = make([]float32, k*d.d)
		} else {
			host = d.batchEmbedHost(k)
		}
		if err := d.gatherEmbeddings(host, tokens); err != nil {
			return err
		}
	}
	if err := d.dx.b.UploadF32(host); err != nil {
		return err
	}
	r, err := d.ops.newRecorder()
	if err != nil {
		return err
	}
	d.enableMLAProjectionPadding(r, k)
	features, err := d.modelRecorders(r)
	if err != nil {
		r.Free()
		return err
	}
	D, H, KVH, dk, kvDim := d.qDim, d.h, d.kvH, d.dk, d.kvDim // D = attention Q/O width (h·dk); = d.d unless head_dim decoupled
	stride := D + 2*kvDim
	rows := k
	var q35 qwen35Scratch
	if d.qwen35 != nil {
		if pos == 0 {
			err = d.resetQwen35State()
		}
		if err == nil {
			q35, err = d.qwen35.scratch(&d.ops, k)
		}
		q35.rotaryShift = result.rotaryShift
		if err == nil && result.visionAngles != nil {
			q35.visionAngles, err = d.ops.newBuffer(result.visionAngles)
			if err == nil {
				defer q35.visionAngles.Release()
			}
		}
		if err != nil {
			r.Free()
			return err
		}
	}
	var denseAngles buffer
	if d.qwen35 == nil && result.visionAngles != nil {
		if d.mla || len(result.visionAngles) != k*2*d.half {
			r.Free()
			return fmt.Errorf("nlp/gpu(%s): per-row rotary angles need a dense decoder and %d values", d.ops.name, k*2*d.half)
		}
		if denseAngles, err = d.ops.newBuffer(result.visionAngles); err != nil {
			r.Free()
			return err
		}
		defer denseAngles.Release()
	}
	longMLA := capture == nil && (lastOnly || result.hidden == nil) && d.directLongMLATile(pos, k)
	for index, b := range d.blocks {
		if d.qwen35 != nil {
			if lastOnly && capture == nil && index == len(d.blocks)-1 {
				rows = 1 // only the final row reaches the head
			}
			if e := d.recordQwen35Block(r, &features, q35, b, pos, k, rows, verifyPair); e != nil {
				r.Free()
				return e
			}
			continue
		}
		var selected []int
		if lastOnly && capture == nil && index == len(d.blocks)-1 && b.moeBank != nil && k > 1 {
			selected = []int{k - 1}
		}
		if d.mla { // DeepSeek-V2 MLA prefill: k new tokens at position pos
			if cacheOnly && d.mlaCompact && index == len(d.blocks)-1 {
				err := d.recordLatentCacheInputs(r, b, k)
				if err == nil {
					err = d.appendLatentCache(r, b.kC, pos*d.kvDim, 0, pos, k)
				}
				return finishCachePrefill(r, err)
			}
			maxKeys := mlaStreamMaxKeys
			if longMLA && index >= mlaDirectCompactBlocks {
				maxKeys = mlaLongMaxKeys
			}
			e := d.recordMLAAttention(r, features.rectangular, b, pos, k, maxKeys)
			if cacheOnly && index == len(d.blocks)-1 {
				return finishCachePrefill(r, e)
			}
			if e := firstErr(e, d.recordFFNRows(r, features.experts, b, k, selected)); e != nil {
				r.Free()
				return e
			}
			continue
		}
		// A fused projection stores Q, K and V in bands of the same row.
		// Rotate and split directly into the query and cache destinations
		// when the recorder supports it. Otherwise copy the rotated bands.
		e := d.recordAttnNorm(r, b, k)
		attnK, attnV, attentionStorage := b.kC, b.vC, d.kvStorage
		prefillQKV := b.wqkv
		mixedQKV := prefillQKV == nil && b.wqkvPrefill != nil && k >= b.minMixedQKVRows &&
			(b.maxMixedQKVRows == 0 || k <= b.maxMixedQKVRows)
		if mixedQKV {
			prefillQKV = b.wqkvPrefill
		}
		if e == nil && prefillQKV != nil && denseAngles != nil {
			// Rows with their own rotary angles (image tiles, and the text after them)
			// rotate separate query and key copies, then fill the cache from those.
			e = firstErr(
				d.recordQKVProjWith(r, prefillQKV, b.qkvBias, k),
				d.recordQKNorm(r, b, k, stride),
				recordBarrier(r),
				r.Copy2D(d.qkv.b, 0, stride, d.q.b, 0, D, k, D),
				r.Copy2D(d.qkv.b, D, stride, d.k.b, 0, kvDim, k, kvDim),
				recordBarrier(r),
				d.recordDenseVisionRotary(r, denseAngles, k),
			)
			if b.attentionSinks == nil && d.kvStorage != kvF32 && pos == 0 && d.dk <= maxF32AttentionHead {
				e = firstErr(e, r.Copy2D(d.qkv.b, D+kvDim, stride, d.v_.b, 0, kvDim, k, kvDim))
				attnK, attnV, attentionStorage = d.k.b, d.v_.b, kvF32
			}
			e = firstErr(e, d.recordKVPairCopy2D(
				r, d.k.b, 0, kvDim, d.qkv.b, D+kvDim, stride,
				b.kC, b.vC, pos*kvDim, kvDim, k, kvDim,
			))
		} else if e == nil && prefillQKV != nil {
			e = firstErr(
				d.recordQKVProjWith(r, prefillQKV, b.qkvBias, k),
				d.recordQKNorm(r, b, k, stride), // per-head QK-norm (Qwen3); no-op otherwise
			)
			split := false
			// Float32 attention can read its cache directly. Initial f16 prefill
			// also needs contiguous float32 K/V alongside the rounded cache.
			needsContiguousKV := b.attentionSinks == nil && d.kvStorage != kvF32 && pos == 0 && d.dk <= maxF32AttentionHead
			if sr, ok := r.(ropePairSplitRecorder); ok && d.kvStorage != kvQ8 && !d.noRope && !d.profiledRotary && d.rotaryDim == d.dk && d.dk%2 == 0 {
				if d.kvStorage == kvF16 {
					e = firstErr(e, sr.RoPEPairSplitF16KV(d.qkv.b, d.dinv.b, d.q.b, d.k.b, d.v_.b, b.kC, b.vC,
						k, stride, H, 0, KVH, D, dk, d.half, D+kvDim, kvDim, pos, pos*kvDim, d.posDiv))
				} else {
					e = firstErr(e, sr.RoPEPairSplitF32KV(
						d.qkv.b, d.dinv.b, d.q.b, b.kC, b.vC,
						k, stride, H, 0, KVH, D, dk, d.half, D+kvDim, kvDim, pos, pos*kvDim, d.posDiv,
					))
				}
				split = true
				if needsContiguousKV {
					attnK, attnV, attentionStorage = d.k.b, d.v_.b, kvF32
				}
			}
			if !split {
				e = firstErr(
					e,
					d.ropeQK(r, features.partial, d.qkv.b, d.rotaryInverseFor(b), k, stride, pos), // q+k bands, ONE dispatch (§T613); full ∨ partial rotary
					r.Copy2D(d.qkv.b, 0, stride, d.q.b, 0, D, k, D),
				)
				// At initial prefill, retain contiguous f32 K/V scratch for the established FlashMM
				// attention path while independently converting the same rows into the f16 decode cache.
				if needsContiguousKV {
					e = firstErr(e,
						r.Copy2D(d.qkv.b, D, stride, d.k.b, 0, kvDim, k, kvDim),
						r.Copy2D(d.qkv.b, D+kvDim, stride, d.v_.b, 0, kvDim, k, kvDim),
					)
					attnK, attnV, attentionStorage = d.k.b, d.v_.b, kvF32
				}
				e = firstErr(e, d.recordKVPairCopy2D(
					r, d.qkv.b, D, stride, d.qkv.b, D+kvDim, stride,
					b.kC, b.vC, pos*kvDim, kvDim, k, kvDim,
				))
			}
		} else if e == nil {
			rotate := func() error { return d.recordSeparateRotary(r, b, 0, k, pos) }
			if denseAngles != nil {
				rotate = func() error {
					return firstErr(recordBarrier(r), d.recordDenseVisionRotary(r, denseAngles, k))
				}
			}
			e = firstErr(
				d.recordSeparateQKV(r, b, k),
				rotate(),
				d.recordKVPairBlit(r, d.k.b, 0, d.v_.b, 0, b.kC, b.vC, pos*kvDim, k*kvDim),
			)
			if b.attentionSinks == nil && d.kvStorage != kvF32 && pos == 0 && d.dk <= maxF32AttentionHead {
				attnK, attnV, attentionStorage = d.k.b, d.v_.b, kvF32
			}
		}
		if cacheOnly && index == len(d.blocks)-1 {
			return finishCachePrefill(r, e)
		}
		e = firstErr(
			e,
			// sq=k vs sk=pos+k: the kernel's causal offset (sk-sq = pos) makes row i attend
			// through absolute position pos+i — exactly the prefill/verify semantics.
			d.recordMHAMasked(r, &features, d.q.b, attnK, attnV, d.attn.b, b.attentionSinks, k, pos+k, b.attentionWindow, attentionStorage, !result.bidirectional),
		)
		if lastOnly && index == len(d.blocks)-1 && e == nil {
			rows = d.finalProjectionRows(&b, k)
			if rows < k {
				// Move disjoint suffixes to the front of the existing scratch buffers.
				// Only the output projection, feed-forward network and final norm remain.
				e = firstErr(
					r.Blit(d.attn.b, (k-rows)*D, d.attn.b, 0, rows*D),
					r.Blit(d.dx.b, (k-rows)*d.d, d.dx.b, 0, rows*d.d),
				)
			}
		}
		e = firstErr(e,
			d.recordOProj(r, b, rows), // dx += attn·Wo (+ optional o-bias)
			d.recordFFNRows(r, features.experts, b, rows, selected),
		)
		if e != nil {
			r.Free()
			return e
		}
	}
	if capture != nil {
		// The draft pairs the first token with a zero residual. Later
		// chunks retain the preceding token's residual in row zero.
		if capture.zero != nil {
			if e := r.Blit(capture.zero, 0, capture.hidden, 0, d.d); e != nil {
				r.Free()
				return e
			}
		}
		if e := firstErr(recordBarrier(r), r.Blit(d.dx.b, 0, capture.hidden, d.d, k*d.d), recordBarrier(r)); e != nil {
			r.Free()
			return e
		}
	}

	if cacheOnly {
		return finishCachePrefill(r, nil)
	}
	if lastOnly {
		// The final norm and LM head read the last live residual from row zero.
		if e := r.Blit(d.dx.b, (rows-1)*d.d, d.dx.b, 0, d.d); e != nil {
			r.Free()
			return e
		}
		rows = 1
	}
	if result.hidden != nil {
		e := d.norm(r, d.dx.b, d.gFinal.b, d.bFinalBeta(), d.xn.b, rows)
		if e := finishCachePrefill(r, e); e != nil {
			return e
		}
		return d.xn.b.DownloadF32(result.hidden)
	}
	if err := finishCachePrefill(r, d.recordPrefillLogits(r, logits, rows)); err != nil {
		return err
	}
	if out == nil {
		return nil
	}
	if err := logits.DownloadF32(out); err != nil {
		return err
	}
	return nil
}

// Generate runs the batched decode as a text-generation loop: it prefills the prompt, then samples
// up to maxNew tokens (bounded by the model's Ctx), feeding each back. Returns prompt+generated
// token ids. [nlp.WithEOS] and [nlp.WithTokenCallback] can stop generation early.
// [WithPromptLookup] enables n-gram speculation. [nlp.WithMTP] uses embedded
// Qwen3.5 draft weights for greedy generation on Metal.
func (d *Decoder) Generate(prompt []int, maxNew int, s nlp.TokenSampler, opts ...nlp.GenerateOption) ([]int, error) {
	control := generation.Resolve(opts)
	if control.MTP && d.qwen35 != nil && d.qwen35.loadMTP != nil && maxNew > 1 && fastGreedySampler(s) {
		return d.generateQwen35MTP(prompt, maxNew, s, control)
	}

	if control.PromptLookup && d.qwen35 != nil {
		if sampler, ok := s.(*nlp.Sampler); ok && sampler != nil && sampler.Temperature <= 0 && !samplerUsesHistory(sampler) {
			out, _, err := promptLookupGenerate(d, prompt, maxNew, 3, 4, sampler, 0, true, control)
			return out, err
		}
	}
	return d.generate(prompt, 0, maxNew, s, nil, control)
}

// generate can continue an existing prefill and report the prompt boundary.
func (d *Decoder) generate(prompt []int, cached, maxNew int, s nlp.TokenSampler, prefillDone func(), control generation.Config) ([]int, error) {
	return d.generateWithPrefill(prompt, maxNew, s, func(logits []float32) error {
		if cached == 0 && prefillDone == nil && d.qwen35 != nil && d.qwen35.prefix != nil {
			_, err := d.prefillQwen35(prompt, logits, nil, false)
			return err
		}
		if err := d.stepNInto(prompt[cached:], cached, true, logits); err != nil {
			return err
		}
		if prefillDone != nil {
			prefillDone()
		}
		return nil
	}, control)
}

func (d *Decoder) generateWithPrefill(prompt []int, maxNew int, s nlp.TokenSampler, prefill func([]float32) error, control generation.Config) ([]int, error) {
	if len(prompt) == 0 {
		return nil, fmt.Errorf("nlp/gpu(%s): Generate needs a non-empty prompt", d.ops.name)
	}
	out := append([]int(nil), prompt...)
	// Resolve device-sampler capability before prefill. Eligible paths can consume the final prompt
	// row directly from d.logits, avoiding the historical first-token full-Vocab host boundary.
	sp, fastK := fastTopKSampler(s, d.v)
	spP, fastC := fastTopPSampler(s, d.v) // pure-top-p device path (mutually exclusive with sp: needs top-k off)
	dt, hasDev := d.logits.b.(deviceTopKer)
	dtInto, hasDevInto := d.logits.b.(deviceTopKIntoer)
	dtP, hasDevP := d.logits.b.(deviceTopPer)
	argmax, hasArgmax := d.logits.b.(deviceArgmaxNer)
	fastGreedy := hasArgmax && !d.eagerGenerateResultControl && fastGreedySampler(s)
	resident := newResidentSampler(s, d.logits.b, d.v, prompt)
	fast := fastGreedy || resident != nil || (sp != nil && hasDev) || (spP != nil && hasDevP)
	// Prefill in batches and project only the final prompt row. Device
	// sampling leaves it resident; host sampling downloads that row.
	var logits []float32
	var err error
	if !fast || d.eagerGeneratePrefillReadbackControl {
		logits = make([]float32, d.v)
	}
	if err := prefill(logits); err != nil {
		return nil, err
	}
	pos := len(prompt)
	hostLogits := logits
	var buf []float64
	// Device-resident top-k sampling fast-path: for a penalty-free TopK sampler AND a logits buffer that
	// can TopK (CUDA GPU reduction or Metal coherent-UMA selection), skip the whole-vocab host download.
	// Read the K highest logits at the resident boundary and draw over them, bit-identical to the
	// full-vocab sampler (see fastTopKSampler/sampleTopKCandidates). Any other sampler/backend takes the
	// flexible host path.
	fullOutput := d.eagerGenerateResultControl
	for generated := range maxNew {
		if pos >= d.maxLen {
			break
		}
		var next int
		if fastGreedy && logits == nil {
			next, err = argmax.ArgmaxN(d.v)
			if err != nil {
				return nil, err
			}
		} else if fast && logits == nil { // decode step, logits resident on device (first d.v of the buffer)
			var resolved bool
			if resident != nil {
				next, resolved, err = resident.sample()
				if err != nil {
					return nil, err
				}
			} else if sp != nil { // top-k (± post-shrink top-p/min-p): draw over the K-candidate superset
				var gi []int32
				var gv []float32
				if hasDevInto {
					gi, gv = d.topKIndices[:fastK], d.topKValues[:fastK]
					if e := dtInto.TopKNInto(d.v, gi, gv); e != nil {
						return nil, e
					}
				} else {
					var e error
					gi, gv, e = dt.TopKN(d.v, fastK)
					if e != nil {
						return nil, e
					}
				}
				if completeTopK(sp, gv, d.v) {
					next = sampleTopKCandidatesInto(sp, gi, gv, d.topKLogits[:fastK])
					resolved = true
				}
			} else { // pure top-p: resolve the nucleus over the top-C candidates using full-vocab stats
				maxL, zexp, e2 := dtP.SoftmaxStatsN(d.v, spP.Temperature)
				if e2 != nil {
					return nil, e2
				}
				// Cheap overflow guard (stats only): top-C mass ≤ C/Zexp; below TopP the nucleus can't fit,
				// so skip the O(n·C) device TopK and fall straight to the host path (see the graph decoder).
				if float64(fastC)/zexp >= spP.TopP {
					var gi []int32
					var gv []float32
					if hasDevInto {
						gi, gv = d.topKIndices[:fastC], d.topKValues[:fastC]
						if e := dtInto.TopKNInto(d.v, gi, gv); e != nil {
							return nil, e
						}
					} else {
						var e error
						gi, gv, e = dtP.TopKN(d.v, fastC)
						if e != nil {
							return nil, e
						}
					}
					cl := d.topKLogits[:len(gv)]
					for i, v := range gv {
						cl[i] = float64(v)
					}
					if tok, ok := spP.SampleTopPFromCandidates(cl, gi, maxL, zexp); ok {
						next = tok
						resolved = true
					}
				}
			}
			if !resolved {
				if hostLogits == nil {
					hostLogits = make([]float32, d.v)
				}
				if err := d.logits.b.DownloadF32(hostLogits); err != nil {
					return nil, err
				}
				logits = hostLogits
			}
		}
		if logits != nil {
			if buf == nil {
				buf = make([]float64, d.v)
			}
			for i, x := range logits {
				buf[i] = float64(x)
			}
			next = s.SampleWithHistory(buf, out)
		}
		out = append(out, next)
		if resident != nil {
			resident.advance(out)
		}
		if control.Stop(next, s) {
			d.dropPending()
			break
		}
		remaining := min(maxNew-generated, d.maxLen-pos)
		needLogits := fullOutput || remaining > 1
		if err := d.stepIntoWithLogits(next, pos, needLogits, fullOutput || remaining > 2); err != nil {
			return nil, err
		}
		if fast || !needLogits {
			logits = nil
		} else {
			if d.eager != nil && d.logits.b == nil {
				logits = d.hostLogits
			} else {
				if d.eagerGenerateResultControl {
					logits = make([]float32, d.v)
				}
				if err := d.logits.b.DownloadF32(logits); err != nil {
					return nil, err
				}
			}
		}
		pos++
	}
	return out, nil
}

// Vocab returns the model's vocabulary size.
func (d *Decoder) Vocab() int { return d.v }

// Ctx returns the model's maximum context length (the KV-cache capacity).
func (d *Decoder) Ctx() int { return d.maxLen }

// Release frees all device buffers and resident quantized weights.
func (d *Decoder) Release() {
	if eager := d.eager; eager != nil {
		d.eager = nil
		if eager.Close != nil {
			_ = eager.Close()
		}
		d.hostLogits = nil
	}
	d.dropPending()
	if d.mlaScores != nil {
		d.mlaScores.Release()
		d.mlaScores = nil
	}
	d.fullLogits.release()
	d.fullScratch.release()
	if d.qwen35 != nil {
		d.qwen35.release()
	}
	d.mlaPrefix = nil
	d.embedBatchHost = nil
	for _, b := range d.all {
		if b != nil {
			b.Release()
		}
	}
	d.all = nil
	for _, w := range d.qweights {
		if w != nil {
			_ = w.Close()
		}
	}
	d.qweights = nil
}

func boolToInt(b bool) int {
	if b {
		return 1
	}
	return 0
}

func firstErr(errs ...error) error {
	for _, e := range errs {
		if e != nil {
			return e
		}
	}
	return nil
}

// rowBlock is the number of source rows converted at a time by forEachRowBlockF32; colTile is the
// column tile flat2DT transposes within such a block. Together they make the transpose a classic
// cache-blocked 2D tile walk: both the contiguous reads and the strided writes stay inside a
// cache-resident working set instead of touching a fresh line (and TLB entry) per element. The
// pair was picked by measurement on a [32000, 2048] lm_head — see the §V22 benchmarks in
// flatten_test.go, where tiling is worth ~1.8× on top of the bulk-slice conversion alone.
const (
	rowBlock = 256
	colTile  = 64
)

// forEachRowBlockF32 walks a rank-2 tensor in blocks of at most rowBlock rows,
// calling fn with the block's first row index and its values converted to float32 in contiguous
// row-major order (len(blk) == (j1-j0)·cols).
//
// This is the bulk-slice idiom the base-perf sweep established: one dtype decision per BLOCK via
// tensor.Cast's typed fast paths, instead of one AtF64 interface dispatch per ELEMENT. It is
// numerically identical to float32(t.AtF64(j, i)) for every dtype — Cast's F64→F32, F16→F32 and
// BF16→F32 paths reproduce the widen-then-narrow composition exactly — so callers stay
// bit-identical to the per-element loops they replace.
func forEachRowBlockF32(t *tensor.Tensor, fn func(j0 int, blk []float32)) {
	rows, cols := t.Shape()[0], t.Shape()[1]
	//perfscan:ignore PS2001 Cast alloc per row-BLOCK (256), model-build bulk-slice upload, amortized
	for j0 := 0; j0 < rows; j0 += rowBlock {
		j1 := min(j0+rowBlock, rows)
		blk, err := t.Slice(0, j0, j1)
		if err != nil { // unreachable for in-range slices; degrade to the per-element read
			scratch := make([]float32, (j1-j0)*cols)
			for j := j0; j < j1; j++ {
				for i := range cols {
					scratch[(j-j0)*cols+i] = float32(t.AtF64(j, i))
				}
			}
			fn(j0, scratch)
			continue
		}
		if blk.Dtype() == tensor.F32 && blk.IsContiguous() {
			// Already the target layout and dtype: hand out the storage window itself, no
			// conversion and no allocation. This is the f32-weight upload path.
			off := blk.Offset()
			fn(j0, blk.Storage().F32()[off:off+(j1-j0)*cols])
			continue
		}
		fn(j0, blk.Cast(tensor.F32).Storage().F32()[:(j1-j0)*cols])
	}
}

// flat2DT flattens the TRANSPOSE of a rank-2 tensor into a row-major float32 slice:
// out[i·rows+j] == float32(t.AtF64(j, i)) for t of shape [rows, cols], i.e. the [cols, rows]
// layout the device matmuls expect from a torch-style [out, in] weight or a tied lm_head.
//
// Used for weight upload at model-build time, where the tensor can be huge — Gemma's tied lm_head
// is [256000, 2048] = 524M elements — so this runs as a blocked bulk-slice transpose rather than
// per-element reads.
func flat2DT(t *tensor.Tensor) []float32 {
	o := make([]float32, t.Shape()[0]*t.Shape()[1])
	flat2DTInto(o, t)
	return o
}

// flat2DTInto is flat2DT writing into a caller-provided destination of exactly rows·cols floats.
// It lets a caller that already owns the target buffer — e.g. the tied-lm_head constructors, which
// need the result inside a [dim, vocab] tensor — skip an intermediate slice, which at Gemma's
// 256k vocab is a 2 GB allocation and a 2 GB copy saved.
func flat2DTInto(o []float32, t *tensor.Tensor) {
	rows, cols := t.Shape()[0], t.Shape()[1]
	forEachRowBlockF32(t, func(j0 int, blk []float32) {
		j1 := j0 + len(blk)/cols
		for i0 := 0; i0 < cols; i0 += colTile {
			i1 := min(i0+colTile, cols)
			for j := j0; j < j1; j++ {
				row := blk[(j-j0)*cols+i0 : (j-j0)*cols+i1]
				for i, v := range row {
					o[(i0+i)*rows+j] = v
				}
			}
		}
	})
}

// flat2D flattens a rank-2 tensor into a row-major float32 slice (no transpose):
// out[i·cols+j] == float32(t.AtF64(i, j)).
func flat2D(t *tensor.Tensor) []float32 {
	r, c := t.Shape()[0], t.Shape()[1]
	o := make([]float32, r*c)
	forEachRowBlockF32(t, func(j0 int, blk []float32) { copy(o[j0*c:], blk) })
	return o
}

// flat1D flattens a rank-1 tensor (a norm γ, a bias) into a float32 slice.
func flat1D(t *tensor.Tensor) []float32 {
	n := t.Shape()[0]
	o := make([]float32, n)
	copy(o, t.Cast(tensor.F32).Storage().F32()[:n])
	return o
}

// embedRowInto reads one embedding row as float32 without allocating. Contiguous F32/F64 tables use
// their typed backing slices; strided and half-precision tables retain the dtype-safe scalar path.
func embedRowInto(dst []float32, table *tensor.Tensor, row, cols int) {
	if table.IsContiguous() {
		off := table.Offset() + row*cols
		switch table.Dtype() {
		case tensor.F32:
			copy(dst, table.Storage().F32()[off:off+cols])
			return
		case tensor.F64:
			for j, v := range table.Storage().F64()[off : off+cols] {
				dst[j] = float32(v)
			}
			return
		}
	}
	for j := range cols {
		dst[j] = float32(table.AtF64(row, j))
	}
}

func embedRow(table *tensor.Tensor, row, cols int) []float32 {
	o := make([]float32, cols)
	embedRowInto(o, table, row, cols)
	return o
}

// gatherEmbeddings reads the requested rows into caller-owned storage.
func (d *Decoder) gatherEmbeddings(dst []float32, tokens []int) error {
	if d.mappedEmbed.Shape != nil {
		if err := d.mappedEmbed.GatherRowsF32(dst, tokens); err != nil {
			return err
		}
	} else {
		for i, token := range tokens {
			embedRowInto(dst[i*d.d:(i+1)*d.d], d.table, token, d.d)
		}
	}
	if d.embMult != 1 {
		for i := range dst {
			dst[i] *= d.embMult
		}
	}
	return nil
}

func compactKVHead(dk int) bool {
	switch dk {
	case 64, 96, 128, 256:
		return true
	}
	return false
}
