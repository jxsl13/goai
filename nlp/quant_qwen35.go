package nlp

import (
	"errors"
	"fmt"
	"math"
	"runtime"
	"slices"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/cpuactivation"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// Qwen35Config is the geometry of a Qwen3.5 hybrid decoder (llama.cpp
// architectures "qwen35" and "qwen35moe"). Three of every four layers are Gated DeltaNet
// recurrences; every fourth is gated grouped-query attention.
type Qwen35Config struct {
	Vocab  int // token vocabulary size
	Dim    int // residual stream width
	Layers int // block count
	Hidden int // dense or routed expert SwiGLU inner width

	// Full-attention layers.
	Heads, KVHeads, HeadDim int
	RopeDim                 int     // rotated channels per head (partial rotary)
	RopeBase                float64 // rope.freq_base

	// Gated DeltaNet layers.
	ConvKernel int // causal depthwise conv width
	KeyHeads   int // ssm.group_count
	ValueHeads int // ssm.time_step_rank
	StateDim   int // ssm.state_size: per-head key and value width

	// SigmoidGate scales the DeltaNet output by sigmoid(z), as in Qwen4,
	// instead of silu(z).
	SigmoidGate bool

	Eps       float32 // RMSNorm epsilon
	Recurrent []bool  // Recurrent[l] reports a Gated DeltaNet layer
}

func (c Qwen35Config) keyDim() int   { return c.KeyHeads * c.StateDim }
func (c Qwen35Config) valueDim() int { return c.ValueHeads * c.StateDim }
func (c Qwen35Config) convDim() int  { return 2*c.keyDim() + c.valueDim() }

// QuantQwen35 runs a llama.cpp-quantized Qwen3.5 checkpoint with its
// projections left in their GGUF block encoding. Load it with
// [QuantQwen35FromGGUF]; decode with [QuantQwen35.NewDecodeState] and
// [QuantQwen35.DecodeStep]. Inference only.
type QuantQwen35 struct {
	Config Qwen35Config        // model geometry
	TokEmb gguf.QuantTensor    // [vocab, dim], rows are dequantized on lookup
	Layers []*QuantQwen35Layer // decoder blocks
	Norm   []float32           // final RMSNorm gain
	Out    *nn.QuantLinear     // output head, [dim] -> [vocab]
	mtp    *Qwen35MTP
	mtpErr error
}

// QuantQwen35Layer is one pre-norm block. Attn or DeltaNet is the mixer.
// FFN or MoE is the feed-forward network.
type QuantQwen35Layer struct {
	AttnNorm []float32             // RMSNorm gain before the mixer
	PostNorm []float32             // RMSNorm gain before the feed-forward network
	Attn     *QuantQwen35Attention // gated attention mixer, or nil
	DeltaNet *QuantQwen35DeltaNet  // Gated DeltaNet mixer, or nil
	FFN      *nn.QuantSwiGLU       // feed-forward network
	MoE      *QuantMoE             // routed and shared experts
}

// QuantQwen35Attention is gated attention: Wq emits each head's query
// followed by its output gate, q and k are RMS-normalized per head before a
// partial NeoX rotation, and the attention output is scaled by sigmoid(gate).
type QuantQwen35Attention struct {
	Wq    *nn.QuantLinear // [dim] -> [Heads, 2*HeadDim], query then gate per head
	Wk    *nn.QuantLinear // [dim] -> [KVHeads*HeadDim]
	Wv    *nn.QuantLinear // [dim] -> [KVHeads*HeadDim]
	Wo    *nn.QuantLinear // [Heads*HeadDim] -> [dim]
	QNorm []float32       // per-head query RMSNorm gain, [HeadDim]
	KNorm []float32       // per-head key RMSNorm gain, [HeadDim]
}

// QuantQwen35DeltaNet is a Gated DeltaNet mixer in llama.cpp's layout.
// Checkpoints may pack either projection pair independently. Small beta and
// alpha projections can also be stored in float32.
type QuantQwen35DeltaNet struct {
	QKV          *nn.QuantLinear // [dim] -> [q | k | v], the conv input
	Gate         *nn.QuantLinear // [dim] -> [ValueHeads*StateDim], the output gate z
	QKVGate      *nn.QuantLinear // [dim] -> [q | k | v | z], used when QKV and Gate are packed
	Beta         *nn.QuantLinear // [dim] -> [ValueHeads], write strength logits
	Alpha        *nn.QuantLinear // [dim] -> [ValueHeads], decay logits
	BetaAlpha    *nn.QuantLinear // [dim] -> [beta | alpha], used when Beta and Alpha are packed
	BetaAlphaF32 *tensor.Tensor  // [dim, 2*ValueHeads], float32 beta and alpha in column order
	Out          *nn.QuantLinear // [ValueHeads*StateDim] -> [dim]
	Conv         []float32       // [convDim, ConvKernel], oldest tap first
	DtBias       []float32       // [ValueHeads]
	A            []float32       // [ValueHeads], stored as -exp(A_log)
	Norm         []float32       // [StateDim] gain of the gated output norm
}

// Qwen35DecodeState holds the per-sequence decode state: a growing K/V cache
// for attention layers and a fixed conv window plus delta-rule state matrix
// for recurrent layers.
type Qwen35DecodeState struct {
	pos  int
	k, v [][]float32 // per layer, [pos, KVHeads*HeadDim]
	conv [][]float32 // per layer, [ConvKernel-1, convDim]
	ssm  [][]float32 // per layer, separate storage for each recurrent head
	work qwen35Workspace
}

// Single-row fallback must remain available when a strict tile rejects
// an activation. Each live projection owns both destinations independently.
type qwen35ProjectionWorkspace struct {
	single nn.QuantProjectionWorkspace
	batch  *nn.QuantProjectionWorkspace
}

type qwen35Workspace struct {
	input, norm, mix, conv, scores, expertRows      []float32
	attention                                       [3]qwen35ProjectionWorkspace
	delta                                           [4]qwen35ProjectionWorkspace
	attentionGroup, deltaInputGroup, deltaGateGroup nn.QuantProjectionWorkspace
	mixerOutput, ffn, logits                        qwen35ProjectionWorkspace
	rotaryRates                                     []float64
	rotaryAngles                                    []qwen35Angle
	rotaryDim                                       int
	rotaryBase                                      float64
}

func qwen35Scratch(data *[]float32, n int) []float32 {
	if cap(*data) < n {
		*data = make([]float32, n)
	}
	*data = (*data)[:n]
	return *data
}

// Len reports how many tokens the state has consumed.
func (st *Qwen35DecodeState) Len() int { return st.pos }

// NewDecodeState returns an empty decode state for m.
func (m *QuantQwen35) NewDecodeState() *Qwen35DecodeState {
	return m.newDecodeState(0)
}

// Reserve the known prompt and at most one more tile. Early stops and
// unbounded generation budgets should not force a full output allocation.
func qwen35CacheRows(prompt, maxNew int) int {
	return prompt + min(qwen35PrefillRows, max(1, maxNew)-1)
}

func (m *QuantQwen35) newDecodeState(cacheRows int) *Qwen35DecodeState {
	c := m.Config
	st := &Qwen35DecodeState{
		k: make([][]float32, c.Layers), v: make([][]float32, c.Layers),
		conv: make([][]float32, c.Layers), ssm: make([][]float32, c.Layers),
	}
	for l, rec := range c.Recurrent {
		if rec {
			st.conv[l] = make([]float32, (c.ConvKernel-1)*c.convDim())
			st.ssm[l] = make([]float32, c.ValueHeads*c.StateDim*c.StateDim)
		} else if cacheRows > 0 {
			size := cacheRows * c.KVHeads * c.HeadDim
			st.k[l] = make([]float32, 0, size)
			st.v[l] = make([]float32, 0, size)
		}
	}
	return st
}

// Use complete four-input tiles before paying for weight expansion.
// Preserve single-row dispatch for small tails and custom backends.
func qwen35CPURows(ctx *backend.Context, x *tensor.Tensor) bool {
	if ctx == nil || ctx.Backend == nil || ctx.Backend.Name() != backend.CPU ||
		ctx.Recorder != nil || ctx.HasOpBackendOverrides() ||
		x.Shape()[0] < 4 || x.Shape()[0] > qwen35PrefillRows {
		return false
	}
	cpu, ok := backend.Get(backend.CPU)
	return ok && cpu == ctx.Backend
}

// Keep the single-row paired gate arithmetic. Eight-column alignment
// ensures that the activation kernel has no cross-row SIMD tails.
func qwen35CPUFFN(ctx *backend.Context, x *tensor.Tensor, s *nn.QuantSwiGLU) ([]float32, bool) {
	if !qwen35CPURows(ctx, x) || s.Gate.QT != gguf.Q4_K || s.Up.QT != gguf.Q4_K ||
		s.Gate.Out != s.Up.Out || s.Gate.Out%8 != 0 {
		return nil, false
	}
	switch s.Down.QT {
	case gguf.Q4_K, gguf.Q5_K, gguf.Q6_K:
	default:
		return nil, false
	}
	f, ok := ctx.Backend.(backend.SwiGLUF32ChunkFuser)
	if !ok {
		return nil, false
	}
	project := func(x *tensor.Tensor, w *nn.QuantLinear) (*tensor.Tensor, bool) {
		return gguf.QMatMulDecodeRows(x, w.Weight, w.QT, w.Out, w.In)
	}
	g, ok := project(x, s.Gate)
	if !ok {
		return nil, false
	}
	u, ok := project(x, s.Up)
	if !ok {
		return nil, false
	}
	f.FuseSwiGLUF32Chunk(qwen35ProjectionData(g), qwen35ProjectionData(u))
	out, ok := project(g, s.Down)
	if !ok {
		return nil, false
	}
	return qwen35ProjectionData(out), true
}

func qwen35Project(ctx *backend.Context, work *qwen35ProjectionWorkspace, w *nn.QuantLinear, x *tensor.Tensor) ([]float32, error) {
	if qwen35CPURows(ctx, x) {
		if out, ok := gguf.QMatMulDecodeRows(x, w.Weight, w.QT, w.Out, w.In); ok {
			return qwen35ProjectionData(out), nil
		}
	}
	return qwen35ProjectRows(ctx, work, x, w.Out, func(row *tensor.Tensor, scratch *nn.QuantProjectionWorkspace) (*tensor.Tensor, error) {
		return scratch.Project(ctx, w, row)
	})
}

// Batch only projections whose native kernel preserves the one-row
// arithmetic. A small rounding change before Q8_K activation quantization
// can alter later recurrent updates over an entire prompt.
func qwen35ProjectRows(ctx *backend.Context, work *qwen35ProjectionWorkspace, x *tensor.Tensor, width int,
	project func(*tensor.Tensor, *nn.QuantProjectionWorkspace) (*tensor.Tensor, error)) ([]float32, error) {
	rows := x.Shape()[0]
	var single *nn.QuantProjectionWorkspace
	if work != nil {
		single = &work.single
	}
	if rows == 1 || canReuseQuantBuffers(ctx) {
		scratch := single
		if rows > 1 {
			if work == nil {
				work = new(qwen35ProjectionWorkspace)
			}
			if work.batch == nil {
				work.batch = nn.NewStrictBatchProjectionWorkspace()
			}
			scratch = work.batch
		}
		y, err := project(x, scratch)
		if err == nil {
			return qwen35ProjectionData(y), nil
		}
		if rows == 1 || !errors.Is(err, backend.ErrQuantUnsupported) {
			return nil, err
		}
	}
	out := make([]float32, rows*width)
	cols := x.Shape()[1]
	var input []float32
	if canReuseQuantBuffers(ctx) && x.IsContiguous() && x.Dtype() == tensor.F32 && x.Device().Kind() == tensor.KindCPU {
		input = x.Storage().F32()[x.Offset():][:rows*cols]
	}
	for i := range rows {
		var row *tensor.Tensor
		if input != nil {
			// The CPU projection consumes its input synchronously. A zero-offset
			// wrapper avoids copying an otherwise contiguous sliced row.
			lo, hi := i*cols, (i+1)*cols
			row = tensor.WrapFloat32(tensor.Shape{1, cols}, input[lo:hi:hi])
		} else {
			var err error
			row, err = x.Slice(0, i, i+1)
			if err != nil {
				return nil, err
			}
		}
		y, err := project(row, single)
		if err != nil {
			return nil, err
		}
		copy(out[i*width:(i+1)*width], qwen35ProjectionData(y))
	}
	return out, nil
}

func qwen35ProjectionData(t *tensor.Tensor) []float32 {
	t = t.Contiguous()
	return t.Storage().F32()[t.Offset():][:t.Numel()]
}

// rmsNormInto writes x/rms(x)·g to dst; dst may alias x.
func rmsNormInto(dst, x, g []float32, eps float32) {
	var ss float32
	for _, v := range x {
		ss += v * v
	}
	s := float32(1 / math.Sqrt(float64(ss/float32(len(x))+eps)))
	for i, v := range x {
		dst[i] = v * s * g[i]
	}
}

// rmsNormUnitInto normalizes without a learned per-feature gain.
func rmsNormUnitInto(dst, src []float32, epsilon float32) {
	var sum float32
	for _, v := range src {
		sum += v * v
	}
	scale := float32(1 / math.Sqrt(float64(sum/float32(len(src))+epsilon)))
	for i, v := range src {
		dst[i] = v * scale
	}
}

func sigmoid32(x float32) float32 { return float32(1 / (1 + math.Exp(-float64(x)))) }
func silu32(x float32) float32    { return x * sigmoid32(x) }

func softplus32(x float32) float32 {
	if x > 20 {
		return x
	}
	return float32(math.Log1p(math.Exp(float64(x))))
}

// DecodeStep consumes token and returns the next-token logits in independent storage.
func (m *QuantQwen35) DecodeStep(ctx *backend.Context, st *Qwen35DecodeState, token int) ([]float32, error) {
	return m.decodeRows(ctx, st, []int{token}, true, nil)
}

func (m *QuantQwen35) decodeRows(ctx *backend.Context, st *Qwen35DecodeState, tokens []int, wantLogits bool, logitsWork *qwen35ProjectionWorkspace) ([]float32, error) {
	x, err := m.embedRows(st, tokens)
	if err != nil {
		return nil, err
	}
	outputRows := 0
	if wantLogits {
		// The projections are row-wise or strict batches with the same
		// single-row arithmetic. Only the last row feeds the sampler.
		outputRows = 1
	}
	if err := m.forwardRows(ctx, st, x, outputRows, nil); err != nil {
		return nil, err
	}
	if !wantLogits {
		return nil, nil
	}
	return m.projectLogits(ctx, st, x[len(x)-m.Config.Dim:], logitsWork)
}

func (m *QuantQwen35) embedRows(st *Qwen35DecodeState, tokens []int) ([]float32, error) {
	c := m.Config
	if len(st.ssm) != c.Layers {
		return nil, fmt.Errorf("nlp: qwen35 decode state has %d layers, model has %d", len(st.ssm), c.Layers)
	}
	for _, token := range tokens {
		if token < 0 || token >= c.Vocab {
			return nil, fmt.Errorf("nlp: token %d outside vocab %d", token, c.Vocab)
		}
	}
	x := qwen35Scratch(&st.work.input, len(tokens)*c.Dim)
	return x, m.TokEmb.GatherRowsF32(x, tokens)
}

// forwardRows advances the cache for every input row. Only the final
// outputRows are consumed after the last layer.
func (m *QuantQwen35) forwardRows(ctx *backend.Context, st *Qwen35DecodeState, x []float32, outputRows int, checkpoint *Qwen35DecodeState) error {
	c, work := m.Config, &st.work
	rows := len(x) / c.Dim
	h := qwen35Scratch(&work.norm, rows*c.Dim)
	input := tensor.WrapFloat32(tensor.Shape{rows, c.Dim}, h)
	var angles []qwen35Angle
	for l, layer := range m.Layers {
		for i := 0; i < len(x); i += c.Dim {
			rmsNormInto(h[i:i+c.Dim], x[i:i+c.Dim], layer.AttnNorm, c.Eps)
		}
		firstOutput := 0
		if l == len(m.Layers)-1 && (outputRows == 0 || layer.MoE == nil) {
			firstOutput = rows - outputRows
		}
		var (
			mix []float32
			err error
		)
		if layer.Attn != nil {
			if angles == nil && c.RopeDim > 0 {
				angles = work.anglesForRows(st.pos, rows, c.RopeDim, c.RopeBase)
			}
			mix, err = m.attentionRows(ctx, st, l, layer.Attn, input, angles, firstOutput, nil)
		} else {
			mix, err = m.deltaNetRows(ctx, st, l, layer.DeltaNet, input, checkpoint)
			if err == nil {
				mix = mix[firstOutput*c.Dim:]
			}
		}
		if err != nil {
			return fmt.Errorf("nlp: qwen35 layer %d: %w", l, err)
		}
		if firstOutput == rows {
			break // the final mixer has already advanced the cache
		}
		if firstOutput > 0 {
			start := firstOutput * c.Dim
			x, h = x[start:], h[start:]
			input = tensor.WrapFloat32(tensor.Shape{outputRows, c.Dim}, h)
		}
		for i, v := range mix {
			x[i] += v
		}
		for i := 0; i < len(x); i += c.Dim {
			rmsNormInto(h[i:i+c.Dim], x[i:i+c.Dim], layer.PostNorm, c.Eps)
		}
		var ff []float32
		switch {
		case layer.MoE == nil:
			if y, ok := qwen35CPUFFN(ctx, input, layer.FFN); ok {
				ff = y
				break
			}
			ff, err = qwen35ProjectRows(ctx, &work.ffn, input, c.Dim, func(row *tensor.Tensor, scratch *nn.QuantProjectionWorkspace) (*tensor.Tensor, error) {
				return layer.FFN.ForwardWithWorkspace(ctx, row, scratch)
			})
		case checkpoint != nil:
			// Batched expert routing may group arithmetic across tokens.
			// Verify with the same per-token expert arithmetic as DecodeStep.
			ff = qwen35Scratch(&work.expertRows, len(x))
			for row := range rows {
				span := row * c.Dim
				routed, e := layer.MoE.Forward(ctx, tensor.WrapFloat32(tensor.Shape{1, c.Dim}, h[span:span+c.Dim]))
				if e != nil {
					err = e
					break
				}
				copy(ff[span:], qwen35ProjectionData(routed))
			}
		default:
			var routed *tensor.Tensor
			routed, err = layer.MoE.Forward(ctx, input)
			if err == nil {
				ff = qwen35ProjectionData(routed)
			}
		}
		if err != nil {
			return fmt.Errorf("nlp: qwen35 layer %d ffn: %w", l, err)
		}
		for i, v := range ff {
			x[i] += v
		}
	}
	st.pos += rows
	return nil
}

func (m *QuantQwen35) projectLogits(ctx *backend.Context, st *Qwen35DecodeState, x []float32, work *qwen35ProjectionWorkspace) ([]float32, error) {
	c := m.Config
	h := qwen35Scratch(&st.work.norm, len(x))
	for i := 0; i < len(x); i += c.Dim {
		rmsNormInto(h[i:i+c.Dim], x[i:i+c.Dim], m.Norm, c.Eps)
	}
	return qwen35Project(ctx, work, m.Out, tensor.WrapFloat32(tensor.Shape{len(x) / c.Dim, c.Dim}, h))
}

// attentionRows appends the keys and values of all rows and returns the output
// of the rows from firstQuery on. A query attends to its own and all earlier
// positions, except those whose scores a non-nil hide sets to negative
// infinity for row.
func (m *QuantQwen35) attentionRows(ctx *backend.Context, st *Qwen35DecodeState, l int, a *QuantQwen35Attention, h *tensor.Tensor, angles []qwen35Angle, firstQuery int, hide func(row int, scores []float32)) ([]float32, error) {
	c, work := m.Config, &st.work
	rows, hd := h.Shape()[0], c.HeadDim
	qw, kvw := c.Heads*hd, c.KVHeads*hd
	var qg, k, v []float32
	var err error
	if rows == 1 && firstQuery == 0 {
		grouped, used, err := work.attentionGroup.TryGroup(ctx, h, a.Wq, a.Wk, a.Wv)
		if err != nil {
			return nil, err
		}
		if used {
			qg, k, v = qwen35ProjectionData(grouped[0]), qwen35ProjectionData(grouped[1]), qwen35ProjectionData(grouped[2])
		}
	}
	queries := rows - firstQuery
	if k == nil {
		if queries > 0 {
			queryInput := h
			if firstQuery > 0 {
				queryInput = tensor.WrapFloat32(tensor.Shape{queries, c.Dim},
					h.Storage().F32()[h.Offset()+firstQuery*c.Dim:][:queries*c.Dim])
			}
			if qg, err = qwen35Project(ctx, &work.attention[0], a.Wq, queryInput); err != nil {
				return nil, err
			}
		}
		if k, err = qwen35Project(ctx, &work.attention[1], a.Wk, h); err != nil {
			return nil, err
		}
		if v, err = qwen35Project(ctx, &work.attention[2], a.Wv, h); err != nil {
			return nil, err
		}
	}
	half := c.RopeDim / 2
	for row := range rows {
		rotation := angles[row*half:][:half]
		key := k[row*kvw : (row+1)*kvw]
		for i := range c.KVHeads {
			head := key[i*hd : (i+1)*hd]
			rmsNormInto(head, head, a.KNorm, c.Eps)
			rotateQwen35Head(head, rotation)
		}
	}
	st.k[l] = append(st.k[l], k...)
	st.v[l] = append(st.v[l], v...)

	if queries == 0 {
		return nil, nil
	}
	out := qwen35Scratch(&work.mix, queries*qw)
	clear(out)
	group := c.Heads / c.KVHeads
	scale := float32(1 / math.Sqrt(float64(hd)))
	visible := st.pos + rows
	// Workers own complete query rows in prefill and disjoint heads in
	// single-token decode. Each worker uses private score scratch.
	workItems := int64(qw) * (int64(queries)*int64(st.pos+firstQuery) + int64(queries)*int64(queries+1)/2)
	jobs := queries
	if queries == 1 {
		jobs = c.Heads
	}
	workers := min(jobs, parallel.Workers(), runtime.GOMAXPROCS(0), max(1, int(workItems>>15)))
	// The visible prefix grows by one on every decode step. Grow capacity
	// geometrically and discard the previous scores.
	work.scores = slices.Grow(work.scores[:0], workers*visible)[:workers*visible]
	scratch := work.scores
	attendHeads := func(row, first, last int, scores []float32) {
		pos := st.pos + firstQuery + row
		rotation := angles[(firstQuery+row)*half:][:half]
		for i := first; i < last; i++ {
			kh := i / group
			band := qg[row*2*qw+2*i*hd:][:2*hd]
			qi, gate := band[:hd], band[hd:]
			rmsNormInto(qi, qi, a.QNorm, c.Eps)
			rotateQwen35Head(qi, rotation)
			weights := scores[:pos+1]
			qwen35AttentionScores(weights, qi, st.k[l][kh*hd:], kvw, scale)
			if hide != nil {
				hide(firstQuery+row, weights)
			}
			peak := float32(math.Inf(-1))
			for _, score := range weights {
				peak = max(peak, score)
			}
			sum := qwen35AttentionExp(weights, peak)
			oi := out[row*qw+i*hd:][:hd]
			qwen35AttentionValues(oi, st.v[l][kh*hd:], weights, kvw, sum)
			qwen35ApplyAttentionGate(oi, gate)
		}
	}
	attend := func(lo, hi int) {
		for worker := lo; worker < hi; worker++ {
			scores := scratch[worker*visible:][:visible]
			if queries == 1 {
				attendHeads(0, worker*jobs/workers, (worker+1)*jobs/workers, scores)
				continue
			}
			for row := worker * jobs / workers; row < (worker+1)*jobs/workers; row++ {
				attendHeads(row, 0, c.Heads, scores)
			}
		}
	}
	if workers == 1 {
		attend(0, 1)
	} else if queries != 1 || !runQwen35DecodeHeads(ctx, workers, visible >= 128, attend) {
		parallel.Rows(workers, attend)
	}
	return qwen35Project(ctx, &work.mixerOutput, a.Wo, tensor.WrapFloat32(tensor.Shape{queries, qw}, out))
}

type qwen35Angle struct{ sin, cos float64 }

// Text-only M-RoPE positions are identical across sections and heads. Compute
// each rotation once for the token row and share it across attention layers.
func (work *qwen35Workspace) anglesForRows(pos, rows, dims int, base float64) []qwen35Angle {
	half := dims / 2
	if work.rotaryDim != dims || work.rotaryBase != base {
		work.rotaryDim, work.rotaryBase = dims, base
		work.rotaryRates = slices.Grow(work.rotaryRates[:0], half)[:half]
		for i := range work.rotaryRates {
			work.rotaryRates[i] = math.Pow(base, -2*float64(i)/float64(dims))
		}
	}
	work.rotaryAngles = slices.Grow(work.rotaryAngles[:0], rows*half)[:rows*half]
	for row := range rows {
		for i, rate := range work.rotaryRates {
			sin, cos := math.Sincos(float64(pos+row) * rate)
			work.rotaryAngles[row*half+i] = qwen35Angle{sin, cos}
		}
	}
	return work.rotaryAngles
}

// NeoX order pairs channel i with i+half in the rotary prefix of each head.
func rotateQwen35Head(head []float32, angles []qwen35Angle) {
	half := len(angles)
	for i, angle := range angles {
		a, b := float64(head[i]), float64(head[i+half])
		head[i] = float32(a*angle.cos - b*angle.sin)
		head[i+half] = float32(a*angle.sin + b*angle.cos)
	}
}

func (m *QuantQwen35) deltaNetRows(ctx *backend.Context, st *Qwen35DecodeState, l int, d *QuantQwen35DeltaNet, h *tensor.Tensor, checkpoint *Qwen35DecodeState) ([]float32, error) {
	c, work := m.Config, &st.work
	rows, cd, vd := h.Shape()[0], c.convDim(), c.valueDim()
	input, err := qwen35ProjectPair(ctx, &work.deltaInputGroup, work.delta[:2], d.QKV, d.Gate, d.QKVGate, h, cd, vd)
	if err != nil {
		return nil, err
	}
	var gates qwen35Pair
	if d.BetaAlphaF32 != nil {
		y, err := exec1(ctx, backend.OpMatMul, nil, h, d.BetaAlphaF32)
		if err != nil {
			return nil, err
		}
		gates = qwen35PackedPair(qwen35ProjectionData(y), c.ValueHeads, c.ValueHeads)
	} else {
		gates, err = qwen35ProjectPair(ctx, &work.deltaGateGroup, work.delta[2:], d.Beta, d.Alpha, d.BetaAlpha, h, c.ValueHeads, c.ValueHeads)
		if err != nil {
			return nil, err
		}
	}

	out := d.updateHeads(ctx, c, st, l, input, gates, rows, checkpoint)
	return qwen35Project(ctx, &work.mixerOutput, d.Out, tensor.WrapFloat32(tensor.Shape{rows, vd}, out))
}

func (d *QuantQwen35DeltaNet) updateHeads(ctx *backend.Context, c Qwen35Config, st *Qwen35DecodeState, l int,
	input, gates qwen35Pair, rows int, checkpoint *Qwen35DecodeState) []float32 {
	cd, vd, kw := c.convDim(), c.valueDim(), c.ConvKernel
	out := qwen35Scratch(&st.work.mix, rows*vd)
	convolved := qwen35Scratch(&st.work.conv, rows*cd)
	window, ssm := st.conv[l], st.ssm[l]
	var savedWindow, savedState []float32
	if checkpoint != nil {
		savedWindow, savedState = checkpoint.conv[l], checkpoint.ssm[l]
	}
	sd, kd := c.StateDim, c.keyDim()
	scale := float32(1 / math.Sqrt(float64(sd)))
	convolve := func(first, last int) {
		qwen35ConvolveRange(input, d.Conv, window, convolved, savedWindow, cd, kw, first*sd, last*sd)
	}
	prepare := func(lo, hi int) {
		convolve(lo, hi)
		convolve(c.KeyHeads+lo, c.KeyHeads+hi)
		for token := range rows {
			mixed := convolved[token*cd:][:cd]
			for hk := lo; hk < hi; hk++ {
				l2NormInPlace(mixed[hk*sd:][:sd], c.Eps)
				l2NormInPlace(mixed[kd+hk*sd:][:sd], c.Eps)
			}
		}
	}
	update := func(lo, hi int) {
		convolve(2*c.KeyHeads+lo, 2*c.KeyHeads+hi)
		for hv := lo; hv < hi; hv++ {
			hk := hv % c.KeyHeads
			state := ssm[hv*sd*sd:][:sd*sd]
			for token := range rows {
				mixed := convolved[token*cd : (token+1)*cd]
				qh, kh, vh := mixed[hk*sd:][:sd], mixed[kd+hk*sd:][:sd], mixed[2*kd+hv*sd:][:sd]
				beta, alpha := gates.row(token)
				_, z := input.row(token)
				b := sigmoid32(beta[hv])
				decay := float32(math.Exp(float64(softplus32(alpha[hv]+d.DtBias[hv]) * d.A[hv])))
				oh := out[token*vd+hv*sd:][:sd]
				qwen35DeltaHead(state, oh, qh, kh, vh, decay, b, scale)
				if savedState != nil && token == 0 {
					copy(savedState[hv*sd*sd:][:sd*sd], state)
				}
				rmsNormInto(oh, oh, d.Norm, c.Eps)
				if c.SigmoidGate {
					qwen35ApplyAttentionGate(oh, z[hv*sd:][:sd])
				} else {
					qwen35ApplyGate(oh, z[hv*sd:][:sd])
				}
			}
		}
	}
	// Keep value heads parallel when they all share one query/key pair.
	if rows*vd*sd < 256*1024 {
		prepare(0, c.KeyHeads)
		update(0, c.ValueHeads)
	} else if c.KeyHeads == 1 {
		prepare(0, 1)
		parallel.Rows(c.ValueHeads, update)
	} else {
		// Each worker owns a range of query/key pairs and every value
		// head that broadcasts from them. No intermediate barrier is needed.
		run := func(lo, hi int) {
			prepare(lo, hi)
			for base := 0; base+lo < c.ValueHeads; base += c.KeyHeads {
				update(base+lo, min(base+hi, c.ValueHeads))
			}
		}
		if rows != 1 || !runQwen35DecodeHeads(ctx, c.KeyHeads, false, run) {
			parallel.Rows(c.KeyHeads, run)
		}
	}
	return out
}

// Single-token updates can borrow the projection workers. Long attention
// windows can use both performance clusters.
// Prompt batches run faster on the Go pool.
func runQwen35DecodeHeads(ctx *backend.Context, heads int, wide bool, update func(int, int)) bool {
	if !canReuseQuantBuffers(ctx) {
		return false
	}
	team, ok := ctx.Backend.(interface {
		RunDecodeRows(int, bool, func(int, int)) bool
	})
	return ok && team.RunDecodeRows(heads, wide, update)
}

// Keep the float32 sum in token order, including across a scalar tail.
func qwen35AttentionExp(scores []float32, peak float32) float32 {
	start := 0
	if len(scores) >= 256 {
		start = cpuactivation.ShiftedExpPrefix(scores, peak)
	}
	var sum float32
	for _, v := range scores[:start] {
		sum += v
	}
	for i := start; i < len(scores); i++ {
		scores[i] = float32(math.Exp(float64(scores[i] - peak)))
		sum += scores[i]
	}
	return sum
}

func qwen35ApplyAttentionGate(out, gate []float32) {
	for i := cpuactivation.MultiplySigmoidPrefix(out, gate); i < len(out); i++ {
		out[i] *= sigmoid32(gate[i])
	}
}

func qwen35ApplyGate(out, gate []float32) {
	for j := cpuactivation.MultiplySiLUPrefix(out, gate); j < len(out); j++ {
		out[j] *= silu32(gate[j])
	}
}

// qwen35ConvolveRange advances a disjoint channel range in token order.
func qwen35ConvolveRange(input qwen35Pair, weights, window, out, savedWindow []float32, width, taps, first, last int) {
	rows := len(out) / width
	for row := range rows {
		qkv, _ := input.row(row)
		mixed := out[row*width : (row+1)*width]
		start := first
		if taps == 4 {
			start += cpuactivation.Conv4SiLUPrefix(mixed, qkv, weights, window, width, first, last)
		}
		for ch := start; ch < last; ch++ {
			w := weights[ch*taps:][:taps]
			s := w[taps-1] * qkv[ch]
			for tap := range taps - 1 {
				s += w[tap] * window[tap*width+ch]
			}
			mixed[ch] = silu32(s)
		}
		for tap := range taps - 2 {
			dst, src := tap*width, (tap+1)*width
			copy(window[dst+first:dst+last], window[src+first:src+last])
		}
		lastTap := (taps - 2) * width
		copy(window[lastTap+first:lastTap+last], qkv[first:last])
		if savedWindow != nil && row == 0 {
			for tap := range taps - 1 {
				base := tap * width
				copy(savedWindow[base+first:base+last], window[base+first:base+last])
			}
		}
	}
}

// A packed projection puts both bands in each row. Split projections
// instead write the bands into two independent matrices.
type qwen35Pair struct {
	left, right             []float32
	leftWidth, rightWidth   int
	leftStride, rightStride int
}

func (p qwen35Pair) row(i int) ([]float32, []float32) {
	return p.left[i*p.leftStride:][:p.leftWidth], p.right[i*p.rightStride:][:p.rightWidth]
}

func qwen35PackedPair(y []float32, left, right int) qwen35Pair {
	stride := left + right
	return qwen35Pair{left: y, right: y[left:], leftWidth: left, rightWidth: right, leftStride: stride, rightStride: stride}
}

func qwen35ProjectPair(ctx *backend.Context, group *nn.QuantProjectionWorkspace, work []qwen35ProjectionWorkspace,
	a, b, packed *nn.QuantLinear, x *tensor.Tensor, leftWidth, rightWidth int) (qwen35Pair, error) {
	pair := qwen35Pair{leftWidth: leftWidth, rightWidth: rightWidth, leftStride: leftWidth, rightStride: rightWidth}
	if packed != nil {
		y, err := qwen35Project(ctx, &work[0], packed, x)
		if err != nil {
			return pair, err
		}
		return qwen35PackedPair(y, leftWidth, rightWidth), nil
	}
	if x.Shape()[0] == 1 {
		y, used, err := group.TryGroup(ctx, x, a, b)
		if err != nil {
			return pair, err
		}
		if used {
			pair.left, pair.right = qwen35ProjectionData(y[0]), qwen35ProjectionData(y[1])
			return pair, nil
		}
	}
	var err error
	pair.left, err = qwen35Project(ctx, &work[0], a, x)
	if err != nil {
		return pair, err
	}
	pair.right, err = qwen35Project(ctx, &work[1], b, x)
	return pair, err
}

// l2NormInPlace scales x to unit L2 norm: x/sqrt(Σx²+eps), as llama.cpp's
// build_gdn_l2_norm does.
func l2NormInPlace(x []float32, eps float32) {
	var ss float32
	for _, v := range x {
		ss += v * v
	}
	s := float32(1 / math.Sqrt(float64(ss+eps)))
	for i := range x {
		x[i] *= s
	}
}

const qwen35PrefillRows = 32

// Generate decodes up to maxNew tokens after prompt and returns prompt plus
// the generated tokens.
func (m *QuantQwen35) Generate(prompt []int, maxNew int, s TokenSampler, opts ...GenerateOption) ([]int, error) {
	gc := generation.Resolve(opts)
	if len(prompt) == 0 {
		return nil, fmt.Errorf("nlp: Generate needs a non-empty prompt")
	}
	ctx := NewQuantProjectionContext(m.Out)
	if gc.MTP && maxNew > 1 {
		if m.mtpErr != nil {
			return nil, m.mtpErr
		}
		if m.mtp != nil {
			return m.generateMTP(ctx, prompt, maxNew, s, gc)
		}
	}
	st := m.newDecodeState(qwen35CacheRows(len(prompt), maxNew))
	out := append([]int(nil), prompt...)
	// Size the batch for the CPU's quantized projection tiles. Only the
	// last prompt row needs the vocabulary projection.
	var logits []float32
	for start := 0; start < len(prompt); {
		end := min(start+qwen35PrefillRows, len(prompt))
		var err error
		logits, err = m.decodeRows(ctx, st, prompt[start:end], end == len(prompt), &st.work.logits)
		if err != nil {
			return nil, err
		}
		start = end
	}
	for i := range maxNew {
		next := sampleToken(s, tensor.WrapFloat32(tensor.Shape{1, len(logits)}, logits), out)
		out = append(out, next)
		if gc.Stop(next, s) || i == maxNew-1 {
			break
		}
		l, err := m.decodeRows(ctx, st, []int{next}, true, &st.work.logits)
		if err != nil {
			return nil, err
		}
		logits = l
	}
	return out, nil
}

// NewQuantProjectionContext returns a context for decoding with quantized
// projections of w's format. Single-row K-quant projections run on the host
// engine when one is registered.
func NewQuantProjectionContext(w *nn.QuantLinear) *backend.Context {
	ctx := backend.NewContext()
	switch ctx.Backend.Name() {
	case backend.CPU, backend.Metal:
		if w != nil && groupedQKVQuant(w.QT) {
			if b, ok := backend.Get(backend.CPUQ8K); ok {
				return ctx.WithBackend(b)
			}
		}
	}
	return ctx
}

// Close releases backend-resident weight copies.
func (m *QuantQwen35) Close() error { return m.closeWeights(true) }

func (m *QuantQwen35) closeWeights(closeHead bool) error {
	var first error
	note := func(w interface{ Close() error }) {
		if err := w.Close(); err != nil && first == nil {
			first = err
		}
	}
	for _, l := range m.Layers {
		if a := l.Attn; a != nil {
			for _, w := range []*nn.QuantLinear{a.Wq, a.Wk, a.Wv, a.Wo} {
				note(w)
			}
		}
		if d := l.DeltaNet; d != nil {
			for _, w := range []*nn.QuantLinear{d.QKV, d.Gate, d.QKVGate, d.Beta, d.Alpha, d.BetaAlpha, d.Out} {
				if w != nil {
					note(w)
				}
			}
		}
		if l.MoE != nil {
			note(l.MoE)
		} else {
			note(l.FFN)
		}
	}
	if draft := m.mtp; draft != nil {
		note(draft.Merge)
		if err := draft.Decoder.closeWeights(draft.Decoder.Out != m.Out); err != nil && first == nil {
			first = err
		}
	}
	if closeHead {
		note(m.Out)
	}
	return first
}
