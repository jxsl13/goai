package nlp

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

const (
	deepSeekV4SparseRatio = 4   // positions per block of compressed sparse attention
	deepSeekV4HeavyRatio  = 128 // positions per block of heavily compressed attention
)

// DeepSeekV4Config is the geometry of a DeepSeek-V4 decoder (llama.cpp
// architecture "deepseek4").
type DeepSeekV4Config struct {
	Vocab  int     // number of tokens
	Dim    int     // channels per residual stream
	Layers int     // decoder blocks, without draft layers
	Eps    float32 // added to the mean square in every RMSNorm

	// Attention uses one key per position for all heads and reads the same
	// vector as its value. RopeDim channels at the end of each head rotate.
	Heads, HeadDim, RopeDim  int
	QueryRank                int // width of the low-rank query projection
	OutputGroups, OutputRank int // the output projection has one low-rank factor per group of heads
	Window                   int // preceding positions that a query reads uncompressed, including its own

	// Ratios holds the positions per compressed block of each layer: 4 for
	// compressed sparse attention, 128 for heavily compressed attention, and 0
	// for a layer that reads its window only.
	Ratios []int
	// Sparse layers score their blocks with a small indexer and read the best
	// IndexBlocks of them. Heavily compressed layers read all blocks.
	IndexHeads, IndexDim, IndexBlocks int

	RopeBase     float64           // rotary base of layers without blocks
	CompressRope backend.RoPEAttrs // rotary settings of layers with blocks

	Streams       int     // parallel residual streams of Dim channels
	SinkhornSteps int     // normalization rounds of the matrix that mixes the streams
	StreamEps     float32 // keeps the mixing weights positive

	Experts                  int       // routed experts per layer
	TopK                     int       // routed experts that a token uses
	Hidden                   int       // width of a routed expert
	SharedHidden             int       // width of the shared expert
	HashLayers               int       // first layers, whose experts depend on the token only
	NormalizeExperts         bool      // whether the weights of the selected experts add up to ExpertScale
	ExpertScale              float32   // factor on the routed output
	ExpertClamp, SharedClamp []float32 // per layer, limit of the gate and up activations, 0 for none
}

// QuantDeepSeekV4 is a DeepSeek-V4 decoder whose projections stay in their
// GGUF encoding. Load it with [QuantDeepSeekV4FromGGUF]. The CPU reference
// supports [QuantDeepSeekV4.MapExperts] and [QuantDeepSeekV4.MapAttention].
// Draft layers are ignored.
type QuantDeepSeekV4 struct {
	Config      DeepSeekV4Config           // model geometry
	TokEmb      gguf.QuantTensor           // [Vocab, Dim], rows are decoded on lookup
	Layers      []*QuantDeepSeekV4Layer    // decoder blocks
	Head        *DeepSeekV4HyperConnection // joins the streams before the output projection
	Norm        []float32                  // [Dim]
	Out         *nn.QuantLinear            // [Dim] -> [Vocab]
	banks       []backend.RoutedIQExperts
	projections []deepSeekV4Projections
	attention   sharedKVDevice
	raw         *gguf.RawFileHandle
	rates       []float64 // rotary rates of layers without blocks
	compRates   []float64 // rotary rates of layers with blocks
}

// QuantDeepSeekV4Layer is one decoder block.
type QuantDeepSeekV4Layer struct {
	AttnMix, FFNMix   *DeepSeekV4HyperConnection // inputs and outputs of the two parts
	AttnNorm, FFNNorm []float32                  // [Dim]
	Attn              *QuantDeepSeekV4Attention  // window and blocks
	MoE               *QuantDeepSeekV4MoE        // routed and shared experts
}

// DeepSeekV4HyperConnection mixes the residual streams. One projection of all
// streams yields the weights that sum them up to a block's input, the weights
// that add its output to each stream, and a nearly doubly stochastic matrix
// that mixes the streams themselves. The output head has the first part only.
type DeepSeekV4HyperConnection struct {
	Weights *nn.QuantLinear // [Streams*Dim] -> [(2+Streams)*Streams], or [Streams] in the head
	Scale   []float32       // one factor per part
	Base    []float32       // one offset per output
}

// QuantDeepSeekV4Attention holds the projections of an attention layer.
type QuantDeepSeekV4Attention struct {
	QA, QB         *nn.QuantLinear            // [Dim] -> [QueryRank] -> [Heads*HeadDim]
	QNorm          []float32                  // [QueryRank]
	KV             *nn.QuantLinear            // [Dim] -> [HeadDim]
	KVNorm         []float32                  // [HeadDim]
	Sinks          []float32                  // [Heads], scores of an additional key without a value
	OA             []*nn.QuantLinear          // per group, [Heads/OutputGroups*HeadDim] -> [OutputRank]
	OB             *nn.QuantLinear            // [OutputGroups*OutputRank] -> [Dim]
	Blocks         *QuantDeepSeekV4Compressor // nil in a layer that reads its window only
	Index          *QuantDeepSeekV4Compressor // keys of the indexer, in sparse layers
	IndexQ         *nn.QuantLinear            // [QueryRank] -> [IndexHeads*IndexDim]
	IndexHeadScale *nn.QuantLinear            // [Dim] -> [IndexHeads]
}

// QuantDeepSeekV4Compressor turns a block of positions into one key. Every
// channel is a softmax-weighted mean over the block. In sparse layers the mean
// also covers the preceding block, through the first half of the outputs.
type QuantDeepSeekV4Compressor struct {
	KV, Gate *nn.QuantLinear // [Dim] -> [width], the values and their softmax scores
	Position []float32       // [ratio, width], added to the scores
	Norm     []float32       // [width], or [width/2] if blocks overlap
}

// QuantDeepSeekV4MoE is the routed feed-forward network of a layer.
type QuantDeepSeekV4MoE struct {
	Router  *nn.QuantLinear   // [Dim] -> [Experts]
	Bias    []float32         // [Experts], added for the selection only
	Routes  []int32           // [Vocab, TopK] experts of each token, replaces the selection if set
	Experts []*nn.QuantSwiGLU // routed experts
	Shared  *nn.QuantSwiGLU   // runs for every token
}

// DeepSeekV4DecodeState is the decode state of one sequence.
type DeepSeekV4DecodeState struct {
	pos    int
	layers []deepSeekV4LayerState
}

type deepSeekV4LayerState struct {
	window        []float32 // keys of the last positions
	blocks, index deepSeekV4Blocks
}

// deepSeekV4Blocks holds one key per complete block, and the compressor output
// of the positions that a later block still needs.
type deepSeekV4Blocks struct {
	keys           []float32
	values, scores []float32
}

// Len reports how many tokens the state has consumed.
func (st *DeepSeekV4DecodeState) Len() int { return st.pos }

// CachedKeys reports how many key vectors the state holds for layer l: those
// of its window and one per complete block, without the keys of the indexer.
func (st *DeepSeekV4DecodeState) CachedKeys(m *QuantDeepSeekV4, l int) (window, blocks int) {
	return len(st.layers[l].window) / m.Config.HeadDim, len(st.layers[l].blocks.keys) / m.Config.HeadDim
}

// NewDecodeState returns an empty decode state for m.
func (m *QuantDeepSeekV4) NewDecodeState() *DeepSeekV4DecodeState {
	return &DeepSeekV4DecodeState{layers: make([]deepSeekV4LayerState, m.Config.Layers)}
}

// DecodeStep consumes token and returns the next-token logits.
func (m *QuantDeepSeekV4) DecodeStep(ctx *backend.Context, st *DeepSeekV4DecodeState, token int) ([]float32, error) {
	return m.decodeRows(ctx, st, []int{token}, true)
}

func (m *QuantDeepSeekV4) decodeRows(ctx *backend.Context, st *DeepSeekV4DecodeState, tokens []int, wantLogits bool) ([]float32, error) {
	c := m.Config
	if len(st.layers) != c.Layers {
		return nil, fmt.Errorf("nlp: deepseek4 decode state has %d layers, model has %d", len(st.layers), c.Layers)
	}
	for _, token := range tokens {
		if token < 0 || token >= c.Vocab {
			return nil, fmt.Errorf("nlp: token %d outside vocab %d", token, c.Vocab)
		}
	}
	rows, wide := len(tokens), c.Streams*c.Dim
	in := make([]float32, rows*c.Dim)
	if err := m.TokEmb.GatherRowsF32(in, tokens); err != nil {
		return nil, err
	}
	x := make([]float32, rows*wide)
	for row := range rows {
		embedding := in[row*c.Dim:][:c.Dim]
		for stream := range c.Streams {
			copy(x[row*wide+stream*c.Dim:], embedding)
		}
	}
	angles, compAngles := ropeAngles(m.rates, st.pos, rows), ropeAngles(m.compRates, st.pos, rows)
	for l, layer := range m.Layers {
		turn := angles
		if c.Ratios[l] != 0 {
			turn = compAngles
		}
		err := m.throughStreams(ctx, layer.AttnMix, layer.AttnNorm, x, func(h *tensor.Tensor) ([]float32, error) {
			// Later layers consume every row. The last layer only needs
			// queries for rows that produce logits, but caches every key.
			queries := rows
			if l == c.Layers-1 {
				queries = 0
				if wantLogits {
					queries = 1
				}
			}
			return m.attend(ctx, *st, l, h, turn, queries)
		})
		if err != nil {
			return nil, fmt.Errorf("nlp: deepseek4 layer %d attention: %w", l, err)
		}
		if l == c.Layers-1 {
			// The state is complete, and only the last row has a use.
			if !wantLogits {
				break
			}
			x, tokens = x[len(x)-wide:], tokens[rows-1:]
		}
		err = m.throughStreams(ctx, layer.FFNMix, layer.FFNNorm, x, func(h *tensor.Tensor) ([]float32, error) {
			return m.feedForward(ctx, l, h, tokens)
		})
		if err != nil {
			return nil, fmt.Errorf("nlp: deepseek4 layer %d experts: %w", l, err)
		}
	}
	st.pos += rows
	if !wantLogits {
		return nil, nil
	}
	mixes, err := m.streamWeights(ctx, m.Head, x)
	if err != nil {
		return nil, err
	}
	out := make([]float32, c.Dim)
	m.joinStreams(out, x, mixes, m.Head)
	rmsNormInto(out, out, m.Norm, c.Eps)
	return deepSeekV4HostProject(ctx, m.Out, tensor.WrapFloat32(tensor.Shape{1, c.Dim}, out))
}

// throughStreams runs a block part between its hyper-connections and updates
// the streams x. A part may return just the trailing rows that are live.
func (m *QuantDeepSeekV4) throughStreams(ctx *backend.Context, w *DeepSeekV4HyperConnection, norm, x []float32, part func(*tensor.Tensor) ([]float32, error)) error {
	c := m.Config
	n, wide := c.Streams, c.Streams*c.Dim
	rows, width := len(x)/wide, (2+n)*n
	mixes, err := m.streamWeights(ctx, w, x)
	if err != nil {
		return err
	}
	h := make([]float32, rows*c.Dim)
	parallel.Rows(rows, func(lo, hi int) {
		for row := lo; row < hi; row++ {
			dst := h[row*c.Dim:][:c.Dim]
			m.joinStreams(dst, x[row*wide:][:wide], mixes[row*width:], w)
			rmsNormInto(dst, dst, norm, c.Eps)
		}
	})
	out, err := part(tensor.WrapFloat32(tensor.Shape{rows, c.Dim}, h))
	if err != nil {
		return err
	}
	if len(out) == 0 {
		return nil
	}
	rows = len(out) / c.Dim
	x = x[len(x)-rows*wide:]
	mixes = mixes[len(mixes)-rows*width:]
	parallel.Rows(rows, func(lo, hi int) {
		old, comb := make([]float32, wide), make([]float32, n*n)
		for row := lo; row < hi; row++ {
			streams, mix := x[row*wide:][:wide], mixes[row*width:][:width]
			copy(old, streams)
			for i := range comb {
				comb[i] = mix[2*n+i]*w.Scale[2] + w.Base[2*n+i]
			}
			sinkhorn(comb, n, c.SinkhornSteps, c.StreamEps)
			for to := range n {
				post := 2 * sigmoid32(mix[n+to]*w.Scale[1]+w.Base[n+to])
				dst := streams[to*c.Dim:][:c.Dim]
				for i, v := range out[row*c.Dim:][:c.Dim] {
					dst[i] = v * post
				}
				for from := range n {
					weight := comb[from*n+to]
					for i, v := range old[from*c.Dim:][:c.Dim] {
						dst[i] += v * weight
					}
				}
			}
		}
	})
	return nil
}

// streamWeights projects the normalized streams of each row of x.
func (m *QuantDeepSeekV4) streamWeights(ctx *backend.Context, w *DeepSeekV4HyperConnection, x []float32) ([]float32, error) {
	wide := m.Config.Streams * m.Config.Dim
	normed := make([]float32, len(x))
	parallel.Rows(len(x)/wide, func(lo, hi int) {
		for row := lo; row < hi; row++ {
			rmsNormUnitInto(normed[row*wide:][:wide], x[row*wide:][:wide], m.Config.Eps)
		}
	})
	input := tensor.WrapFloat32(tensor.Shape{len(x) / wide, wide}, normed)
	// F32 GGUF projections accumulate in feature order even when batched.
	// Decode each stream-mixing weight row only once per prompt chunk.
	if w.Weights.QT == gguf.F32 && len(x) > wide && canReuseQuantBuffers(ctx) {
		y, err := w.Weights.Forward(ctx, input)
		if err != nil {
			return nil, err
		}
		return qwen35ProjectionData(y), nil
	}
	return deepSeekV4HostProject(ctx, w.Weights, input)
}

// joinStreams writes the weighted sum of the streams of one row to dst.
func (m *QuantDeepSeekV4) joinStreams(dst, streams, mix []float32, w *DeepSeekV4HyperConnection) {
	clear(dst)
	for s := range m.Config.Streams {
		weight := sigmoid32(mix[s]*w.Scale[0]+w.Base[s]) + m.Config.StreamEps
		for i, v := range streams[s*len(dst):][:len(dst)] {
			dst[i] += v * weight
		}
	}
}

// sinkhorn turns the logits a, [n, n], into a nearly doubly stochastic matrix.
// It ends with the columns, so their sums are the more accurate ones.
func sinkhorn(a []float32, n, steps int, eps float32) {
	for from := 0; from < len(a); from += n {
		row := a[from : from+n]
		peak := slices.Max(row)
		var sum float32
		for i, v := range row {
			row[i] = float32(math.Exp(float64(v - peak)))
			sum += row[i]
		}
		for i := range row {
			row[i] = row[i]/sum + eps
		}
	}
	normalize := func(first, stride int) {
		sum := eps
		for i := range n {
			sum += a[first+i*stride]
		}
		for i := range n {
			a[first+i*stride] /= sum
		}
	}
	for step := range steps {
		if step > 0 {
			for from := range n {
				normalize(from*n, 1)
			}
		}
		for to := range n {
			normalize(to, n)
		}
	}
}

type deepSeekV4Projections struct {
	qa, qb, kv, oa, ob backend.ResidentWeight
}

type groupedQ8Device interface {
	MapGroupedQ8(*gguf.RawFileHandle, string, int) (backend.ResidentWeight, error)
}

type groupedQ5KDevice interface {
	MapGroupedQ5K(*gguf.RawFileHandle, string, int) (backend.ResidentWeight, error)
}

func (p deepSeekV4Projections) close() error {
	var err error
	for _, w := range []backend.ResidentWeight{p.qa, p.qb, p.kv, p.oa, p.ob} {
		if w != nil {
			err = errors.Join(err, w.Close())
		}
	}
	return err
}

// MapAttention maps supported Q8_0 attention projections and Q5_K query
// factor A. Query factor B and the output factors use mapped weights at
// 16 or more prompt rows. Query factor A and the shared key/value
// projection use them above 32 rows. Call once before inference.
// The return value counts matrices, including each stack as one matrix.
// With at least one mapping, supported devices can also evaluate shared
// key/value attention for longer contexts during prefill and decode.
// Unsupported projections stay on the host. FP32 reduction order may
// change near-tied predictions.
func (m *QuantDeepSeekV4) MapAttention(device backend.Backend) (int, error) {
	dev, ok := device.(groupedQ8Device)
	if !ok || m.raw == nil {
		return 0, nil
	}
	if m.projections != nil {
		return 0, fmt.Errorf("nlp: deepseek4 attention already mapped")
	}
	projections := make([]deepSeekV4Projections, len(m.Layers))
	count := 0
	for l := range projections {
		p := &projections[l]
		for _, spec := range []struct {
			name   string
			groups int
			dst    *backend.ResidentWeight
		}{
			{"attn_q_a", 1, &p.qa},
			{"attn_q_b", 1, &p.qb},
			{"attn_kv", 1, &p.kv},
			{"attn_output_a", m.Config.OutputGroups, &p.oa},
			{"attn_output_b", 1, &p.ob},
		} {
			name := fmt.Sprintf("blk.%d.%s.weight", l, spec.name)
			mapWeight := dev.MapGroupedQ8
			if spec.dst == &p.qa && m.Layers[l].Attn.QA.QT == gguf.Q5_K {
				q5, ok := device.(groupedQ5KDevice)
				if !ok {
					continue
				}
				mapWeight = q5.MapGroupedQ5K
			}
			w, err := mapWeight(m.raw, name, spec.groups)
			if errors.Is(err, backend.ErrQuantUnsupported) {
				continue
			}
			if err == nil && w == nil {
				err = errors.New("missing mapped attention weight")
			}
			if err != nil {
				for _, prev := range projections[:l+1] {
					err = errors.Join(err, prev.close())
				}
				return 0, fmt.Errorf("nlp: map %s: %w", name, err)
			}
			*spec.dst = w
			count++
		}
	}
	if count > 0 && m.Config.HeadDim == 512 {
		m.attention, _ = device.(sharedKVDevice)
	}
	m.projections = projections
	return count, nil
}

func deepSeekV4Project(ctx *backend.Context, w *nn.QuantLinear, mapped backend.ResidentWeight, x *tensor.Tensor) ([]float32, error) {
	if mapped == nil {
		return deepSeekV4HostProject(ctx, w, x)
	}
	y, err := mapped.QMatMul(x)
	if err != nil {
		return nil, err
	}
	return qwen35ProjectionData(y), nil
}

type sharedKVDevice interface {
	SharedKV512(out, queries, window, blocks, sinks []float32, indices []uint32, stride int) error
}

// sharedKVTable lists the causal window followed by completed compressed
// blocks for each row. Block indices follow the entire window buffer,
// including later prompt rows that the current query cannot see.
func sharedKVTable(rows, before, position, window, ratio, stride int, picks [][]int) []uint32 {
	table := make([]uint32, rows*stride)
	for row := range rows {
		end := before + row + 1
		entries := table[row*stride:][:stride]
		count := 0
		for i := max(0, end-window); i < end; i++ {
			count++
			entries[count] = uint32(i)
		}
		if ratio != 0 {
			start := before + rows
			if picks != nil && picks[row] != nil {
				for _, i := range picks[row] {
					count++
					entries[count] = uint32(start + i)
				}
			} else {
				for i := range (position + row + 1) / ratio {
					count++
					entries[count] = uint32(start + i)
				}
			}
		}
		entries[0] = uint32(count)
	}
	return table
}

func (m *QuantDeepSeekV4) attendValues(st *DeepSeekV4DecodeState, l, before int, queries, out []float32, angles []qwen35Angle, selected func(int, int) []int) error {
	c, a, state := m.Config, m.Layers[l].Attn, &st.layers[l]
	dim, half := c.HeadDim, c.RopeDim/2
	rows := len(queries) / (c.Heads * dim)
	// A short window cannot amortize submission. Bound the copied block
	// history at 8 MiB per call and the score scratch at 4 KiB per head.
	blocks := len(state.blocks.keys) / dim
	maxBlocks := blocks
	if selected != nil {
		maxBlocks = min(maxBlocks, c.IndexBlocks)
	}
	stride := 1 + min(before+rows, c.Window) + maxBlocks
	if m.attention != nil && before+rows >= 96 && stride <= 1025 && blocks <= 4096 {
		var picks [][]int
		if selected != nil {
			// Selection rotates each index query in place. Reuse its results
			// if the device declines the operation.
			picks = make([][]int, rows)
			parallel.Rows(rows, func(lo, hi int) {
				for row := lo; row < hi; row++ {
					picks[row] = selected(row, (st.pos+row+1)/c.Ratios[l])
				}
			})
			selected = func(row, visible int) []int { return picks[row] }
		}
		table := sharedKVTable(rows, before, st.pos, c.Window, c.Ratios[l], stride, picks)
		err := m.attention.SharedKV512(out, queries, state.window, state.blocks.keys, a.Sinks, table, stride)
		if err == nil {
			parallel.Rows(rows, func(lo, hi int) {
				for row := lo; row < hi; row++ {
					for head := range c.Heads {
						rotateTail(out[(row*c.Heads+head)*dim:][:dim], angles[row*half:][:half], -1)
					}
				}
			})
			return nil
		}
		if !errors.Is(err, backend.ErrQuantUnsupported) {
			return err
		}
	}
	scale := float32(1 / math.Sqrt(float64(dim)))
	parallel.Rows(rows, func(lo, hi int) {
		var picked, scores []float32
		for row := lo; row < hi; row++ {
			end := before + row + 1
			window := state.window[max(0, end-c.Window)*dim : end*dim]
			var blocks []float32
			if a.Blocks != nil {
				visible := (st.pos + row + 1) / c.Ratios[l]
				blocks = state.blocks.keys[:visible*dim]
				if selected != nil {
					if best := selected(row, visible); best != nil {
						picked = picked[:0]
						for _, block := range best {
							picked = append(picked, blocks[block*dim:][:dim]...)
						}
						blocks = picked
					}
				}
			}
			near := len(window) / dim
			total := near + len(blocks)/dim
			scores = slices.Grow(scores[:0], total)[:total]
			for head := range c.Heads {
				q := queries[(row*c.Heads+head)*dim:][:dim]
				qwen35AttentionScores(scores[:near], q, window, dim, scale)
				qwen35AttentionScores(scores[near:], q, blocks, dim, scale)
				softmaxWithSink(scores, a.Sinks[head])
				y := out[(row*c.Heads+head)*dim:][:dim]
				qwen35AttentionValues(y, window, scores[:near], dim, 1)
				qwen35AttentionValues(y, blocks, scores[near:], dim, 1)
				// Values carry the rotation of their position. Take that of
				// the query back.
				rotateTail(y, angles[row*half:][:half], -1)
			}
		}
	})
	return nil
}

func (state *deepSeekV4LayerState) trimWindow(c DeepSeekV4Config) {
	if keep := (c.Window - 1) * c.HeadDim; len(state.window) > keep {
		state.window = append(state.window[:0], state.window[len(state.window)-keep:]...)
	}
}

// attend caches every row but only returns the trailing queryRows outputs.
// Pass st by value to advance the query position locally while sharing
// the layer caches with the caller.
func (m *QuantDeepSeekV4) attend(ctx *backend.Context, st DeepSeekV4DecodeState, l int, h *tensor.Tensor, angles []qwen35Angle, queryRows int) ([]float32, error) {
	c, a, state := m.Config, m.Layers[l].Attn, &st.layers[l]
	rows, dim, half := h.Shape()[0], c.HeadDim, c.RopeDim/2
	var mapped deepSeekV4Projections
	// Keep the host reduction on short tails. At eight rows only one
	// quarter of the Metal tile is active and the latency gain is small.
	if rows >= 16 && m.projections != nil {
		mapped = m.projections[l]
		// The narrow input projections only amortize submission beyond
		// a single 32-row tile. Keep the host reduction for short tails.
		if rows <= 32 {
			mapped.qa, mapped.kv = nil, nil
		}
	}
	keys, err := deepSeekV4Project(ctx, a.KV, mapped.kv, h)
	if err != nil {
		return nil, err
	}
	parallel.Rows(rows, func(lo, hi int) {
		for row := lo; row < hi; row++ {
			turn := angles[row*half:][:half]
			k := keys[row*dim:][:dim]
			rmsNormInto(k, k, a.KVNorm, c.Eps)
			rotateTail(k, turn, 1)
		}
	})
	before := len(state.window) / dim // cached positions before the first row
	state.window = append(state.window, keys...)
	if a.Blocks != nil {
		if err := m.compress(ctx, a.Blocks, &state.blocks, h, st.pos, c.Ratios[l]); err != nil {
			return nil, err
		}
	}
	if a.Index != nil {
		if err := m.compress(ctx, a.Index, &state.index, h, st.pos, c.Ratios[l]); err != nil {
			return nil, err
		}
	}
	if queryRows == 0 {
		state.trimWindow(c)
		return nil, nil
	}
	// Preserve the full chunk's projection dispatch and causal positions.
	if skip := rows - queryRows; skip > 0 {
		var err error
		h, err = h.Slice(0, skip, rows)
		if err != nil {
			return nil, err
		}
		angles = angles[skip*half:]
		before += skip
		st.pos += skip
		rows = queryRows
	}
	low, err := deepSeekV4Project(ctx, a.QA, mapped.qa, h)
	if err != nil {
		return nil, err
	}
	for i := 0; i < len(low); i += c.QueryRank {
		rmsNormInto(low[i:i+c.QueryRank], low[i:i+c.QueryRank], a.QNorm, c.Eps)
	}
	lowRows := tensor.WrapFloat32(tensor.Shape{rows, c.QueryRank}, low)
	queries, err := deepSeekV4Project(ctx, a.QB, mapped.qb, lowRows)
	if err != nil {
		return nil, err
	}
	parallel.Rows(rows, func(lo, hi int) {
		for row := lo; row < hi; row++ {
			turn := angles[row*half:][:half]
			for head := range c.Heads {
				q := queries[(row*c.Heads+head)*dim:][:dim]
				rmsNormUnitInto(q, q, c.Eps)
				rotateTail(q, turn, 1)
			}
		}
	})
	var selected func(row, visible int) []int
	if a.Index != nil {
		if selected, err = m.selectBlocks(ctx, &st, l, h, lowRows, angles); err != nil {
			return nil, err
		}
	}

	out := make([]float32, rows*c.Heads*dim)
	if err := m.attendValues(&st, l, before, queries, out, angles, selected); err != nil {
		return nil, err
	}
	state.trimWindow(c)

	width := c.Heads / c.OutputGroups * dim
	if mapped.oa != nil {
		y, err := mapped.oa.QMatMul(tensor.WrapFloat32(tensor.Shape{rows, width * c.OutputGroups}, out))
		if err != nil {
			return nil, err
		}
		return deepSeekV4Project(ctx, a.OB, mapped.ob, y)
	}
	reduced := make([]float32, rows*c.OutputGroups*c.OutputRank)
	part := make([]float32, rows*width)
	for g, w := range a.OA {
		for row := range rows {
			copy(part[row*width:][:width], out[(row*c.OutputGroups+g)*width:])
		}
		y, err := deepSeekV4HostProject(ctx, w, tensor.WrapFloat32(tensor.Shape{rows, width}, part))
		if err != nil {
			return nil, err
		}
		for row := range rows {
			copy(reduced[(row*c.OutputGroups+g)*c.OutputRank:], y[row*c.OutputRank:][:c.OutputRank])
		}
	}
	return deepSeekV4Project(ctx, a.OB, mapped.ob, tensor.WrapFloat32(tensor.Shape{rows, c.OutputGroups * c.OutputRank}, reduced))
}

// compress feeds the rows h, which start at position pos, to the compressor w
// and appends the keys of the blocks they complete.
func (m *QuantDeepSeekV4) compress(ctx *backend.Context, w *QuantDeepSeekV4Compressor, st *deepSeekV4Blocks, h *tensor.Tensor, pos, ratio int) error {
	values, err := deepSeekV4HostProject(ctx, w.KV, h)
	if err != nil {
		return err
	}
	scores, err := deepSeekV4HostProject(ctx, w.Gate, h)
	if err != nil {
		return err
	}
	width, dim := w.KV.Out, len(w.Norm)
	logits := make([]float32, 2*ratio)
	for row := range h.Shape()[0] {
		at := (pos + row) % ratio
		st.values = append(st.values, values[row*width:][:width]...)
		for i, v := range scores[row*width:][:width] {
			st.scores = append(st.scores, v+w.Position[at*width+i])
		}
		if at != ratio-1 {
			continue
		}
		key := make([]float32, dim)
		held := len(st.values) / width // ratio, or twice that with a preceding block
		for i := range key {
			for j := range held {
				channel := i
				if width > dim && j >= held-ratio {
					channel += dim // the block's own rows use the second half
				}
				logits[j] = st.scores[j*width+channel]
			}
			softmaxWithSink(logits[:held], float32(math.Inf(-1)))
			for j, weight := range logits[:held] {
				channel := i
				if width > dim && j >= held-ratio {
					channel += dim
				}
				key[i] += weight * st.values[j*width+channel]
			}
		}
		rmsNormInto(key, key, w.Norm, m.Config.Eps)
		// A block has the position of its first member.
		rotateTail(key, ropeAngles(m.compRates, pos+row+1-ratio, 1), 1)
		st.keys = append(st.keys, key...)
		drop := len(st.values)
		if width > dim {
			drop -= ratio * width
		}
		st.values = append(st.values[:0], st.values[drop:]...)
		st.scores = append(st.scores[:0], st.scores[drop:]...)
	}
	return nil
}

// selectBlocks uses the cached index keys to list the blocks read by each
// query. A nil selection means all visible blocks are read.
func (m *QuantDeepSeekV4) selectBlocks(ctx *backend.Context, st *DeepSeekV4DecodeState, l int, h, low *tensor.Tensor, angles []qwen35Angle) (func(row, visible int) []int, error) {
	c, a, state := m.Config, m.Layers[l].Attn, &st.layers[l].index
	rows, dim, half := h.Shape()[0], c.IndexDim, c.RopeDim/2
	if (st.pos+rows)/c.Ratios[l] <= c.IndexBlocks {
		return nil, nil
	}
	queries, err := deepSeekV4HostProject(ctx, a.IndexQ, low)
	if err != nil {
		return nil, err
	}
	weights, err := deepSeekV4HostProject(ctx, a.IndexHeadScale, h)
	if err != nil {
		return nil, err
	}
	scale := float32(1 / math.Sqrt(float64(dim*c.IndexHeads)))
	return func(row, visible int) []int {
		if visible <= c.IndexBlocks {
			return nil
		}
		total, part := make([]float32, visible), make([]float32, visible)
		for head := range c.IndexHeads {
			q := queries[(row*c.IndexHeads+head)*dim:][:dim]
			rotateTail(q, angles[row*half:][:half], 1)
			qwen35AttentionScores(part, q, state.keys[:visible*dim], dim, 1)
			weight := weights[row*c.IndexHeads+head] * scale
			for i, v := range part {
				total[i] += max(v, 0) * weight
			}
		}
		return bestIndices(total, c.IndexBlocks)
	}, nil
}

// bestIndices returns the positions of the n largest scores in ascending order.
func bestIndices(scores []float32, n int) []int {
	order := make([]int, len(scores))
	for i := range order {
		order[i] = i
	}
	slices.SortFunc(order, func(a, b int) int {
		return cmp.Or(cmp.Compare(scores[b], scores[a]), a-b)
	})
	best := order[:min(n, len(order))]
	slices.Sort(best)
	return best
}

// softmaxWithSink normalizes scores together with one more score, whose
// weight is dropped.
func softmaxWithSink(scores []float32, sink float32) {
	peak := max(slices.Max(scores), sink)
	sum := float32(math.Exp(float64(sink - peak)))
	for i, v := range scores {
		scores[i] = float32(math.Exp(float64(v - peak)))
		sum += scores[i]
	}
	for i := range scores {
		scores[i] /= sum
	}
}

// ropeAngles returns the rotations of rows consecutive positions from pos.
func ropeAngles(rates []float64, pos, rows int) []qwen35Angle {
	angles := make([]qwen35Angle, 0, rows*len(rates))
	for row := range rows {
		for _, rate := range rates {
			sin, cos := math.Sincos(float64(pos+row) * rate)
			angles = append(angles, qwen35Angle{sin, cos})
		}
	}
	return angles
}

// rotateTail rotates consecutive channel pairs at the end of v. A direction
// of -1 undoes the rotation.
func rotateTail(v []float32, angles []qwen35Angle, direction float64) {
	tail := v[len(v)-2*len(angles):]
	for i, angle := range angles {
		x, y, sin := float64(tail[2*i]), float64(tail[2*i+1]), angle.sin*direction
		tail[2*i] = float32(x*angle.cos - y*sin)
		tail[2*i+1] = float32(x*sin + y*angle.cos)
	}
}

type iqExpertDevice interface {
	MapIQExperts(*gguf.RawFileHandle, [3]string) (backend.RoutedIQExperts, error)
}

// MapExperts enables device execution of supported routed expert banks.
// Call once after loading and before starting any sequences. Other layers,
// routing and shared experts continue on the CPU. See also
// [QuantDeepSeekV4.MapAttention]. The count excludes unsupported layouts
// and banks outside the device budget.
// Metal uses float32 reductions, which can change near-tied predictions.
func (m *QuantDeepSeekV4) MapExperts(device backend.Backend) (int, error) {
	dev, ok := device.(iqExpertDevice)
	if !ok || m.raw == nil {
		return 0, nil
	}
	if m.banks != nil {
		return 0, fmt.Errorf("nlp: deepseek4 expert mapping already configured")
	}
	banks := make([]backend.RoutedIQExperts, len(m.Layers))
	count := 0
	for l := range banks {
		names := expertWeightNames
		for i, name := range names {
			names[i] = fmt.Sprintf("blk.%d.%s", l, name)
		}
		bank, err := dev.MapIQExperts(m.raw, names)
		if errors.Is(err, backend.ErrQuantUnsupported) {
			continue
		}
		if err == nil && bank == nil {
			err = errors.New("missing expert bank")
		}
		if err != nil {
			for _, prev := range banks[:l] {
				if prev != nil {
					err = errors.Join(err, prev.Close())
				}
			}
			return 0, fmt.Errorf("nlp: deepseek4 layer %d: %w", l, err)
		}
		banks[l] = bank
		count++
	}
	m.banks = banks
	return count, nil
}

type concurrentIQExperts interface {
	AddWithShared([]float32, [][]backend.ExpertToken, float32, func() ([]float32, error)) ([]float32, error)
}

// feedForward returns the output of the shared and the selected experts.
func (m *QuantDeepSeekV4) feedForward(ctx *backend.Context, l int, h *tensor.Tensor, tokens []int) ([]float32, error) {
	c, moe := m.Config, m.Layers[l].MoE
	logits, err := deepSeekV4HostProject(ctx, moe.Router, h)
	if err != nil {
		return nil, err
	}
	routes := make([][]backend.ExpertToken, c.Experts)
	for row, token := range tokens {
		selected, weights := moe.route(c, logits[row*c.Experts:][:c.Experts], token)
		for i, e := range selected {
			routes[e] = append(routes[e], backend.ExpertToken{Row: row, Weight: weights[i]})
		}
	}
	// The shared expert reads the same input but does not depend on
	// routing. Keep its result private until the device work finishes.
	shared := func() ([]float32, error) {
		out, err := clampedSwiGLU(ctx, moe.Shared, h, c.SharedClamp[l])
		if err != nil {
			return nil, err
		}
		// The projection may own the result.
		return slices.Clone(out), nil
	}
	in := qwen35ProjectionData(h)
	var bank backend.RoutedIQExperts
	if m.banks != nil {
		bank = m.banks[l]
	}
	if concurrent, ok := bank.(concurrentIQExperts); ok && canReuseQuantBuffers(ctx) {
		return concurrent.AddWithShared(in, routes, c.ExpertClamp[l], shared)
	}
	out, err := shared()
	if err != nil {
		return nil, err
	}
	if bank != nil {
		if err := bank.Add(out, in, routes, c.ExpertClamp[l]); err != nil {
			return nil, err
		}
		return out, nil
	}
	for e, group := range routes {
		if len(group) == 0 {
			continue
		}
		batch := make([]float32, 0, len(group)*c.Dim)
		for _, r := range group {
			batch = append(batch, in[r.Row*c.Dim:][:c.Dim]...)
		}
		y, err := clampedSwiGLU(ctx, moe.Experts[e], tensor.WrapFloat32(tensor.Shape{len(group), c.Dim}, batch), c.ExpertClamp[l])
		if err != nil {
			return nil, err
		}
		for i, r := range group {
			dst := out[r.Row*c.Dim:][:c.Dim]
			for j, v := range y[i*c.Dim:][:c.Dim] {
				dst[j] += v * r.Weight
			}
		}
	}
	return out, nil
}

// route returns the experts of a token and their weights. The weights come
// from the router even if a table selects the experts.
func (moe *QuantDeepSeekV4MoE) route(c DeepSeekV4Config, logits []float32, token int) ([]int, []float32) {
	probs := make([]float32, len(logits))
	for i, v := range logits {
		probs[i] = float32(math.Sqrt(float64(softplus32(v))))
	}
	var selected []int
	if moe.Routes != nil {
		for _, e := range moe.Routes[token*c.TopK:][:c.TopK] {
			selected = append(selected, int(e))
		}
	} else {
		scores := slices.Clone(probs)
		for i, b := range moe.Bias {
			scores[i] += b
		}
		selected = bestIndices(scores, c.TopK)
	}
	total := float32(1)
	if c.NormalizeExperts {
		total = 0
		for _, e := range selected {
			total += probs[e]
		}
		total = max(total, 0x1p-14) // the smallest normal binary16 value
	}
	weights := make([]float32, len(selected))
	for i, e := range selected {
		weights[i] = probs[e] / total * c.ExpertScale
	}
	return selected, weights
}

// clampedSwiGLU is a SwiGLU network that bounds the gate from above and the up
// activations from both sides before it multiplies them. A limit of 1e-6 or less is none.
func clampedSwiGLU(ctx *backend.Context, w *nn.QuantSwiGLU, x *tensor.Tensor, limit float32) ([]float32, error) {
	gate, err := deepSeekV4HostProject(ctx, w.Gate, x)
	if err != nil {
		return nil, err
	}
	up, err := deepSeekV4HostProject(ctx, w.Up, x)
	if err != nil {
		return nil, err
	}
	if limit <= 1e-6 {
		limit = float32(math.Inf(1))
	}
	hidden := make([]float32, len(gate))
	for i, g := range gate {
		hidden[i] = silu32(min(g, limit)) * min(max(up[i], -limit), limit)
	}
	return deepSeekV4HostProject(ctx, w.Down, tensor.WrapFloat32(tensor.Shape{x.Shape()[0], w.Down.In}, hidden))
}

// Keep the packed CPU kernels within their 32-row limit even when Metal
// reuses expert weights across a larger prompt chunk.
func deepSeekV4HostProject(ctx *backend.Context, w *nn.QuantLinear, x *tensor.Tensor) ([]float32, error) {
	rows := x.Shape()[0]
	if rows < 8 || !canReuseQuantBuffers(ctx) {
		return qwen35Project(ctx, nil, w, x)
	}
	project := func(part *tensor.Tensor) ([]float32, error) {
		// The BF16 router can use GGUF's exact batch product directly. The
		// strict packed path otherwise retries one input row at a time.
		if w.QT == gguf.BF16 && part.Shape()[0] >= 8 {
			y, err := w.Forward(ctx, part)
			if err != nil {
				return nil, err
			}
			return qwen35ProjectionData(y), nil
		}
		return qwen35Project(ctx, nil, w, part)
	}
	if rows <= qwen35PrefillRows {
		return project(x)
	}
	out := make([]float32, rows*w.Out)
	for i := 0; i < rows; i += qwen35PrefillRows {
		hi := min(rows, i+qwen35PrefillRows)
		part, err := x.Slice(0, i, hi)
		if err != nil {
			return nil, err
		}
		y, err := project(part)
		if err != nil {
			return nil, err
		}
		copy(out[i*w.Out:], y)
	}
	return out, nil
}

func (m *QuantDeepSeekV4) promptRows(ctx *backend.Context) int {
	if !canReuseQuantBuffers(ctx) || m.attention == nil || len(m.banks) == 0 {
		return qwen35PrefillRows
	}
	rows := math.MaxInt
	for _, bank := range m.banks {
		dev, ok := bank.(interface{ ExpertPromptRows() int })
		if !ok {
			return qwen35PrefillRows
		}
		rows = min(rows, dev.ExpertPromptRows())
	}
	return max(rows, qwen35PrefillRows)
}

// Generate decodes up to maxNew tokens after prompt and returns prompt plus
// the generated tokens.
func (m *QuantDeepSeekV4) Generate(prompt []int, maxNew int, s TokenSampler, opts ...GenerateOption) ([]int, error) {
	if len(prompt) == 0 {
		return nil, fmt.Errorf("nlp: Generate needs a non-empty prompt")
	}
	gc := generation.Resolve(opts)
	ctx := NewQuantProjectionContext(m.Out)
	st := m.NewDecodeState()
	out := slices.Clone(prompt)
	var logits []float32
	for chunk := range slices.Chunk(prompt, m.promptRows(ctx)) {
		var err error
		if logits, err = m.decodeRows(ctx, st, chunk, st.Len()+len(chunk) == len(prompt)); err != nil {
			return nil, err
		}
	}
	for i := range maxNew {
		next := sampleToken(s, tensor.WrapFloat32(tensor.Shape{1, len(logits)}, logits), out)
		out = append(out, next)
		if gc.Stop(next, s) || i == maxNew-1 {
			break
		}
		var err error
		if logits, err = m.DecodeStep(ctx, st, next); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// Close releases backend-resident weight copies.
func (m *QuantDeepSeekV4) Close() error {
	var err error
	note := func(weights ...*nn.QuantLinear) {
		for _, w := range weights {
			if w != nil {
				err = errors.Join(err, w.Close())
			}
		}
	}
	for _, p := range m.projections {
		err = errors.Join(err, p.close())
	}
	for _, bank := range m.banks {
		if bank != nil {
			err = errors.Join(err, bank.Close())
		}
	}
	note(m.Out, m.Head.Weights)
	for _, layer := range m.Layers {
		a := layer.Attn
		note(layer.AttnMix.Weights, layer.FFNMix.Weights, a.QA, a.QB, a.KV, a.OB, a.IndexQ, a.IndexHeadScale, layer.MoE.Router)
		note(a.OA...)
		for _, w := range []*QuantDeepSeekV4Compressor{a.Blocks, a.Index} {
			if w != nil {
				note(w.KV, w.Gate)
			}
		}
		err = errors.Join(err, layer.MoE.Shared.Close())
		for _, expert := range layer.MoE.Experts {
			err = errors.Join(err, expert.Close())
		}
	}
	return err
}
