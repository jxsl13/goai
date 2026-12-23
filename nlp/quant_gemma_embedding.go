package nlp

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/gemmatext"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

// gemmaEmbeddingBlock bounds the query rows of one windowed attention call,
// so its key slice stays near the window rather than the whole input.
const gemmaEmbeddingBlock = 256

// QuantEmbeddingModel produces one contextual hidden row per input token.
type QuantEmbeddingModel interface {
	ContextLength() int
	Forward(*backend.Context, []int) (*tensor.Tensor, error)
	Close() error
}

type gemmaEmbedding struct{ model *quantGemmaText }

// QuantGemmaEmbeddingFromGGUF opens a bidirectional EmbeddingGemma model.
// Keep raw open until Close. Forward returns unpooled, normalized hidden states.
func QuantGemmaEmbeddingFromGGUF(raw *gguf.RawFileHandle) (QuantEmbeddingModel, error) {
	if raw == nil || raw.RawFile == nil || raw.Metadata["general.architecture"] != "gemma-embedding" {
		return nil, fmt.Errorf("nlp: expected a gemma-embedding checkpoint")
	}
	for _, name := range []string{"dense_2.weight", "dense_3.weight"} {
		if _, ok := raw.Tensors[name]; ok {
			return nil, fmt.Errorf("nlp: EmbeddingGemma's sentence-transformers dense layers (%s) are not supported", name)
		}
	}
	m, err := loadQuantGemmaText(raw)
	if err != nil {
		return nil, err
	}
	if m.topK != 0 {
		m.Close()
		return nil, fmt.Errorf("nlp: EmbeddingGemma requires dense layers")
	}
	return &gemmaEmbedding{m}, nil
}

func (e *gemmaEmbedding) ContextLength() int                          { return e.model.context }
func (e *gemmaEmbedding) Close() error                                { return e.model.Close() }
func (e *gemmaEmbedding) Gemma3Weights() (gemmatext.DenseModel, bool) { return e.model.Gemma3Weights() }

// Forward runs EmbeddingGemma (GGUF architecture gemma-embedding) over one
// input, as llama.cpp's llama_model_gemma_embedding: Gemma 3 layers with
// bidirectional attention, where sliding-window layers see the keys within
// half the window on either side of each query. It returns the rows after
// the output norm, ready for pooling.
func (e *gemmaEmbedding) Forward(ctx *backend.Context, tokens []int) (*tensor.Tensor, error) {
	m := e.model
	if ctx == nil || ctx.Backend == nil {
		ctx = backend.NewContext()
	}
	rows := len(tokens)
	if rows == 0 || rows > m.context {
		return nil, fmt.Errorf("nlp: EmbeddingGemma input length %d outside [1,%d]", rows, m.context)
	}
	state := make([]float32, rows*m.dim)
	normed := make([]float32, rows*m.dim)
	if err := m.embedding.GatherRowsF32(state, tokens); err != nil {
		return nil, err
	}
	scale := float32(math.Sqrt(float64(m.dim)))
	for i := range state {
		state[i] *= scale
	}
	var rotary [2][]rotaryPhase
	for i := range m.layers {
		l := &m.layers[i]
		mode := 0
		if l.attention.window > 0 {
			mode = 1
		}
		if rotary[mode] == nil {
			rotary[mode] = make([]rotaryPhase, rows)
			for j := range rows {
				rotary[mode][j].set(l.attention.frequencies, j)
			}
		}
		if err := m.encodeLayer(ctx, l, rotary[mode], state, normed); err != nil {
			return nil, fmt.Errorf("nlp: EmbeddingGemma layer %d: %w", i, err)
		}
	}
	m.normRows(normed, state, m.norm)
	return tensor.WrapFloat32(tensor.Shape{rows, m.dim}, normed), nil
}

func (m *quantGemmaText) encodeLayer(ctx *backend.Context, l *gemmaTextLayer, rope []rotaryPhase, state, normed []float32) error {
	cfg := l.attention
	rows := len(rope)
	m.normRows(normed, state, l.attnNorm)
	projections, err := gemmaTextProject(ctx, tensor.WrapFloat32(tensor.Shape{rows, m.dim}, normed), []*nn.QuantLinear{l.q, l.k, l.v})
	if err != nil {
		return err
	}
	q, k, v := gemmaTextData(projections[0]), gemmaTextData(projections[1]), gemmaTextData(projections[2])
	qWidth, kvWidth := cfg.width*cfg.heads, cfg.width*cfg.kvHeads
	for i := range rows {
		rope[i].normalizeAndRotate(q[i*qWidth:][:qWidth], l.qNorm, cfg.width, m.epsilon)
		rope[i].normalizeAndRotate(k[i*kvWidth:][:kvWidth], l.kNorm, cfg.width, m.epsilon)
	}
	attrs := backend.AttnAttrs{Heads: cfg.heads, KVHeads: cfg.kvHeads, Scale: cfg.scoreScale}
	attn, err := symmetricWindowAttention(ctx, attrs, q, k, v, rows, qWidth, kvWidth, cfg.window/2)
	if err != nil {
		return err
	}
	return m.finishAttention(ctx, nil, l, tensor.WrapFloat32(tensor.Shape{rows, qWidth}, attn), state, normed)
}

// symmetricWindowAttention attends every query row i to the keys j with
// |i-j| <= half (all keys when half is 0), llama.cpp's
// LLAMA_SWA_TYPE_SYMMETRIC. The backend's attention bounds keys by a
// causal edge and a trailing window, so each call takes a block of rows
// and a key slice placed to turn those edges into the symmetric ones:
//   - rows with i+half inside the input attend causally with offset
//     half and window 2*half+1;
//   - later rows with i-half > 0 attend non-causally with a window that
//     ends at the input;
//   - rows whose window covers the input attend to all keys.
func symmetricWindowAttention(ctx *backend.Context, attrs backend.AttnAttrs, q, k, v []float32, rows, qWidth, kvWidth, half int) ([]float32, error) {
	out := make([]float32, rows*qWidth)
	call := func(start, end, keyStart, keyEnd int, causal bool, window int) error {
		a := attrs
		a.Causal, a.Window = causal, window
		kvShape := tensor.Shape{keyEnd - keyStart, kvWidth}
		y, err := exec1(ctx, backend.OpMHA, a,
			tensor.WrapFloat32(tensor.Shape{end - start, qWidth}, q[start*qWidth:end*qWidth]),
			tensor.WrapFloat32(kvShape, k[keyStart*kvWidth:keyEnd*kvWidth]),
			tensor.WrapFloat32(kvShape, v[keyStart*kvWidth:keyEnd*kvWidth]))
		if err != nil {
			return err
		}
		copy(out[start*qWidth:end*qWidth], gemmaTextData(y))
		return nil
	}
	if half <= 0 || half >= rows-1 {
		return out, call(0, rows, 0, rows, false, 0)
	}
	// Rows whose upper edge i+half lies inside the input.
	for start := 0; start < rows-half; start += gemmaEmbeddingBlock {
		end := min(start+gemmaEmbeddingBlock, rows-half)
		if err := call(start, end, max(0, start-half), end+half, true, 2*half+1); err != nil {
			return nil, err
		}
	}
	// The remaining rows see every key up to the end. Those with i <= half
	// see every key; the rest stop at i-half.
	tail := rows - half
	if tail <= half {
		end := min(rows, half+1)
		if err := call(tail, end, 0, rows, false, 0); err != nil {
			return nil, err
		}
		tail = end
	}
	for start := tail; start < rows; start += gemmaEmbeddingBlock {
		end := min(start+gemmaEmbeddingBlock, rows)
		// The backend's trailing window begins at row r's key
		// (keys-queries)+r-window+1; this window puts it at i-half.
		if err := call(start, end, start-half, rows, false, rows-end+half+1); err != nil {
			return nil, err
		}
	}
	return out, nil
}
