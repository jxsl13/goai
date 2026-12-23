package gpu

import (
	"errors"
	"fmt"

	"github.com/jxsl13/goai/backend/gpudecode"
)

type partialRotaryRecorder interface {
	RoPEPartialPair(qkv, inv buffer, seq, stride, headsQ, offQ, headsK, offK, hd, rotaryDim, pos int, posDiv float32) error
}

// A head uses either a single broadcast gate or the final headWidth
// logits in each gateStride-wide projection row.
type headGateRecorder interface {
	SigmoidHeadGate(attention, gates buffer, headWidth, count, gateStride int) error
}

type cappedAttentionRecorder interface {
	MHACap(q, k, v, out buffer, sq, sk, dim, heads, kvHeads, dk, causal, window int, scale, cap float32) error
}

type alibiAttentionRecorder interface {
	MHAALiBi(q, k, v, out, slopes buffer, sq, sk, dim, heads, kvHeads, dk, causal, window int, scale float32) error
}

type rectangularAttentionRecorder interface {
	MHARect(q, k, v, out buffer, sq, sk, heads, kvHeads, dqk, dv, causal, window int, scale float32) error
}

type mlaCacheRecorder interface {
	PrepareMLACache(q, compressed, kv, inv, kCache, vCache buffer, rows, heads, nope, rope, value, rank, pos int, posDiv float32) error
}

type mlaLatentRecorder interface {
	Copy2DF32ToF16(src buffer, srcOff, srcStride int, dst buffer, dstOff, dstStride, rows, width int) error
	PrepareMLALatents(q, compressed, latent, weights, inv, queries, cache buffer, rows, heads, nope, rope, rank, pos int, posDiv float32) error
	AttendMLALatentsWithOptions(queries, cache, out buffer, sq, sk, heads, rank, rope int, scale float32, fast bool, scores buffer) error
	ProjectMLALatents(latent, weights, out buffer, rows, heads, rank, width int) error
}

type mlaStreamRecorder interface {
	StreamMLAPrefill(q, compressed, latent, keyWeights, valueWeights, inv, cache, queries, out buffer,
		rows, pos int, divisor, scale float32) (bool, error)
}

// T5 uses an explicit per-head score bias for self-attention.
type t5Recorder interface {
	recorder
	MHABias(q, k, v, out, bias buffer, sq, sk, dim, heads, kvHeads, dk, causal, window int, scale float32) error
}

type expertMixRecorder interface {
	MoEGate(logits, weights buffer, rows, experts, topK, raw int, scale float32) error
	rowAxpyRecorder
}

type moeRowRecorder interface {
	MoEAddSelected(x, logits, residual, selectionBias buffer, weights qweight, rows int, selected []int, topK int,
		raw, sigmoid bool, scale float32) error
}

type sharedExpertRecorder interface {
	SharedExpertAdd(input, gate, update, residual buffer, rows, width int) (bool, error)
}

type rowAxpyRecorder interface {
	RowAxpy(dst, src, weights buffer, rows, cols int) error
}

type convolutionRecorder interface {
	Conv1DStep(x, w, bias, state, out buffer, dim, width int) error
}

type mambaRecorder interface {
	convolutionRecorder
	SSMStep(u, delta, a, b, c, skip, state, out buffer, dim, n int) error
}

type mamba2Recorder interface {
	convolutionRecorder
	SSDStep(x, delta, a, b, c, skip, state, out buffer, heads, headDim, groups, n int) error
}

type wkvRecorder interface {
	WKVStep(k, v, w, u, aa, bb, pp, out buffer, dim int) error
}

// Bind only the extensions this model uses, before issuing its first command.
// In particular an eager recorder must not partially advance KV or recurrent state.
type modelRecorders struct {
	partial     partialRotaryRecorder
	alibi       alibiAttentionRecorder
	capped      cappedAttentionRecorder
	rectangular rectangularAttentionRecorder
	experts     expertMixRecorder
	mamba       mambaRecorder
	mamba2      mamba2Recorder
	wkv         wkvRecorder
	gatedDelta  gatedDeltaRecorder
}

func missingRecorderFeature(name, feature string) error {
	return fmt.Errorf("nlp/gpu (%s): %s: %w", name, feature, errors.ErrUnsupported)
}

func (d *Decoder) modelRecorders(r recorder) (modelRecorders, error) {
	var c modelRecorders
	// Qwen3.5 rotates separate q and k buffers, where the ordinary RoPE
	// kernel already leaves channels past rotaryDim untouched.
	if !d.noRope && !d.profiledRotary && d.rotaryDim < d.dk && d.qwen35 == nil {
		if c.partial, _ = r.(partialRotaryRecorder); c.partial == nil {
			return c, missingRecorderFeature(d.ops.name, "partial-rotary RoPE")
		}
	}
	if d.aliBiSlopes != nil {
		if c.alibi, _ = r.(alibiAttentionRecorder); c.alibi == nil {
			return c, missingRecorderFeature(d.ops.name, "ALiBi attention")
		}
	} else if d.attnCap > 0 {
		if c.capped, _ = r.(cappedAttentionRecorder); c.capped == nil {
			return c, missingRecorderFeature(d.ops.name, "attention-logit soft-cap")
		}
	}
	if d.mla {
		if c.rectangular, _ = r.(rectangularAttentionRecorder); c.rectangular == nil {
			return c, missingRecorderFeature(d.ops.name, "rectangular MLA attention")
		}
	}
	if d.mamba || d.jamba {
		if c.mamba, _ = r.(mambaRecorder); c.mamba == nil {
			return c, missingRecorderFeature(d.ops.name, "Mamba convolution and SSM step")
		}
	}
	if d.mamba2 {
		if c.mamba2, _ = r.(mamba2Recorder); c.mamba2 == nil {
			return c, missingRecorderFeature(d.ops.name, "Mamba-2 convolution and SSD step")
		}
	}
	if d.qwen35 != nil {
		if c.gatedDelta, _ = r.(gatedDeltaRecorder); c.gatedDelta == nil {
			return c, missingRecorderFeature(d.ops.name, "gated delta step")
		}
	}
	if d.rwkv {
		if c.wkv, _ = r.(wkvRecorder); c.wkv == nil {
			return c, missingRecorderFeature(d.ops.name, "RWKV WKV step")
		}
	}
	if d.residentMoE || d.hostExperts != nil {
		if _, ok := r.(gpudecode.MoERecorder); d.residentMoE && !ok {
			return c, missingRecorderFeature(d.ops.name, "resident MoE")
		}
		if d.moeSharedWidth > 0 {
			if _, ok := r.(rowAxpyRecorder); !ok {
				return c, missingRecorderFeature(d.ops.name, "shared expert weighted residual")
			}
		}
	} else if d.moe {
		if c.experts, _ = r.(expertMixRecorder); c.experts == nil {
			return c, missingRecorderFeature(d.ops.name, "MoE routing and weighted combine")
		}
	}
	return c, nil
}

func newT5Recorder(ops backendOps) (t5Recorder, error) {
	r, err := ops.newRecorder()
	if err != nil {
		return nil, err
	}
	t5, ok := r.(t5Recorder)
	if !ok {
		r.Free()
		return nil, missingRecorderFeature(ops.name, "per-head bias attention for T5")
	}
	return t5, nil
}
