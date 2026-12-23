package gpu

import (
	"fmt"

	"github.com/jxsl13/goai/format/gguf"
)

type gemmaEmbeddingMetal struct{ decoder *Decoder }

func newGemmaEmbeddingMetal(raw *gguf.RawFileHandle, limit int) (Encoder, error) {
	d, err := newGemma3Metal(raw, limit)
	if err != nil {
		return nil, err
	}
	return &gemmaEmbeddingMetal{decoder: d}, nil
}

func (e *gemmaEmbeddingMetal) Release() {
	if e.decoder != nil {
		e.decoder.Release()
		e.decoder = nil
	}
}

func (e *gemmaEmbeddingMetal) ForwardBatch(sequences [][]int) ([][]float32, error) {
	d := e.decoder
	if d == nil {
		return nil, fmt.Errorf("nlp/gpu: EmbeddingGemma encoder is closed")
	}
	for _, tokens := range sequences {
		if err := d.validatePrefill(tokens, 0); err != nil {
			return nil, err
		}
	}
	out := make([][]float32, len(sequences))
	for i, tokens := range sequences {
		// Drain transient Metal objects after each sequence, including
		// when a later input in the same batch needs larger scratch.
		run := func() error {
			var err error
			out[i], err = d.encodeGemma(tokens)
			return err
		}
		if scope := d.ops.withDecodeResources; scope != nil {
			if err := scope(run); err != nil {
				return nil, err
			}
		} else if err := run(); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// Each input needs its full bidirectional context. All layers reuse the
// same Q/K/V scratch without retaining a decoder cache.
func (d *Decoder) encodeGemma(tokens []int) ([]float32, error) {
	rows := len(tokens)
	scratch, err := d.scratchForRows(rows)
	if err != nil {
		return nil, err
	}
	resident := d.selectScratch(scratch)
	defer d.selectScratch(resident)
	host := d.batchEmbedHost(rows)
	if err := d.gatherEmbeddings(host, tokens); err != nil {
		return nil, err
	}
	if err := d.dx.b.UploadF32(host); err != nil {
		return nil, err
	}
	r, err := d.ops.newRecorder()
	if err != nil {
		return nil, err
	}
	defer r.Free()
	attention, ok := r.(interface {
		MHASymmetric(q, k, v, o buffer, rows, heads, kvHeads, dim, radius int, scale float32) error
	})
	if !ok {
		return nil, fmt.Errorf("nlp/gpu: recorder lacks symmetric attention")
	}
	fused, ok := r.(interface {
		SupportsEncoderNorm() bool
		SandwichNorm(residual, update, post, pre, out buffer, rows, dim int, eps float32) error
		HeadNormRoPE(q, k, qGain, kGain, inv buffer, rows, heads, kvHeads, dim int, eps float32) error
	})
	available := ok && fused.SupportsEncoderNorm()
	canRotate := available && d.dk >= 64 && d.dk <= 256 && d.dk%64 == 0 && d.posDiv == 1
	canSandwich := available && d.d%256 == 0 && d.d <= 1024
	project := func(b block) error {
		if canRotate {
			return firstErr(
				d.recordSeparateProjections(r, b, rows),
				fused.HeadNormRoPE(d.q.b, d.k.b, b.qN, b.kN, b.rotaryInverse, rows, d.h, d.kvH, d.dk, d.eps),
			)
		}
		return firstErr(d.recordSeparateQKV(r, b, rows), d.recordSeparateRotary(r, b, 0, rows, 0))
	}
	// The last normalization in each block prepares the next block's
	// input, or the final hidden states when there is no next block.
	if err := d.recordAttnNorm(r, d.blocks[0], rows); err != nil {
		return nil, err
	}
	for i, b := range d.blocks {
		next := d.gFinal.b
		if i+1 < len(d.blocks) {
			next = d.blocks[i+1].gAttn
		}
		if err := firstErr(
			project(b),
			attention.MHASymmetric(d.q.b, d.k.b, d.v_.b, d.attn.b, rows, d.h, d.kvH, d.dk, b.attentionWindow/2, d.scale),
		); err != nil {
			return nil, fmt.Errorf("nlp/gpu: EmbeddingGemma layer %d: %w", i, err)
		}
		if canSandwich {
			if err := firstErr(
				b.wo.record(r, d.attn.b, d.ao.b, rows),
				fused.SandwichNorm(d.dx.b, d.ao.b, b.gAttn2, b.gFFN, d.xn2.b, rows, d.d, d.eps),
				d.recordGeGLUTanh(r, b, d.xn2.b, rows),
				b.wD.record(r, d.gate.b, d.mo.b, rows),
				fused.SandwichNorm(d.dx.b, d.mo.b, b.gFFN2, next, d.xn.b, rows, d.d, d.eps),
			); err != nil {
				return nil, err
			}
		} else if err := firstErr(d.recordAttentionFFN(r, nil, b, rows), d.norm(r, d.dx.b, next, nil, d.xn.b, rows)); err != nil {
			return nil, err
		}
	}
	if err := r.Finish(); err != nil {
		return nil, err
	}
	out := make([]float32, rows*d.d)
	return out, d.xn.b.DownloadF32(out)
}
