package main

import (
	"context"
	"fmt"
	"slices"

	"github.com/jxsl13/goai/backend/gpudecode"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/nlp/serve"
	"github.com/jxsl13/goai/tensor"
)

type metalEngine struct {
	scheduler *gpu.BatchScheduler
	context   int
}

func (e metalEngine) Submit(ctx context.Context, req gpu.BatchRequest) (serve.Stream, error) {
	return e.scheduler.Submit(ctx, req)
}

func openEngine(raw *gguf.RawFileHandle, ctx, sequences, checkpointContext int) (metalEngine, error) {
	arch, _ := raw.Metadata["general.architecture"].(string)
	batched := arch == "llama" || arch == "qwen35" || arch == "qwen35moe"
	if sequences == 0 {
		sequences = 1
		if batched {
			sequences = 4
		}
	}
	if ctx == 0 && arch != "qwen35" && arch != "qwen35moe" {
		ctx = 8192
		if checkpointContext > 0 {
			ctx = min(ctx, checkpointContext)
		}
	}
	var dec gpudecode.BatchedLlama
	if sequences > 1 {
		var err error
		dec, err = gpu.NewBatchedMetalFromGGUF(raw, sequences, ctx)
		if err != nil {
			return metalEngine{}, err
		}
	} else {
		one, err := gpu.NewMetalFromGGUF(raw, ctx)
		if err != nil {
			return metalEngine{}, err
		}
		dec = &singleDecoder{dec: one, reusable: batched, hybrid: arch == "qwen35" || arch == "qwen35moe"}
	}
	limit := dec.Ctx()
	scheduler, err := gpu.NewBatchScheduler(dec, gpu.BatchSchedulerConfig{ReusePrompt: true})
	if err != nil {
		dec.Close()
		return metalEngine{}, err
	}
	return metalEngine{scheduler: scheduler, context: limit}, nil
}

// Adapt a single-sequence decoder to the scheduler's admission queue.
type singleDecoder struct {
	dec              *gpu.Decoder
	seq              *singleSequence
	reusable, hybrid bool
	live, prompt     []int
	checkpoint       *gpu.Qwen35Checkpoint
}

type singleSequence struct {
	owner *singleDecoder
	pos   int
}

func (s *singleSequence) Len() int { return s.pos }
func (s *singleSequence) Release() {
	if s.owner.seq == s {
		s.owner.seq = nil
	}
}

func (d *singleDecoder) Ctx() int { return d.dec.Ctx() }
func (d *singleDecoder) Close()   { d.dec.Release() }

func (d *singleDecoder) NewSequence() gpudecode.BatchSequence {
	if d.seq != nil {
		return nil
	}
	d.live, d.prompt = nil, nil
	d.checkpoint.Release()
	d.checkpoint = nil
	d.seq = &singleSequence{owner: d}
	return d.seq
}

func (d *singleDecoder) NewSequenceForPrompt(prompt []int) gpudecode.BatchSequence {
	if d.seq != nil {
		return nil
	}
	if !d.reusable || len(prompt) == 0 {
		return d.NewSequence()
	}
	prefix := prompt[:len(prompt)-1]
	pos := generation.SharedPrefix(prefix, d.live)
	if d.hybrid {
		if pos < len(d.live) {
			pos = 0
		}
		if len(d.prompt) > pos && generation.SharedPrefix(prefix, d.prompt) == len(d.prompt) {
			if err := d.dec.RestoreQwen35(d.checkpoint); err == nil {
				pos = len(d.prompt)
			} else {
				pos = 0
			}
		}
	}
	d.live = nil
	if pos < len(d.prompt) {
		d.checkpoint.Release()
		d.checkpoint, d.prompt = nil, nil
	}
	d.seq = &singleSequence{owner: d, pos: pos}
	return d.seq
}

func (s *singleSequence) RememberPrompt(tokens []int) {
	d := s.owner
	if d.seq != s || !d.hybrid || len(tokens) == 0 || len(tokens) != s.pos || slices.Equal(d.prompt, tokens) {
		return
	}
	d.checkpoint.Release()
	d.checkpoint, d.prompt = nil, nil
	if checkpoint, err := d.dec.CheckpointQwen35(); err == nil {
		d.checkpoint, d.prompt = checkpoint, slices.Clone(tokens)
	}
}

func (s *singleSequence) RememberConsumed(tokens []int) {
	d := s.owner
	if d.seq == s && d.reusable && len(tokens) == s.pos {
		d.live = slices.Clone(tokens)
	}
}

func (d *singleDecoder) step(active []gpudecode.BatchSequence, tokens []int32) ([]float32, error) {
	if len(active) != 1 || len(tokens) != 1 || d.seq == nil || active[0] != d.seq {
		return nil, fmt.Errorf("goai-serve: invalid single-decoder step")
	}
	out, err := d.dec.Step(int(tokens[0]), d.seq.pos)
	if err != nil {
		return nil, err
	}
	d.seq.pos++
	return out, nil
}

func (d *singleDecoder) Decode(active []gpudecode.BatchSequence, tokens []int32) ([]int32, error) {
	row, err := d.step(active, tokens)
	if err != nil {
		return nil, err
	}
	return []int32{int32(sampling.Argmax(row))}, nil
}

func (d *singleDecoder) Logits(active []gpudecode.BatchSequence, tokens []int32) (gpudecode.BatchLogits, error) {
	row, err := d.step(active, tokens)
	if err != nil {
		return nil, err
	}
	return singleLogits{row: row}, nil
}

func (d *singleDecoder) Prefill(active []gpudecode.BatchSequence, prompts [][]int32) ([]int32, error) {
	if len(active) != 1 || len(prompts) != 1 || d.seq == nil || active[0] != d.seq {
		return nil, fmt.Errorf("goai-serve: invalid single-decoder prefill")
	}
	tokens := make([]int, len(prompts[0]))
	for i, id := range prompts[0] {
		tokens[i] = int(id)
	}
	row, err := d.dec.StepNLast(tokens, d.seq.pos)
	if err != nil {
		return nil, err
	}
	d.seq.pos += len(tokens)
	return []int32{int32(sampling.Argmax(row))}, nil
}

type singleLogits struct{ row []float32 }

func (s singleLogits) Rows() int { return 1 }
func (s singleLogits) Cols() int { return len(s.row) }
func (s singleLogits) Free()     {}
func (s singleLogits) DownloadF32(dst []float32) error {
	if len(dst) != len(s.row) {
		return fmt.Errorf("goai-serve: invalid logits destination")
	}
	copy(dst, s.row)
	return nil
}
func (s singleLogits) ToHost() (*tensor.Tensor, error) {
	return tensor.WrapFloat32(tensor.Shape{1, len(s.row)}, s.row), nil
}
