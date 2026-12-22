package gpu

import (
	"fmt"
	"math/rand/v2"

	"github.com/jxsl13/goai/internal/sampling"
	"github.com/jxsl13/goai/nlp"
)

// A recurrent window owns one reusable device snapshot. KV rows before
// the window stay resident; speculative writes are confined to its suffix.
type speculativeRollback struct {
	decoder    *Decoder
	checkpoint *Qwen35Checkpoint
}

func newSpeculativeRollback(stepper Stepper) (speculativeRollback, error) {
	if d, ok := stepper.(*Decoder); ok {
		if d.qwen35 != nil {
			return speculativeRollback{decoder: d}, nil
		}
		if d.hasUncheckpointedRecurrentState() {
			return speculativeRollback{}, fmt.Errorf("nlp/gpu: speculative decoding requires recurrent checkpoint support")
		}
	}
	return speculativeRollback{}, nil
}

func (r *speculativeRollback) release() {
	r.checkpoint.Release()
}

func (r *speculativeRollback) save(pos, rows int) error {
	d := r.decoder
	if d == nil || rows <= 1 || pos == 0 {
		return nil
	}
	if d.qwen35.nextPos != pos {
		return fmt.Errorf("nlp/gpu: speculative checkpoint needs position %d, decoder is at %d", pos, d.qwen35.nextPos)
	}
	if r.checkpoint == nil || r.checkpoint.owner != d {
		var err error
		r.checkpoint, err = d.CheckpointQwen35()
		return err
	}
	r.checkpoint.position = pos
	if err := d.copyQwen35State(r.checkpoint.data, 0, pos%2, false, false); err != nil {
		r.release()
		return err
	}
	return nil
}

func (r *speculativeRollback) accept(window []int, pos, written, accepted int) error {
	d := r.decoder
	if d == nil || accepted >= written {
		return nil
	}
	if pos != 0 {
		if err := d.RestoreQwen35(r.checkpoint); err != nil {
			return err
		}
	}
	if accepted > 1 {
		return d.runPrefill(window[:accepted], pos, true, true, nil)
	}
	if accepted == 1 {
		return d.stepCache(window[0], pos)
	}
	return nil
}

func samplerUsesHistory(s *nlp.Sampler) bool {
	return (s.RepeatPenalty > 0 && s.RepeatPenalty != 1) || s.FreqPenalty != 0 ||
		s.PresencePenalty != 0 || s.DRYMultiplier > 0
}

func beginSpeculativeTarget(target Stepper, prompt []int, maxNew int, s *nlp.Sampler, rng *rand.Rand) ([]int, error) {
	out := append([]int(nil), prompt...)
	if d, ok := target.(*Decoder); ok && d.qwen35 != nil {
		// Prime the first sample with the same full prompt batch as
		// Generate. Subsequent windows begin at the first new token.
		logits := make([]float32, d.Vocab())
		var err error
		if d.qwen35.prefix != nil {
			_, err = d.prefillQwen35(prompt, logits, nil, false)
		} else {
			err = d.StepNLastInto(prompt, 0, logits)
		}
		if err != nil {
			return nil, err
		}
		if maxNew > 0 && len(prompt) < d.Ctx() {
			var token int
			if s.Temperature <= 0 {
				token = sampling.Argmax(logits)
			} else {
				token = sampleFrom(speculativeDist(s, logits), rng)
			}
			out = append(out, token)
		}
		return out, nil
	}
	if pos := len(prompt) - 1; pos > 0 {
		if err := prefillSpeculativeCache(target, prompt[:pos]); err != nil {
			return nil, err
		}
	}
	return out, nil
}
