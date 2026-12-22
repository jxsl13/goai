package gpu

import (
	"slices"

	"github.com/jxsl13/goai/internal/sampling"
)

type deviceArgmaxRows interface {
	ArgmaxRowsInto(width int, indices []int32) error
}

type greedyWindowStepper interface {
	stepGreedyWindow(tokens []int, pos int, indices []int32) (bool, error)
}

type greedyTokenStepper interface {
	stepGreedyToken(token, pos int) (int, bool, error)
}

func (d *Decoder) stepGreedyToken(token, pos int) (int, bool, error) {
	return stepGreedyIndex(token, pos, d.v, d.logits.b, d.stepInto)
}

func (d *GPTDecoder) stepGreedyToken(token, pos int) (int, bool, error) {
	return stepGreedyIndex(token, pos, d.v, d.logits.b, func(token, pos int) error {
		return d.stepInto(token, pos, true)
	})
}

func stepGreedyIndex(token, pos, vocab int, logits buffer, step func(int, int) error) (int, bool, error) {
	argmax, ok := logits.(deviceArgmaxNer)
	if !ok {
		return 0, false, nil
	}
	if err := step(token, pos); err != nil {
		return 0, true, err
	}
	index, err := argmax.ArgmaxN(vocab)
	return index, true, err
}

func (d *Decoder) stepGreedyWindow(tokens []int, pos int, indices []int32) (bool, error) {
	if d.hasUncheckpointedRecurrentState() {
		return false, nil
	}
	rows := d.prefillChunkRows(pos, len(tokens))
	if rows < len(tokens) {
		if len(indices) != len(tokens) {
			return false, nil
		}
		if _, ok := d.logits.b.(deviceArgmaxRows); !ok {
			return false, nil
		}
		if err := d.validatePrefill(tokens, pos); err != nil {
			return true, err
		}
		for rows < len(tokens) {
			used, err := stepGreedyRows(tokens[:rows], pos, indices[:rows], d.v, d.logits.b, d.logitsRows, &d.fullLogits, d.stepNInto)
			if err != nil || !used {
				return used, err
			}
			pos += rows
			tokens, indices = tokens[rows:], indices[rows:]
			rows = d.prefillChunkRows(pos, len(tokens))
		}
	}
	return stepGreedyRows(tokens, pos, indices, d.v, d.logits.b, d.logitsRows, &d.fullLogits, d.stepNInto)
}

func (d *GPTDecoder) stepGreedyWindow(tokens []int, pos int, indices []int32) (bool, error) {
	return stepGreedyRows(tokens, pos, indices, d.v, d.logits.b, d.logitsRows, &d.fullLogits, d.gptStepNInto)
}

func stepGreedyRows(tokens []int, pos int, indices []int32, vocab int, logits buffer, residentRows int, overflow *growBuffer, step func([]int, int, bool, []float32) error) (bool, error) {
	if _, ok := logits.(deviceArgmaxRows); !ok {
		return false, nil
	}
	if err := step(tokens, pos, false, nil); err != nil {
		return true, err
	}
	if len(tokens) > residentRows {
		logits = overflow.b
	}
	if sampler, ok := logits.(deviceArgmaxRows); ok {
		return true, sampler.ArgmaxRowsInto(vocab, indices)
	}
	// A backend can use a different storage implementation for expanded rows.
	host := make([]float32, len(tokens)*vocab)
	if err := logits.DownloadF32(host); err != nil {
		return true, err
	}
	for row := range indices {
		indices[row] = int32(sampling.Argmax(host[row*vocab : (row+1)*vocab]))
	}
	return true, nil
}

type greedyVerifier struct {
	target   Stepper
	device   greedyWindowStepper
	single   greedyTokenStepper
	indices  []int32
	accepted []int
}

func newGreedyVerifier(target Stepper) greedyVerifier {
	v := greedyVerifier{target: target}
	if !deviceTopKSamplingDisabled() {
		v.device, _ = target.(greedyWindowStepper)
		v.single, _ = target.(greedyTokenStepper)
	}
	return v
}

func (v *greedyVerifier) verify(tokens []int, pos int) ([]int, error) {
	if len(tokens) == 1 && v.single != nil {
		token, used, err := v.single.stepGreedyToken(tokens[0], pos)
		if err != nil {
			return nil, err
		}
		if used {
			v.accepted = append(v.accepted[:0], token)
			return v.accepted, nil
		}
	}
	if v.device != nil {
		v.indices = slices.Grow(v.indices[:0], len(tokens))[:len(tokens)]
		used, err := v.device.stepGreedyWindow(tokens, pos, v.indices)
		if err != nil {
			return nil, err
		}
		if used {
			v.accepted = acceptLookupRows(v.accepted[:0], tokens, v.indices)
			return v.accepted, nil
		}
	}
	logits, err := v.target.StepN(tokens, pos)
	if err != nil {
		return nil, err
	}
	return verifyGreedyWindow(logits, v.target.Vocab(), tokens[1:]), nil
}

func acceptLookupRows(out, window []int, indices []int32) []int {
	for row, index := range indices {
		token := int(index)
		out = append(out, token)
		if row+1 < len(window) && token != window[row+1] {
			break
		}
	}
	return out
}
