package nn

import (
	"fmt"

	"github.com/jxsl13/goai/tensor"
)

type grokfastUpdate struct {
	ema            *Grokfast
	slot           *tensor.Tensor
	raw            []uint16
	lambda, div    float64
	evict, amplify bool
}

func (f *grokfastUpdate) run(out, grad *tensor.Tensor, state []float64) error {
	if !grad.Shape().Equal(out.Shape()) {
		return fmt.Errorf("nn: Grokfast gradient shape %v != parameter %v", grad.Shape(), out.Shape())
	}
	// The base optimizer may return a view of the previous output.
	// Read that input before overwriting any of the shared coordinates.
	if optimizerStorageOverlaps(out, grad) {
		grad = grad.Cast(grad.Dtype())
	} else if !grad.IsContiguous() && grad.Ndim() != 2 {
		grad = grad.Contiguous()
	}
	// A half slot always matches the source format. Copy its original
	// words directly, including subnormals and NaN payloads.
	if f.slot != nil && f.slot.Dtype().IsFloat16() {
		f.raw = flatHalf(grad)
	}
	u := mixedUpdate{filter: f, m: state}
	if !u.run(out, grad) {
		return fmt.Errorf("nn: invalid Grokfast output layout")
	}
	return nil
}

func grokfastTile[T float32 | float64](out, grad []T, state []float64, base int, f *grokfastUpdate) {
	if e := f.ema; e != nil {
		alpha := e.Alpha
		for i := grokfastPrefix(out, grad, state, nil, f); i < len(grad); i++ {
			v := grad[i]
			gv := float64(v)
			prev := state[i]
			if !e.inited {
				prev = gv
			}
			state[i] = alpha*prev + float64((1-alpha)*gv)
			out[i] = T(gv + f.lambda*state[i])
		}
		return
	}
	var tmp [stepTile]T
	end := base + len(grad)
	var history []T
	if f.evict {
		history = loadStepTile(f.slot, base, end, tmp[:len(grad)])
	} else {
		history = stepDestination(f.slot, base, end, tmp[:len(grad)])
	}
	for i := grokfastPrefix(out, grad, state, history, f); i < len(grad); i++ {
		v := grad[i]
		s := state[i]
		if f.evict {
			s -= float64(history[i])
		}
		history[i] = v
		gv := float64(v)
		s += gv
		state[i] = s
		if f.amplify {
			gv += f.lambda * (s / f.div)
		}
		out[i] = T(gv)
	}
	if f.raw != nil {
		copy(f.slot.Storage().U16()[base:end], f.raw[base:end])
	} else {
		storeStepTile(f.slot, base, end, history)
	}
}
