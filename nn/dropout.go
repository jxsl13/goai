package nn

import (
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/tensor"
)

// Dropout is inverted dropout (Srivastava, Hinton et al. 2014). During training it
// zeros each activation independently with probability Rate (the DROP probability)
// and scales the survivors by 1/(1−Rate); at evaluation it is the identity, so the
// forward pass needs no rescaling. Because E[out]=x (§R55), the layer changes the
// training signal but not the expected activation.
//
// MODE DEFAULTS TO TRAINING, AND NOTHING SWITCHES IT FOR YOU. A freshly built
// Dropout has Training == true, so if you run inference without switching modes,
// dropout keeps firing and your predictions are noisy — silently, with no error.
// Before predicting, call [Dropout.Eval] on the layer, or [SetTrain](model, false)
// / [Sequential.Eval] on the model that contains it, which propagate to every
// nested mode-dependent layer. Call [Dropout.Train] (or SetTrain(model, true)) to
// resume training. See [Mode] for the opt-in interface and [SetTrain] for the one
// case a generic walk cannot reach.
//
// It carries no learnable parameters and is implemented as an elementwise multiply
// by a fresh Bernoulli mask through the recording context, so its gradient comes
// entirely from the Mul VJP: ∂L/∂x = mask ⊙ ∂L/∂out (gradient flows only through
// the kept, up-scaled units).
type Dropout struct {
	Rate     float64 // probability of dropping a unit, in [0,1)
	Training bool    // when false, Forward is the identity (inference)
	pcg      *rand.PCG
}

// NewDropout builds a dropout layer with the given drop rate, in training mode.
// The seed makes the mask sequence deterministic. Panics on an out-of-range rate.
func NewDropout(rate float64, seed uint64) *Dropout {
	if rate < 0 || rate >= 1 {
		panic(fmt.Sprintf("nn: dropout rate %g out of [0,1)", rate))
	}
	pcg := rand.NewPCG(seed, 0xd709)
	return &Dropout{Rate: rate, Training: true, pcg: pcg}
}

// Train and Eval toggle the mode. In eval mode Forward is the identity.

// Train switches the layer to training mode (dropout active).
func (d *Dropout) Train() { d.Training = true }

// Eval switches the layer to evaluation mode (Forward is the identity).
func (d *Dropout) Eval() { d.Training = false }

// Forward applies inverted dropout in training mode, or returns x unchanged in
// eval mode (or when Rate is 0). The mask is a fresh Bernoulli(1−Rate)/(1−Rate)
// tensor multiplied into x through ctx, so autograd differentiates it via Mul.
func (d *Dropout) Forward(ctx *backend.Context, x *tensor.Tensor) (*tensor.Tensor, error) {
	if !d.Training || d.Rate == 0 {
		return x, nil
	}
	mask := tensor.New(x.Dtype(), x.Shape())
	fillDropoutMask(mask, d.pcg, d.Rate)
	return applyTrainingMask(ctx, x, mask)
}

// Params returns nil — dropout has no learnable parameters.
func (d *Dropout) Params() []*tensor.Tensor { return nil }

func fillDropoutMask(mask *tensor.Tensor, src *rand.PCG, rate float64) {
	threshold := maskThreshold(rate)
	scale := 1 / (1 - rate)
	switch mask.Dtype() {
	case tensor.F64:
		fillMask(mask.Storage().F64(), src, threshold, scale)
	case tensor.F32:
		fillMask(mask.Storage().F32(), src, threshold, float32(scale))
	default:
		// The original half loop tested draw < rate, including for NaN.
		if math.IsNaN(rate) {
			threshold = 0
		}
		v := half.NarrowF16(float32(scale))
		if mask.Dtype() == tensor.BF16 {
			v = half.NarrowBF16(float32(scale))
		}
		fillMask(mask.Storage().U16(), src, threshold, v)
	}
}

func fillMask[T float32 | float64 | uint16](dst []T, src *rand.PCG, threshold uint64, scale T) {
	maskRows(src, len(dst), func(r *rand.PCG, lo, hi int) {
		var buf [stepTile]uint64
		for start := lo; start < hi; start += stepTile {
			end := min(hi, start+stepTile)
			keep := buf[:end-start]
			maskBlock(r, threshold, keep)
			switch out := any(dst[start:end]).(type) {
			case []float32:
				v := math.Float32bits(float32(scale))
				for i, k := range keep {
					out[i] = math.Float32frombits(v & uint32(k))
				}
			case []float64:
				v := math.Float64bits(float64(scale))
				for i, k := range keep {
					out[i] = math.Float64frombits(v & k)
				}
			case []uint16:
				for i, k := range keep {
					out[i] = uint16(scale) & uint16(k)
				}
			}
		}
	})
}

// Without a tape the freshly generated mask can hold the result.
// Recording must retain the original mask for the input gradient.
// Half kernels may need to replay NaNs, so keep their sources separate.
func applyTrainingMask(ctx *backend.Context, x, mask *tensor.Tensor) (*tensor.Tensor, error) {
	inputs := []*tensor.Tensor{x, mask}
	if ctx != nil && ctx.Recorder == nil && !ctx.HasOpBackendOverrides() && !x.Dtype().IsFloat16() {
		if cpu, ok := backend.Get(backend.CPU); ok && ctx.Backend == cpu {
			if err := backend.ExecuteInto(ctx, backend.OpMul, inputs, []*tensor.Tensor{mask}, nil); err != nil {
				return nil, err
			}
			return mask, nil
		}
	}
	out, err := backend.Execute(ctx, backend.OpMul, inputs, nil)
	if err != nil {
		return nil, err
	}
	return out[0], nil
}
