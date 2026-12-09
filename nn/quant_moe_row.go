package nn

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/hostmoe"
	"github.com/jxsl13/goai/tensor"
)

// TryQuantMoERow evaluates one eager F32 input row with quantized SwiGLU
// experts. Logits are [1, number of experts]. It uses TopKGating and combines
// the selected outputs in ascending expert order. A false second result asks
// the caller to use its regular operator path, including for recorded graphs,
// heterogeneous output widths or weights bound to a different device. Packed
// CPUQ8K projections use their own worker team and run in expert order.
func TryQuantMoERow(ctx *backend.Context, x, logits *tensor.Tensor, experts []*QuantSwiGLU, topK int) (*tensor.Tensor, bool, error) {
	if ctx == nil || ctx.Backend == nil || ctx.Recorder != nil || ctx.HasOpBackendOverrides() {
		return nil, false, nil
	}
	if x == nil || x.Device() != tensor.CPU() || x.Dtype() != tensor.F32 ||
		x.Ndim() != 2 || x.Shape()[0] != 1 || x.Shape()[1] == 0 {
		return nil, false, nil
	}
	if topK < 1 || len(experts) == 0 || logits == nil || logits.Device() != x.Device() ||
		logits.Dtype() != tensor.F32 || !logits.Shape().Equal(tensor.Shape{1, len(experts)}) {
		return nil, false, nil
	}
	b := backend.Default()
	packed := b.Name() == backend.CPUQ8K && ctx.Backend.Name() == backend.CPUQ8K
	if !packed && (hostmoe.Select(ctx, x, len(experts)) == nil || b != ctx.Backend) {
		return nil, false, nil
	}
	var scratch [256]float64
	selected, weights := TopKGating(hostmoe.GateScores(logits, scratch[:]), topK)
	width := 0
	for _, id := range selected {
		e := experts[id]
		if e == nil || e.Gate == nil || e.Up == nil || e.Down == nil {
			return nil, false, nil
		}
		if e.Gate.In != x.Shape()[1] || e.Up.In != e.Gate.In ||
			e.Gate.Out <= 0 || e.Up.Out != e.Gate.Out || e.Down.In != e.Gate.Out {
			return nil, false, nil
		}
		n := e.Down.Out
		// Bound the simultaneously live output rows independently of untrusted widths.
		if n <= 0 || n > (1<<20)/len(selected) || (width != 0 && n != width) {
			return nil, false, nil
		}
		width = n
	}
	for _, id := range selected {
		e := experts[id]
		// Paired Q4_K reads both raw matrices directly. Leave their lazy handles
		// alone, as in Forward; the down projection still follows its own binding.
		if !e.pairedQ4K(ctx, x, b) && (!e.Gate.hostRowOn(b, ctx.Backend, packed) || !e.Up.hostRowOn(b, ctx.Backend, packed)) {
			return nil, false, nil
		}
		if !e.Down.hostRowOn(b, ctx.Backend, packed) {
			return nil, false, nil
		}
	}
	out, err := hostmoe.DecodeRow(x, selected, weights, !packed, func(id int, in *tensor.Tensor) (*tensor.Tensor, error) {
		return experts[id].forwardOn(ctx, in, b)
	})
	return out, true, err
}

// A handle can outlive a change of backend preference. Unknown resident
// handles may reuse scratch or require serial consumption of every result.
func (q *QuantLinear) hostRowOn(b, active backend.Backend, packed bool) bool {
	q.prepareResident(b)
	if !packed {
		return q.res == nil
	}
	w, ok := q.res.(interface {
		SupportsHostExpertRow(backend.Backend, int, int) bool
	})
	return ok && w.SupportsHostExpertRow(b, q.Out, q.In) && w.SupportsHostExpertRow(active, q.Out, q.In)
}
