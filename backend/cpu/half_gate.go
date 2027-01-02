package cpu

import (
	"fmt"
	"math"
	"sync"
	"sync/atomic"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/half"
	"github.com/jxsl13/goai/tensor"
)

type halfGate struct{ op backend.Op }

func init() {
	for _, op := range []backend.Op{backend.OpSiLU, backend.OpSiLUBackward, backend.OpGELU, backend.OpGELUBackward} {
		for _, dt := range []tensor.Dtype{tensor.F16, tensor.BF16} {
			std.add(op, dt, halfGate{op}.run)
		}
	}
}

func (k halfGate) inputs(in []*tensor.Tensor) (*tensor.Tensor, *tensor.Tensor, error) {
	backward := k.op == backend.OpSiLUBackward || k.op == backend.OpGELUBackward
	if (!backward && len(in) != 1) || (backward && len(in) != 2) {
		return nil, nil, fmt.Errorf("cpu: %v got %d inputs", k.op, len(in))
	}
	x := in[0]
	if !x.Dtype().IsFloat16() {
		return nil, nil, fmt.Errorf("cpu: %v requires half storage", k.op)
	}
	if !backward {
		return x, nil, nil
	}
	if !x.Shape().Equal(in[1].Shape()) {
		return nil, nil, fmt.Errorf("cpu: %v gradient shape mismatch", k.op)
	}
	return x, in[1], nil
}

func (k halfGate) run(ctx *backend.Context, in []*tensor.Tensor, _ backend.Attrs) ([]*tensor.Tensor, error) {
	x, g, err := k.inputs(in)
	if err != nil {
		return nil, err
	}
	out := tensor.NewOn(ctx.Device(), x.Dtype(), x.Shape())
	if err := k.write(out, x, g); err != nil {
		return nil, err
	}
	return []*tensor.Tensor{out}, nil
}

func (k halfGate) into(ctx *backend.Context, in, outputs []*tensor.Tensor, _ backend.Attrs) error {
	x, g, err := k.inputs(in)
	if err != nil {
		return err
	}
	if len(outputs) != 1 || outputs[0] == nil {
		return fmt.Errorf("cpu: %v requires one output", k.op)
	}
	out := outputs[0]
	if out.Dtype() != x.Dtype() || !out.Shape().Equal(x.Shape()) || !out.IsContiguous() || out.Offset() != 0 || out.Device().Kind() != ctx.Device().Kind() {
		return fmt.Errorf("cpu: invalid %v destination", k.op)
	}
	x = binarySource(out, x)
	if g != nil && g.Dtype() == x.Dtype() {
		g = binarySource(out, g)
	}
	return k.write(out, x, g)
}

func gateValue(dt tensor.Dtype, w uint16) float64 {
	if dt == tensor.F16 {
		return float64(half.WidenF16(w))
	}
	return float64(half.WidenBF16(w))
}

func gateWord(dt tensor.Dtype, x float64) uint16 {
	if dt == tensor.F16 {
		return half.NarrowF16(float32(x))
	}
	return half.NarrowBF16(float32(x))
}

func (k halfGate) scalar(x, g float64) float64 {
	switch k.op {
	case backend.OpSiLU:
		return x * stableSigmoid64(x)
	case backend.OpSiLUBackward:
		s := stableSigmoid64(x)
		return g * s * (1 + x*(1-s))
	case backend.OpGELU:
		return .5 * x * (1 + math.Erf(x/math.Sqrt2))
	default:
		return geluGradF64(x, g)
	}
}

func (k halfGate) scalarWrite(out, x, g *tensor.Tensor) bool {
	var replay atomic.Bool
	dt := x.Dtype()
	src, dst := halfInput(x), out.Storage().U16()[:x.Numel()]
	var grad []uint16
	if g != nil && g.Dtype() == dt {
		grad = halfInput(g)
	}
	parallelWork(len(src), 8, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			var v float64
			if grad != nil {
				v = gateValue(dt, grad[i])
			} else if g != nil {
				v = g.AtF64(tensor.Unravel(i, g.Shape())...)
			}
			value := gateValue(dt, src[i])
			if math.IsNaN(v) && !(math.Abs(value) <= math.MaxFloat64) {
				replay.Store(true)
			}
			dst[i] = gateWord(dt, k.scalar(value, v))
		}
	})
	return replay.Load()
}

// Every input encoding is a direct index, including subnormals, signed
// zeros and NaNs. Build only the operation and format actually requested.
const halfCodes = 1 << 16

type siluFactors struct{ sigmoid, correction float64 }
type gateTables struct {
	silu, gelu func() *[halfCodes]uint16
	siluGrad   func() *[halfCodes]siluFactors
	geluGrad   func() *[halfCodes]float64
}

func makeGateTables(dt tensor.Dtype) gateTables {
	forward := func(op backend.Op) func() *[halfCodes]uint16 {
		return sync.OnceValue(func() *[halfCodes]uint16 {
			table := new([halfCodes]uint16)
			k := halfGate{op}
			parallelWork(halfCodes, 8, func(lo, hi int) {
				for i := lo; i < hi; i++ {
					table[i] = gateWord(dt, k.scalar(gateValue(dt, uint16(i)), 0))
				}
			})
			return table
		})
	}
	return gateTables{
		silu: forward(backend.OpSiLU),
		gelu: forward(backend.OpGELU),
		siluGrad: sync.OnceValue(func() *[halfCodes]siluFactors {
			table := new([halfCodes]siluFactors)
			parallelWork(halfCodes, 8, func(lo, hi int) {
				for i := lo; i < hi; i++ {
					x := gateValue(dt, uint16(i))
					s := stableSigmoid64(x)
					table[i] = siluFactors{s, 1 + x*(1-s)}
				}
			})
			return table
		}),
		geluGrad: sync.OnceValue(func() *[halfCodes]float64 {
			table := new([halfCodes]float64)
			parallelWork(halfCodes, 8, func(lo, hi int) {
				for i := lo; i < hi; i++ {
					table[i] = geluGradF64(gateValue(dt, uint16(i)), 1)
				}
			})
			return table
		}),
	}
}

var f16Gates = makeGateTables(tensor.F16)
var bf16Gates = makeGateTables(tensor.BF16)

// Two NaNs can have opposite signs or different payloads. Compilers
// may choose different operand registers between scalar, table and
// race builds. Replay these rare cases with the actual reference kernel.
func (k halfGate) write(out, x, g *tensor.Tensor) error {
	if !k.compute(out, x, g) {
		return nil
	}
	ref := backend.Reference()
	if ref == nil {
		k.scalarWrite(out, x, g)
		return nil
	}
	values, err := backend.Execute(backend.NewContext().WithBackend(ref), k.op, []*tensor.Tensor{x, g}, nil)
	if err != nil {
		return err
	}
	copy(out.Storage().U16()[:out.Numel()], values[0].Storage().U16())
	return nil
}

func (k halfGate) compute(out, x, g *tensor.Tensor) bool {
	dt := x.Dtype()
	if x.Numel() < 512 || g != nil && g.Dtype() != dt {
		return k.scalarWrite(out, x, g)
	}
	tables := &f16Gates
	if dt == tensor.BF16 {
		tables = &bf16Gates
	}
	src, dst := halfInput(x), out.Storage().U16()[:x.Numel()]
	if g == nil {
		lookup := tables.silu
		if k.op == backend.OpGELU {
			lookup = tables.gelu
		}
		table := lookup()
		parallel(len(src), func(lo, hi int) {
			for i := lo; i < hi; i++ {
				dst[i] = table[src[i]]
			}
		})
		return false
	}
	grad := halfInput(g)
	var silu *[halfCodes]siluFactors
	var gelu *[halfCodes]float64
	if k.op == backend.OpSiLUBackward {
		silu = tables.siluGrad()
	} else {
		gelu = tables.geluGrad()
	}
	var replay atomic.Bool
	parallelWork(len(src), 2, func(lo, hi int) {
		var buf [1024]float32
		for i := lo; i < hi; i += len(buf) {
			end := min(hi, i+len(buf))
			v := buf[:end-i]
			if dt == tensor.F16 {
				half.WidenF16Words(v, grad[i:end])
			} else {
				half.WidenBF16Words(v, grad[i:end])
			}
			words := src[i:end]
			if silu != nil {
				// Match (g * sigmoid) * correction, with no intermediate narrowing.
				for j, w := range words {
					f := silu[w]
					upstream := float64(v[j])
					if math.IsNaN(upstream) && math.IsNaN(f.correction) {
						replay.Store(true)
					}
					v[j] = float32(upstream * f.sigmoid * f.correction)
				}
			} else {
				for j, w := range words {
					factor, upstream := gelu[w], float64(v[j])
					if math.IsNaN(upstream) && math.IsNaN(factor) {
						replay.Store(true)
					}
					v[j] = float32(upstream * factor)
				}
			}
			if dt == tensor.F16 {
				half.NarrowF16Words(dst[i:end], v)
			} else {
				half.NarrowBF16Words(dst[i:end], v)
			}
		}
	})
	return replay.Load()
}
