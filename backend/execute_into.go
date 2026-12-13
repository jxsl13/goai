package backend

import (
	"fmt"
	"time"

	"github.com/jxsl13/goai/tensor"
)

// ExecuteInto executes op into caller-owned outputs when the selected backend
// exposes a native IntoKernel. It preserves the ordinary Execute dispatch and
// fallback semantics; unsupported into forms run through Execute and copy the
// result into outputs. Outputs must be dense, offset-zero tensors with the same
// shape, dtype, and device kind as the produced values. Contexts with per-op
// routes use the copying path when an output shares storage with an input
// or another output.
//
// A recorder sees the caller-owned outputs, so recorded graphs never retain the
// temporary tensors used by the compatibility fallback.
func ExecuteInto(ctx *Context, op Op, inputs, outputs []*tensor.Tensor, attrs Attrs) error {
	if ctx == nil {
		ctx = NewContext()
	}
	if len(outputs) == 0 {
		return fmt.Errorf("backend: ExecuteInto %v requires at least one output", op)
	}
	if attrs != nil {
		if err := checkAttrs(op, attrs); err != nil {
			return err
		}
	}

	dtype := tensor.Invalid
	if len(inputs) > 0 {
		dtype = inputs[0].Dtype()
	}
	var into IntoKernel
	var kernelCtx *Context
	if hasRoPEProfile(attrs) {
		var err error
		ctx, err = profileRoPEContext(ctx, op, dtype)
		if err != nil {
			return err
		}
		// Resolve the same CPU/reference kernel as Execute, even when the caller
		// has a per-op route to an accelerator without profiled RoPE.
		if ctx.opBackends != nil {
			ctx = newContext(ctx.Backend, ctx.Recorder, nil)
		}
	}
	if ctx.opBackends == nil {
		if table := contextDispatchTable(ctx); table != uncachedDispatchTable {
			resolved, err := cachedDispatch(ctx, op, dtype, table)
			if err != nil {
				return err
			}
			into = outputKernel(resolved.backend, op, dtype)
			kernelCtx = resolved.kernelCtx
		} else if into = outputKernel(ctx.Backend, op, dtype); into != nil {
			// A scoped backend can implement a native destination kernel
			// without owning a registered dispatch table.
			if _, has := ctx.Backend.Kernel(op, dtype); has {
				kernelCtx = ctx
				if ctx.Recorder != nil {
					kernelCtx = ctx.WithRecorder(nil)
				}
			} else {
				into = nil
			}
		}
	} else {
		into, kernelCtx = ctx.routedOutputKernel(op, dtype, inputs, outputs, attrs)
	}
	if into != nil {
		var start time.Time
		if debugTimeOps {
			start = time.Now()
		}
		err := into(kernelCtx, inputs, outputs, attrs)
		if debugTimeOps {
			logOpTime(op, kernelCtx.Backend, inputs, start)
		}
		if err != nil {
			return err
		}
		if ctx.Recorder != nil {
			ctx.Recorder.Record(op, inputs, outputs, attrs)
		}
		return nil
	}

	execCtx := ctx
	if ctx.Recorder != nil {
		execCtx = ctx.WithRecorder(nil)
	}
	produced, err := Execute(execCtx, op, inputs, attrs)
	if err != nil {
		return err
	}
	if err := copyIntoOutputs(outputs, produced); err != nil {
		return err
	}
	if ctx.Recorder != nil {
		ctx.Recorder.Record(op, inputs, outputs, attrs)
	}
	return nil
}

// A context with per-op overrides resolves against the current registry on
// each call. If its selected provider has no ordinary kernel, Execute owns
// the fallback chain. The copy path also preserves overlapping destinations.
func (c *Context) routedOutputKernel(op Op, dtype tensor.Dtype, inputs, outputs []*tensor.Tensor, attrs Attrs) (IntoKernel, *Context) {
	var target Backend
	if name, ok := c.opBackends[op]; ok {
		target = c.routeDestination(name, op, dtype)
	}
	selected := target
	if selected == nil {
		selected = c.Backend
		if selected == nil {
			return nil, nil
		}
		if _, ok := selected.Kernel(op, dtype); !ok {
			return nil, nil
		}
	}
	k := outputKernel(selected, op, dtype)
	if k == nil {
		return nil, nil
	}
	for i, out := range outputs {
		if out == nil {
			return nil, nil
		}
		for _, in := range inputs {
			if in != nil && out.Storage() == in.Storage() {
				return nil, nil
			}
		}
		for _, prior := range outputs[:i] {
			if out.Storage() == prior.Storage() {
				return nil, nil
			}
		}
	}
	if target != nil {
		if observer, ok := c.Backend.(RoutedKernelObserver); ok {
			observer.BeforeRoutedKernel(target, op, inputs, attrs)
		}
	}
	if target == nil && c.Recorder == nil {
		return k, c
	}
	return k, newContext(selected, nil, c.opBackends)
}

func outputKernel(b Backend, op Op, dt tensor.Dtype) IntoKernel {
	if into, ok := b.(IntoBackend); ok {
		if k, ok := into.IntoKernel(op, dt); ok {
			return k
		}
	}
	return nil
}

func copyIntoOutputs(dst, src []*tensor.Tensor) error {
	if len(dst) != len(src) {
		return fmt.Errorf("backend: ExecuteInto output count %d != produced %d", len(dst), len(src))
	}
	for i := range dst {
		d, s := dst[i], src[i]
		if d == nil || s == nil {
			return fmt.Errorf("backend: ExecuteInto output %d is nil", i)
		}
		if d.Dtype() != s.Dtype() || !d.Shape().Equal(s.Shape()) {
			return fmt.Errorf("backend: ExecuteInto output %d has %v/%v, want %v/%v",
				i, d.Shape(), d.Dtype(), s.Shape(), s.Dtype())
		}
		if !d.IsContiguous() || d.Offset() != 0 || d.Device().Kind() != s.Device().Kind() {
			return fmt.Errorf("backend: ExecuteInto output %d must be dense offset-zero on %v", i, s.Device().Kind())
		}
		switch d.Dtype() {
		case tensor.F32, tensor.F64, tensor.F16, tensor.BF16:
		default:
			return fmt.Errorf("backend: ExecuteInto output %d has unsupported dtype %v", i, d.Dtype())
		}
	}
	// A backend may return a view of one of its inputs. Preserve any source
	// a preceding destination would overwrite before the first copy starts.
	var saved []*tensor.Tensor
	for i, s := range src {
		for _, prior := range dst[:i] {
			if s.Storage() != prior.Storage() {
				continue
			}
			if saved == nil {
				saved = append([]*tensor.Tensor(nil), src...)
			}
			if s.IsContiguous() {
				saved[i] = s.Cast(s.Dtype())
			} else {
				saved[i] = s.Contiguous()
			}
			break
		}
	}
	if saved != nil {
		src = saved
	}
	for i, d := range dst {
		s := src[i].Contiguous()
		n := d.Numel()
		switch d.Dtype() {
		case tensor.F32:
			copy(d.Storage().F32()[:n], s.Storage().F32()[:n])
		case tensor.F64:
			copy(d.Storage().F64()[:n], s.Storage().F64()[:n])
		case tensor.F16, tensor.BF16:
			copy(d.Storage().U16()[:n], s.Storage().U16()[:n])
		}
	}
	return nil
}
