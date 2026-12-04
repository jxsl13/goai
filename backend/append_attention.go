package backend

import (
	"fmt"

	"github.com/jxsl13/goai/tensor"
)

// AppendOnlyAttentionBackend can prepare a kernel for one layer of a single
// decoding stream. Every call supplies the complete visible K/V tensors,
// whose previous rows must be unchanged. The kernel may keep a private
// representation of those rows and must return an independent output.
// Create a fresh kernel when replacing the prefix or starting another stream.
type AppendOnlyAttentionBackend interface {
	NewAppendOnlyAttention(dtype tensor.Dtype) (Kernel, bool)
}

// NewAppendOnlyAttention binds a single-query kernel to the context's
// selected attention backend. It returns nil when recording or when the
// selected backend uses ordinary attention. Call the returned function
// sequentially with one layer's growing prefix. Its buffers are owned by
// that function and can be reclaimed when the function is discarded.
func (c *Context) NewAppendOnlyAttention(dtype tensor.Dtype) func(q, k, v *tensor.Tensor, attrs AttnAttrs) (*tensor.Tensor, error) {
	if c == nil || c.Backend == nil || c.Recorder != nil {
		return nil
	}
	dst := c.Backend
	kernelCtx := c
	var observer RoutedKernelObserver
	if name, ok := c.opBackends[OpMHA]; ok {
		if target := c.routeDestination(name, OpMHA, dtype); target != nil {
			dst = target
			kernelCtx = c.WithBackend(dst)
			observer, _ = c.Backend.(RoutedKernelObserver)
		}
	}
	if _, ok := dst.Kernel(OpMHA, dtype); !ok {
		return nil
	}
	p, ok := dst.(AppendOnlyAttentionBackend)
	if !ok {
		return nil
	}
	kernel, ok := p.NewAppendOnlyAttention(dtype)
	if !ok || kernel == nil {
		return nil
	}
	return func(q, k, v *tensor.Tensor, attrs AttnAttrs) (*tensor.Tensor, error) {
		if q == nil || k == nil || v == nil || q.Dtype() != dtype || k.Dtype() != dtype || v.Dtype() != dtype {
			return nil, fmt.Errorf("backend: append-only attention requires three %v tensors", dtype)
		}
		inputs := [3]*tensor.Tensor{q, k, v}
		if observer != nil {
			observer.BeforeRoutedKernel(dst, OpMHA, inputs[:], attrs)
		}
		out, err := kernel(kernelCtx, inputs[:], attrs)
		if err != nil {
			return nil, err
		}
		if len(out) != 1 || out[0] == nil {
			return nil, fmt.Errorf("backend: append-only attention returned %d outputs", len(out))
		}
		return out[0], nil
	}
}
