//go:build cgo && (arm64 || amd64) && (darwin || linux)

package cpuq8k

import (
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/backend/cpu"
	"github.com/jxsl13/goai/tensor"
)

// The ordinary CPU attention kernel can use the same cores as the native
// projection helpers. Park idle helpers before a sufficiently large
// single-query call. The next projection wakes only the helpers it needs.
func (p provider) attention(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
	p.parkForAttention(in, attrs)
	return p.mha(ctx.WithBackend(p.cpu), in, attrs)
}

func (p provider) NewAppendOnlyAttention(dtype tensor.Dtype) (backend.Kernel, bool) {
	b, ok := p.cpu.(backend.AppendOnlyAttentionBackend)
	if !ok {
		return nil, false
	}
	kernel, ok := b.NewAppendOnlyAttention(dtype)
	if !ok {
		return nil, false
	}
	return func(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) ([]*tensor.Tensor, error) {
		return kernel(p.appendAttentionContext(ctx, in, attrs), in, attrs)
	}, true
}

// NewAppendOnlyAttentionInto binds attention to a caller-owned output row.
func (p provider) NewAppendOnlyAttentionInto(dtype tensor.Dtype) (backend.IntoKernel, bool) {
	b, ok := p.cpu.(interface {
		NewAppendOnlyAttentionInto(tensor.Dtype) (backend.IntoKernel, bool)
	})
	if !ok {
		return nil, false
	}
	kernel, ok := b.NewAppendOnlyAttentionInto(dtype)
	if !ok {
		return nil, false
	}
	return func(ctx *backend.Context, in, out []*tensor.Tensor, attrs backend.Attrs) error {
		return kernel(p.appendAttentionContext(ctx, in, attrs), in, out, attrs)
	}, true
}

func (p provider) appendAttentionContext(ctx *backend.Context, in []*tensor.Tensor, attrs backend.Attrs) *backend.Context {
	// The native team can serve the CPU attention kernel directly. That
	// kernel parks the team if the current row needs the ordinary Go path.
	if _, ok := p.cpu.(*cpu.Backend); ok && shouldParkForAttention(in, attrs) {
		if native, ok := ctx.Backend.(*groupedProvider); ok && native.pool == p.pool {
			if _, ok := any(native).(interface {
				RunAppendAttentionRows(int, bool, func(int, int)) bool
			}); ok {
				return ctx
			}
		}
	}
	p.parkForAttention(in, attrs)
	return ctx.WithBackend(p.cpu)
}

// BeforeRoutedKernel yields the projection cores when an explicit CPU
// attention override bypasses the provider's ordinary attention kernel.
func (p provider) BeforeRoutedKernel(destination backend.Backend, op backend.Op, in []*tensor.Tensor, attrs backend.Attrs) {
	if op == backend.OpMHA && destination.Device().Kind() == tensor.KindCPU {
		p.parkForAttention(in, attrs)
	}
}

func (p provider) parkForAttention(in []*tensor.Tensor, attrs backend.Attrs) {
	if p.pool != nil && shouldParkForAttention(in, attrs) {
		p.pool.parkIdle()
	}
}

func shouldParkForAttention(in []*tensor.Tensor, attrs backend.Attrs) bool {
	if len(in) != 3 || in[0] == nil || in[1] == nil || in[0].Ndim() != 2 ||
		in[1].Ndim() != 2 || in[0].Shape()[0] != 1 {
		return false
	}
	width, keys := in[0].Shape()[1], in[1].Shape()[0]
	a, _ := attrs.(backend.AttnAttrs)
	if a.Window > 0 {
		keys = min(keys, a.Window)
	}
	// Use visible key rows so a short sliding window stays on the warm
	// projection path regardless of the total cache length.
	const minElements = 1 << 19
	return width > 0 && keys > (minElements-1)/width
}
