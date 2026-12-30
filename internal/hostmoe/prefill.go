// Package hostmoe gathers and combines token rows for CPU mixture-of-experts layers.
package hostmoe

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// Route is one token selected for an expert, in input order.
type Route struct {
	Row    int
	Weight float64
}

// Project evaluates the expert on a packed batch of its selected input rows.
type Project func(expert int, batch *tensor.Tensor) (*tensor.Tensor, error)

// Kernel runs an eager prefill for routes grouped in ascending expert order.
type Kernel func(x *tensor.Tensor, routes [][]Route, project Project) (*tensor.Tensor, error)

// Provider supplies an opt-in kernel only for its concrete backend. A wrapper
// embedding that backend can override individual operations and must dispatch them.
type Provider[B interface {
	backend.Backend
	comparable
}] struct{}

func (Provider[B]) hostExpertPrefill(active backend.Backend) Kernel {
	if _, ok := active.(B); !ok {
		return nil
	}
	registered, _ := backend.Get(active.Name())
	if active != registered {
		return nil
	}
	return run
}

// Select returns a kernel only when the active backend handles eager host routing itself.
func Select(ctx *backend.Context, x *tensor.Tensor, experts int) Kernel {
	if ctx.Recorder != nil || experts == 0 {
		return nil
	}
	return selectHost(ctx, x)
}

// SupportsPackedRouting reports whether the same concrete host backend
// can group recorded routing operations without bypassing explicit routes.
func SupportsPackedRouting(ctx *backend.Context, x *tensor.Tensor) bool {
	return selectHost(ctx, x) != nil
}

func selectHost(ctx *backend.Context, x *tensor.Tensor) Kernel {
	if ctx.HasOpBackendOverrides() {
		return nil
	}
	if x.Device() != tensor.CPU() || (x.Dtype() != tensor.F32 && x.Dtype() != tensor.F64) {
		return nil
	}
	if b, ok := ctx.Backend.(interface{ hostExpertPrefill(backend.Backend) Kernel }); ok {
		return b.hostExpertPrefill(ctx.Backend)
	}
	return nil
}

func run(x *tensor.Tensor, routes [][]Route, project Project) (*tensor.Tensor, error) {
	if x.Dtype() == tensor.F64 {
		return forward(x, routes, project, (*tensor.Storage).F64)
	}
	return forward(x, routes, project, (*tensor.Storage).F32)
}

func forward[T float32 | float64](x *tensor.Tensor, routes [][]Route, expert Project, values func(*tensor.Storage) []T) (*tensor.Tensor, error) {
	src := x.Contiguous()
	tokens, dim := x.Shape()[0], x.Shape()[1]
	input := values(src.Storage())
	out := tensor.New(x.Dtype(), tensor.Shape{tokens, dim})
	result := values(out.Storage())
	// Experts read immutable weights and produce disjoint batches. Reduce their
	// outputs afterwards in expert order, independent of how workers finish.
	type partial struct {
		values []T
		err    error
	}
	partials := make([]partial, len(routes))
	evaluate := func(lo, hi int) {
		for e := lo; e < hi; e++ {
			group := routes[e]
			if len(group) == 0 {
				continue
			}
			batch := src
			if len(group) < tokens {
				batch = tensor.New(x.Dtype(), tensor.Shape{len(group), dim})
				packed := values(batch.Storage())
				for i, route := range group {
					t := route.Row
					copy(packed[i*dim:(i+1)*dim], input[t*dim:(t+1)*dim])
				}
			}
			y, err := expert(e, batch)
			if err != nil {
				partials[e].err = err
				continue
			}
			if y.Dtype() != x.Dtype() || !y.Shape().Equal(tensor.Shape{len(group), dim}) {
				partials[e].err = fmt.Errorf("nn: expert %d returned %v %v, want %v [%d %d]", e, y.Dtype(), y.Shape(), x.Dtype(), len(group), dim)
				continue
			}
			partials[e].values = values(y.Contiguous().Storage())
		}
	}
	// Long sequences or dense routing can produce many full-size expert
	// outputs. Reduce consecutive groups as soon as their buffers reach the
	// budget. A single expert with more rows still runs in one batch.
	maxBufferedValues := 1 << 20 // 8 MiB of F64
	if x.Dtype() == tensor.F32 {
		// Larger groups keep expert work available across more workers
		// between reductions.
		maxBufferedValues = 4 << 20 // 16 MiB of F32
	}
	maxRows := maxBufferedValues / max(1, dim)
	for first := 0; first < len(routes); {
		last := first + 1
		rows := len(routes[first])
		for last < len(routes) && rows+len(routes[last]) <= maxRows {
			rows += len(routes[last])
			last++
		}
		if last-first >= 4 && rows*dim >= 2048 {
			parallel.Rows(last-first, func(lo, hi int) { evaluate(first+lo, first+hi) })
		} else {
			evaluate(first, last)
		}
		for e := first; e < last; e++ {
			if partials[e].err != nil {
				return nil, partials[e].err
			}
			v := partials[e].values
			for i, route := range routes[e] {
				t := route.Row
				dst := result[t*dim : (t+1)*dim]
				w := T(route.Weight)
				for j, a := range v[i*dim : (i+1)*dim] {
					// Round the product as in the separate multiply and add ops.
					dst[j] += T(a * w)
				}
			}
			partials[e].values = nil
		}
		first = last
	}
	return out, nil
}
