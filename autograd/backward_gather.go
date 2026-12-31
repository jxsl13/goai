package autograd

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/hostmoe"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// backwardGatherGroup handles consecutive host lookups into one table
// with disjoint slices of the same index vector. Pack cotangents in reverse
// tape order. Strictly increasing IDs within each lookup ensure that each
// row receives at most one addition per node, preserving FP32 rounding.
func (t *Tape) backwardGatherGroup(last int, uses gradientUses) (int, error) {
	n, prevNode := t.nodes[last], t.nodes[last-1]
	if len(n.inputs) != 2 || len(prevNode.inputs) != 2 {
		return 0, nil
	}
	table, idx := n.inputs[0], n.inputs[1]
	if prevNode.inputs[0] != table || prevNode.inputs[1].Storage() != idx.Storage() ||
		!uses[table].needed || t.grads[table] != nil || idx.Dtype() != tensor.F64 ||
		!hostmoe.SupportsPackedRouting(t.exec, table) {
		return 0, nil
	}
	end := idx.Offset() + idx.Numel()
	var ids, grads []*tensor.Tensor
	for i := last; i >= 0; i-- {
		entry := t.nodes[i]
		if entry.op != backend.OpEmbed || len(entry.inputs) != 2 || len(entry.outputs) != 1 || entry.inputs[0] != table {
			break
		}
		part := entry.inputs[1]
		if part.Storage() != idx.Storage() || part.Ndim() != 1 || part.Numel() == 0 || !part.IsContiguous() || part.Offset()+part.Numel() != end {
			break
		}
		grad := t.grads[entry.outputs[0]]
		if grad == nil || grad.Dtype() != table.Dtype() || grad.Device() != tensor.CPU() || !grad.Shape().Equal(entry.outputs[0].Shape()) {
			return 0, nil
		}
		prev := -1
		for _, v := range part.Storage().F64()[part.Offset():end] {
			row := int(v)
			if row <= prev || row >= table.Shape()[0] {
				return 0, nil
			}
			prev = row
		}
		ids = append(ids, part)
		grads = append(grads, grad)
		end = part.Offset()
	}
	if len(ids) < 2 {
		return 0, nil
	}
	indices, err := exec1(t.exec, backend.OpConcat, ids...)
	if err != nil {
		return 0, err
	}
	upstream, err := exec1(t.exec, backend.OpConcat, grads...)
	if err != nil {
		return 0, err
	}
	dx, err := exec1(t.exec, backend.OpEmbedBackward, table, indices, upstream)
	if err != nil {
		return 0, fmt.Errorf("autograd: grouped embed backward: %w", err)
	}
	t.grads[table] = dx
	for i := last; i > last-len(ids); i-- {
		entry := t.nodes[i]
		t.dropConsumedGradients(uses, entry.inputs, i+1)
		t.dropConsumedGradients(uses, entry.outputs, i+1)
		t.nodes[i] = node{}
	}
	return len(ids), nil
}

// sharedScatter accumulates directly into a private gradient of a leaf
// embedding table. Borrowed gradients, including checkpoint seeds, stay
// on the ordinary path. After a fallback the result may be shared.
func (t *Tape) sharedScatter(n node, g *tensor.Tensor, uses gradientUses, use gradientUse) (bool, error) {
	table, ids := n.inputs[0], n.inputs[1]
	dst := t.grads[table]
	first := use.gather == sharedGather
	// If positions outnumber table elements the index chains alone
	// can cost more memory than the original scatter.
	if (first && dst != nil) || (!first && dst == nil) ||
		!hostmoe.SupportsPackedRouting(t.exec, table) ||
		ids.Device() != tensor.CPU() || g.Device() != tensor.CPU() || g.Dtype() != table.Dtype() ||
		table.Ndim() != 2 || ids.Ndim() != 1 || g.Ndim() != 2 || g.Shape()[0] != ids.Numel() ||
		g.Shape()[1] != table.Shape()[1] || !g.IsContiguous() || ids.Numel() > table.Numel() {
		use.gather = otherUse
		uses[table] = use
		return false, nil
	}
	if first {
		dst = tensor.New(table.Dtype(), table.Shape())
		t.grads[table] = dst
	} else if use.gather == privateProjection {
		// Dense addition adds positive zero even to untouched rows.
		// Preserve that behavior for signed zero and signaling NaNs.
		if table.Dtype() == tensor.F32 {
			addScatterZero(dst.Storage().F32())
		} else {
			addScatterZero(dst.Storage().F64())
		}
	}
	use.gather = privateScatter
	uses[table] = use
	rows, d := table.Shape()[0], table.Shape()[1]
	var err error
	if table.Dtype() == tensor.F32 {
		err = scatterLookup(dst.Storage().F32(), g.Storage().F32()[g.Offset():][:g.Numel()], ids, rows, d, first)
	} else {
		err = scatterLookup(dst.Storage().F64(), g.Storage().F64()[g.Offset():][:g.Numel()], ids, rows, d, first)
	}
	if err != nil {
		return true, fmt.Errorf("autograd: VJP %v: %w", n.op, err)
	}
	return true, nil
}

// Each individual lookup sums its repeated IDs before the tape adds
// that lookup to the running gradient. Group positions by row without
// changing either reduction order. Only one scratch row is needed.
func scatterLookup[T float32 | float64](dst, g []T, ids *tensor.Tensor, rows, d int, first bool) error {
	count := ids.Numel()
	if first {
		for i := range count {
			row := int(ids.AtF64(i))
			if row < 0 || row >= rows {
				return fmt.Errorf("embed-backward index %d out of range [0,%d)", row, rows)
			}
			addLookupRow(dst[row*d:][:d], g[i*d:][:d])
		}
		return nil
	}
	// Linked lists use one-based positions so zero terminates a chain.
	heads := make(map[int]int, min(rows, count))
	next := make([]int, count)
	for i := count - 1; i >= 0; i-- {
		row := int(ids.AtF64(i))
		if row < 0 || row >= rows {
			return fmt.Errorf("embed-backward index %d out of range [0,%d)", row, rows)
		}
		next[i] = heads[row]
		heads[row] = i + 1
	}
	var tmp []T
	for row, head := range heads {
		out := dst[row*d:][:d]
		if next[head-1] == 0 {
			addLookupRow(out, g[(head-1)*d:][:d])
			continue
		}
		if tmp == nil {
			tmp = make([]T, d)
		} else {
			clear(tmp)
		}
		for pos := head; pos != 0; pos = next[pos-1] {
			addLookupRow(tmp, g[(pos-1)*d:][:d])
		}
		addLookupRow(out, tmp)
	}
	return nil
}

func addLookupRow[T float32 | float64](dst, g []T) {
	for j, v := range g {
		dst[j] = T(float64(dst[j]) + float64(v))
	}
}

func addScatterZero[T float32 | float64](dst []T) {
	work := func(lo, hi int) {
		for i := lo; i < hi; i++ {
			dst[i] += 0
		}
	}
	if len(dst) < 1<<16 {
		work(0, len(dst))
		return
	}
	parallel.Rows(len(dst), work)
}
