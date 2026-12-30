package autograd

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/hostmoe"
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
