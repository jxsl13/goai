package nn

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/tensor"
)

// GKDLoss is the generalized Jensen-Shannon divergence used by GKD (Agarwal, Vieillard,
// Zhou, Stanczyk, Ramos, Geist & Bachem 2024, "On-Policy Distillation of Language Models",
// arXiv:2306.13649, ICLR'24) for knowledge distillation. With the teacher distribution
// P = softmax(teacherLogits), the student Q = softmax(studentLogits), and the mixture
// M = β·P + (1−β)·Q over the last (vocab) axis:
//
//	JSD^β(P‖Q) = β·KL(P‖M) + (1−β)·KL(Q‖M)          (β ∈ (0,1))
//
// averaged over rows. At β=0.5 this is the symmetric Jensen-Shannon
// divergence. The endpoints explicitly select forward KL(P‖Q) at β=0 and
// reverse KL(Q‖P) at β=1. These can differ from the one-sided limits of
// the unscaled divergence. Both logits are differentiable. β must be in [0,1].
func GKDLoss(ctx *backend.Context, studentLogits, teacherLogits *tensor.Tensor, beta float64) (*tensor.Tensor, error) {
	if studentLogits.Ndim() < 1 || !studentLogits.Shape().Equal(teacherLogits.Shape()) {
		return nil, fmt.Errorf("nn: GKDLoss needs equal-shaped rank≥1 logits, got %v and %v", studentLogits.Shape(), teacherLogits.Shape())
	}
	if beta < 0 || beta > 1 {
		return nil, fmt.Errorf("nn: GKDLoss beta must be in [0,1], got %g", beta)
	}
	if ctx == nil {
		ctx = backend.NewContext()
	}
	//perfscan:ignore PS3024 rdropExec variadic-pack alloc, resource-only; softmax op dominates
	p, err := rdropExec(ctx, backend.OpSoftmax, nil, teacherLogits) // P = teacher
	if err != nil {
		return nil, err
	}
	//perfscan:ignore PS3024 variadic-pack alloc, resource-only; softmax op dominates
	q, err := rdropExec(ctx, backend.OpSoftmax, nil, studentLogits) // Q = student
	if err != nil {
		return nil, err
	}
	// Retain the two softmax outputs for backward. Fuse the vocabulary
	// arithmetic and ordered reduction on ordinary CPU and BLAS tapes.
	if p.Numel() > 0 && p.Dtype() == q.Dtype() && canFuseCPU(ctx, backend.OpGKD, p) {
		return exec1(ctx, backend.OpGKD, backend.GKDAttrs{Beta: beta}, p, q)
	}
	//perfscan:ignore PS3024 variadic-pack alloc, resource-only; log op dominates
	logP, err := rdropExec(ctx, backend.OpLog, nil, p)
	if err != nil {
		return nil, err
	}
	//perfscan:ignore PS3024 variadic-pack alloc, resource-only; log op dominates
	logQ, err := rdropExec(ctx, backend.OpLog, nil, q)
	if err != nil {
		return nil, err
	}

	var terms *tensor.Tensor
	switch beta {
	case 0: // forward KL(P‖Q) = Σ P·(log P − log Q)
		terms, err = klTerms(ctx, p, logP, logQ)
	case 1: // reverse KL(Q‖P) = Σ Q·(log Q − log P)
		terms, err = klTerms(ctx, q, logQ, logP)
	default:
		// M = β·P + (1−β)·Q = Q + β·(P−Q)
		var pmq, m, logM, klP, klQ, scaledQ *tensor.Tensor
		//perfscan:ignore PS3024 variadic-pack alloc, resource-only; vocab-op dominated loss
		if pmq, err = rdropExec(ctx, backend.OpSub, nil, p, q); err != nil {
			return nil, err
		}
		//perfscan:ignore PS3024 variadic-pack alloc, resource-only; axpy op dominates
		if m, err = rdropExec(ctx, backend.OpAXPY, backend.AXPYAttrs{Alpha: beta}, pmq, q); err != nil {
			return nil, err
		}
		//perfscan:ignore PS3024 variadic-pack alloc, resource-only; log op dominates
		if logM, err = rdropExec(ctx, backend.OpLog, nil, m); err != nil {
			return nil, err
		}
		if klP, err = klTerms(ctx, p, logP, logM); err != nil { // P·log(P/M)
			return nil, err
		}
		if klQ, err = klTerms(ctx, q, logQ, logM); err != nil { // Q·log(Q/M)
			return nil, err
		}
		// terms = β·klP + (1−β)·klQ
		//perfscan:ignore PS3024 variadic-pack alloc, resource-only; axpy op dominates
		if scaledQ, err = rdropExec(ctx, backend.OpAXPY, backend.AXPYAttrs{Alpha: 1 - beta}, klQ, tensor.New(klQ.Dtype(), klQ.Shape())); err != nil {
			return nil, err
		}
		//perfscan:ignore PS3024 variadic-pack alloc, resource-only; axpy op dominates
		terms, err = rdropExec(ctx, backend.OpAXPY, backend.AXPYAttrs{Alpha: beta}, klP, scaledQ)
	}
	if err != nil {
		return nil, err
	}

	//perfscan:ignore PS3024 variadic-pack alloc, resource-only; sum op dominates
	total, err := rdropExec(ctx, backend.OpSum, nil, terms) // Σ over all elements
	if err != nil {
		return nil, err
	}
	d := studentLogits.Shape()[studentLogits.Ndim()-1]
	rows := studentLogits.Numel() / d
	// mean over rows
	//perfscan:ignore PS3024 variadic-pack alloc, resource-only; final mean axpy
	return rdropExec(ctx, backend.OpAXPY, backend.AXPYAttrs{Alpha: 1 / float64(rows)}, total, tensor.New(studentLogits.Dtype(), tensor.Shape{}))
}

// klTerms returns the elementwise KL contribution a·(logA − logB) (summed later).
func klTerms(ctx *backend.Context, a, logA, logB *tensor.Tensor) (*tensor.Tensor, error) {
	//perfscan:ignore PS3024 klTerms variadic-pack alloc, resource-only; sub op dominates
	diff, err := rdropExec(ctx, backend.OpSub, nil, logA, logB)
	if err != nil {
		return nil, err
	}
	//perfscan:ignore PS3024 variadic-pack alloc, resource-only; mul op dominates
	return rdropExec(ctx, backend.OpMul, nil, a, diff)
}
