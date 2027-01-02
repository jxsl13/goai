package nn

import (
	"fmt"
	"sort"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/tensor"
)

// Model soups (Wortsman, Ilharco, Gadre, Roelofs, Gontijo-Lopes, Morcos, Namkoong, Farhadi,
// Carmon, Kornblith & Schmidt 2022, "Model soups: averaging weights of multiple fine-tuned models
// improves accuracy without increasing inference time", ICML, arXiv:2203.05482). Averaging the
// WEIGHTS of several models fine-tuned from the same pretrained initialization (with different
// hyperparameters/seeds/augmentations) often beats the single best model — at NO extra inference
// cost, since the soup is one model. Unlike SWA/EMA (nn.SWA/nn.EMA), which average snapshots along
// ONE training run, a soup averages INDEPENDENT fine-tunes; unlike TIES/DARE it is a plain mean.
//
// UniformSoup averages all candidates; GreedySoup (Algorithm 1) adds candidates one at a time in
// decreasing validation-accuracy order, keeping each only when it does not lower the soup's
// held-out accuracy — so the greedy soup never underperforms the best individual model on that set.

// UniformSoup returns the unweighted elementwise average of every model's parameters. Each entry
// of models is a parallel list of parameter tensors with matching shapes/dtypes.
func UniformSoup(models [][]*tensor.Tensor) ([]*tensor.Tensor, error) {
	if err := checkModels(models); err != nil {
		return nil, err
	}
	idx := make([]int, len(models))
	for i := range idx {
		idx[i] = i
	}
	return soupMean(models, idx, nil, 0), nil
}

// GreedySoup builds a soup by greedy selection (Algorithm 1). It sorts the candidate models by
// DECREASING valAcc, then walks them in that order, adding each to the ingredient set only if the
// uniform average of the ingredients-so-far PLUS that model scores ≥ the current ingredients'
// average under eval (the held-out accuracy of a soup, supplied by the caller). The first (best)
// model is always taken. It returns the averaged soup weights and the accepted ORIGINAL model
// indices in the order they were added (always non-empty). eval is called on candidate averaged
// weights; higher is better. Each trial is independent. While selecting,
// keep the input checkpoints fixed. Once two models are accepted with
// at least two trials remaining, an FP64 running sum uses eight bytes
// per weight to avoid repeatedly reading the accepted checkpoints.
func GreedySoup(models [][]*tensor.Tensor, valAcc []float64, eval func([]*tensor.Tensor) float64) (soup []*tensor.Tensor, chosen []int, err error) {
	if err := checkModels(models); err != nil {
		return nil, nil, err
	}
	if len(valAcc) != len(models) {
		return nil, nil, fmt.Errorf("nn: GreedySoup needs one valAcc per model, got %d for %d models", len(valAcc), len(models))
	}
	if eval == nil {
		return nil, nil, fmt.Errorf("nn: GreedySoup needs a non-nil eval")
	}
	// order = model indices sorted by decreasing validation accuracy (stable on ties).
	order := make([]int, len(models))
	for i := range order {
		order[i] = i
	}
	//perfscan:ignore PS3002,PS6009 tiny n (models), eval-dominated cold merge path | tiny n cold model-merge sort
	sort.SliceStable(order, func(a, b int) bool { return valAcc[order[a]] > valAcc[order[b]] })

	chosen = make([]int, 0, len(models))
	var sums [][]float64
	cached := 0
	var best float64
	for i, m := range order {
		// Defer committing the last accepted model to the next pass.
		// Never subtract a rejected trial from a rounded running sum.
		if sums == nil && len(chosen) >= 2 && len(order)-i >= 2 {
			sums = zeroLike(models[0])
		}
		trial := append(chosen, m)
		candidate := soupMean(models, trial, sums, cached)
		if sums != nil {
			cached = len(chosen)
		}
		if score := eval(candidate); i == 0 || score >= best {
			chosen, best = trial, score
		}
	}
	return soupMean(models, chosen, sums, cached), chosen, nil
}

// checkModels validates a non-empty model list with a consistent parameter layout.
func checkModels(models [][]*tensor.Tensor) error {
	if len(models) == 0 {
		return fmt.Errorf("nn: model soup needs ≥1 model")
	}
	ref := models[0]
	if len(ref) == 0 {
		return fmt.Errorf("nn: model soup model 0 has no parameters")
	}
	for t, m := range models {
		if len(m) != len(ref) {
			return fmt.Errorf("nn: model soup model %d has %d params, model 0 has %d", t, len(m), len(ref))
		}
		for i := range ref {
			if !m[i].Shape().Equal(ref[i].Shape()) {
				return fmt.Errorf("nn: model soup model %d param %d shape %v != %v", t, i, m[i].Shape(), ref[i].Shape())
			}
			if m[i].Dtype() != ref[i].Dtype() {
				return fmt.Errorf("nn: model soup model %d param %d dtype %v != %v", t, i, m[i].Dtype(), ref[i].Dtype())
			}
		}
	}
	return nil
}

// Start each tile with the exact sum of previously accepted weights, if
// any. Each result owns its storage, including candidates handed to eval.
func soupMean(models [][]*tensor.Tensor, idxs []int, sums [][]float64, cached int) []*tensor.Tensor {
	ref := models[0]
	// Only accepted models may be committed to the prefix. The final
	// return may have no pending model if the last trial was rejected.
	pending := idxs[cached:]
	var commit []int
	if sums != nil && len(pending) > 1 {
		commit, pending = pending[:len(pending)-1], pending[len(pending)-1:]
	}
	out := make([]*tensor.Tensor, len(ref))
	inv := 1 / float64(len(idxs))
	parallel.Rows(len(ref), func(first, last int) {
		for k := first; k < last; k++ {
			p := ref[k]
			dst := tensor.New(p.Dtype(), p.Shape())
			out[k] = dst
			body := func(lo, hi int) {
				var buf [stepTile]float64
				for i := lo; i < hi; i += stepTile {
					end := min(hi, i+stepTile)
					acc := buf[:end-i]
					if sums != nil {
						prefix := sums[k][i:end]
						for j, m := range commit {
							soupAdd(prefix, models[m][k], i, end, cached == 0 && j == 0)
						}
						copy(acc, prefix)
					}
					for j, m := range pending {
						soupAdd(acc, models[m][k], i, end, sums == nil && j == 0)
					}
					soupWrite(dst, i, end, acc, inv)
				}
			}
			if len(ref) == 1 && p.Numel() >= 1<<15 && len(idxs) > 1 && sums == nil {
				parallel.Rows(p.Numel(), body)
			} else if len(ref) == 1 {
				parStep(p.Numel(), body)
			} else {
				body(0, p.Numel())
			}
		}
	})
	return out
}

func soupAdd(acc []float64, x *tensor.Tensor, lo, hi int, first bool) {
	if d := flatF64(x); d != nil {
		accumulateChunk(acc, d[lo:hi], first)
		return
	}
	if d := flatF32(x); d != nil {
		accumulateChunk(acc, d[lo:hi], first)
		return
	}
	if d := flatHalf(x); d != nil {
		done := accumHalfPrefix(acc, d[lo:hi], x.Dtype() == tensor.BF16, first)
		if done == len(acc) {
			return
		}
		lo += done
		acc = acc[done:]
	}
	var tmp [stepTile]float64
	values := mergeValues(x, lo, hi, tmp[:hi-lo])
	accumulateChunk(acc, values, first)
}

func soupWrite(dst *tensor.Tensor, lo, hi int, acc []float64, inv float64) {
	if d := flatF64(dst); d != nil {
		scaleClippedGradients(d[lo:hi], acc, inv)
		return
	}
	if d := flatF32(dst); d != nil {
		accumMeanF32(d[lo:hi], acc, inv)
		return
	}
	var buf [stepTile]float32
	accumMeanF32(buf[:hi-lo], acc, inv)
	storeStepTile(dst, lo, hi, buf[:hi-lo])
}
