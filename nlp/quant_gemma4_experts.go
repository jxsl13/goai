package nlp

import (
	"math"
	"slices"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nn"
	"github.com/jxsl13/goai/tensor"
)

func (m *quantGemmaText) decodeExperts(ctx *backend.Context, st *gemmaTextDecode, r *gemma4Experts, residual, normed, ffn []float32) error {
	rows := len(residual) / m.dim
	scale := float32(1 / math.Sqrt(float64(m.dim)))
	for start := 0; start < len(residual); start += m.dim {
		end := start + m.dim
		rmsNormUnitInto(normed[start:end], residual[start:end], m.epsilon)
		for j, x := range normed[start:end] {
			normed[start+j] = x * scale * r.routerScale[j]
		}
	}
	shape := tensor.Shape{rows, m.dim}
	scores, err := exec1(ctx, backend.OpMatMul, nil, tensor.WrapFloat32(shape, normed), r.router)
	if err != nil {
		return err
	}
	count := len(r.experts)
	if cap(st.routerLogits) < count {
		st.routerLogits = make([]float64, count)
	}
	st.routerLogits = st.routerLogits[:count]
	m.normRows(normed, residual, r.preNorm)
	logits := gemmaTextData(scores)
	if rows > 1 {
		return m.prefillExperts(ctx, st, r, logits, normed, ffn)
	}
	ids, weights := gemma4Route(st.routerLogits, logits, m.topK)
	x := gemmaTextRow(normed)
	clear(st.expertSum)
	for i, id := range ids {
		y, err := gemmaTextGeGLU(ctx, &r.experts[id], x)
		if err != nil {
			return err
		}
		weight := float32(weights[i]) * r.expertScale[id]
		for j, v := range y {
			st.expertSum[j] += v * weight
		}
	}
	m.finishExperts(st.expertSum, ffn, r.postNorm)
	return nil
}

func gemma4Route(dst []float64, scores []float32, count int) ([]int, []float64) {
	for i, score := range scores {
		dst[i] = float64(score)
	}
	return nn.TopKGating(dst, count)
}

func (m *quantGemmaText) finishExperts(sum, ffn, gain []float32) {
	rmsNormInto(sum, sum, gain, m.epsilon)
	for i, v := range sum {
		ffn[i] += v
	}
}

type gemma4RoutedRow struct {
	input, slot int
	weight      float32
}

type gemma4RoutedRows struct {
	assignments [][]gemma4RoutedRow
	input, sums []float32
}

func (m *quantGemmaText) prefillExperts(ctx *backend.Context, st *gemmaTextDecode, r *gemma4Experts, logits, input, ffn []float32) error {
	rows, count := len(input)/m.dim, len(r.experts)
	work := &st.routedRows
	work.assignments = slices.Grow(work.assignments[:0], count)[:count]
	for i, group := range work.assignments {
		work.assignments[i] = group[:0]
	}
	for row := range rows {
		ids, weights := gemma4Route(st.routerLogits, logits[row*count:][:count], m.topK)
		for j, id := range ids {
			work.assignments[id] = append(work.assignments[id], gemma4RoutedRow{
				input: row * m.dim, slot: (row*m.topK + j) * m.dim,
				weight: float32(weights[j]) * r.expertScale[id],
			})
		}
	}
	size := rows * m.topK * m.dim
	work.sums = slices.Grow(work.sums[:0], size)[:size]
	for id, group := range work.assignments {
		if len(group) == 0 {
			continue
		}
		n := len(group) * m.dim
		work.input = slices.Grow(work.input[:0], n)[:n]
		for i, job := range group {
			copy(work.input[i*m.dim:], input[job.input:][:m.dim])
		}
		y, err := gemmaTextGeGLU(ctx, &r.experts[id], tensor.WrapFloat32(tensor.Shape{len(group), m.dim}, work.input))
		if err != nil {
			return err
		}
		for i, job := range group {
			dst := work.sums[job.slot:][:m.dim]
			for j, v := range y[i*m.dim:][:m.dim] {
				dst[j] = v * job.weight
			}
		}
	}
	// Dispatch in expert order and sum in the router's selected order,
	// matching the incremental decoder's reduction.
	for row := range rows {
		clear(st.expertSum)
		for k := range m.topK {
			for j, v := range work.sums[(row*m.topK+k)*m.dim:][:m.dim] {
				st.expertSum[j] += v
			}
		}
		m.finishExperts(st.expertSum, ffn[row*m.dim:][:m.dim], r.postNorm)
	}
	return nil
}
