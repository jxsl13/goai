package classic

import (
	"fmt"
	"math"

	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

// FitCSR trains multinomial logistic regression from [CSR] observations.
// Labels must be in [0,k). The objective and Newton iterations match
// [SoftmaxRegression.Fit]. Local feature interactions permit a banded
// solve. Scattered columns may still require a quadratic Hessian.
func (m *SoftmaxRegression) FitCSR(x CSR, y []int, k, steps int) error {
	n := len(y)
	if n == 0 || len(x.RowPtr)-1 != n || k < 1 {
		return fmt.Errorf("classic: invalid CSR softmax dimensions")
	}
	if _, err := x.validate(); err != nil {
		return err
	}
	if x.Cols >= math.MaxInt/8/k || n > math.MaxInt/8/k {
		return fmt.Errorf("classic: CSR softmax dimensions too large")
	}
	for _, label := range y {
		if label < 0 || label >= k {
			return fmt.Errorf("classic: label %d out of range [0,%d)", label, k)
		}
	}
	p := (x.Cols + 1) * (k - 1)
	if p > 0 && p > math.MaxInt/8/p {
		return fmt.Errorf("classic: CSR softmax Hessian dimensions too large")
	}
	if x.Cols > 0 && len(x.Values)/n == x.Cols {
		rows := make([][]float64, n)
		for i := range rows {
			rows[i] = x.Values[i*x.Cols:][:x.Cols:x.Cols]
		}
		return m.Fit(rows, y, k, steps)
	}
	sparse := make(softmaxSparse, n)
	data := make([]softmaxEntry, 0, len(x.Values)+n)
	for i, end := range x.RowPtr[1:] {
		start := len(data)
		for j := x.RowPtr[i]; j < end; j++ {
			if v := x.Values[j]; v != 0 {
				data = append(data, softmaxEntry{x.ColInd[j], v})
			}
		}
		data = append(data, softmaxEntry{x.Cols, 1})
		sparse[i] = data[start:len(data):len(data)]
	}
	return m.fitNewton(nil, y, k, steps, sparse)
}

// PredictProbaCSR returns class probabilities for compressed sparse rows.
// It accepts contiguous CPU float64 models from Fit or FitCSR. Empty
// observations use only the model's intercepts.
func (m *SoftmaxRegression) PredictProbaCSR(x CSR) ([][]float64, error) {
	if m.W == nil || m.B == nil || m.W.Ndim() != 2 || m.B.Ndim() != 1 ||
		m.W.Shape()[0] != x.Cols || m.W.Shape()[1] != m.B.Numel() || m.B.Numel() == 0 ||
		m.W.Dtype() != tensor.F64 || m.B.Dtype() != tensor.F64 ||
		m.W.Device().Kind() != tensor.KindCPU || m.B.Device().Kind() != tensor.KindCPU ||
		!m.W.IsContiguous() || !m.B.IsContiguous() {
		return nil, fmt.Errorf("classic: PredictProbaCSR needs matching contiguous float64 CPU weights and bias")
	}
	if _, err := x.validate(); err != nil {
		return nil, err
	}
	n, k := len(x.RowPtr)-1, m.B.Numel()
	if n > math.MaxInt/8/k {
		return nil, fmt.Errorf("classic: CSR softmax output too large")
	}
	if n > 0 && x.Cols > 0 && len(x.Values)/n == x.Cols {
		rows := make([][]float64, n)
		for i := range rows {
			rows[i] = x.Values[i*x.Cols:][:x.Cols:x.Cols]
		}
		return m.PredictProba(rows)
	}
	w := m.W.Storage().F64()[m.W.Offset():]
	bias := m.B.Storage().F64()[m.B.Offset():][:k]
	out := make([][]float64, n)
	data := make([]float64, n*k)
	for i, end := range x.RowPtr[1:] {
		row := data[i*k:][:k:k]
		start := x.RowPtr[i]
		switch k {
		case 2:
			var a, b float64
			for j := start; j < end; j++ {
				v := x.Values[j]
				z := w[2*x.ColInd[j]:][:2]
				a += v * z[0]
				b += v * z[1]
			}
			row[0], row[1] = a, b
		case 3:
			var a, b, c float64
			for j := start; j < end; j++ {
				v := x.Values[j]
				z := w[3*x.ColInd[j]:][:3]
				a += v * z[0]
				b += v * z[1]
				c += v * z[2]
			}
			row[0], row[1], row[2] = a, b, c
		default:
			for j := x.RowPtr[i]; j < end; j++ {
				v := x.Values[j]
				weights := w[x.ColInd[j]*k:][:k]
				for c := range row {
					row[c] += v * weights[c]
				}
			}
		}
		mx := math.Inf(-1)
		for c, b := range bias {
			row[c] += b
			mx = max(mx, row[c])
		}
		inv := 1 / simd.ExpSumF64(row, row, mx)
		for c := range row {
			row[c] *= inv
		}
		out[i] = row
	}
	return out, nil
}
