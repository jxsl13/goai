package classic

import (
	"fmt"
	"math"
)

// CSR is a float64 matrix in compressed sparse row format. Row i uses
// the half-open interval RowPtr[i] to RowPtr[i+1] in ColInd and Values.
// RowPtr starts at zero and ends at len(Values). Equal consecutive
// offsets represent empty rows. Each row has strictly increasing,
// zero-based column indices. Explicit zeros are allowed.
type CSR struct {
	Cols   int       // number of columns, including trailing empty columns
	RowPtr []int     // cumulative entry counts, length number of rows plus one
	ColInd []int     // column of each stored value
	Values []float64 // finite feature values
}

func (x CSR) checkShape() error {
	if x.Cols < 0 || len(x.RowPtr) == 0 || x.RowPtr[0] != 0 || len(x.Values) != len(x.ColInd) || x.RowPtr[len(x.RowPtr)-1] != len(x.Values) {
		return fmt.Errorf("classic: invalid CSR shape or entry counts")
	}
	return nil
}

// Validate and measure the largest feature span without densifying x.
// Index validation also guarantees that each band update stays in bounds.
func (x CSR) validate() (int, error) {
	if err := x.checkShape(); err != nil {
		return 0, err
	}
	if x.validFullRows() {
		return x.Cols, nil
	}
	width := 1
	start := 0
	for i, end := range x.RowPtr[1:] {
		if end < start || end > len(x.Values) {
			return 0, fmt.Errorf("classic: invalid CSR offset at row %d", i)
		}
		prev := -1
		for j := start; j < end; j++ {
			c := x.ColInd[j]
			if c <= prev || c >= x.Cols {
				return 0, fmt.Errorf("classic: invalid or unordered CSR column %d at row %d", c, i)
			}
			if !(math.Abs(x.Values[j]) < math.Inf(1)) {
				return 0, fmt.Errorf("classic: nonfinite CSR value at row %d", i)
			}
			prev = c
		}
		if end > start {
			width = max(width, 1+prev-x.ColInd[start])
		}
		start = end
	}
	return width, nil
}

// FitCSR fits ordinary least squares with an intercept directly from
// compressed sparse rows. The model also accepts dense queries via
// [LinearRegression.Predict]. Inputs are neither retained nor modified.
//
// Supply finite targets, one per row, with more rows than columns.
// The solver uses normal equations as in [LinearRegression.Fit]. A
// narrow feature span permits banded Cholesky. Widely separated active
// columns can require quadratic storage in the feature count.
func (m *LinearRegression) FitCSR(x CSR, y []float64) error {
	d, n := x.Cols, len(y)
	if len(x.RowPtr)-1 != n || n <= d {
		return fmt.Errorf("classic: CSR regression needs matching targets and more rows than features")
	}
	width, err := x.validate()
	if err != nil {
		return err
	}
	for i, v := range y {
		if !(math.Abs(v) < math.Inf(1)) {
			return fmt.Errorf("classic: nonfinite target at row %d", i)
		}
	}
	var fit LinearRegression
	if d > 0 && len(x.Values)/n == d {
		// Strictly ordered indices imply every row contains all columns.
		// Borrow the underlying storage, including explicit zeros.
		rows := make([][]float64, n)
		for i := range rows {
			rows[i] = x.Values[i*d:][:d:d]
		}
		err = fit.Fit(rows, y)
	} else {
		err = fit.fitCSRGram(x, y, width)
	}
	if err != nil {
		return err
	}
	largest := math.Abs(fit.Intercept)
	for _, v := range fit.Coef {
		largest = max(largest, math.Abs(v))
	}
	if !(largest < math.Inf(1)) {
		return fmt.Errorf("classic: nonfinite CSR regression result")
	}
	*m = fit
	return nil
}

func (m *LinearRegression) fitCSRGram(x CSR, y []float64, width int) error {
	d := x.Cols
	g, err := newOLSGram(d, width)
	if err != nil {
		return err
	}
	for i, target := range y {
		start, end := x.RowPtr[i], x.RowPtr[i+1]
		cols, vals := x.ColInd[start:end], x.Values[start:end]
		if len(cols) > 1 && cols[len(cols)-1]-cols[0]+1 == len(cols) {
			g.addRun(cols[0], vals, target)
		} else {
			for a, j := range cols {
				v := vals[a]
				base := g.base(j)
				for b, u := range cols[:a+1] {
					g.data[base+u] += v * vals[b]
				}
				g.sums[j] += v
				g.rhs[j] += v * target
			}
		}
		g.rhs[d] += target
	}
	for j := range d {
		if math.IsInf(g.data[g.base(j)+j], 0) {
			return fmt.Errorf("classic: CSR Gram overflow at column %d", j)
		}
	}
	return g.solve(m, len(y))
}

// PredictCSR predicts one value per compressed sparse row. It accepts
// coefficients from either [LinearRegression.Fit] or [LinearRegression.FitCSR].
// Empty rows predict the intercept.
func (m *LinearRegression) PredictCSR(x CSR) ([]float64, error) {
	if len(m.Coef) != x.Cols {
		return nil, fmt.Errorf("classic: CSR width %d, want %d", x.Cols, len(m.Coef))
	}
	if err := x.checkShape(); err != nil {
		return nil, err
	}
	// Fuse validation with prediction. Accumulate in feature order
	// and discard the private output on an invalid row.
	out := make([]float64, len(x.RowPtr)-1)
	start := 0
	for i, end := range x.RowPtr[1:] {
		if end < start || end > len(x.Values) {
			return nil, fmt.Errorf("classic: invalid CSR offset at row %d", i)
		}
		sum := m.Intercept
		prev := -1
		for j := start; j < end; j++ {
			c, v := x.ColInd[j], x.Values[j]
			if c <= prev || c >= len(m.Coef) || !(math.Abs(v) < math.Inf(1)) {
				return nil, fmt.Errorf("classic: invalid CSR entry %d at row %d", j, i)
			}
			sum += m.Coef[c] * v
			prev = c
		}
		out[i] = sum
		start = end
	}
	return out, nil
}
