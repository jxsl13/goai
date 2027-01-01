package classic

import (
	"fmt"
	"math"
	"runtime"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

// --- OLS linear regression ---

// LinearRegression fits y = X·coef + intercept by ordinary least squares via
// the normal equations (XᵀX)β = Xᵀy solved with Cholesky. Note: normal
// equations square the condition number vs sklearn's SVD lstsq — parity holds
// to ~1e-8 on well-conditioned data (tolerance justified in the golden test).
type LinearRegression struct {
	Coef      []float64 // fitted per-feature coefficients/weights
	Intercept float64   // fitted bias term
}

// Fit solves OLS for X[n][d], y[n] with an intercept column.
func (m *LinearRegression) Fit(x [][]float64, y []float64) error {
	n := len(x)
	if n == 0 || len(y) != n {
		return fmt.Errorf("classic: bad shapes n=%d len(y)=%d", n, len(y))
	}
	d := len(x[0])
	for _, row := range x {
		if len(row) != d {
			return fmt.Errorf("classic: ragged X")
		}
	}
	be, ok := backend.Get(backend.CPU)
	if !ok {
		return fmt.Errorf("classic: cpu backend unavailable")
	}
	sparse := d <= binaryMaxFeatures && olsLowDensity(x, d)
	if sparse && d >= 128 && n >= 256 {
		if ok, err := m.fitSparseRows(x, y, d); ok {
			return err
		}
	}
	sparse = sparse && d <= olsGramLimit
	// On portable builds a single worker can accumulate sparse outer
	// products faster than packing and counting intersections.
	if d >= 64 && d <= binaryMaxFeatures && n >= 512 && (!sparse || nativeGram4 || runtime.GOMAXPROCS(0) > 1) {
		if columns := olsColumns(x, y, d); columns != nil {
			return m.fitGram(x, y, d, false, columns)
		}
	}
	if !sparse {
		if data, stride := tryDenseGram(x, nil, y); data != nil {
			return m.solveOLSGram(data, stride, d)
		}
	}
	if d <= olsGramLimit {
		// On portable builds the backend wins for larger serial
		// products and wide dense matrices.
		if sparse || nativeGram4 || d <= 32 || d <= 128 && runtime.GOMAXPROCS(0) > 1 && n*d*d >= 1<<18 {
			return m.fitGram(x, y, d, sparse, nil)
		}
	}
	da := d + 1
	// Larger Gram matrices use the backend's blocked matrix multiply.
	xaug := tensor.New(tensor.F64, tensor.Shape{n, da})
	xf := xaug.Storage().F64()
	for r := range n {
		row := x[r]
		base := r * da
		copy(xf[base:base+d], row)
		xf[base+d] = 1
	}
	yt := tensor.New(tensor.F64, tensor.Shape{n, 1})
	copy(yt.Storage().F64(), y)
	ctx := backend.NewContext().WithBackend(be)
	xaugT, err := xaug.Transpose(0, 1)
	if err != nil {
		return err
	}
	gram, err := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{xaugT, xaug}, nil)
	if err != nil {
		return err
	}
	xtyRes, err := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{xaugT, yt}, nil)
	if err != nil {
		return err
	}
	// Both products are private temporaries. Factor the Gram matrix in
	// place and solve directly into the right-hand side.
	gf := gram[0].Storage().F64()
	xtx := make([][]float64, da)
	for i := range xtx {
		xtx[i] = gf[i*da : (i+1)*da : (i+1)*da]
	}
	beta := xtyRes[0].Storage().F64()[:da:da]
	if err := solveGram(xtx, beta, beta, da); err != nil {
		return err
	}
	m.Coef = beta[:d]
	m.Intercept = beta[d]
	return nil
}

// Predict returns X·coef + intercept for each row.
//
// It errors on a row whose width differs from the coefficient vector, matching
// every other estimator in this package. Ranging over the row alone (the former
// behaviour) silently DROPPED the trailing coefficient terms for a short row and
// returned a plausible wrong number with no error — the exact feature-count
// mismatch the sibling estimators reject (§B100).
func (m *LinearRegression) Predict(x [][]float64) ([]float64, error) {
	out := make([]float64, len(x))
	for i, row := range x {
		if len(row) != len(m.Coef) {
			return nil, fmt.Errorf("classic: LinearRegression.Predict row %d width %d, want %d", i, len(row), len(m.Coef))
		}
		if len(x) < 4 {
			sum := m.Intercept
			for j, v := range row {
				sum += m.Coef[j] * v
			}
			out[i] = sum
		}
	}
	if len(x) >= 4 {
		m.predictRows(out, x)
	}
	return out, nil
}

// --- softmax (multinomial logistic) regression ---

// SoftmaxRegression fits multinomial logistic regression without penalty by a
// full multinomial NEWTON / IRLS solver (§B25) — the cross-entropy is strictly
// convex (up to the softmax gauge), so the second-order method converges in a
// handful of iterations to the same optimum as sklearn's
// LogisticRegression(penalty=None) and predicted probabilities agree. Each
// iteration forms the exact gradient g and block-structured Hessian
// H[(a,c),(b,c')] = 1/n·Σ_i xa_i·xb_i·p_ic·(δ_cc' − p_ic') over the (d+1)·k
// augmented weights (intercept as a trailing all-ones column), solves the
// (small) damped system (H + εI)·Δ = g by Cholesky, and takes an Armijo
// line-searched step W ← W − α·Δ. A tiny ridge εI only lifts the softmax gauge
// null space (and any feature collinearity) to keep the system PD; it perturbs
// the step, not the objective, so the fixed point g = 0 — hence the fitted
// probabilities — is unbiased.
type SoftmaxRegression struct {
	W *tensor.Tensor // [d, k]
	B *tensor.Tensor // [k]
}

// Fit trains a k-class multinomial logistic regression for up to steps Newton
// iterations. An Armijo line search chooses the step size.
func (m *SoftmaxRegression) Fit(x [][]float64, y []int, k, steps int) error {
	n := len(x)
	if n == 0 || len(y) != n {
		return fmt.Errorf("classic: bad shapes")
	}
	if k < 1 {
		return fmt.Errorf("classic: k=%d must be ≥1", k)
	}
	d := len(x[0])
	for i := range x {
		if len(x[i]) != d {
			return fmt.Errorf("classic: ragged X")
		}
		if y[i] < 0 || y[i] >= k {
			return fmt.Errorf("classic: label %d out of range [0,%d)", y[i], k)
		}
	}

	return m.fitNewton(x, y, k, steps, compressSoftmax(x, d))
}

func (m *SoftmaxRegression) fitNewton(x [][]float64, y []int, k, steps int, sparse softmaxSparse) error {
	n := len(y)
	var d int
	if sparse != nil {
		d = sparse[0][len(sparse[0])-1].index
	} else {
		d = len(x[0])
	}
	// Augmented design: xa[i] = [x[i]..., 1] so the trailing weight row is the
	// per-class intercept. The softmax has a gauge freedom (adding a per-sample
	// constant to every logit leaves probabilities unchanged), so we fix the
	// last class as the reference (weights ≡ 0) and fit only kEff = k−1 free
	// classes. This removes the Hessian's null space (making it strictly PD) and
	// halves its size, while the predicted probabilities are unchanged — the
	// optimum over the probability simplex is unique regardless of gauge.
	// Parameters are flattened feature-major as theta[a*kEff+c], c∈[0,kEff).
	mAug := d + 1
	kEff := k - 1
	// The last four-feature load may extend past the intercept.
	// Zero padding keeps each load inside the same observation.
	xaStride := (mAug + 3) &^ 3
	finite := true
	var xaFlat []float64
	if sparse == nil {
		xaFlat = make([]float64, n*xaStride)
		for i := range n {
			row := xaFlat[i*xaStride : i*xaStride+mAug : i*xaStride+mAug]
			copy(row, x[i])
			for _, v := range x[i] {
				if !(math.Abs(v) < math.Inf(1)) {
					finite = false
					break
				}
			}
			row[d] = 1
		}
	}
	p := mAug * kEff
	theta := make([]float64, p)

	probFlat := make([]float64, n*k)
	// forward computes softmax probabilities into probFlat and returns mean
	// cross-entropy loss, both from the given weights. The reference class k−1
	// carries logit 0; log-sum-exp keeps the exponentials bounded.
	losses := make([]float64, n)
	forward := func(th []float64) float64 {
		work := func(lo, hi int) {
			batchEnd := lo
			if sparse == nil && mAug >= 8 && (k == 2 || k == 3 || k == 5) {
				for ; batchEnd+4 <= hi; batchEnd += 4 {
					softmaxTrain4(probFlat[batchEnd*k:][:4*k], xaFlat[batchEnd*xaStride:][:4*xaStride], th, xaStride, mAug, k)
				}
			}
			for i := lo; i < hi; i++ {
				pr := probFlat[i*k:][:k]
				if sparse != nil {
					sparse.logits(pr[:kEff], th, i)
				} else if i >= batchEnd {
					softmaxLogits(pr[:kEff], xaFlat[i*xaStride:][:mAug], th)
				}
				pr[kEff] = 0
				var maxz float64
				for _, v := range pr[:kEff] {
					if v > maxz {
						maxz = v
					}
				}
				sum := simd.ExpSumF64Exact(pr, pr, maxz)
				inv := 1 / sum
				for j := range pr {
					pr[j] *= inv
				}
				losses[i] = -math.Log(pr[y[i]])
			}
		}
		if n*mAug*k >= 1<<16 {
			parallel.Rows(n, work)
		} else {
			work(0, n)
		}
		// Preserve the line search's serial reduction order.
		var loss float64
		for _, v := range losses {
			loss += v
		}
		return loss / float64(n)
	}

	// Reuse the same contiguous Hessian and workspace for each step.
	grad := make([]float64, p)
	width := sparse.bandwidth(d)
	var h [][]float64
	if width > 0 {
		h = softmaxBandRows(d, kEff, width)
	} else {
		hf := make([]float64, p*p)
		h = make([][]float64, p)
		for i := range h {
			h[i] = hf[i*p : (i+1)*p : (i+1)*p]
		}
	}
	numPairs := kEff * (kEff + 1) / 2
	// Only the upper triangle of a feature-pair block is unique.
	// Round its start down for aligned four-column loads.
	offsets := make([]int, mAug+1)
	for a := range mAug {
		end := xaStride
		if width > 0 {
			end = min(a+width, d) + 1
		}
		offsets[a+1] = offsets[a] + end - (a &^ 3)
	}
	grams := make([]float64, numPairs*offsets[mAug])
	// The line search overwrites the entire trial point on each attempt.
	trial := make([]float64, p)
	invN := 1 / float64(n)

	const (
		gTol    = 1e-11 // gradient inf-norm convergence
		lossTol = 1e-13 // relative loss-decrease convergence
	)
	if steps < 1 {
		steps = 1
	}
	// Zero coefficients give identical initial probabilities on finite
	// input. Repeat the scalar loss addition to preserve line search rounding.
	var loss float64
	if finite {
		p0 := 1 / float64(k)
		for i := range probFlat {
			probFlat[i] = p0
		}
		l0 := -math.Log(p0)
		for range n {
			loss += l0
		}
		loss /= float64(n)
	} else {
		loss = forward(theta)
	}
	// Split class pairs first. When there are too few pairs to keep
	// workers busy, split each upper triangle by cumulative feature work.
	workers := softmaxGramWorkers(n, mAug, numPairs)
	cuts := softmaxBands(mAug, max(1, workers/max(1, numPairs)))
	pairs := make([][2]int, 0, numPairs)
	for i := range kEff {
		for j := i; j < kEff; j++ {
			pairs = append(pairs, [2]int{i, j})
		}
	}
	buildGrams := softmaxGramBuilder(grams, offsets, sparse, xaFlat, xaStride, probFlat, k, pairs, cuts, workers)
	var buildInitial func()
	if finite && numPairs > 2 {
		initialCuts := softmaxBands(mAug, max(1, workers/2))
		buildInitial = softmaxGramBuilder(grams, offsets, sparse, xaFlat, xaStride, probFlat, k, pairs[:2], initialCuts, workers)
	}
	// Accumulate contiguous class gradients in the trial workspace.
	// Each class sees every observation in the same order as the loss.
	gradient := func(lo, hi int) {
		for c := lo; c < hi; c++ {
			sums := trial[c*mAug:][:mAug]
			if sparse != nil {
				sparse.gradient(sums, probFlat, y, k, c)
			} else {
				softmaxGradient(sums, xaFlat, probFlat, y, xaStride, k, c, finite)
			}
			for a, v := range sums {
				grad[a*kEff+c] = v * invN
			}
		}
	}
	var delta []float64
	for step := range steps {
		if kEff > 1 && n*p >= 1<<17 {
			parallel.Rows(kEff, gradient)
		} else {
			gradient(0, kEff)
		}
		var gInf float64
		for _, g := range grad {
			if v := math.Abs(g); v > gInf {
				gInf = v
			}
		}
		if gInf < gTol {
			break
		}

		// Hessian: for each unique class pair (c1≤c2) accumulate the weighted
		// Gram Σ_i wᵢ·xa_i·xa_iᵀ with wᵢ = p_i,c1·(δ − p_i,c2) into a small block,
		// then scatter the required lower triangle into H.
		if step == 0 && buildInitial != nil {
			// At zero weights, all diagonal blocks are identical and all
			// off-diagonal blocks are identical. Compute one of each.
			buildInitial()
			size := offsets[mAug]
			for q := 2; q < numPairs; q++ {
				src := 0
				if pairs[q][0] != pairs[q][1] {
					src = size
				}
				copy(grams[q*size:][:size], grams[src:src+size])
			}
		} else {
			buildGrams()
		}

		// The solve may overwrite the lower triangle. Rebuild from the
		// unmodified Gram blocks if a larger damping term is required.
		if delta == nil {
			delta = make([]float64, p)
		}
		eps := 1e-8
		for {
			var err error
			if width > 0 {
				softmaxBandHessian(h, grams, offsets, kEff, width, invN, eps)
				err = softmaxBandSolve(h, grad, delta, kEff, width)
			} else {
				softmaxHessian(h, grams, offsets, kEff, invN, eps)
				err = softmaxSolve(h, grad, delta)
			}
			if err == nil {
				break
			}
			eps *= 10
			if eps > 1e6 {
				return fmt.Errorf("classic: softmax Hessian not solvable (ε=%g): %w", eps, err)
			}
		}

		// Armijo backtracking on the full Newton step: W ← W − α·Δ.
		var gd float64 // g·Δ ≥ 0 (descent amount)
		//perfscan:ignore PS3010 g·Δ dot O(p) once per step, negligible
		for i := range delta {
			gd += grad[i] * delta[i]
		}
		alpha := 1.0
		var newLoss float64
		accepted := false
		for range 40 {
			for i := range theta {
				trial[i] = theta[i] - alpha*delta[i]
			}
			// A zero feature times a nonfinite coefficient cannot be
			// omitted. Replay with explicit zeros if a trial overflows.
			if sparse != nil {
				for _, v := range trial {
					if !(math.Abs(v) < math.Inf(1)) {
						if x == nil {
							return fmt.Errorf("classic: nonfinite sparse softmax trial")
						}
						return m.fitNewton(x, y, k, steps, nil)
					}
				}
			}
			newLoss = forward(trial)
			if newLoss <= loss-1e-4*alpha*gd {
				accepted = true
				break
			}
			alpha *= 0.5
		}
		if !accepted {
			// No decrease found: at (or numerically at) the optimum.
			break
		}
		copy(theta, trial)
		if loss-newLoss <= lossTol*(1+math.Abs(loss)) {
			loss = newLoss
			break
		}
		loss = newLoss
	}

	// Write fitted weights back into W[d,k] and B[k]. The reference class k−1
	// keeps its zero weights (tensor.New zero-initialises), so its logit is 0
	// exactly as during fitting — PredictProba's softmax over all k classes then
	// reproduces the same probabilities.
	m.W = tensor.New(tensor.F64, tensor.Shape{d, k})
	m.B = tensor.New(tensor.F64, tensor.Shape{k})
	for a := range d {
		//perfscan:ignore PS1005 one-time weight write-back O(d·kEff), cold path
		for c := range kEff {
			m.W.SetF64(theta[a*kEff+c], a, c)
		}
	}
	for c := range kEff {
		m.B.SetF64(theta[d*kEff+c], c)
	}
	return nil
}

// PredictProba returns softmax probabilities [n][k].
func (m *SoftmaxRegression) PredictProba(x [][]float64) ([][]float64, error) {
	return m.predictProba(x, nil, false)
}

// PredictProbaInto writes the probabilities from PredictProba to dst in
// row-major order. Its length must equal len(x) times the number of classes.
// The destination must not overlap observations or model parameters.
// Validation errors leave dst unchanged.
func (m *SoftmaxRegression) PredictProbaInto(dst []float64, x [][]float64) error {
	_, err := m.predictProba(x, dst, true)
	return err
}

func (m *SoftmaxRegression) predictProba(x [][]float64, dst []float64, into bool) ([][]float64, error) {
	method := "PredictProba"
	if into {
		method = "PredictProbaInto"
	}
	if m.W == nil {
		return nil, fmt.Errorf("classic: SoftmaxRegression.%s before Fit", method)
	}
	n, d := len(x), m.W.Shape()[0]
	k := m.W.Shape()[1]
	if into && len(dst) != n*k {
		return nil, fmt.Errorf("classic: SoftmaxRegression.%s destination length %d, want %d", method, len(dst), n*k)
	}
	for i, row := range x {
		if len(row) != d {
			return nil, fmt.Errorf("classic: SoftmaxRegression.%s row %d width %d, want %d", method, i, len(row), d)
		}
	}
	var out [][]float64
	if !into {
		out = make([][]float64, n)
		dst = make([]float64, n*k)
	}
	// Fitted CPU models can write logits and probabilities into the
	// same result slab. Retain backend dispatch for other layouts.
	if k > 0 && k <= 64 && m.B != nil && m.B.Ndim() == 1 && m.B.Numel() == k &&
		m.W.Dtype() == tensor.F64 && m.B.Dtype() == tensor.F64 &&
		m.W.IsContiguous() && m.B.IsContiguous() &&
		m.W.Device().Kind() == tensor.KindCPU && m.B.Device().Kind() == tensor.KindCPU &&
		backend.Default().Name() == backend.CPU {
		predictSoftmaxRows(out, dst, x, m.W.Storage().F64()[m.W.Offset():][:d*k], m.B.Storage().F64()[m.B.Offset():][:k])
		return out, nil
	}
	xt := tensor.New(tensor.F64, tensor.Shape{n, d})
	data := xt.Storage().F64()
	for i, row := range x {
		copy(data[i*d:][:d], row)
	}
	ctx := backend.NewContext()
	z, err := backend.Execute(ctx, backend.OpMatMul, []*tensor.Tensor{xt, m.W}, nil)
	if err != nil {
		return nil, err
	}
	zb, err := backend.Execute(ctx, backend.OpAddBias, []*tensor.Tensor{z[0], m.B}, nil)
	if err != nil {
		return nil, err
	}
	p, err := backend.Execute(ctx, backend.OpSoftmax, []*tensor.Tensor{zb[0]}, nil)
	if err != nil {
		return nil, err
	}
	if p[0].Dtype() == tensor.F64 && p[0].IsContiguous() {
		copy(dst, p[0].Storage().F64()[p[0].Offset():])
	} else {
		for i := range n {
			row := dst[i*k:][:k]
			for j := range row {
				row[j] = p[0].AtF64(i, j)
			}
		}
	}
	for i := range out {
		out[i] = dst[i*k : (i+1)*k : (i+1)*k]
	}
	return out, nil
}

// --- k-means (Lloyd) ---

// KMeans runs Lloyd's algorithm from the given initial centers until labels
// stabilize (or maxIter). Ties in assignment go to the lowest center index
// (sklearn behavior). Returns final centers and labels.
func KMeans(x [][]float64, init [][]float64, maxIter int) (centers [][]float64, labels []int, err error) {
	n := len(x)
	k := len(init)
	if n == 0 || k == 0 {
		return nil, nil, fmt.Errorf("classic: kmeans needs data and init centers")
	}
	d := len(x[0])
	for _, row := range x {
		if len(row) != d {
			return nil, nil, fmt.Errorf("classic: kmeans ragged X (row width %d, want %d)", len(row), d)
		}
	}
	for _, c := range init {
		if len(c) != d {
			return nil, nil, fmt.Errorf("classic: kmeans init center width %d, want %d", len(c), d)
		}
	}
	centers = make([][]float64, k)
	for i := range centers {
		centers[i] = append([]float64(nil), init[i]...)
	}
	labels = make([]int, n)
	be, ok := backend.Get(backend.CPU)
	if !ok {
		return nil, nil, fmt.Errorf("classic: cpu backend unavailable")
	}
	if maxIter <= 0 {
		return centers, labels, nil
	}
	// With one cluster no scores are needed. Accumulate in the same
	// order as the general centroid update, starting at positive zero.
	if k == 1 {
		center := centers[0]
		clear(center)
		for _, row := range x {
			for j, v := range row {
				center[j] += v
			}
		}
		for j := range center {
			center[j] /= float64(n)
		}
		return centers, labels, nil
	}
	if d == 1 && n >= 256 && (k == 2 || k > lloydLimit || maxIter >= 3) && lloydLine(x, centers, labels, maxIter) {
		return centers, labels, nil
	}
	if p := newBinaryLloyd(x, centers); p != nil {
		lloydRun(nil, centers, labels[:len(p.rows)], d, maxIter, p)
		// Each representative precedes or equals its original row.
		for i := len(p.owner) - 1; i >= 0; i-- {
			labels[i] = labels[p.owner[i]]
		}
		return centers, labels, nil
	}
	if d >= 96 && d <= binaryMaxFeatures && n >= 256 && maxIter > 1 {
		if sparse := lloydCompress(x, centers); sparse != nil {
			sparse.lloyd(centers, labels, maxIter)
			releaseCompressedRows(sparse)
			return centers, labels, nil
		}
	}
	if useLloydBounds(n, d, k, maxIter) {
		lloydBounded(x, centers, labels, d, maxIter)
		return centers, labels, nil
	}
	// Assignment through the CPU GEMM: the nearest centre is argmin_c ‖x−c‖² =
	// argmin_c (‖c‖² − 2 x·c) since ‖x‖² is constant per row, and the inner
	// products x·c for all (row, centre) are exactly the matmul X·Cᵀ. This is
	// scikit-learn's own BLAS decomposition — it reproduces its labels — while
	// routing the O(n·k·d) work through the vectorised kernel instead of a scalar
	// distance loop. X is built once; C is rebuilt each iteration.
	xt := tensor.New(tensor.F64, tensor.Shape{n, d})
	xf := xt.Storage().F64()
	for r := range n {
		copy(xf[r*d:r*d+d], x[r])
	}
	ctx := backend.NewContext().WithBackend(be)
	cnorm := make([]float64, k)
	// The transpose is a view. Refill its backing storage each iteration,
	// keeping a single score matrix and centroid workspace for the fit.
	ct := tensor.New(tensor.F64, tensor.Shape{k, d})
	cf := ct.Storage().F64()
	ctT, err := ct.Transpose(0, 1)
	if err != nil {
		return nil, nil, err
	}
	scores := tensor.New(tensor.F64, tensor.Shape{n, k})
	inputs, outputs := []*tensor.Tensor{xt, ctT}, []*tensor.Tensor{scores}
	df := scores.Storage().F64()
	counts := make([]int, k)
	sums := make([]float64, k*d)
	var changes []bool
	if workers := min(runtime.GOMAXPROCS(0), n*k/8192); workers > 1 {
		changes = make([]bool, workers)
	}
	for iter := range maxIter {
		//perfscan:ignore PS3067 centroid tensor build O(k·d), <1% vs GEMM
		for c := range k {
			copy(cf[c*d:c*d+d], centers[c])
			var s float64
			//perfscan:ignore PS3010 cnorm sum O(k·d) per iter, tiny vs GEMM
			for j := 0; j < d; j++ {
				//perfscan:ignore PS3016 same cnorm loop two-deep index, tiny
				s += centers[c][j] * centers[c][j]
			}
			cnorm[c] = s
		}
		if err := backend.ExecuteInto(ctx, backend.OpMatMul, inputs, outputs, nil); err != nil {
			return nil, nil, err
		}
		var changed bool
		if changes == nil {
			changed = lloydAssign(labels, df, cnorm)
		} else {
			changed = lloydParallel(labels, df, cnorm, changes)
		}
		// Unchanged assignments give the same means in the same row order.
		if !changed && iter > 0 {
			break
		}
		clear(counts)
		clear(sums)
		lloydAccumulate(xf, labels, counts, sums, d)
		for c := range k {
			if counts[c] == 0 {
				continue // keep empty cluster's center (sklearn relocates; our golden has none)
			}
			cc, sc, cnt := centers[c], sums[c*d:(c+1)*d], float64(counts[c])
			//perfscan:ignore PS5001 division kept deliberately for sklearn-parity bit-exactness (comment)
			for j := 0; j < d; j++ {
				cc[j] = sc[j] / cnt // keep division (bit-identical to the sklearn-parity golden)
			}
		}
	}
	return centers, labels, nil
}

// --- PCA ---

// PCA computes principal components of the centered sample covariance
// (denominator n−1, matching sklearn). Components carry a sign
// ambiguity — compare |cosine| against reference implementations.
type PCA struct {
	Components        [][]float64 // [ncomp][d]
	ExplainedVariance []float64   // eigenvalues, descending
	Mean              []float64   // per-feature mean subtracted before projection
}

// Fit computes the top ncomp components of X[n][d].
func (p *PCA) Fit(x [][]float64, ncomp int) error {
	n := len(x)
	if n < 2 {
		return fmt.Errorf("classic: PCA needs ≥2 samples")
	}
	d := len(x[0])
	if ncomp < 1 || ncomp > d {
		return fmt.Errorf("classic: ncomp %d outside [1,%d]", ncomp, d)
	}
	for _, row := range x {
		if len(row) != d {
			return fmt.Errorf("classic: PCA ragged X (row width %d, want %d)", len(row), d)
		}
	}
	if n >= 64 && d >= 64 && d <= binaryMaxFeatures {
		if csr := compressSparseRows(x); csr != nil {
			defer releaseCompressedRows(csr)
			return p.fitSparsePCA(*csr, ncomp)
		}
	}
	mean := make([]float64, d)
	first := pcaSumPrefix(mean, x)
	for _, row := range x[first:] {
		for j, v := range row {
			mean[j] += v
		}
	}
	for j := range mean {
		mean[j] /= float64(n)
	}
	p.Mean = mean
	be, ok := backend.Get(backend.CPU)
	if !ok {
		return fmt.Errorf("classic: cpu backend unavailable")
	}
	if d >= 32 && n >= 16 && p.fitRepeated(x, ncomp) {
		return nil
	}
	if data, stride := tryDenseGram(x, p.Mean, nil); data != nil {
		cov := make([][]float64, d)
		for i := range cov {
			cov[i] = data[i*stride:][:d:d]
		}
		p.ExplainedVariance, p.Components = pcaFromLower(cov, n, ncomp)
		return nil
	}
	if n >= 1024 && d >= 8 && d <= pcaTallLimit && n*d*d >= 1<<18 {
		p.ExplainedVariance, p.Components = pcaTall(x, p.Mean, ncomp)
		return nil
	}
	if d >= 2*n && n <= 96 {
		if done, err := p.tryShortWide(be, x, n, d, ncomp); done {
			return err
		}
	}
	// The same centered matrix is used by both covariance orientations.
	xc := tensor.New(tensor.F64, tensor.Shape{n, d})
	xcf := xc.Storage().F64()
	for r := range n {
		row := x[r]
		base := r * d
		for j := range d {
			xcf[base+j] = row[j] - p.Mean[j]
		}
	}
	ctx := backend.NewContext().WithBackend(be)
	if d >= 2*n {
		return p.fitWide(ctx, xc, n, d, ncomp)
	}
	vals, vecs, err := pcaGram(ctx, xc, false, d, n, ncomp)
	if err != nil {
		return err
	}
	p.ExplainedVariance = vals
	p.Components = vecs
	return nil
}

// softmaxGramParWork gates the feature split in the Hessian accumulation: fork only when the
// pass — samples times features times class pairs — is large enough to pay for it.
const softmaxGramParWork = 1 << 15

// softmaxGramWorkers returns how many workers the Gram pass should use, one at least.
func softmaxGramWorkers(n, mAug, numPairs int) int {
	w := runtime.GOMAXPROCS(0)
	if w <= 1 || mAug < 2 || n*mAug*numPairs < softmaxGramParWork {
		return 1
	}
	return min(w, mAug)
}

// triangularBands cuts [0,m) into at most nw bands of roughly equal WORK for a loop whose
// iteration a costs m-a. Returned as nw+1 or fewer boundaries, ascending, starting at 0 and
// ending at m. An equal-count split would be badly skewed: the first band does 2*m/nw times the
// last band's work.
func triangularBands(m, nw int) []int {
	total := m * (m + 1) / 2
	cuts := make([]int, 0, nw+1)
	cuts = append(cuts, 0)
	acc, target, band := 0, total/nw, 1
	for a := 0; a < m; a++ {
		acc += m - a
		if band < nw && acc >= target*band && a+1 < m {
			cuts = append(cuts, a+1)
			band++
		}
	}
	return append(cuts, m)
}
