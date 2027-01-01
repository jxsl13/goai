package classic

import (
	"fmt"
	"math"
	"runtime"

	"github.com/jxsl13/goai/internal/parallel"
	"github.com/jxsl13/goai/internal/simd"
)

// SVMKernel selects the kernel function K(x,z) an [SVC] uses to measure
// similarity between samples. The kernel trick lets a linear max-margin solver
// carve nonlinear decision boundaries by working in an implicit feature space
// (Cortes & Vapnik, "Support-Vector Networks", Machine Learning 1995).
type SVMKernel int

const (
	// SVMKernelLinear is the plain dot product K(x,z)=x·z — the boundary is a
	// hyperplane in the input space.
	SVMKernelLinear SVMKernel = iota
	// SVMKernelRBF is the Gaussian radial basis kernel K(x,z)=exp(−γ‖x−z‖²)
	// (sklearn's default); it can separate any well-behaved finite dataset.
	SVMKernelRBF
	// SVMKernelPoly is the polynomial kernel K(x,z)=(γ·x·z+coef0)^degree.
	SVMKernelPoly
)

// String renders the kernel name (matching sklearn's kernel strings).
func (k SVMKernel) String() string {
	switch k {
	case SVMKernelLinear:
		return "linear"
	case SVMKernelRBF:
		return "rbf"
	case SVMKernelPoly:
		return "poly"
	default:
		return fmt.Sprintf("SVMKernel(%d)", int(k))
	}
}

// SVMOption configures an [SVC]. Options are prefixed WithSVM* to avoid
// collision with the other classic estimators' option namespaces.
type SVMOption func(*svmConfig)

type svmConfig struct {
	c            float64
	kernel       SVMKernel
	gamma        float64 // resolved value; used only when gammaScale is false
	gammaScal    bool    // true ⇒ γ = 1/(d·Var(X)) ("scale", sklearn default)
	degree       int
	coef0        float64
	tol          float64
	maxIter      int
	packSupports bool
}

func defaultSVMConfig() svmConfig {
	return svmConfig{
		c:         1.0,
		kernel:    SVMKernelRBF,
		gammaScal: true,
		degree:    3,
		coef0:     0.0,
		tol:       1e-3,
		maxIter:   5000,
	}
}

// WithSVMC sets the soft-margin regularization strength C (default 1.0). Larger
// C penalizes margin violations harder (lower bias, higher variance); C must be
// > 0. It is the upper bound on every dual coefficient: 0 ≤ αᵢ ≤ C.
func WithSVMC(c float64) SVMOption { return func(cfg *svmConfig) { cfg.c = c } }

// WithSVMKernel selects the kernel (default [SVMKernelRBF]).
func WithSVMKernel(k SVMKernel) SVMOption { return func(cfg *svmConfig) { cfg.kernel = k } }

// WithSVMGamma sets an explicit kernel coefficient γ for the RBF and polynomial
// kernels (default: "scale", γ = 1/(n_features·Var(X)), matching sklearn's
// gamma='scale'). γ must be > 0.
func WithSVMGamma(g float64) SVMOption {
	return func(cfg *svmConfig) { cfg.gamma = g; cfg.gammaScal = false }
}

// WithSVMDegree sets the polynomial-kernel degree (default 3).
func WithSVMDegree(d int) SVMOption { return func(cfg *svmConfig) { cfg.degree = d } }

// WithSVMCoef0 sets the polynomial-kernel independent term coef0 (default 0).
func WithSVMCoef0(c float64) SVMOption { return func(cfg *svmConfig) { cfg.coef0 = c } }

// WithSVMPackedSupports requests an extra feature-major copy of the
// support vectors for repeated short queries. Off by default. Native
// ARM64 builds pack complete groups of eight during Fit for continuous
// models with at least 32 supports and eight features, up to 8 MiB.
// Models using sparse postings skip the packed copy. Other models
// and builds keep their ordinary scoring paths.
func WithSVMPackedSupports(enable bool) SVMOption {
	return func(cfg *svmConfig) { cfg.packSupports = enable }
}

// WithSVMTol sets the KKT tolerance for the SMO stopping test (default 1e-3,
// as in libsvm/sklearn).
func WithSVMTol(tol float64) SVMOption { return func(cfg *svmConfig) { cfg.tol = tol } }

// WithSVMMaxIter sets the SMO iteration budget (default 5000). For n
// training rows the solver allows at least 100*n working-set steps,
// including updates attempted by the linear subproblem solver.
// An ill-conditioned fit can reach its numerical or iteration limit
// before satisfying WithSVMTol.
func WithSVMMaxIter(n int) SVMOption { return func(cfg *svmConfig) { cfg.maxIter = n } }

// SVC is a binary Support Vector Classifier. It solves the soft-margin dual
//
//	maximize   Σ αᵢ − ½ ΣᵢΣⱼ αᵢαⱼ yᵢyⱼ K(xᵢ,xⱼ)
//	subject to 0 ≤ αᵢ ≤ C   and   Σᵢ αᵢyᵢ = 0
//
// by Sequential Minimal Optimization (SMO) with the second-order
// working-set selection libsvm/scikit-learn use (Platt, "Sequential Minimal
// Optimization", MSR-TR-98-14, 1998; Fan, Chen & Lin, "Working Set Selection
// Using Second Order Information for Training SVM", JMLR 2005). Each step picks
// the maximal-violating pair (i,j) from a maintained gradient, solves the
// two-variable sub-problem analytically with box/equality clipping, and only
// the selected kernel columns are evaluated and cached on demand. A reduced
// working set can skip rows temporarily. The solver restores their errors
// before computing the intercept and can exit at its work limit. For linear
// and small RBF problems it can solve several free coefficients together
// and check the full kernel expansion before accepting that solution.
//
// The prediction rule is the sign of the decision function
//
//	f(x) = Σᵢ αᵢ yᵢ K(xᵢ,x) + b
//
// where the sum runs over the support vectors (the xᵢ with αᵢ > 0).
//
// # For AI practitioners
//
// SVC is the canonical max-margin classifier. Construct with [NewSVC] and one
// or more WithSVM* options, then [SVC.Fit] then [SVC.Predict]. Labels may be
// supplied as ±1 or 0/1 (any two distinct values, in fact); binary only. The
// RBF kernel (default) handles nonlinearly separable data — e.g. concentric
// circles — that the linear kernel cannot. Inspect the fitted model via
// [SVC.SupportVectors], [SVC.DualCoef] and [SVC.Intercept].
//
// # For everyone else
//
// A support vector machine draws the widest possible "no-man's-land" between two
// classes; the few points touching its edges are the "support vectors" and the
// only ones that matter. The kernel is a similarity measure that lets the same
// idea bend the boundary into curves, so it can separate groups a straight line
// never could.
type SVC struct {
	cfg svmConfig

	// fitted state (support vectors only)
	sv       [][]float64 // support vectors, one row each
	dualCoef []float64   // αᵢ·yᵢ per support vector (sklearn dual_coef_)
	svAlpha  []float64   // αᵢ per support vector (0 < αᵢ ≤ C)
	svY      []float64   // ±1 label per support vector
	b        float64     // bias term (decision function intercept)
	gammaVal float64     // resolved γ actually used
	nFeat    int
	classNeg float64 // original label mapped to −1
	classPos float64 // original label mapped to +1
	short    []float64
	sparse   *svcSparse
	binary   *svcBinary
	linear   *svcLinearPredictor
	poly     *svcPolynomialPredictor
	fitted   bool

	// Acceptance-only scalar control for value-changing kernel experiments. It
	// packs beside fitted, so it does not enlarge SVC or affect the public API.
	forceScalarRBF bool
}

// NewSVC constructs a binary support vector classifier with the given options
// (defaults: C=1, RBF kernel, γ="scale", degree=3, coef0=0, tol=1e-3).
func NewSVC(opts ...SVMOption) *SVC {
	cfg := defaultSVMConfig()
	for _, o := range opts {
		o(&cfg)
	}
	return &SVC{cfg: cfg}
}

// kernel evaluates K(a,b) under the configured kernel and resolved γ.
func (m *SVC) kernel(a, b []float64) float64 {
	switch m.cfg.kernel {
	case SVMKernelLinear:
		return dot(a, b)
	case SVMKernelRBF:
		var s float64
		for i := range a {
			d := a[i] - b[i]
			s += d * d
		}
		return math.Exp(-m.gammaVal * s)
	case SVMKernelPoly:
		return svcPolynomialPower(m.gammaVal*dot(a, b)+m.cfg.coef0, m.cfg.degree)
	default:
		return dot(a, b)
	}
}

// In this range the square and cube use normal intermediate and final
// products. Direct multiplication preserves the integer-power result.
func svcPolynomialPower(value float64, degree int) float64 {
	if degree == 2 {
		magnitude := math.Abs(value)
		if magnitude == 0 || (magnitude >= 0x1p-510 && magnitude <= 0x1p510) {
			return value * value
		}
	}
	if degree == 3 {
		magnitude := math.Abs(value)
		if magnitude == 0 || (magnitude >= 0x1p-340 && magnitude <= 0x1p340) {
			return (value * value) * value
		}
	}
	return math.Pow(value, float64(degree))
}

func dot(a, b []float64) float64 {
	var s float64
	//perfscan:ignore PS3010 memory-bound dot inside already-parallel column kernel
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

// Fit trains the classifier on X[n][d] with binary labels y[n]. y may hold any
// two distinct values (e.g. ±1 or 0/1); the larger becomes the positive class.
// It returns an error on empty/ragged/mismatched input, non-binary labels, or
// C ≤ 0.
func (m *SVC) Fit(x [][]float64, y []float64) error {
	_, err := m.fit(x, y)
	return err
}

// fit returns the measured SMO step count to same-package acceptance tests.
func (m *SVC) fit(x [][]float64, y []float64) (int, error) {
	return m.fitInput(x, nil, y)
}

func (m *SVC) fitInput(x [][]float64, csr *CSR, y []float64) (int, error) {
	n := len(x)
	if csr != nil {
		n = len(csr.RowPtr) - 1
	}
	if n == 0 || len(y) != n {
		return 0, fmt.Errorf("classic: svc bad shapes n=%d len(y)=%d", n, len(y))
	}
	if m.cfg.c <= 0 {
		return 0, fmt.Errorf("classic: svc C must be > 0, got %g", m.cfg.c)
	}
	var d int
	if csr != nil {
		d = csr.Cols
	} else {
		d = len(x[0])
	}
	if d == 0 {
		return 0, fmt.Errorf("classic: svc needs ≥1 feature")
	}
	for _, row := range x {
		if len(row) != d {
			return 0, fmt.Errorf("classic: svc ragged X")
		}
	}
	// binary label check
	neg, pos, ok := twoLabels(y)
	if !ok {
		return 0, fmt.Errorf("classic: svc requires exactly 2 distinct labels (binary only)")
	}
	m.classNeg, m.classPos = neg, pos
	m.nFeat = d

	// map labels to ±1 (larger value ⇒ +1, matching sklearn's sorted classes_)
	yi := make([]float64, n)
	for i := range y {
		if y[i] == pos {
			yi[i] = 1
		} else {
			yi[i] = -1
		}
	}

	// resolve γ ("scale" = 1/(d·Var(X)), population variance over all entries)
	m.gammaVal = m.cfg.gamma
	if m.cfg.gammaScal && csr != nil {
		m.gammaVal = csrGamma(*csr)
	} else if m.cfg.gammaScal {
		var mean, m2 float64
		cnt := 0
		for _, row := range x {
			for _, v := range row {
				mean += v
				cnt++
			}
		}
		mean /= float64(cnt)
		for _, row := range x {
			for _, v := range row {
				dv := v - mean
				m2 += dv * dv
			}
		}
		varX := m2 / float64(cnt)
		if varX <= 0 {
			m.gammaVal = 1.0 / float64(d)
		} else {
			m.gammaVal = 1.0 / (float64(d) * varX)
		}
	}

	// SMO with a lazy, bounded kernel-column cache (libsvm-style). Instead of
	// materializing the full O(n²) Gram matrix up front — the bulk of which is
	// never touched — kernel columns K(:,i) are computed on demand and cached,
	// so the solver only pays for the columns of the indices it actually selects
	// into a working set (≈ the support vectors + KKT violators).
	cache := kernelCacheFor(m, x, csr, n, d)
	alpha, b, steps := m.smo(cache, yi, n)
	cache.releasePanels()
	cache.storage.release()

	// Own just the support rows. CSR fits keep them compressed.
	// Refit replaces the entire previous snapshot.
	count := 0
	for _, a := range alpha {
		if a > 0 {
			count++
		}
	}
	var rows []float64
	m.sv = nil
	if csr == nil {
		m.sv = make([][]float64, count)
		rows = make([]float64, count*d)
	}
	coeff := make([]float64, 3*count)
	m.dualCoef = coeff[:count:count]
	m.svAlpha = coeff[count : 2*count : 2*count]
	m.svY = coeff[2*count:]
	j := 0
	for i, a := range alpha {
		if a > 0 {
			if csr == nil {
				m.sv[j] = rows[j*d : (j+1)*d : (j+1)*d]
				copy(m.sv[j], x[i])
			}
			m.dualCoef[j], m.svAlpha[j], m.svY[j] = a*yi[i], a, yi[i]
			j++
		}
	}
	// SMO tracks Platt's threshold in u(x)=ΣαyK−b; we expose the decision
	// function as f(x)=ΣαyK+intercept, so intercept = −b (matching sklearn's
	// intercept_ = −rho).
	m.b = -b
	m.binary = cache.binary.supports(alpha, count)
	if cache.smallRBF != nil {
		m.binary = newSVCBinary(m, m.sv)
	}
	m.sparse = nil
	if csr != nil {
		m.sparse = newSparseSVCIndex(csrSupports(*csr, alpha, count), m.cfg.kernel)
		m.short, m.linear, m.poly = nil, m.prepareLinearPredictor(), nil
		m.fitted = true
		return steps, nil
	}
	if cache.sparse != nil {
		releaseCompressedRows(cache.sparse.x)
		m.sparse = m.sparseIndex(m.sv)
	}
	m.short = nil
	if m.cfg.packSupports && svcVectorRows && m.binary == nil && m.sparse == nil && count >= 32 && d >= 8 && d <= (1<<20)/count {
		nPacked := count &^ 7
		m.short = make([]float64, nPacked*d)
		svcPack(m.short, m.sv[:nPacked], d)
	}
	m.linear = m.prepareLinearPredictor()
	m.poly = m.preparePolynomialPredictor()
	m.fitted = true
	return steps, nil
}

// kernelCache lazily computes and caches kernel columns K(:,i) for the SMO
// solver. Only the columns of indices the solver actually selects into a
// working set are ever materialized, so a well-separated problem pays for a
// small fraction of the full O(n²) Gram matrix. The cache is bounded (FIFO
// eviction past a memory budget) and single-threaded, so it needs no locking.
type kernelCache struct {
	sparse   *svcSparse
	binary   *svcBinary
	storage  svcColumns
	packed   []float64
	smallRBF *smallRBFCache
	m        *SVC
	x        [][]float64
	n        int
	diag     []float64   // K(xᵢ,xᵢ), precomputed (the QP curvature diagonal)
	cols     [][]float64 // indexed by training row, nil until first use
	next     int         // oldest column in the FIFO ring
	spare    []float64   // retired on the last miss, safe for the next pair
	hold     bool        // the dual trial can keep more than a pair of columns
	order    []int       // FIFO insertion order for eviction
	cap      int         // max cached columns (0 ⇒ unbounded)
}

func newKernelCache(m *SVC, x [][]float64, n int) *kernelCache {
	return kernelCacheFor(m, x, nil, n, len(x[0]))
}

func kernelCacheFor(m *SVC, x [][]float64, csr *CSR, n, d int) *kernelCache {
	kc := &kernelCache{m: m, x: x, n: n, diag: make([]float64, n)}
	if csr != nil {
		kc.sparse = newSparseSVCIndex(csr, m.cfg.kernel)
	} else {
		if n > 256 || m.cfg.kernel != SVMKernelRBF {
			kc.binary = newSVCBinary(m, x)
		}
		if kc.binary == nil && (m.cfg.kernel != SVMKernelRBF || n > 256) {
			kc.sparse = m.sparseIndex(x)
		}
	}
	if p := kc.sparse; p != nil {
		for i := range kc.diag {
			if m.cfg.kernel == SVMKernelRBF {
				kc.diag[i] = 1
				continue
			}
			var sum float64
			for _, v := range p.x.row(i).vals {
				sum += v * v
			}
			kc.diag[i] = sum
		}
		if m.cfg.kernel == SVMKernelPoly {
			m.transformKernels(kc.diag)
		}
	} else if p := kc.binary; p != nil {
		for i := range kc.diag {
			if p.norms == nil {
				kc.diag[i] = p.table[0]
			} else {
				kc.diag[i] = p.table[p.norms[i]]
			}
		}
	} else {
		// Every diagonal entry is an independent kernel evaluation writing only its own slot.
		parallelBands(n, len(x[0]), func(lo, hi int) {
			for i := lo; i < hi; i++ {
				kc.diag[i] = m.kernel(x[i], x[i])
			}
		})
	}
	// Raising this to 256 MB (libsvm's default is 200) was measured and changes nothing: 5.84/5.92
	// against 5.86/5.68 ms on the 4000x20 scorecard fit. At n=4000 the 64 MB budget already holds
	// 2097 of 4000 columns, and the fit touches fewer distinct columns than that, so the cache
	// never evicts and its size is not a lever.
	//
	// Bound the cache to ~64 MB of columns (each column is 8n bytes). This
	// comfortably holds every column a well-separated fit touches while
	// capping worst-case memory; a miss merely recomputes, never wrong.
	const budgetBytes = 64 << 20
	c := budgetBytes / (8 * n)
	if c < 256 {
		c = 256
	}
	if c > n {
		c = n
	}
	kc.cap = c
	// Up to 256 rows the complete float64 cache fits in 512 KiB.
	if csr == nil && n <= 256 && m.cfg.kernel == SVMKernelRBF && !m.forceScalarRBF {
		kc.smallRBF = newSmallRBFCache(x)
	} else {
		kc.cols = make([][]float64, n)
	}
	// Pack once per fit, up to 16 MiB. The small RBF cache only
	// processes rows that have not yet been selected as columns.
	if kc.binary == nil && kc.sparse == nil && svcVectorRows && !m.forceScalarRBF && d <= (2<<20)/n {
		if kc.smallRBF != nil {
			if n >= 32 && d >= 12 && d <= 128 {
				kc.smallRBF.packed = svcTrainingPanels(x, d)
			}
		} else if n >= 128 && d >= 4 {
			kc.packed = svcTrainingPanels(x, d)
		}
	}
	return kc
}

// rbfColumnBand interleaves four independent distance sums. Each sum visits
// the features in order, preserving the scalar working-set trajectory.
func rbfColumnBand(dst, x []float64, rows [][]float64, gamma float64) {
	rbfDistanceBand(dst, x, rows)
	simd.ExpScaledF64(dst, dst, -gamma)
}

func rbfDistanceBand(dst, x []float64, rows [][]float64) {
	rows = rows[:len(dst)]
	i := 0
	for ; i+4 <= len(rows); i += 4 {
		a, b := rows[i][:len(x)], rows[i+1][:len(x)]
		c, d := rows[i+2][:len(x)], rows[i+3][:len(x)]
		dst[i], dst[i+1], dst[i+2], dst[i+3] = squaredDistances4(x, a, b, c, d)
	}
	for ; i < len(rows); i++ {
		row := rows[i][:len(x)]
		var sum float64
		for j, v := range x {
			d := v - row[j]
			sum += d * d
		}
		dst[i] = sum
	}
}

// dotColumnBand interleaves four independent dot products. Each output
// retains the feature order used by the prediction kernel.
func dotColumnBand(dst, x []float64, rows [][]float64) {
	rows = rows[:len(dst)]
	i := 0
	for ; i+4 <= len(dst); i += 4 {
		a, b := rows[i][:len(x)], rows[i+1][:len(x)]
		c, d := rows[i+2][:len(x)], rows[i+3][:len(x)]
		var sa, sb, sc, sd float64
		for j, v := range x {
			sa += v * a[j]
			sb += v * b[j]
			sc += v * c[j]
			sd += v * d[j]
		}
		dst[i], dst[i+1], dst[i+2], dst[i+3] = sa, sb, sc, sd
	}
	for ; i < len(dst); i++ {
		dst[i] = dot(x, rows[i])
	}
}

// column computes K(:,i) on a miss. Returned storage stays valid through
// the next column call. Trials holding more columns suspend recycling.
func (kc *kernelCache) column(i int) []float64 {
	if kc.smallRBF != nil {
		return kc.smallRBF.column(i, kc.x[i], kc.m.gammaVal)
	}
	if col := kc.cols[i]; col != nil {
		return col
	}
	// A step can still read its first column after fetching the second.
	// The preceding eviction has already passed this grace period.
	col := kc.spare
	kc.spare = nil
	if col == nil {
		col = kc.storage.alloc(kc.n)
	}
	if kc.binary != nil {
		kc.binary.column(col, i, kc.m.gammaVal)
	} else if kc.sparse != nil {
		kc.sparse.column(col, i, kc.m)
	} else {
		kc.fillColumn(col, kc.x[i])
	}
	if kc.cap > 0 && len(kc.order) == kc.cap {
		old := kc.order[kc.next]
		if !kc.hold {
			kc.spare = kc.cols[old]
		}
		kc.cols[old] = nil
		kc.order[kc.next] = i
		kc.next = (kc.next + 1) % kc.cap
	} else {
		kc.order = append(kc.order, i)
	}
	kc.cols[i] = col
	return col
}

func svcBandWorkers(n, d, grain int) int { return min(n, runtime.GOMAXPROCS(0), n*d/grain) }

// Preserve RBF band boundaries, including scalar tails in vector
// builds. Packed dot products need more work to amortize dispatch.
func (kc *kernelCache) fillColumn(col, xi []float64) {
	n := len(col)
	grain := classicBandGrain
	if kc.packed != nil && kc.m.cfg.kernel != SVMKernelRBF {
		grain *= 8
	}
	workers := svcBandWorkers(n, len(xi), grain)
	if workers <= 1 {
		kc.fillBand(col, xi, 0)
		return
	}
	chunk := (n + workers - 1) / workers
	parallel.Rows((n+chunk-1)/chunk, func(first, last int) {
		for part := first; part < last; part++ {
			lo, hi := part*chunk, min(n, (part+1)*chunk)
			kc.fillBand(col[lo:hi], xi, lo)
		}
	})
}

func (kc *kernelCache) fillBand(band, xi []float64, lo int) {
	rows := kc.x[lo : lo+len(band)]
	m := kc.m
	if m.cfg.kernel == SVMKernelRBF && !m.forceScalarRBF {
		if kc.packed == nil {
			rbfColumnBand(band, xi, rows, m.gammaVal)
			return
		}
		svcProducts(band, xi, rows, kc.packed, lo, true)
		simd.ExpScaledF64(band, band, -m.gammaVal)
	} else if m.cfg.kernel == SVMKernelLinear || m.cfg.kernel == SVMKernelPoly {
		svcProducts(band, xi, rows, kc.packed, lo, false)
		if m.cfg.kernel == SVMKernelPoly {
			for i, v := range band {
				band[i] = svcPolynomialPower(m.gammaVal*v+m.cfg.coef0, m.cfg.degree)
			}
		}
	} else {
		for i, row := range rows {
			band[i] = m.kernel(xi, row)
		}
	}
}

// smo solves the soft-margin dual by libsvm-style SMO and returns the dual
// variables α together with the threshold ρ such that the decision function is
// f(x)=Σ αᵢyᵢK(xᵢ,x) − ρ (Fit exposes intercept = −ρ).
//
// It maintains the gradient of the dual objective through the error vector
// eᵢ = u(xᵢ) − yᵢ where u(x)=Σⱼ αⱼyⱼK(xⱼ,x). Because −yᵢGᵢ = b − eᵢ for a common
// b, the maximal-violating pair (Fan et al.'s second-order working-set
// selection, JMLR 2005 — the rule libsvm uses) reduces to ranking eᵢ over the
// up/low index sets, so each step is O(n) and touches only two kernel columns.
// Shrinking limits the rows scanned between full working-set checks. The
// numerical-progress and iteration limits also apply to ill-conditioned fits.
func (m *SVC) smo(kc *kernelCache, y []float64, n int) ([]float64, float64, int) {
	C := m.cfg.c
	tol := m.cfg.tol
	// Keep alpha and its error vector in one allocation so the active-set
	// status cache below does not increase allocations per fit.
	state := make([]float64, 2*n)
	alpha := state[:n:n]
	// e_i = u(x_i) − y_i; with α = 0, u ≡ 0 ⇒ e_i = −y_i.
	e := state[n:]
	sets := make([]svcSMOBlock, (n+63)/64)
	for i := range n {
		e[i] = -y[i]
		sets[i/64].set(i, svcSMOStatus(y[i], alpha[i], C))
	}

	// The working set is chosen from two index sets:
	//   I_up  : (y=+1 ∧ α<C) ∨ (y=−1 ∧ α>0)
	//   I_low : (y=+1 ∧ α>0) ∨ (y=−1 ∧ α<C)
	// i = argmin_{I_up} e (the maximal violator), j = the I_low index giving the
	// greatest objective decrease. Stop when max_{I_low} e − min_{I_up} e < tol.
	maxSteps := m.cfg.maxIter
	if lim := 100 * n; maxSteps < lim {
		maxSteps = lim // WSS steps are single pairs, not sweeps; ensure room to converge
	}

	// The KKT gap can grow between successful steps. Measure progress in
	// the dual objective, whose upper bound is n*C because the penalty
	// term is nonnegative. Guard ill-conditioned fits when a whole
	// window gains less than floating-point resolution at that scale and
	// the KKT gap has also stopped improving.
	const progressWindow = 2000
	objectiveResolution := C * (float64(n) * 0x1p-52)
	steps := 0
	var trial svcDualTrial
	var nextTrial, trialEvery, trialBudget int
	switch {
	case m.cfg.kernel == SVMKernelLinear:
		nextTrial, trialEvery, trialBudget = 256, 256, 128
	case kc.smallRBF != nil:
		// Give the pair solver at least one step per row before trying
		// a short solve with the current bound coefficients fixed.
		trialEvery, trialBudget = 128, 4
		nextTrial = ((n + trialEvery - 1) / trialEvery) * trialEvery
	}
	shrinkEvery := max(64, min(256, n/8))
	if kc.smallRBF != nil {
		shrinkEvery = 32
	}
	for phase := range 2 {
		var windowGain float64
		var windowSteps int
		bestGap := math.Inf(1)
		remaining := n
		var active []int
		for steps < maxSteps {
			steps++
			if steps == nextTrial {
				nextTrial += trialEvery
				rho, moves, ok := trial.finish(kc, alpha, e, y, active == nil, min(trialBudget, maxSteps-steps))
				steps += moves
				if ok {
					return trial.alpha, rho, steps
				}
			}
			// While the full gradient is current, reconsider every row at
			// each shrinking pass. A formerly excluded bound can violate
			// the margin again as the dual moves.
			if phase == 0 && steps%shrinkEvery == 0 && remaining < n && active == nil {
				resetSMOBlocks(sets, alpha, y, C)
				remaining = n
			}
			i, eUpMin := svcWorkingSetMin(sets, e)
			if i < 0 {
				break
			}
			Ki := kc.column(i)
			j, eta, eLowMax := svcWorkingPartner(sets, e, kc.diag, Ki, kc.diag[i], eUpMin)
			gap := eLowMax - eUpMin
			// A small RBF solve can continue on the reduced set before
			// the mandatory global check. Restore earlier on a long fit.
			restoreEarly := remaining < n && gap < 10*tol
			if kc.smallRBF != nil && steps <= 10*n {
				restoreEarly = false
			}
			if gap < tol || restoreEarly {
				break // check the full set before accepting a reduced-set stop
			}
			if gap < bestGap {
				bestGap = gap
				windowGain, windowSteps = 0, 0
			}

			// Once the reduced solve ends, the second phase checks all rows.
			if phase == 0 && steps%shrinkEvery == 0 {
				dropped := shrinkSMOBlocks(sets, e, eUpMin, eLowMax)
				remaining -= dropped
				// A dense pass is cheaper for small inputs or a mostly full set.
				compact := n >= 256 && remaining <= n/2
				if kc.smallRBF != nil {
					compact = remaining*4 <= n*3
				}
				if dropped > 0 && compact {
					active = svcActiveRows(active, sets)
				}
			}

			if j < 0 {
				break
			}

			// two-variable analytic sub-problem on (i, j)
			a1, a2 := alpha[i], alpha[j]
			y1, y2 := y[i], y[j]
			gradDiff := e[j] - e[i]
			a1new, a2new, move := svcPairStep(a1, a2, y1, y2, C, gradDiff/eta)
			if a1new == a1 && a2new == a2 {
				// Reselecting from identical alphas and errors repeats this pair.
				break
			}

			// incremental gradient update: e_t += y1·Δα1·K(i,t) + y2·Δα2·K(j,t)
			d1 := y1 * (a1new - a1)
			d2 := y2 * (a2new - a2)
			Kj := kc.column(j)
			// Round the second product first in both loops, matching
			// the ARM64 vector path and preserving the working-set order.
			if active == nil {
				for t := svcGradientPrefix(e, Ki, Kj, d1, d2); t < n; t++ {
					e[t] += d1*Ki[t] + float64(d2*Kj[t])
				}
			} else {
				for _, t := range active {
					e[t] += d1*Ki[t] + float64(d2*Kj[t])
				}
			}
			alpha[i] = a1new
			alpha[j] = a2new
			sets[i/64].set(i, svcSMOStatus(y1, a1new, C))
			sets[j/64].set(j, svcSMOStatus(y2, a2new, C))

			windowGain += move * (gradDiff - 0.5*eta*move)
			windowSteps++
			if windowSteps == progressWindow {
				if windowGain <= objectiveResolution {
					break
				}
				windowGain, windowSteps = 0, 0
			}
		}
		if remaining == n {
			break
		}
		if active != nil {
			restoreSMOErrors(kc, sets, alpha, y, e)
		}
		resetSMOBlocks(sets, alpha, y, C)
	}

	return alpha, m.calcRho(alpha, e, y, n), steps
}

// svcPairStep moves i in direction yi and j in direction -yj, keeping
// their signed sum constant to rounding precision. Assigning a reached
// endpoint exactly keeps roundoff from creating a spurious free variable.
func svcPairStep(ai, aj, yi, yj, C, requested float64) (nextI, nextJ, move float64) {
	var boundI, boundJ float64
	if yi > 0 {
		boundI = C
	}
	if yj < 0 {
		boundJ = C
	}
	roomI, roomJ := math.Abs(boundI-ai), math.Abs(boundJ-aj)
	move = min(requested, roomI, roomJ)
	nextI, nextJ = ai+yi*move, aj-yj*move
	if move == roomI {
		nextI = boundI
	}
	if move == roomJ {
		nextJ = boundJ
	}
	return nextI, nextJ, move
}

const (
	svcSMOIUp uint8 = 1 << iota
	svcSMOILow
)

// A block holds the two working sets for 64 consecutive training samples.
// Scanning the set bits visits eligible indices in their original order,
// preserving the solver's last-index tie break.
type svcSMOBlock struct{ up, low uint64 }

func (b *svcSMOBlock) set(i int, status uint8) {
	bit := uint64(1) << uint(i%64)
	b.up &^= bit
	b.low &^= bit
	if status&svcSMOIUp != 0 {
		b.up |= bit
	}
	if status&svcSMOILow != 0 {
		b.low |= bit
	}
}

func svcSMOStatus(y, alpha, C float64) uint8 {
	var status uint8
	if (y > 0 && alpha < C) || (y < 0 && alpha > 0) {
		status |= svcSMOIUp
	}
	if (y > 0 && alpha > 0) || (y < 0 && alpha < C) {
		status |= svcSMOILow
	}
	return status
}

// calcRho recovers the decision threshold ρ from the converged dual, averaging
// the gradient over free support vectors (0 < αᵢ < C) and falling back to the
// midpoint of the bounding KKT gap when there are none (libsvm's rule). Note
// eᵢ = u(xᵢ) − yᵢ = yᵢGᵢ, the per-sample gradient libsvm's calc_rho uses.
func (m *SVC) calcRho(alpha, e, y []float64, n int) float64 {
	C := m.cfg.c
	ub, lb := math.Inf(1), math.Inf(-1)
	var sumFree float64
	nFree := 0
	for i := range n {
		yG := e[i]
		switch {
		case alpha[i] >= C: // upper bound
			if y[i] < 0 {
				//perfscan:ignore PS3082 scalar min/max, calcRho runs once at end
				ub = math.Min(ub, yG)
			} else {
				//perfscan:ignore PS3082 scalar min/max, calcRho runs once at end
				lb = math.Max(lb, yG)
			}
		case alpha[i] <= 0: // lower bound
			if y[i] > 0 {
				//perfscan:ignore PS3082 scalar min/max, calcRho runs once at end
				ub = math.Min(ub, yG)
			} else {
				//perfscan:ignore PS3082 scalar min/max, calcRho runs once at end
				lb = math.Max(lb, yG)
			}
		default: // free
			nFree++
			sumFree += yG
		}
	}
	if nFree > 0 {
		return sumFree / float64(nFree)
	}
	return (ub + lb) / 2
}

// twoLabels reports the two distinct label values (neg=smaller, pos=larger) and
// whether y has exactly two distinct values.
func twoLabels(y []float64) (neg, pos float64, ok bool) {
	first := y[0]
	var other float64
	found := false
	for _, v := range y {
		if v == first {
			continue
		}
		if !found {
			other, found = v, true
			continue
		}
		if v != other {
			return 0, 0, false // ≥3 distinct
		}
	}
	if !found {
		return 0, 0, false // only 1 distinct
	}
	if first < other {
		return first, other, true
	}
	return other, first, true
}

// decision evaluates f(x)=Σ αᵢyᵢK(xᵢ,x)+b over the support vectors.
func (m *SVC) decision(x []float64) float64 {
	if m.sv == nil && m.sparse != nil {
		var out [1]float64
		m.sparseQueries(out[:], [][]float64{x})
		return out[0]
	}
	s := m.b
	//perfscan:ignore PS3010 reduction; predict already row-parallelized
	for i := range m.sv {
		s += m.dualCoef[i] * m.kernel(m.sv[i], x)
	}
	return s
}

// DecisionFunction returns the signed distance-like score f(x) for each row of
// X. It is positive for the positive class and its magnitude is ≈1 on the
// margin for support vectors. Returns an error if called before [SVC.Fit].
func (m *SVC) DecisionFunction(x [][]float64) ([]float64, error) {
	return m.scores(x, false)
}

// Predict returns the predicted class label (one of the two values seen in Fit)
// for each row of X: the positive class where f(x) ≥ 0, else the negative
// class. Returns an error if called before [SVC.Fit].
func (m *SVC) Predict(x [][]float64) ([]float64, error) {
	return m.scores(x, true)
}

// SupportVectors returns a copy of the fitted support vectors (the training
// rows with αᵢ > 0).
func (m *SVC) SupportVectors() [][]float64 {
	if m.sv == nil && m.sparse != nil {
		out := gmmRows(len(m.dualCoef), m.nFeat)
		for i, row := range out {
			r := m.sparse.x.row(i)
			for j, c := range r.cols {
				row[c] = r.vals[j]
			}
		}
		return out
	}
	out := make([][]float64, len(m.sv))
	for i, r := range m.sv {
		out[i] = append([]float64(nil), r...)
	}
	return out
}

// DualCoef returns the signed dual coefficients αᵢ·yᵢ, one per support vector
// (scikit-learn's dual_coef_).
func (m *SVC) DualCoef() []float64 { return append([]float64(nil), m.dualCoef...) }

// Alphas returns the dual variables αᵢ (0 < αᵢ ≤ C), one per support vector.
func (m *SVC) Alphas() []float64 { return append([]float64(nil), m.svAlpha...) }

// Intercept returns the bias term b of the decision function f(x)=ΣαᵢyᵢK+b.
func (m *SVC) Intercept() float64 { return m.b }

// Gamma returns the kernel coefficient γ actually used (resolved from "scale"
// when γ was not set explicitly). Zero for the linear kernel's purposes.
func (m *SVC) Gamma() float64 { return m.gammaVal }
