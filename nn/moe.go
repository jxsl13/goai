package nn

import (
	"fmt"
	"math"
	"slices"
	"sort"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/internal/hostmoe"
	"github.com/jxsl13/goai/internal/simd"
	"github.com/jxsl13/goai/tensor"
)

// Mixture-of-Experts routing and load balancing (§T61). A router scores N experts
// per token; the token is sent to its top-k experts (k=1 Switch, k=2 Mixtral) with
// renormalized gate weights, and a load-balancing auxiliary loss keeps expert use
// even (Fedus et al. 2021; Jiang et al. 2024, §R61).

// TopKGating routes one token: it softmaxes the expert gate logits, selects the k
// highest-probability experts, and renormalizes their probabilities to sum to 1.
// It returns the selected expert indices (highest first) and their gate weights —
// the y = Σ_{i∈topk} weightᵢ·Eᵢ(x) combination coefficients. The routing decision
// itself is non-differentiable (the differentiable signal is the balance loss).
func TopKGating(gateLogits []float64, k int) (experts []int, weights []float64) {
	n := len(gateLogits)
	if k > n {
		k = n
	}
	if k <= 0 {
		return nil, nil
	}
	m := math.Inf(-1)
	for _, v := range gateLogits {
		if v > m {
			m = v
		}
	}
	// Most routers fit in this stack buffer, including Qwen4's 256 experts.
	var local [256]float64
	var probs []float64
	if n <= len(local) {
		probs = local[:n]
	} else {
		probs = make([]float64, n)
	}
	sum := simd.ExpSumF64Exact(probs, gateLogits, m)
	// Sparse rows usually reject most experts at the cutoff; normalize dense rows in bulk.
	if k <= 16 && k <= n/16 && !math.IsNaN(sum) {
		return topSoftmaxExperts(probs, sum, k)
	}
	for i := range probs {
		probs[i] /= sum
	}
	// A NaN softmax denominator makes every probability NaN, preserving input order.
	experts = topExpertIndices(probs, k, false)
	var wsum float64
	//perfscan:ignore PS3010 wsum over topK (few), trivial trip count
	for _, e := range experts {
		wsum += probs[e]
	}
	weights = make([]float64, k)
	for i, e := range experts {
		weights[i] = probs[e] / wsum // renormalized over the selected experts
	}
	return experts, weights
}

// topSoftmaxExperts compares most exponentials before division. Dividing by the
// positive softmax sum preserves order but can turn distinct values into ties.
// Rank candidates by their rounded probabilities to retain the earlier ID on ties.
func topSoftmaxExperts(exps []float64, sum float64, k int) ([]int, []float64) {
	ids := make([]int, 0, k)
	weights := make([]float64, k)
	ids = rankSoftmaxExperts(exps, sum, ids, weights)
	var selectedSum float64
	for _, p := range weights {
		selectedSum += p
	}
	for i := range weights {
		weights[i] /= selectedSum
	}
	return ids, weights
}

// rankSoftmaxExperts keeps the rounded probabilities only until ranking
// is complete. Training obtains differentiable weights from the tape.
func rankSoftmaxExperts(exps []float64, sum float64, ids []int, weights []float64) []int {
	k := len(weights)
	cutoff := -1.0 // every exponential is nonnegative
	for id, exp := range exps {
		if exp <= cutoff {
			continue
		}
		p := exp / sum
		if len(ids) < k {
			ids = append(ids, id)
		} else if p <= weights[k-1] {
			continue
		}
		j := len(ids) - 1
		for j > 0 && p > weights[j-1] {
			ids[j], weights[j] = ids[j-1], weights[j-1]
			j--
		}
		ids[j], weights[j] = id, p
		if len(ids) == k {
			cutoff = exps[ids[k-1]]
		}
	}
	return ids
}

// trainingExperts reuses the temporary row and ranking buffers across
// tokens. Match TopKGating's tie order even when all probabilities are NaN.
func trainingExperts(row []float64, ids []int, weights []float64) []int {
	peak := math.Inf(-1)
	for _, v := range row {
		if v > peak {
			peak = v
		}
	}
	sum := simd.ExpSumF64Exact(row, row, peak)
	if math.IsNaN(sum) {
		for i := range ids {
			ids[i] = i
		}
		return ids
	}
	return rankSoftmaxExperts(row, sum, ids[:0], weights)
}

// topExpertIndices keeps earlier expert indices first on ties.
func topExpertIndices(scores []float64, k int, mixedNaNsPossible bool) []int {
	// Sparse routers typically select only a handful of experts. Once the
	// list fills, most scores need just one comparison against the cutoff.
	if k <= 16 && (!mixedNaNsPossible || !slices.ContainsFunc(scores, math.IsNaN)) {
		best := make([]int, 0, k)
		for i, score := range scores {
			if len(best) < k {
				best = append(best, i)
			} else if !(score > scores[best[k-1]]) {
				continue
			}
			j := len(best) - 1
			for j > 0 && score > scores[best[j-1]] {
				best[j] = best[j-1]
				j--
			}
			best[j] = i
		}
		return best
	}
	idx := make([]int, len(scores))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(a, b int) bool { return scores[idx[a]] > scores[idx[b]] })
	return append([]int(nil), idx[:k]...)
}

// TopKGatingBiased is the auxiliary-loss-free load-balancing router (Wang et al.
// 2024, arXiv:2408.15664, "Auxiliary-Loss-Free Load Balancing", as deployed in
// DeepSeek-V3, arXiv:2412.19437; §R242). It generalizes TopKGating with a
// per-expert bias b_i that steers WHICH experts win the top-k selection WITHOUT
// touching the gate weights:
//
//   - Raw router logits become sigmoid affinities s_i = sigmoid(logit_i), as in
//     DeepSeek-V3. SELECTION is by argmax over (s_i + bias_i): raising bias_i
//     makes expert i more likely to be picked, lowering it makes i less likely.
//   - The returned WEIGHTS are the sigmoid affinities of the selected experts,
//     renormalized over that set. The bias never enters a gate value. This
//     separation is the crux: balancing changes the routing distribution, not
//     the mixing coefficients, so it cannot fight the main training objective
//     the way an auxiliary loss can.
//
// A nil bias is treated as all-zero. It intentionally does not equal TopKGating's
// softmax weights: enabling loss-free routing selects DeepSeek's sigmoid gate,
// while omitting [WithLossFreeBalance] preserves the historical softmax path.
// bias, when non-nil, must be at least len(gateLogits) long.
//
// In plain terms: it is a thermostat for experts. If one expert is getting too
// much traffic, its bias is nudged down so the router picks it less often — but
// the amount each chosen expert contributes to the answer is untouched, so
// nudging the thermostat never distorts the model's predictions.
func TopKGatingBiased(gateLogits, bias []float64, k int) (experts []int, weights []float64) {
	n := len(gateLogits)
	if k > n {
		k = n
	}
	if k <= 0 {
		return nil, nil
	}
	// DeepSeek's raw routing affinities are independent sigmoids, not a softmax.
	// They are deliberately NOT normalized before the bias is added for selection.
	affinity := make([]float64, n)
	//perfscan:ignore PS4003 sigmoid over small E router; dominated by expert FFNs
	for i, v := range gateLogits {
		affinity[i] = sigmoidAffinity(v)
	}
	selection := affinity
	if bias != nil {
		selection = make([]float64, n)
		for i, score := range affinity {
			selection[i] = score + bias[i]
		}
	}
	experts = topExpertIndices(selection, k, true)
	var wsum float64
	//perfscan:ignore PS3010 wsum over topK, trivial trip count
	for _, e := range experts {
		wsum += affinity[e]
	}
	weights = make([]float64, k)
	if wsum == 0 {
		return experts, weights
	}
	for i, e := range experts {
		weights[i] = affinity[e] / wsum // raw sigmoid affinity; bias never inflates it
	}
	return experts, weights
}

func sigmoidAffinity(x float64) float64 {
	if x >= 0 {
		z := math.Exp(-x)
		return 1 / (1 + z)
	}
	z := math.Exp(x)
	return z / (1 + z)
}

// SparseMoE is a Mixtral-style sparse Mixture-of-Experts feed-forward layer
// (Jiang et al. 2024, §R61) — the differentiable core of an MoE transformer
// block. A linear router scores E experts per token; each token is routed to its
// top-k experts (k=2 in Mixtral) and their SwiGLU FFN outputs are mixed with
// gate weights renormalized over the selected experts:
//
//	y = Σ_{i∈topk} g_i·E_i(x)
//
// By default g is Softmax(TopK) of the router logits (Mixtral). With
// [WithLossFreeBalance], g is the renormalized sigmoid affinity of the selected
// experts (DeepSeek-V3); the control bias affects selection only.
//
// Forward gathers the tokens selected for each expert. The recording path uses
// differentiable gather, weighting, and scatter operations so gradients reach
// the router, input, and expert parameters.
type SparseMoE struct {
	Router  *Linear   // dim → E gate logits
	Experts []*SwiGLU // E expert FFNs (dim → hidden → dim)
	TopK    int       // number of experts routed to per token

	// balancer holds the auxiliary-loss-free load-balancing state (§R242): the
	// per-expert bias b_i and update rate u. It is nil when balancing is disabled
	// (the default). It is a plain control object, NOT a trainable Parameter — it
	// lives outside the autograd graph, has no VJP, and is excluded from Params().
	// See WithLossFreeBalance and UpdateLoadBias.
	balancer *LossFreeBalancer
	// loadCount accumulates, per expert, the number of tokens routed to it since
	// the last UpdateLoadBias; Forward increments it while balancing is enabled.
	loadCount []int
}

// SparseMoEOption configures a SparseMoE at construction (functional-options
// idiom, §C12). The zero set of options reproduces the historical behavior
// exactly; each option opts into an additional capability.
type SparseMoEOption func(*SparseMoE)

// WithLossFreeBalance enables auxiliary-loss-free load balancing (Wang et al.
// 2024, arXiv:2408.15664; DeepSeek-V3, arXiv:2412.19437; §R242) with bias-update
// step u = rate. A per-expert bias steers the top-k SELECTION toward
// under-used experts while leaving every gate WEIGHT untouched (see
// TopKGatingBiased). The training loop calls UpdateLoadBias once per batch to
// adjust the bias from the observed per-expert load; the bias is a control
// buffer, never a learned Parameter, so it adds no gradient and cannot conflict
// with the main objective.
//
// rate ≤ 0 selects the research default 0.001. The knob trades responsiveness
// against stability: larger u balances faster but, if too large, makes the bias
// oscillate around the balanced point; u → 0 freezes the bias so no balancing
// occurs. Because rate ≤ 0 selects the research default, use a small positive
// rate when near-frozen control is desired. When this option is not passed the
// historical softmax layer remains byte-identical.
//
// In plain terms: this balances how evenly the experts are used without adding a
// penalty term that pulls against the model's real goal — a thermostat, not a
// tug-of-war.
func WithLossFreeBalance(rate float64) SparseMoEOption {
	return func(m *SparseMoE) {
		m.balancer = NewLossFreeBalancer(len(m.Experts), rate) // rate ≤ 0 ⇒ default 0.001
		m.loadCount = make([]int, len(m.Experts))
	}
}

// NewSparseMoE builds a layer with numExperts SwiGLU experts (dim→hidden→dim) and
// top-k routing. Deterministic via seed. Pass WithLossFreeBalance to opt into
// auxiliary-loss-free load balancing (§R242); with no options the layer behaves
// exactly as before.
func NewSparseMoE(dtype tensor.Dtype, dim, hidden, numExperts, topK int, seed uint64, opts ...SparseMoEOption) *SparseMoE {
	experts := make([]*SwiGLU, numExperts)
	for i := range experts {
		experts[i] = NewSwiGLU(dtype, dim, hidden, seed+uint64(i)*7+1)
	}
	m := &SparseMoE{
		Router:  NewLinear(dtype, dim, numExperts, seed),
		Experts: experts,
		TopK:    topK,
	}
	for _, o := range opts {
		o(m)
	}
	return m
}

// Forward routes x[T,dim] through the top-k experts and returns the mixed output
// y[T,dim] together with the raw router gate logits [T,E] (feed the latter to
// MoEBalanceLoss for the load-balancing auxiliary loss).
func (m *SparseMoE) Forward(ctx *backend.Context, x *tensor.Tensor) (y, gateLogits *tensor.Tensor, err error) {
	logits, err := m.Router.Forward(ctx, x)
	if err != nil {
		return nil, nil, err
	}
	tks, e := logits.Shape()[0], logits.Shape()[1]

	// Eager routing computes the selected weights directly from the logits.
	// Keep the gate dispatch when recording or honoring explicit operator routes.
	kernel := hostmoe.Select(ctx, x, e)
	var gates []*tensor.Tensor
	if kernel == nil {
		gateOp := backend.OpSoftmax
		if m.balancer != nil {
			gateOp = backend.OpSigmoid
		}
		gates, err = backend.Execute(ctx, gateOp, []*tensor.Tensor{logits}, nil)
		if err != nil {
			return nil, nil, err
		}
	}
	if ctx.Recorder == nil {
		y, err := m.forwardSparsePrefill(ctx, x, logits, kernel)
		if err != nil {
			return nil, nil, err
		}
		return y, logits, nil
	}

	// Only ordinary host tapes can replace the individual gate operations.
	packed := hostmoe.SupportsPackedRouting(ctx, x)
	fused := packed && canFuseHost(ctx, backend.OpRoutedCombine, x.Dtype()) && gates[0].Dtype() == x.Dtype()
	// For dense routes bound the packed expert outputs to four million
	// elements. Small batches retain the per-expert graph.
	dense := fused && tks >= 128 && e >= 4 && m.TopK > 0 && m.TopK <= e && x.Numel() <= (4<<20)/m.TopK
	var perTok [][]int
	masked := gates[0]
	if dense && m.TopK == e {
		// Every expert receives every token in input order. Ranking and
		// multiplying the gates by an all-ones mask would have no effect.
		rows := make([]int, tks)
		for i := range rows {
			rows[i] = i
		}
		perTok = make([][]int, e)
		for i := range perTok {
			perTok[i] = rows
			if m.balancer != nil {
				m.loadCount[i] += tks
			}
		}
	} else {
		var mask *tensor.Tensor
		mask, perTok = m.trainingRoutes(logits)
		masked, err = exec1(ctx, backend.OpMul, nil, gates[0], mask)
		if err != nil {
			return nil, nil, err
		}
	}
	// Preserve the differentiable renormalization over selected gates.
	ex := func(op backend.Op, at backend.Attrs, in ...*tensor.Tensor) (*tensor.Tensor, error) {
		o, e2 := backend.Execute(ctx, op, in, at)
		if e2 != nil {
			return nil, e2
		}
		return o[0], nil
	}
	denom, err := ex(backend.OpSum, backend.ReduceAttrs{Axes: []int{1}, KeepDims: true}, masked) // [T,1]
	if err != nil {
		return nil, nil, err
	}
	rweights, err := ex(backend.OpDiv, nil, masked, denom) // [T,E] renormalized over selected experts
	if err != nil {
		return nil, nil, err
	}
	if packed && m.TopK > 0 && (m.TopK <= e/2 || dense) {
		active := 0
		for _, tokens := range perTok {
			if len(tokens) > 0 {
				active++
			}
		}
		if active >= 4 && (m.TopK <= active/2 || dense) {
			y, err = m.packedTraining(ctx, x, rweights, perTok, active, fused)
			if err != nil {
				return nil, nil, err
			}
			return y, logits, nil
		}
	}
	for i := range e {
		n := len(perTok[i])
		if n == 0 {
			continue
		}
		idx := tensor.New(tensor.F64, tensor.Shape{n})
		idf := idx.Storage().F64()
		for k := 0; k < n; k++ {
			idf[k] = float64(perTok[i][k])
		}
		xi, err := ex(backend.OpEmbed, nil, x, idx) // [n,dim] this expert's tokens
		if err != nil {
			return nil, nil, err
		}
		outi, err := m.Experts[i].Forward(ctx, xi) // [n,dim]
		if err != nil {
			return nil, nil, err
		}
		wCol, err := ex(backend.OpSlice, backend.SliceAttrs{Axis: 1, Start: i, End: i + 1}, rweights) // [T,1]
		if err != nil {
			return nil, nil, err
		}
		wI, err := ex(backend.OpEmbed, nil, wCol, idx) // [n,1] gathered renorm weights
		if err != nil {
			return nil, nil, err
		}
		weighted, err := ex(backend.OpMul, nil, outi, wI) // [n,dim]*[n,1]
		if err != nil {
			return nil, nil, err
		}
		scattered, err := ex(backend.OpEmbedBackward, nil, x, idx, weighted) // [T,dim] scatter
		if err != nil {
			return nil, nil, err
		}
		if y == nil {
			y = scattered
		} else if y, err = ex(backend.OpAdd, nil, y, scattered); err != nil {
			return nil, nil, err
		}
	}
	if y == nil {
		y = tensor.New(x.Dtype(), tensor.Shape{tks, x.Shape()[1]})
	}
	return y, logits, nil
}

func (m *SparseMoE) trainingRoutes(logits *tensor.Tensor) (mask *tensor.Tensor, perTok [][]int) {
	tks, e := logits.Shape()[0], logits.Shape()[1]
	// top-k routing mask (constant: the discrete choice is non-differentiable) + per-expert token lists.
	mask = tensor.New(logits.Dtype(), tensor.Shape{tks, e})
	perTok = make([][]int, e)
	row := make([]float64, e)
	var ids [16]int
	var scores [16]float64
	var flat []float32
	if logits.Dtype() == tensor.F32 && logits.IsContiguous() {
		flat = logits.Storage().F32()[logits.Offset():]
	}
	for t := range tks {
		if flat != nil {
			for i, v := range flat[t*e:][:e] {
				row[i] = float64(v)
			}
		} else {
			for i := range e {
				row[i] = logits.AtF64(t, i)
			}
		}
		// Biased selection when auxiliary-loss-free balancing is enabled; the
		// sigmoid gate values computed above are unaffected by the bias. When
		// disabled this is exactly the historical softmax TopKGating path.
		var selected []int
		if m.balancer != nil {
			selected, _ = TopKGatingBiased(row, m.balancer.Bias, m.TopK)
			for _, i := range selected {
				m.loadCount[i]++ // accumulate per-expert routed-token load for UpdateLoadBias
			}
		} else if m.TopK > 0 && m.TopK <= len(ids) && m.TopK <= e/2 {
			selected = trainingExperts(row, ids[:m.TopK], scores[:m.TopK])
		} else {
			selected, _ = TopKGating(row, m.TopK)
		}
		//perfscan:ignore PS1001 Txk mask scatter, negligible vs expert FFNs
		for _, i := range selected {
			mask.SetF64(1, t, i)
			perTok[i] = append(perTok[i], t)
		}
	}
	return mask, perTok
}

// packedTraining processes active expert batches in expert order.
// Each routed row has one token index and one flattened gate index.
// Ordinary host tapes combine the batches directly. Other recorders
// retain the separate concatenate, scale and scatter operations.
func (m *SparseMoE) packedTraining(ctx *backend.Context, x, weights *tensor.Tensor, perTok [][]int, active int, fused bool) (*tensor.Tensor, error) {
	count := x.Shape()[0] * m.TopK
	tokens := tensor.New(tensor.F64, tensor.Shape{count})
	gates := tensor.New(tensor.F64, tensor.Shape{count})
	tokenIDs, gateIDs := tokens.Storage().F64(), gates.Storage().F64()
	parts := make([]*tensor.Tensor, 0, active)
	experts := make([]int, 0, active)
	pos := 0
	for expert, rows := range perTok {
		if len(rows) == 0 {
			continue
		}
		start := pos
		for _, t := range rows {
			tokenIDs[pos] = float64(t)
			gateIDs[pos] = float64(t*len(perTok) + expert)
			pos++
		}
		idx, err := tokens.Slice(0, start, pos)
		if err != nil {
			return nil, err
		}
		batch, err := exec1(ctx, backend.OpEmbed, nil, x, idx)
		if err != nil {
			return nil, err
		}
		parts = append(parts, batch)
		experts = append(experts, expert)
	}
	// Keep the gathers adjacent so their backward scatters can run together.
	if err := m.trainExperts(ctx, parts, experts); err != nil {
		return nil, err
	}
	if fused {
		inputs := make([]*tensor.Tensor, 2, len(parts)+2)
		inputs[0], inputs[1] = weights, gates
		return exec1(ctx, backend.OpRoutedCombine, nil, append(inputs, parts...)...)
	}
	outputs, err := exec1(ctx, backend.OpConcat, backend.ConcatAttrs{Axis: 0}, parts...)
	if err != nil {
		return nil, err
	}
	flat, err := exec1(ctx, backend.OpReshape, backend.ReshapeAttrs{Shape: tensor.Shape{weights.Numel(), 1}}, weights)
	if err != nil {
		return nil, err
	}
	selected, err := exec1(ctx, backend.OpEmbed, nil, flat, gates)
	if err != nil {
		return nil, err
	}
	scaled, err := exec1(ctx, backend.OpMul, nil, outputs, selected)
	if err != nil {
		return nil, err
	}
	return exec1(ctx, backend.OpEmbedBackward, nil, x, tokens, scaled)
}

// ForwardDecode is the inference-only sparse counterpart of [SparseMoE.Forward]: it
// evaluates ONLY the top-k experts each token actually routes to, instead of the dense
// all-E evaluation Forward does. At decode (one token, top-k of E experts) that skips the
// (E−k)/E of the expert FFN GEMVs Forward wastes — a 4× saving for Mixtral (k=2, E=8) and
// far more for many-expert MoEs (Qwen2/Qwen3-MoE) — where the expert FFNs are the
// weight-bandwidth decode floor. The result is NUMERICALLY IDENTICAL to Forward: the
// combine weights are the same renormalized top-k gate values (softmax by default,
// sigmoid affinity with loss-free balancing, exactly what OpMoECombine produces
// from Forward's masked gates), and the unselected experts contribute zero in Forward.
//
// It records NO gradient and does NOT touch the load-balancer accumulator (decode is
// inference-neutral). Use it in the KV-cached decode path; keep [SparseMoE.Forward] for
// training and batched prefill (where most/all experts are active across the batch, so the
// dense evaluation wastes nothing and stays on the autograd tape).
func (m *SparseMoE) ForwardDecode(ctx *backend.Context, x *tensor.Tensor) (y, gateLogits *tensor.Tensor, err error) {
	logits, err := m.Router.Forward(ctx, x)
	if err != nil {
		return nil, nil, err
	}
	tks, e := logits.Shape()[0], logits.Shape()[1]
	if tks == 1 && m.TopK > 0 && x.Dtype() == tensor.F32 && logits.Dtype() == tensor.F32 &&
		hostmoe.Select(ctx, x, e) != nil {
		var scratch [256]float64
		selected, weights := m.decodeGates(hostmoe.GateScores(logits, scratch[:]))
		if m.canDecodeHostRow(ctx, selected) {
			fuser, _ := ctx.Backend.(backend.SwiGLUInPlaceFuser)
			y, err := hostmoe.DecodeRow(x, selected, weights, true, func(id int, in *tensor.Tensor) (*tensor.Tensor, error) {
				return m.Experts[id].forward(ctx, in, false, fuser)
			})
			if err != nil {
				return nil, nil, err
			}
			return y, logits, nil
		}
	}

	// Per-token top-k routing + renormalized weights, and the union of experts any
	// token selected. TopKGating(Biased)'s weights ARE the renormalized combine
	// weights — identical to Forward's masked-then-OpMoECombine path.
	weight := tensor.New(x.Dtype(), tensor.Shape{tks, e}) // 0 for unselected
	used := make([]bool, e)
	row := make([]float64, e)
	for t := range tks {
		//perfscan:ignore PS1001 decode TxE logit copy, dominated by expert FFN GEMVs
		for i := range e {
			row[i] = logits.AtF64(t, i)
		}
		selected, weights := m.decodeGates(row)
		//perfscan:ignore PS1001 Txk weight scatter, negligible vs FFNs
		for j, i := range selected {
			weight.SetF64(weights[j], t, i) // dtype-agnostic: Storage().F64() panics on F32/F16
			used[i] = true
		}
	}

	// Evaluate ONLY the used experts and accumulate y = Σ_i weight[:,i] ⊙ expert_i(x).
	for i := range e {
		if !used[i] {
			continue
		}
		out, err := m.Experts[i].Forward(ctx, x) // [tks, dim]
		if err != nil {
			return nil, nil, err
		}
		wcol, err := weight.Slice(1, i, i+1) // [tks, 1] column of expert i's weights
		if err != nil {
			return nil, nil, err
		}
		// Recorder-guarded pooled input slices on the MoE decode hot path (T965): both ops
		// run once per used expert per token, and ForwardDecode is inference-only.
		term, err := execPool2(ctx, backend.OpMul, nil, out, wcol.Contiguous())
		if err != nil {
			return nil, nil, err
		}
		if y == nil {
			y = term
		} else if y, err = execPool2(ctx, backend.OpAdd, nil, y, term); err != nil {
			return nil, nil, err
		}
	}
	return y, logits, nil
}

func (m *SparseMoE) decodeGates(row []float64) ([]int, []float64) {
	if m.balancer != nil {
		return TopKGatingBiased(row, m.balancer.Bias, m.TopK)
	}
	return TopKGating(row, m.TopK)
}

// forwardSparsePrefill runs each expert only on its selected rows and updates
// load counts in token order. Combining in expert order keeps inference reproducible.
func (m *SparseMoE) forwardSparsePrefill(ctx *backend.Context, x, logits *tensor.Tensor, kernel hostmoe.Kernel) (*tensor.Tensor, error) {
	tks, e := logits.Shape()[0], logits.Shape()[1]
	dim := x.Shape()[1]
	routes := make([][]hostmoe.Route, e)
	row := make([]float64, e)
	for t := 0; t < tks; t++ {
		for i := 0; i < e; i++ {
			row[i] = logits.AtF64(t, i)
		}
		var sel []int
		var wts []float64
		if m.balancer != nil {
			sel, wts = TopKGatingBiased(row, m.balancer.Bias, m.TopK)
			for _, i := range sel {
				m.loadCount[i]++
			}
		} else {
			sel, wts = TopKGating(row, m.TopK)
		}
		for j, i := range sel {
			routes[i] = append(routes[i], hostmoe.Route{Row: t, Weight: wts[j]})
		}
	}
	if kernel != nil {
		var fuser backend.SwiGLUInPlaceFuser
		if x.Dtype() == tensor.F32 {
			fuser, _ = ctx.Backend.(backend.SwiGLUInPlaceFuser)
		}
		return kernel(x, routes, func(i int, batch *tensor.Tensor) (*tensor.Tensor, error) {
			if i >= len(m.Experts) || m.Experts[i] == nil {
				return nil, fmt.Errorf("nn: missing sparse expert %d", i)
			}
			ex := m.Experts[i]
			if ex.Wgate == nil || ex.Wup == nil || ex.Wdown == nil || ex.Wgate.Ndim() != 2 || ex.Wup.Ndim() != 2 || ex.Wdown.Ndim() != 2 {
				return nil, fmt.Errorf("nn: expert %d requires three projection matrices", i)
			}
			return ex.forward(ctx, batch, false, fuser)
		})
	}
	ex := func(op backend.Op, at backend.Attrs, in ...*tensor.Tensor) (*tensor.Tensor, error) {
		o, err := backend.Execute(ctx, op, in, at)
		if err != nil {
			return nil, err
		}
		return o[0], nil
	}
	dt := x.Dtype()
	var y *tensor.Tensor
	for i := 0; i < e; i++ {
		n := len(routes[i])
		if n == 0 {
			continue
		}
		idx := tensor.New(tensor.F64, tensor.Shape{n})
		wcol := tensor.New(dt, tensor.Shape{n, 1})
		idf := idx.Storage().F64()
		for k := 0; k < n; k++ {
			idf[k] = float64(routes[i][k].Row)
			wcol.SetF64(routes[i][k].Weight, k, 0)
		}
		xi, err := ex(backend.OpEmbed, nil, x, idx) // [n, dim] gathered rows
		if err != nil {
			return nil, err
		}
		outi, err := m.Experts[i].Forward(ctx, xi) // [n, dim]
		if err != nil {
			return nil, err
		}
		weighted, err := ex(backend.OpMul, nil, outi, wcol) // [n,dim]*[n,1]
		if err != nil {
			return nil, err
		}
		scattered, err := ex(backend.OpEmbedBackward, nil, x, idx, weighted) // zeros[tks,dim] scatter
		if err != nil {
			return nil, err
		}
		if y == nil {
			y = scattered
		} else if y, err = ex(backend.OpAdd, nil, y, scattered); err != nil {
			return nil, err
		}
	}
	if y == nil {
		y = tensor.New(dt, tensor.Shape{tks, dim}) // no tokens routed (degenerate): zeros
	}
	return y, nil
}

// UpdateLoadBias performs one gradient-free load-balancing step (§R242) and
// returns the per-expert routed-token counts it acted on. Call it once per batch,
// AFTER the Forward calls whose routing should be balanced: each Forward has
// accumulated how many tokens went to each expert, and this method nudges every
// bias toward the mean load,
//
//	b_i ← b_i + u·sign(meanLoad − load_i),   meanLoad = Σloadⱼ / E
//
// (sign-based, NOT proportional — the DeepSeek-V3 rule), then resets the
// accumulator for the next batch. u is the rate set by WithLossFreeBalance
// (default 0.001). Over-loaded experts get a lower bias (picked less often),
// under-loaded experts a higher one, driving routing toward uniform use.
//
// It is a no-op returning nil when auxiliary-loss-free balancing is disabled
// (the layer was built without WithLossFreeBalance). The bias lives outside the
// autograd graph, so this update touches no gradients and never runs during
// Backward — it is a control loop, not learning.
//
// In plain terms: after each batch, look at which experts were overworked and
// which were idle, and gently rebalance future traffic — without ever changing
// how the model weighs the experts it did pick.
func (m *SparseMoE) UpdateLoadBias() []int {
	if m.balancer == nil {
		return nil // balancing disabled — nothing to do
	}
	load := m.loadCount
	m.balancer.Update(load)                   // b_i ← b_i + u·sign(meanLoad − load_i)
	m.loadCount = make([]int, len(m.Experts)) // reset the accumulator for the next batch
	return load
}

// Params returns the router and all expert weights. The load-balancing bias
// buffer (§R242) is deliberately excluded — it is a control buffer, not a
// trainable Parameter, so optimizers never see it.
func (m *SparseMoE) Params() []*tensor.Tensor {
	ps := m.Router.Params()
	for _, ex := range m.Experts {
		ps = append(ps, ex.Wgate, ex.Wup, ex.Wdown)
	}
	return ps
}

// MoEBalanceLoss is the Switch-Transformer load-balancing auxiliary loss
// L = α·N·Σ_i f_i·P_i over gateLogits[T, N] and per-token top-1 assignments[T]:
// f_i is the (detached) fraction of tokens dispatched to expert i and P_i the mean
// router probability for expert i. It equals α at perfectly uniform routing and
// grows with imbalance; add it (scaled by α, default 0.01) to the training loss to
// push the router toward even expert use. Differentiable through P_i only (§R61).
func MoEBalanceLoss(ctx *backend.Context, gateLogits, assignments *tensor.Tensor, alpha float64) (*tensor.Tensor, error) {
	if alpha <= 0 {
		alpha = 0.01
	}
	//perfscan:ignore PS3038 single per-batch balance-loss dispatch, cold path
	out, err := backend.Execute(ctx, backend.OpMoEBalance,
		[]*tensor.Tensor{gateLogits, assignments}, backend.MoEBalanceAttrs{Alpha: alpha})
	if err != nil {
		return nil, err
	}
	return out[0], nil
}
