package main

import (
	"errors"
	"fmt"
	"maps"
	"math"
	"slices"
	"time"

	"github.com/jxsl13/goai/internal/hwprobe"
	"github.com/jxsl13/goai/nlp/gpu"
)

const (
	gib                   = int64(1 << 30)
	maxMetalSlots         = 512
	admissionProbeContext = 512
	defaultPromptChunk    = 32
	defaultPrefillRows    = 512
)

type calibrationMode string

const (
	calibrationAuto  calibrationMode = "auto"
	calibrationOff   calibrationMode = "off"
	calibrationForce calibrationMode = "force"
	calibrationOnly  calibrationMode = "only"
)

type plannerSettings struct {
	denseTiles       bool
	mlx4Experts      bool
	replayMLX4       bool
	denseReplays     bool
	vision           visionMemory
	draft            *gpu.ModelMemory
	calibrate        calibrationMode
	calibrateBudget  time.Duration
	profile          string
	minStreamTPS     float64
	q8KV             bool
	q4Values         bool // paged Q8 keys with four-bit values, set with q8KV
	reconstructedMLA bool
	fitOff           bool
	fitMarginMiB     int64
	fitContext       int
	slotCeiling      int
	calibratedPool   int64
	observed         []decodeObservation
}

// Plan contains the Metal allocation, admission policy, and execution sizes.
type Plan struct {
	// DraftContext limits the separate draft decoder to one sequence.
	DraftContext int
	// PoolBytes is the reserved byte budget for shared Metal KV.
	PoolBytes int64
	// PoolTokens is the usable page-rounded shared Metal KV token capacity.
	PoolTokens int64
	// MaxContext is the per-request token limit.
	MaxContext int
	// Capacity is the number of logical decode slots the working set can support.
	Capacity int
	// Admission defines how many of those slots may run concurrently.
	Admission AdmissionPolicy
	// TokenBudget limits total prompt and decode rows in an iteration.
	TokenBudget int
	// PrefillChunk limits rows for a standalone prefill pass.
	PrefillChunk int
	// SoloPrefillBatch preserves the narrower projection width for a lone request.
	SoloPrefillBatch int
	// MergedPrefill limits a lone prompt's pass over several chunks that
	// share one read of the expert weights. Zero disables such passes.
	MergedPrefill int
	// HeadScreen keeps the high bits of the output head to speed up greedy steps.
	HeadScreen bool
	// ExpertSlots is the number of experts per layer in memory if the others
	// are read from the checkpoint on demand. Zero keeps all of them.
	ExpertSlots int
	// PromptChunk limits prompt rows added to an iteration with running decodes.
	PromptChunk int
	// WeightCacheBytes reserves optional expanded weights.
	WeightCacheBytes    int64
	mlaPrefillWorkspace int64
	replayBudget        int64
	shareReplayKV       bool
	// Speculation is the requested or measured default draft mode.
	Speculation gpu.SpeculativeMode
	// LookupLimit is the measured width that pauses adaptive lookup.
	LookupLimit int
	// Reasons records the source of the chosen settings.
	Reasons []string
	// UserSet records the canonical names of explicit CLI and environment settings.
	UserSet map[string]bool
}

// MakePlan selects a Metal configuration from host counters and model
// geometry. It does not probe the host, open a checkpoint, or start a decoder.
func MakePlan(host hwprobe.Host, model gpu.ModelMemory, cal *gpu.Calibration, user settings) (Plan, error) {
	if user.expertCacheMiB > 0 {
		return planExpertCache(host, model, cal, user)
	}
	plan, err := makePlan(host, model, cal, user)
	if err != nil && errors.Is(err, errPlanMemory) {
		if streamed, ok := fitExpertCache(host, model, cal, user); ok {
			return streamed, nil
		}
	}
	return plan, err
}

func makePlan(host hwprobe.Host, model gpu.ModelMemory, cal *gpu.Calibration, user settings) (Plan, error) {
	if host.MetalBudget <= 0 || host.MetalAllocated < 0 || host.PhysicalRAM <= 0 || host.HostAvailable < 0 {
		return Plan{}, fmt.Errorf("gollama: invalid Metal host budget or physical memory")
	}
	if user.cpuOnly || user.device == "none" {
		return Plan{}, fmt.Errorf("gollama: Metal planning requires an available GPU")
	}
	if model.TrainedContext < 1 || user.parallel < -1 || user.parallel == 0 && user.userSet["parallel"] ||
		user.parallel > maxMetalSlots || user.totalContext < 0 || user.slotContext < 0 || user.kvPoolBytes < 0 ||
		user.planning.fitContext < 0 {
		return Plan{}, fmt.Errorf("gollama: invalid model or requested Metal capacity")
	}
	if user.planning.fitContext > model.TrainedContext {
		return Plan{}, fmt.Errorf("gollama: --fit-ctx exceeds the trained context")
	}
	if user.planning.q8KV && !user.userSet["kv-type"] {
		return Plan{}, fmt.Errorf("gollama: Q8 KV requires an explicit --kv-type setting")
	}
	margin, err := user.fitMargin()
	if err != nil {
		return Plan{}, err
	}
	budget := memoryBudget(host, model, margin)
	plan := Plan{UserSet: maps.Clone(user.userSet)}
	if model.HostExpertBytes > 0 {
		plan.Reasons = append(plan.Reasons, fmt.Sprintf("CPU-placed weights use %.2f GiB of host memory outside the Metal working set", float64(model.HostExpertBytes)/float64(gib)))
	}

	if model.DiskWeights > 0 {
		plan.Reasons = append(plan.Reasons, fmt.Sprintf("the n-gram table (%.2f GiB) stays on the SSD, only the rows of each token are read", float64(model.DiskWeights)/float64(gib)))
	}

	plan.Admission, err = makeAdmission(host, model, cal, user)
	if err != nil {
		return Plan{}, err
	}
	plan.PrefillChunk = choosePrefill(cal, user)
	plan.Speculation, plan.LookupLimit = chooseSpeculation(cal, user)
	maxSlots := slotLimit(model, plan.Admission, user.parallel)
	if user.parallel < 1 {
		if user.planning.slotCeiling > 0 {
			maxSlots = min(maxSlots, user.planning.slotCeiling)
		}
		// The scheduler needs at least one token row per active slot.
		if limit := user.explicitTokenBudget(); limit > 0 {
			maxSlots = min(maxSlots, limit)
		}
	}
	if user.userSet["kv-unified"] && !user.unifiedKV && user.kvPoolBytes > 0 {
		return Plan{}, fmt.Errorf("gollama: --kv-pool-bytes requires shared KV")
	}
	paged := model.Batchable && !user.planning.reconstructedMLA
	if user.userSet["kv-unified"] {
		paged = user.unifiedKV
	}
	paged = paged || user.kvPoolBytes > 0
	if plan.Speculation == gpu.SpeculativeMTP {
		if model.Draft == nil || user.planning.q8KV || user.unifiedKV || user.kvPoolBytes > 0 {
			return Plan{}, fmt.Errorf("gollama: MTP requires a draft checkpoint and contiguous binary16 KV")
		}
		paged = false
	}
	if paged && !model.Batchable {
		return Plan{}, fmt.Errorf("gollama: shared Metal KV requires a batching architecture")
	}
	if user.planning.q8KV {
		switch {
		case paged && !model.SupportsPagedQ8KV:
			return Plan{}, fmt.Errorf("gollama: this model cannot store Q8 pages in the shared Metal KV pool")
		case !paged && user.planning.q4Values:
			return Plan{}, fmt.Errorf("gollama: --kv-type q8q4 needs the shared Metal KV pool")
		case !paged && !model.SupportsQ8KV:
			return Plan{}, fmt.Errorf("gollama: a contiguous Q8 KV cache needs a Qwen3.5 model, keep the shared KV pool")
		case !paged && user.parallel > 1:
			return Plan{}, fmt.Errorf("gollama: a contiguous Q8 KV cache serves one sequence, keep the shared KV pool for --parallel")
		case !paged:
			maxSlots = 1
			plan.Admission.Adaptive = false
		}
	}

	if paged && user.planning.vision.batches {
		user.planning.vision = user.planning.vision.joinBatch()
	}

	var draftBytes int64
	if plan.Speculation == gpu.SpeculativeDraft {
		if user.planning.draft == nil {
			return Plan{}, fmt.Errorf("gollama: missing draft model profile")
		}
		// Apply the same automatic row fallback as the target-only search.
		// Refit both decoders because the draft can inherit the target chunk.
		for {
			plan.DraftContext, draftBytes, err = reserveDraft(model, *user.planning.draft, user, budget, plan.PrefillChunk, paged)
			if err != errDraftBudget || user.microBatch > 0 || plan.PrefillChunk <= 1 {
				break
			}
			plan.PrefillChunk /= 2
		}
		if err != nil {
			return Plan{}, err
		}
		budget -= draftBytes
	}
	var request gpu.MetalMemoryRequest
	var capacity gpu.MetalMemoryCapacity
	if rows := mergedPrefillRows(model, user, plan, paged); rows > 0 {
		// Wider projections round differently, which can change the experts
		// a token selects. Merged passes are faster without that.
		chunk, extra := min(plan.PrefillChunk, defaultPrefillRows), int64(rows)*model.MergedExpertRow
		request, capacity, err = findPlanMemory(model, user, budget-extra, maxSlots, chunk, paged)
		if err == nil && request.ScratchRows == chunk {
			budget -= extra
			plan.PrefillChunk, plan.MergedPrefill = chunk, rows
			plan.Reasons = append(plan.Reasons, fmt.Sprintf("a lone prompt reads each expert once per %d rows, using %d MiB", rows, extra>>20))
		}
	}
	if plan.MergedPrefill == 0 {
		request, capacity, err = findPlanMemory(model, user, budget, maxSlots, plan.PrefillChunk, paged)
	}
	if err != nil {
		return Plan{}, fmt.Errorf("%w (host available %.2f GiB, Metal available %.2f GiB, margin %.2f GiB)", err,
			float64(host.HostAvailable)/float64(gib), float64(max(0, host.MetalBudget-host.MetalAllocated))/float64(gib),
			float64(margin)/float64(gib))
	}
	if extra := model.HeadScreen; user.headScreen && extra > 0 && (paged || plan.Speculation == gpu.SpeculativeMTP) {
		// Faster greedy steps are not worth a shorter context, fewer slots
		// or much of the prompt cache.
		trial, fit, err := findPlanMemory(model, user, budget-extra, maxSlots, request.ScratchRows, paged)
		if err == nil && trial.ScratchRows == request.ScratchRows && trial.Slots == request.Slots &&
			fit.Context == capacity.Context && fit.PoolBytes >= capacity.PoolBytes-capacity.PoolBytes/8 {
			budget -= extra
			request, capacity, plan.HeadScreen = trial, fit, true
			plan.Reasons = append(plan.Reasons, fmt.Sprintf("greedy steps screen the output head, using %d MiB", extra>>20))
		}
	}
	if user.planning.vision.fixed != 0 {
		reason := fmt.Sprintf("reserved %.2f GiB for --mmproj, whose requests share the KV pool", float64(budget-request.Budget)/float64(gib))
		if user.planning.vision.kv != 0 {
			reason = fmt.Sprintf("reserved %.2f GiB for --mmproj and one media decoder with %d tokens of F16 KV", float64(budget-request.Budget)/float64(gib), capacity.Context)
		}
		if images := user.planning.vision.images; images != 0 {
			reason += fmt.Sprintf(", including %d MiB for projected images", images>>20)
		}
		if n := user.planning.vision.checkpoint; n != 0 {
			reason += fmt.Sprintf(" and %.2f MiB for one recurrent image checkpoint", float64(n)/(1<<20))
		}
		plan.Reasons = append(plan.Reasons, reason)
		budget = request.Budget
	}
	// Compare prefill sizes at the pool each would actually serve. A cached
	// pool can leave enough room for wider scratch even when maximizing
	// the pool at both sizes would give the narrower prefill more pages.
	selectPool := func(req gpu.MetalMemoryRequest, fit gpu.MetalMemoryCapacity) gpu.MetalMemoryCapacity {
		if cal != nil && req.Paged && user.automaticPool() {
			return stablePool(model, req, fit, user.planning.calibratedPool)
		}
		return fit
	}
	capacity = selectPool(request, capacity)
	// At full concurrency no idle slots remain to hold overflow replays.
	// Keep at least 90% of both automatic context and shared KV when lending.
	expertReplays := user.planning.replayMLX4 && model.MergedExpertRow > 0
	denseReplays := user.planning.denseReplays && !model.RoutedDecode() && shareReplayKV(request) && request.Slots <= 16
	if host.GPUName == "Apple M2 Pro" && (expertReplays || denseReplays) &&
		request.Paged && !request.Q8 && user.cachePrompt && len(user.lora) == 0 &&
		len(user.cpuExpertLayers) == 0 && user.expertCacheMiB == 0 && plan.DraftContext == 0 {
		trial, fit, reserve := reservePromptReplays(model, user, request)
		if reserve > 0 {
			fit = selectPool(trial, fit)
			divisor := 5
			if shareReplayKV(trial) {
				divisor = 10
			}
			if fit.PoolBytes >= capacity.PoolBytes-capacity.PoolBytes/int64(divisor) && fit.Context >= capacity.Context-capacity.Context/divisor &&
				(trial.Context != 0 || fit.Context >= user.planning.minimumContext(model.TrainedContext)) {
				request, capacity, plan.replayBudget = trial, fit, reserve
				plan.shareReplayKV = shareReplayKV(trial)
				reason := fmt.Sprintf("reserved %.2f MiB for up to %d recurrent prompt replays under load", float64(reserve)/(1<<20), request.Slots)
				if plan.shareReplayKV {
					reason = fmt.Sprintf("reserved 256 MiB for recurrent replays, up to %.2f MiB using uncommitted KV space", float64(reserve)/(1<<20))
				}
				plan.Reasons = append(plan.Reasons, reason)
			}
		}
	}
	// On M2 Pro the first standalone sample is slower than the default
	// on long dense prompts. Use the wider tile only when its scratch
	// still fits the selected slot count and context. Qwen4 reads prompts
	// 20% faster this way, which is worth up to 1/16 of the context.
	keptDefault := false
	minContext := capacity.Context
	if model.DiskWeights > 0 {
		minContext -= minContext / 16
	}
	if host.GPUName == "Apple M2 Pro" && request.Paged && (!model.RoutedDecode() || model.DiskWeights > 0) &&
		plan.PrefillChunk == 256 && incompletePrefillGrid(cal, user) {
		trial := request
		trial.ScratchRows = max(request.ScratchRows, defaultPrefillRows)
		// Growing the target must not spend the draft's scratch allowance.
		var draftErr error
		largerDraft := draftBytes
		if plan.DraftContext > 0 {
			largerDraft, draftErr = user.draft.minimumBudget(*user.planning.draft, defaultPrefillRows, plan.DraftContext)
		}
		if draftErr == nil && largerDraft <= trial.Budget+draftBytes {
			trial.Budget += draftBytes - largerDraft
			if larger, err := model.PlanMetalMemory(trial); err == nil {
				larger = selectPool(trial, larger)
				if larger.Context >= minContext {
					request, capacity, draftBytes = trial, larger, largerDraft
					plan.PrefillChunk = defaultPrefillRows
					keptDefault = true
				}
			}
		}
	}
	// A wider streamed MLA pass reuses each reconstructed tile across more
	// queries. Keep the fitted KV capacity and any measured prefill choice.
	const wideMLARows = 2048
	if host.GPUName == "Apple M2 Pro" && model.StreamedMLAWorkspace > 0 && user.fastCachedAttention &&
		request.Paged && !request.Q8 && request.Slots == 1 && capacity.Context >= wideMLARows &&
		plan.DraftContext == 0 && plan.PrefillChunk == defaultPrefillRows && user.explicitTokenBudget() == 0 &&
		(cal == nil || !slices.ContainsFunc(cal.Prompt, func(p gpu.PromptTiming) bool { return p.Prefill > 0 })) {
		trial := request
		trial.Context, trial.PoolTokens, trial.PoolBytes = capacity.Context, 0, capacity.PoolBytes
		trial.ScratchRows = wideMLARows
		trial.WeightCacheBytes = chooseWeightCache(model, cal, request, capacity)
		if minimum, err := model.MinimumMetalBudget(trial); err == nil && minimum <= trial.Budget-model.StreamedMLAWorkspace {
			request.Budget -= model.StreamedMLAWorkspace
			request.ScratchRows = wideMLARows
			plan.PrefillChunk = wideMLARows
			plan.Reasons = append(plan.Reasons, "using the 2048-row M2 Pro streamed MLA prefill fallback")
		}
	}
	if plan.DraftContext > 0 {
		if user.draft.q8KV {
			plan.Reasons = append(plan.Reasons, "separate draft uses paged Q8 KV")
		}
		plan.Reasons = append(plan.Reasons, fmt.Sprintf("reserved %.2f GiB for one draft slot with up to %d tokens", float64(draftBytes)/float64(gib), plan.DraftContext))
	}
	if cal != nil && request.Paged {
		// Report the selected pool in the plan. Live host headroom is
		// printed separately and can fluctuate even with a fixed pool.
		plan.Reasons = append(plan.Reasons, fmt.Sprintf("Shared KV budget %.2f GiB after %.2f GiB memory margin",
			float64(capacity.PoolBytes)/float64(gib), float64(margin)/float64(gib)))
	} else {
		resource := "Metal"
		if model.HostExpertBytes > 0 {
			resource = "Combined CPU and Metal"
		}
		plan.Reasons = append(plan.Reasons, fmt.Sprintf("%s budget %.2f GiB after %.2f GiB memory margin",
			resource, float64(budget)/float64(gib), float64(margin)/float64(gib)))
	}
	if keptDefault {
		plan.Reasons = append(plan.Reasons, "using the 512-row M2 Pro prefill default because only 256 rows were measured")
	}
	plan.PoolBytes, plan.PoolTokens = capacity.PoolBytes, capacity.PoolTokens
	plan.MaxContext, plan.Capacity = capacity.Context, request.Slots
	if request.ScratchRows < plan.PrefillChunk {
		plan.Reasons = append(plan.Reasons, fmt.Sprintf("memory fit reduced standalone prefill from %d to %d rows", plan.PrefillChunk, request.ScratchRows))
		plan.PrefillChunk = request.ScratchRows
	}
	if plan.DraftContext > 0 {
		rows := user.draft.prefillRows(plan.PrefillChunk, min(plan.MaxContext, plan.DraftContext))
		plan.Reasons = append(plan.Reasons, fmt.Sprintf("draft prefill limited to %d rows", rows))
	}
	// A full tile helps concurrent prompts, but the 512-row projection
	// can change expert routing on a lone prompt. Retain the previous
	// chunk size when calibration measured the wide tile first.
	if host.GPUName == "Apple M2 Pro" && user.planning.mlx4Experts && request.Paged && user.microBatch == 0 &&
		plan.PrefillChunk == defaultPrefillRows && cal != nil && len(cal.Prompt) > 0 &&
		cal.Prompt[0].Rows == defaultPrefillRows && cal.Prompt[0].Prefill > 0 {
		plan.SoloPrefillBatch = defaultPrefillRows / 2
		plan.Reasons = append(plan.Reasons, "using 256-row projections for lone MLX4 prompts and 512 rows for concurrent prefill")
	}
	plan.TokenBudget = max(defaultPrefillRows, plan.PrefillChunk)
	if limit := user.explicitTokenBudget(); limit > 0 {
		plan.TokenBudget = limit
	}
	var promptReason string
	limit := mixedPromptLimit(plan.TokenBudget, request.ScratchRows, plan.Capacity)
	if cal == nil && user.planning.calibrate == calibrationOff && user.planning.denseTiles && request.Paged && plan.Capacity > 1 {
		plan.PromptChunk, promptReason = densePromptFallback(plan.Admission, plan.Capacity, plan.MaxContext, limit)
	} else {
		plan.PromptChunk, promptReason = choosePromptChunk(cal, plan.Admission, plan.Capacity, limit)
	}
	if plan.Capacity > 1 {
		plan.Reasons = append(plan.Reasons, promptReason)
	}
	plan.WeightCacheBytes = chooseWeightCache(model, cal, request, capacity)
	if host.GPUName == "Apple M2 Pro" && !user.fastCachedAttention {
		request.WeightCacheBytes = plan.WeightCacheBytes
		plan.mlaPrefillWorkspace = model.MLAPrefillWorkspace(request, capacity)
		if plan.mlaPrefillWorkspace > 0 {
			plan.Reasons = append(plan.Reasons, fmt.Sprintf("long MLA prefill workspace limit %.1f MiB", float64(plan.mlaPrefillWorkspace)/(1<<20)))
		}
	}

	source := "bandwidth fallback"
	switch {
	case len(plan.Admission.observed) > 0:
		source = "observed serving decode steps"
	case plan.Admission.cost.Measured():
		source = "measured decode steps"
	}
	plan.Reasons = append(plan.Reasons, fmt.Sprintf("%d slots with %d context tokens per request using %s",
		plan.Capacity, plan.MaxContext, source))
	if model.RoutedDecode() && !plan.Admission.cost.Measured() {
		plan.Reasons = append(plan.Reasons, routedEstimate)
	}
	if plan.Admission.retainedTPS > 0 {
		plan.Reasons = append(plan.Reasons, "latency admission requires 98% of the estimated single-stream rate at the shortest context")
	}
	for _, name := range slices.Sorted(maps.Keys(plan.UserSet)) {
		if plan.UserSet[name] {
			plan.Reasons = append(plan.Reasons, "set by --"+name)
		}
	}
	return plan, nil
}

func (cfg settings) automaticPool() bool {
	return cfg.totalContext == 0 && cfg.slotContext == 0 && cfg.kvPoolBytes == 0 &&
		!cfg.planning.fitOff && !cfg.userSet["fit-target"] && cfg.planning.fitContext == 0
}

// stablePool treats a previous fit as a preference, never as permission
// to allocate more than today's budget. Ignore transient gains of up to
// 1 GiB (four growth extents), bounded to a sixth of the previous pool.
// Take a larger fit if it unlocks the full trained context. After a drop of
// less than that, leave headroom, so that the next launches find a pool that
// still fits when free memory varies by a few MiB.
func stablePool(model gpu.ModelMemory, req gpu.MetalMemoryRequest, fit gpu.MetalMemoryCapacity, previous int64) gpu.MetalMemoryCapacity {
	tolerance := poolTolerance(previous)
	if previous <= 0 || previous == fit.PoolBytes || previous-fit.PoolBytes >= tolerance {
		return fit
	}
	// When memory recovers enough for a full context, keep the full
	// request and round only the surplus down to 256 MiB extents.
	// This leaves room for small VM fluctuations on the next launch.
	perToken := model.RequestKVBytes(req)
	if fit.Context == model.TrainedContext && previous/perToken < int64(fit.Context) {
		full := int64(fit.Context) * perToken
		const extent = 256 << 20
		// Free memory dropped by 40 MiB between consecutive starts.
		// Keep a quarter extent of headroom only on a tight fit.
		trial := req
		trial.Budget -= extent / 4
		if smaller, err := model.PlanMetalMemory(trial); err == nil && smaller.PoolBytes == fit.PoolBytes {
			return fit
		}
		surplus := max(0, fit.PoolBytes-full-extent/4)
		req.PoolTokens = (full + surplus/extent*extent) / perToken
		if recovered, err := model.PlanMetalMemory(req); err == nil && recovered.Context == fit.Context {
			return recovered
		}
		return fit
	}
	candidate := fit
	shrinks := previous > fit.PoolBytes
	if !shrinks {
		trial := req
		trial.PoolBytes = previous
		var err error
		candidate, err = model.PlanMetalMemory(trial)
		if err != nil || candidate.PoolTokens*perToken != previous || candidate.Context < min(4096, model.TrainedContext) {
			return fit
		}
	}
	if shrinks || fit.PoolBytes-previous > tolerance {
		// Avoid anchoring future launches to a transient peak. While the
		// context is memory-limited, reserve at most a quarter extent and
		// only if the smaller fit still clears the growth threshold.
		headroom := 3 * tolerance / 4
		minimumGain := int64(0)
		if fit.Context < model.TrainedContext {
			headroom = min(headroom, 64<<20)
			minimumGain = tolerance
		}
		trial := req
		trial.Budget -= headroom
		var err error
		candidate, err = model.PlanMetalMemory(trial)
		if err != nil || !shrinks && candidate.PoolBytes-previous <= minimumGain {
			return fit
		}
	}
	if fit.Context == model.TrainedContext {
		// A complete request is worth more than extra headroom. Count
		// the final page of each request even for unaligned contexts.
		full := req
		full.PoolTokens = int64(fit.Context)
		one, err := model.PlanMetalMemory(full)
		if err != nil {
			return fit
		}
		requests := func(c gpu.MetalMemoryCapacity) int64 { return c.PoolTokens / one.PoolTokens }
		if shrinks && requests(candidate) < requests(fit) {
			// Keep the last request if the smallest headroom allows it.
			trial := req
			trial.Budget -= min(tolerance, 64<<20)
			if candidate, err = model.PlanMetalMemory(trial); err != nil {
				return fit
			}
		}
		if candidate.Context < fit.Context || requests(candidate) < requests(fit) {
			return fit
		}
	}
	return candidate
}

// poolTolerance is the change of free memory that does not count as a new
// situation for a pool of the given size.
func poolTolerance(pool int64) int64 { return min(gib, pool/6) }

func makeAdmission(host hwprobe.Host, model gpu.ModelMemory, cal *gpu.Calibration, user settings) (AdmissionPolicy, error) {
	var measured []gpu.DecodeTiming
	if cal != nil {
		measured = cal.Decode
	}
	// The estimate uses 80% of peak unified memory bandwidth. Apple publishes
	// 200 GB/s for the M2 Pro; use the lower variant for split GPU tiers.
	throughput := 0.8 * peakMetalBandwidth(host)
	cost := model.DecodeCost(measured, throughput, user.planning.q8KV)
	observed := collectDecodeObservations(user.planning.observed)
	floor, retained := 10.0, 0.0
	switch user.planning.profile {
	case "", "balanced", "first-response":
	case "latency":
		context := min(admissionProbeContext, model.TrainedContext)
		retained = 0.98
		floor = retained * float64(time.Second) / float64(observed.stepTime(cost, 1, context))
	case "throughput":
		floor = 5.3
	default:
		return AdmissionPolicy{}, fmt.Errorf("gollama: unknown calibration profile %q", user.planning.profile)
	}
	if user.userSet["min-stream-tps"] {
		floor, retained = user.planning.minStreamTPS, 0
		if floor <= 0 || math.IsNaN(floor) || math.IsInf(floor, 0) {
			return AdmissionPolicy{}, fmt.Errorf("gollama: --min-stream-tps must be finite and positive")
		}
	}
	stall := min(float64(math.MaxInt64-1024), 2*float64(time.Second)/floor)
	return AdmissionPolicy{
		Adaptive: user.parallel < 1 && model.Batchable, MinStreamTPS: floor,
		MinThroughputGain: 0.01, StallBudget: time.Duration(max(1, stall)), cost: cost, observed: observed, retainedTPS: retained,
	}, nil
}

func peakMetalBandwidth(host hwprobe.Host) float64 {
	var gigs float64
	switch host.GPUName {
	case "Apple M1":
		gigs = 68.25
	case "Apple M2", "Apple M3":
		gigs = 100
	case "Apple M4":
		gigs = 120
	case "Apple M5":
		gigs = 153
	case "Apple M1 Pro", "Apple M2 Pro":
		gigs = 200
	case "Apple M1 Max", "Apple M2 Max":
		gigs = 400
	case "Apple M1 Ultra", "Apple M2 Ultra", "Apple M3 Ultra":
		gigs = 800
	case "Apple M3 Pro":
		gigs = 150
	case "Apple M3 Max":
		gigs = 300
		if host.GPUCores >= 40 {
			gigs = 400
		}
	case "Apple M4 Pro":
		gigs = 273
	case "Apple M4 Max":
		gigs = 410
		if host.GPUCores >= 40 {
			gigs = 546
		}
	case "Apple M5 Pro":
		gigs = 307
	case "Apple M5 Max":
		gigs = 460
		if host.GPUCores >= 40 {
			gigs = 614
		}
	default:
		gigs = 64
	}
	return gigs * 1e9
}

func slotLimit(model gpu.ModelMemory, policy AdmissionPolicy, explicit int) int {
	if explicit > 0 {
		return explicit
	}
	if !model.Batchable {
		return 1
	}
	probe := min(admissionProbeContext, model.TrainedContext)
	slots := 1
	for slots < maxMetalSlots && policy.permits(gpu.AdmissionState{
		Running: slots, KVTokens: slots * probe, ShortestKV: probe, CandidatePrompt: probe,
	}) {
		slots++
	}
	return slots
}

// fitMargin returns the memory left unused on the Metal device and on the
// host, 1 GiB unless --fit-target sets it, as in llama.cpp. The Metal
// working-set limit already reserves memory for the system, and reclaimable
// host memory already excludes the memory of other processes.
func (cfg settings) fitMargin() (int64, error) {
	if !cfg.userSet["fit-target"] {
		return gib, nil
	}
	if cfg.planning.fitMarginMiB < 0 || cfg.planning.fitMarginMiB > math.MaxInt64>>20 {
		return 0, fmt.Errorf("gollama: invalid --fit-target memory margin")
	}
	return cfg.planning.fitMarginMiB << 20, nil
}

// memoryBudget limits the plan to the unified budget less the margin.
// The host probe runs after loading any in-memory MLX weights.
func memoryBudget(host hwprobe.Host, model gpu.ModelMemory, margin int64) int64 {
	budget := model.UnifiedBudget(host.HostAvailable, host.MetalBudget-host.MetalAllocated)
	return max(0, budget-margin)
}

func (p plannerSettings) minimumContext(trained int) int {
	if p.fitOff {
		return trained
	}
	if p.fitContext > 0 {
		return p.fitContext
	}
	return min(4096, trained)
}

func findPlanMemory(model gpu.ModelMemory, user settings, budget int64, slots, prefill int, paged bool) (gpu.MetalMemoryRequest, gpu.MetalMemoryCapacity, error) {
	if !model.Batchable && slots > 1 {
		return gpu.MetalMemoryRequest{}, gpu.MetalMemoryCapacity{}, fmt.Errorf("gollama: this Metal architecture accepts one sequence")
	}
	minimum := user.planning.minimumContext(model.TrainedContext)
	leastSlots := 1
	if user.parallel > 0 {
		leastSlots = slots
	}
	fit := func(count, rows int) (gpu.MetalMemoryRequest, gpu.MetalMemoryCapacity, error) {
		req := planMemoryRequest(model, user, budget, count, rows, paged)
		return user.planning.vision.fit(model, req, minimum)
	}
	// A total contiguous context is divided by the slot count. Rounding
	// can make a larger count cheaper, so keep the descending scan there.
	monotone := paged || user.totalContext == 0 || user.slotContext > 0
	var last error
	var failed gpu.MetalMemoryRequest
search:
	for rows := prefill; ; rows = max(1, rows/2) {
		for count := slots; count >= leastSlots; count-- {
			req, capacity, err := fit(count, rows)
			if err == nil {
				return req, capacity, nil
			}
			failed, last = req, err
			if !monotone {
				continue
			}
			if rows == prefill && rows > 1 && user.microBatch == 0 {
				// A failed minimum rules out all narrower prefill attempts.
				if smallest, _, err := fit(leastSlots, 1); err != nil {
					failed, last = smallest, err
					break search
				}
			}
			if count == leastSlots {
				break
			}
			req, capacity, err = fit(leastSlots, rows)
			if err != nil {
				failed, last = req, err
				break
			}
			// The low end fits and the high end failed. Keep the best
			// result so the winning layout needs no additional probe.
			for high := count; high-req.Slots > 1; {
				mid := (high + req.Slots) / 2
				trial, limit, err := fit(mid, rows)
				if err != nil {
					high = mid
				} else {
					req, capacity = trial, limit
				}
			}
			return req, capacity, nil
		}
		if rows == 1 || user.microBatch > 0 {
			break
		}
	}
	if user.planning.vision.fixed != 0 {
		return gpu.MetalMemoryRequest{}, gpu.MetalMemoryCapacity{}, fmt.Errorf("gollama: text and --mmproj media engines do not fit together: %w", last)
	}
	// A failure before even one page fits still needs the entire
	// minimum context when reporting how much memory to free.
	if failed.Context == 0 {
		failed.Context = minimum
	}
	allowQ8 := user.speculative != gpu.SpeculativeMTP
	return gpu.MetalMemoryRequest{}, gpu.MetalMemoryCapacity{}, memoryPlanError(model, failed, last, allowQ8)
}

func planMemoryRequest(model gpu.ModelMemory, user settings, budget int64, slots, rows int, paged bool) gpu.MetalMemoryRequest {
	req := gpu.MetalMemoryRequest{
		Budget: budget, Slots: slots, ScratchRows: max(rows, slots+1), Context: user.slotContext,
		Paged: paged, PoolBytes: user.kvPoolBytes, Q8: user.planning.q8KV, Q4Values: user.planning.q4Values,
		UseDraft: user.speculative == gpu.SpeculativeMTP,
	}
	if user.totalContext > 0 && paged && req.PoolBytes == 0 {
		req.PoolTokens = int64(user.totalContext)
		if req.Context == 0 {
			req.Context = min(model.TrainedContext, user.totalContext)
		}
	} else if user.totalContext > 0 && req.Context == 0 {
		req.Context = user.totalContext
		if !paged {
			// A positive total context requests capacity across every slot.
			// Keep an impossible per-slot allocation distinguishable from auto.
			req.Context /= slots
			if req.Context < 2 {
				req.Context = -1
			}
		}
	}
	if req.Context == 0 && user.planning.fitOff {
		req.Context = model.TrainedContext
	}
	return req
}

func memoryPlanError(model gpu.ModelMemory, request gpu.MetalMemoryRequest, failure error, allowQ8 bool) error {
	original := request.Budget
	lower, err := model.MinimumMetalBudget(request)
	if err != nil {
		return fmt.Errorf("gollama: %w", failure)
	}
	hint := "use a smaller quant"
	if q8 := request.Paged && model.SupportsPagedQ8KV || !request.Paged && model.SupportsQ8KV && request.Slots == 1; allowQ8 && q8 && !request.Q8 {
		alternate := request
		alternate.Budget = original
		alternate.Q8 = true
		if alternate.Context == 0 {
			alternate.Context = model.TrainedContext
		}
		if _, err := model.PlanMetalMemory(alternate); err == nil {
			hint += " or set --kv-type q8"
		}
	}
	return fmt.Errorf("gollama: %w needs %.2f more GiB for %d tokens per slot, %s: %w", errPlanMemory, float64(lower-original)/float64(gib), request.Context, hint, failure)
}
