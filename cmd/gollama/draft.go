package main

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"

	"github.com/jxsl13/goai/nlp/gpu"
)

// draftSettings are llama-server's --spec-draft-* options for a separate
// draft model.
type draftSettings struct {
	path       string
	max, min   int
	microBatch int
	q8KV       bool
	pMin       float64
	repo       string // --spec-draft-hf: a Hugging Face repo as owner/model[:quant]
	// layers is --spec-draft-ngl: auto, all or a full-offload count.
	// device is --spec-draft-device. gollama keeps the draft whole on
	// Metal, so both accept only the values that mean that.
	layers, device string
	gpuLayers      int
}

// placement parses --spec-draft-ngl and --spec-draft-device. Values that
// would leave draft layers on the CPU are refused.
func (d *draftSettings) placement() error {
	switch d.device {
	case "", metalDeviceID:
	case "none":
		return fmt.Errorf("gollama: --spec-draft-device none would run the draft model on the CPU; gollama runs it on Metal")
	default:
		return fmt.Errorf("gollama: unsupported --spec-draft-device %q; see --list-devices", d.device)
	}
	switch d.layers {
	case "", "auto", "all":
		return nil
	}
	n, err := strconv.Atoi(d.layers)
	if err != nil || n < 0 {
		return fmt.Errorf("gollama: --spec-draft-ngl must be auto, all, or a full-offload layer count")
	}
	if n == 0 {
		return fmt.Errorf("gollama: --spec-draft-ngl 0 would run the draft model on the CPU; gollama runs it on Metal")
	}
	d.gpuLayers = n
	return nil
}

func (d draftSettings) validate(mode gpu.SpeculativeMode) error {
	switch {
	case d.path != "" && d.repo != "":
		return fmt.Errorf("gollama: set only one of --spec-draft-model and --spec-draft-hf")
	case mode == gpu.SpeculativeDraft && d.path == "" && d.repo == "":
		return fmt.Errorf("gollama: --speculative draft (--spec-type draft-simple) needs --spec-draft-model or --spec-draft-hf")
	case d.microBatch < 0:
		return fmt.Errorf("gollama: --spec-draft-n-ubatch must be nonnegative")
	case d.max < 1 || d.max > 24 || d.min < 0 || math.IsNaN(d.pMin) || d.pMin < 0 || d.pMin > 1:
		return fmt.Errorf("gollama: --spec-draft-n-max must be 1 to 24, --spec-draft-n-min at least 0, and --spec-draft-p-min 0 to 1")
	}
	return nil
}

// draftVocabularyMatches checks that the draft model speaks the target's
// tokens, as llama.cpp's common_speculative_are_compatible: the same
// tokenizer type, BOS/EOS handling, at most 128 more or fewer token IDs
// (padding) and the same token text from ID 5 on. The scheduler never
// passes either model an ID the other lacks.
func draftVocabularyMatches(target, draft map[string]any) error {
	keys := []string{"tokenizer.ggml.model", "tokenizer.ggml.add_bos_token", "tokenizer.ggml.add_eos_token"}
	// The special IDs matter only when the tokenizer inserts them.
	if ggufAddsBOS(target) {
		keys = append(keys, "tokenizer.ggml.bos_token_id")
	}
	if target["tokenizer.ggml.add_eos_token"] == true {
		keys = append(keys, "tokenizer.ggml.eos_token_id")
	}
	for _, key := range keys {
		t, d := target[key], draft[key]
		if key == "tokenizer.ggml.add_bos_token" {
			t, d = ggufAddsBOS(target), ggufAddsBOS(draft)
		}
		if key != "tokenizer.ggml.model" && t == nil {
			t = false
		}
		if key != "tokenizer.ggml.model" && d == nil {
			d = false
		}
		if fmt.Sprint(t) != fmt.Sprint(d) {
			return fmt.Errorf("gollama: the draft model's %s (%v) differs from the target's (%v)", key, d, t)
		}
	}
	tv, _ := target["tokenizer.ggml.tokens"].([]any)
	dv, _ := draft["tokenizer.ggml.tokens"].([]any)
	if len(tv) == 0 || len(dv) == 0 || max(len(dv)-len(tv), len(tv)-len(dv)) > 128 {
		return fmt.Errorf("gollama: the draft vocabulary has %d tokens, the target's %d", len(dv), len(tv))
	}
	shared := min(len(tv), len(dv))
	if !slices.Equal(tv[min(5, shared):shared], dv[min(5, shared):shared]) {
		return fmt.Errorf("gollama: the draft and target vocabularies assign different tokens")
	}
	return nil
}

// Draft prefill cannot exceed the dense Metal tile or the draft context.
func (d draftSettings) prefillRows(targetRows, context int) int {
	rows := d.microBatch
	if rows == 0 {
		rows = targetRows
	}
	return min(rows, defaultPrefillRows, context)
}

var errDraftBudget = errors.New("gollama: target and draft model do not fit the Metal budget together")

func (d draftSettings) minimumBudget(model gpu.ModelMemory, rows, context int) (int64, error) {
	req := gpu.MetalMemoryRequest{
		Slots: 1, Context: context, ScratchRows: d.prefillRows(rows, context),
		Q8: d.q8KV, Paged: d.q8KV,
	}
	if req.Paged {
		req.PoolTokens = int64(context)
	}
	return model.MinimumMetalBudget(req)
}

// reserveDraft finds the longest draft context that leaves room for the
// target. Only a lone request drafts. Its attention cache needs one slot,
// even when the target can serve several requests concurrently.
func reserveDraft(model, draft gpu.ModelMemory, user settings, budget int64, rows int, paged bool) (int, int64, error) {
	if !draft.Batchable || draft.StatePerStream != 0 || !model.Batchable {
		return 0, 0, fmt.Errorf("gollama: separate drafts require a batched target and an attention-only draft model")
	}
	target := planMemoryRequest(model, user, budget, max(1, user.parallel), rows, paged)
	limit := min(model.TrainedContext, draft.TrainedContext)
	if target.Context > 0 {
		limit = min(limit, target.Context)
	} else if target.Context == 0 {
		// The target can keep generating after the separate draft runs out
		// of context. Leave room for its minimum before extending the draft.
		target.Context = user.planning.minimumContext(model.TrainedContext)
	}
	if user.draft.q8KV && !draft.SupportsPagedQ8KV {
		return 0, 0, fmt.Errorf("gollama: the draft model does not support paged Q8 KV")
	}
	fits := func(context int) (int64, bool) {
		bytes, err := user.draft.minimumBudget(draft, rows, context)
		if err != nil || bytes > budget {
			return 0, false
		}
		trial := target
		trial.Context = max(target.Context, context)
		left, ok := user.planning.vision.reserve(budget-bytes, trial.Context)
		if !ok {
			return 0, false
		}
		targetBytes, err := model.MinimumMetalBudget(trial)
		return bytes, err == nil && targetBytes <= left
	}
	// Check the endpoints first. If even two tokens cannot fit, try
	// smaller automatic prompt chunks without searching every length.
	if limit < 2 {
		return 0, 0, errDraftBudget
	}
	if bytes, ok := fits(limit); ok {
		return limit, bytes, nil
	}
	fit := 2
	reserved, ok := fits(fit)
	if !ok {
		return 0, 0, errDraftBudget
	}
	for limit-fit > 1 {
		mid := fit + (limit-fit)/2
		if bytes, ok := fits(mid); ok {
			fit, reserved = mid, bytes
		} else {
			limit = mid
		}
	}
	return fit, reserved, nil
}

func openDraftModel(cfg settings, plan Plan) (*gpu.DraftModel, error) {
	limit := min(plan.MaxContext, plan.DraftContext)
	var options []gpu.MetalBatchOption
	if cfg.draft.q8KV {
		options = []gpu.MetalBatchOption{gpu.WithMetalKVPoolTokens(limit), gpu.WithMetalKVQ8()}
	}
	dec, err := gpu.NewBatchedMetalFromGGUF(cfg.draftRaw, 1, limit, options...)
	if err != nil {
		return nil, fmt.Errorf("gollama: --spec-draft-model: %w", err)
	}
	// The combined plan reserves optional score space for the target only.
	limitMLAPrefillWorkspace(dec, 0)
	return &gpu.DraftModel{
		Decoder: dec, PrefillChunk: cfg.draft.prefillRows(plan.PrefillChunk, dec.Ctx()),
		Max: cfg.draft.max, Min: cfg.draft.min, MinProbability: float32(cfg.draft.pMin),
	}, nil
}
