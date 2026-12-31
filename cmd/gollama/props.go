package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"

	"github.com/jxsl13/goai/nlp/gpu"
)

// serverProperties is GET /props: llama-server's fields that apply to
// gollama, plus the startup plan.
type serverProperties struct {
	Defaults        generationSettings `json:"default_generation_settings"`
	TotalSlots      int                `json:"total_slots"`
	Context         int                `json:"n_ctx"`
	ModelAlias      string             `json:"model_alias"`
	ModelPath       string             `json:"model_path"`
	Modalities      modalities         `json:"modalities"`
	EndpointSlots   bool               `json:"endpoint_slots"`
	EndpointProps   bool               `json:"endpoint_props"`
	EndpointMetrics bool               `json:"endpoint_metrics"`
	ChatTemplate    string             `json:"chat_template"`
	BOSToken        string             `json:"bos_token"`
	EOSToken        string             `json:"eos_token"`
	BuildInfo       string             `json:"build_info"`
	IsSleeping      bool               `json:"is_sleeping"`
	Plan            *planProperties    `json:"goai_plan,omitempty"`
	admission       func() admissionStatus
	// active counts the requests being generated, for GET /slots.
	active func() int
	// slots serves POST /slots/{id} with --slot-save-path.
	slots *slotEngine
}

type generationSettings struct {
	Context int `json:"n_ctx"`
}

// modalities lists enabled inputs besides text.
type modalities struct {
	Vision bool `json:"vision"`
	Video  bool `json:"video"`
	Audio  bool `json:"audio"`
}

// slotStatus is one entry of llama-server's GET /slots.
type slotStatus struct {
	ID           int  `json:"id"`
	Context      int  `json:"n_ctx"`
	Speculative  bool `json:"speculative"`
	IsProcessing bool `json:"is_processing"`
}

// describe fills the properties that come from the model and options.
func (p *serverProperties) describe(cfg settings, meta map[string]any, modelPath, name string) {
	p.Defaults.Context = p.Context
	p.ModelAlias, p.ModelPath = name, modelPath
	p.EndpointSlots, p.EndpointProps, p.EndpointMetrics = cfg.slotsEndpoint, cfg.propsEndpoint, cfg.metrics
	switch {
	case cfg.chatTemplate == "":
		p.ChatTemplate, _ = meta["tokenizer.chat_template"].(string)
	case looksLikeJinja(cfg.chatTemplate):
		p.ChatTemplate = cfg.chatTemplate
	default:
		// Native family overrides have no Jinja source to advertise.
		p.ChatTemplate = ""
	}
	tokens, _ := meta["tokenizer.ggml.tokens"].([]any)
	tokenText := func(key string) string {
		if id, ok := metadataInt(meta[key]); ok && id >= 0 && id < len(tokens) {
			text, _ := tokens[id].(string)
			return text
		}
		return ""
	}
	p.BOSToken, p.EOSToken = tokenText("tokenizer.ggml.bos_token_id"), tokenText("tokenizer.ggml.eos_token_id")
	p.BuildInfo = buildVersion()
}

type planProperties struct {
	GPU              string              `json:"gpu"`
	GPUCores         int                 `json:"gpu_cores"`
	Profile          string              `json:"profile"`
	KVType           string              `json:"kv_type"`
	PoolBytes        int64               `json:"pool_bytes"`
	PoolTokens       int64               `json:"pool_tokens"`
	ModelWeights     int64               `json:"model_weight_bytes"`
	DiskWeights      int64               `json:"disk_weight_bytes,omitempty"`
	StatePerStream   int64               `json:"state_bytes_per_stream"`
	KVPerToken       int64               `json:"kv_bytes_per_token"`
	TrainedContext   int                 `json:"trained_context"`
	PrefillChunk     int                 `json:"prefill_chunk"`
	SoloPrefillBatch int                 `json:"solo_prefill_batch,omitempty"`
	MergedPrefill    int                 `json:"merged_prefill,omitempty"`
	HeadScreen       bool                `json:"head_screen,omitempty"`
	ExpertSlots      int                 `json:"expert_slots,omitempty"`
	MixedPromptChunk int                 `json:"mixed_prompt_chunk"`
	TokenBudget      int                 `json:"token_budget"`
	WeightCacheBytes int64               `json:"weight_cache_bytes"`
	Speculation      gpu.SpeculativeMode `json:"speculation"`
	LookupLimit      int                 `json:"lookup_limit,omitempty"`
	Adaptive         bool                `json:"adaptive"`
	MinStreamTPS     float64             `json:"min_stream_tps"`
	SingleStreamTPS  float64             `json:"estimated_single_stream_tps"`
	Calibration      string              `json:"calibration"`
	CalibrationMS    int64               `json:"calibration_ms"`
	Reasons          []string            `json:"reasons"`
	Admission        *admissionStatus    `json:"live_admission,omitempty"`
}

func (s startupPlan) props() serverProperties {
	p := s.Plan
	step := p.Admission.cost.StepTime(1, min(512, p.MaxContext))
	rate := float64(time.Second) / float64(step)
	if p.ExpertSlots > 0 {
		rate = 0 // the bandwidth estimate knows nothing about file reads
	}
	kv := gpu.MetalMemoryRequest{Q8: s.KVType == "q8" || s.KVType == "q8q4", Q4Values: s.KVType == "q8q4"}
	return serverProperties{TotalSlots: p.Capacity, Context: p.MaxContext, Plan: &planProperties{
		GPU: s.Host.GPUName, GPUCores: s.Host.GPUCores, Profile: s.Profile, KVType: s.KVType,
		PoolBytes: p.PoolBytes, PoolTokens: p.PoolTokens, ModelWeights: max(s.Model.MetalWeights, s.Model.Weights),
		DiskWeights:    s.Model.DiskWeights,
		StatePerStream: s.Model.StatePerStream, KVPerToken: s.Model.RequestKVBytes(kv), TrainedContext: s.Model.TrainedContext,
		PrefillChunk: p.PrefillChunk, SoloPrefillBatch: p.SoloPrefillBatch, MergedPrefill: p.MergedPrefill, HeadScreen: p.HeadScreen, ExpertSlots: p.ExpertSlots, MixedPromptChunk: p.PromptChunk, TokenBudget: p.TokenBudget, WeightCacheBytes: p.WeightCacheBytes,
		Speculation: p.Speculation, LookupLimit: p.LookupLimit, Adaptive: p.Admission.Adaptive, MinStreamTPS: p.Admission.MinStreamTPS,
		SingleStreamTPS: rate, Calibration: s.Source, CalibrationMS: s.Measurement.Milliseconds(),
		Reasons: p.Reasons,
	}}
}

func (s startupPlan) print(log io.Writer, name string) {
	p := s.props()
	power := "AC"
	if s.Host.OnBattery {
		power = "battery"
	}
	fmt.Fprintf(log, "gollama: %s (%d GPU cores), Metal budget %.2f GiB, host available %.2f GiB, %s power\n",
		p.Plan.GPU, p.Plan.GPUCores, float64(s.Host.MetalBudget)/float64(gib), float64(s.Host.HostAvailable)/float64(gib), power)
	fmt.Fprintf(log, "model: %s, %.2f GiB weights, %.1f KiB KV/token, %.2f MiB state/stream, trained context %d\n",
		name, float64(p.Plan.ModelWeights)/float64(gib), float64(p.Plan.KVPerToken)/1024, float64(p.Plan.StatePerStream)/(1<<20), p.Plan.TrainedContext)
	fmt.Fprintf(log, "plan: %d slots, %d tokens per request, %d shared KV tokens, %s KV, prefill %d, mixed %d, speculation %s\n",
		p.TotalSlots, p.Context, p.Plan.PoolTokens, p.Plan.KVType, p.Plan.PrefillChunk, p.Plan.MixedPromptChunk, p.Plan.Speculation)
	estimate := fmt.Sprintf("%.1f estimated tok/s for one stream", p.Plan.SingleStreamTPS)
	if p.Plan.ExpertSlots > 0 {
		estimate = "no estimate while experts are read on demand"
	}
	duration := s.Measurement.Round(time.Millisecond).String()
	if s.Source == "cache" {
		duration = "original probe " + duration
	}
	fmt.Fprintf(log, "speed: %s, %.1f tok/s admission floor, profile %s, calibration %s (%s)\n",
		estimate, p.Plan.MinStreamTPS, p.Plan.Profile, p.Plan.Calibration, duration)
	if s.CachePath != "" && (s.Source == "cache" || s.Source == "fresh") {
		fmt.Fprintln(log, "calibration cache", s.CachePath)
	}
	for _, reason := range p.Plan.Reasons {
		fmt.Fprintln(log, "plan:", reason)
	}
}

func withProperties(handler http.Handler, props serverProperties) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("GET /props", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		current := props
		if current.Plan != nil && current.admission != nil {
			plan := *current.Plan
			state := current.admission()
			plan.Admission = &state
			current.Plan = &plan
		}
		_ = json.NewEncoder(w).Encode(current)
	})
	mux.HandleFunc("POST /props", func(w http.ResponseWriter, _ *http.Request) {
		if !props.EndpointProps {
			writeNotSupported(w, "This server does not support changing global properties. Start it with `--props`")
			return
		}
		// Like llama-server, no property can be changed yet.
		writeJSONResponse(w, http.StatusOK, map[string]bool{"success": true})
	})
	mux.HandleFunc("GET /slots", func(w http.ResponseWriter, _ *http.Request) {
		if !props.EndpointSlots {
			writeNotSupported(w, "This server does not support slots endpoint. Start it with `--slots`")
			return
		}
		// gollama schedules requests onto a shared pool rather than fixed
		// slots, so the first slots stand for the running requests.
		active := 0
		if props.active != nil {
			active = props.active()
		}
		slots := make([]slotStatus, max(props.TotalSlots, 1))
		for i := range slots {
			slots[i] = slotStatus{ID: i, Context: props.Context, IsProcessing: i < active}
		}
		writeJSONResponse(w, http.StatusOK, slots)
	})
	mux.HandleFunc("POST /slots/{id}", func(w http.ResponseWriter, r *http.Request) {
		if props.slots == nil {
			writeNotSupported(w, "This server does not support slots action. Start it with `--slot-save-path`")
			return
		}
		props.slots.serveSlotAction(w, r)
	})
	mux.Handle("/", handler)
	return mux
}

func writeJSONResponse(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(value)
}

// writeNotSupported answers as llama-server does for a disabled endpoint.
func writeNotSupported(w http.ResponseWriter, message string) {
	writeJSONResponse(w, http.StatusNotImplemented, map[string]any{"error": map[string]any{
		"code": http.StatusNotImplemented, "message": message, "type": "not_supported_error"}})
}
