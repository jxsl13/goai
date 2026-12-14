package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"time"

	"github.com/jxsl13/goai/nlp/gpu"
)

type serverProperties struct {
	TotalSlots int             `json:"total_slots"`
	Context    int             `json:"n_ctx"`
	Plan       *planProperties `json:"goai_plan,omitempty"`
	admission  func() admissionStatus
}

type planProperties struct {
	GPU              string              `json:"gpu"`
	GPUCores         int                 `json:"gpu_cores"`
	Profile          string              `json:"profile"`
	KVType           string              `json:"kv_type"`
	PoolBytes        int64               `json:"pool_bytes"`
	PoolTokens       int64               `json:"pool_tokens"`
	ModelWeights     int64               `json:"model_weight_bytes"`
	StatePerStream   int64               `json:"state_bytes_per_stream"`
	KVPerToken       int64               `json:"kv_bytes_per_token"`
	TrainedContext   int                 `json:"trained_context"`
	PrefillChunk     int                 `json:"prefill_chunk"`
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
	return serverProperties{TotalSlots: p.Capacity, Context: p.MaxContext, Plan: &planProperties{
		GPU: s.Host.GPUName, GPUCores: s.Host.GPUCores, Profile: s.Profile, KVType: s.KVType,
		PoolBytes: p.PoolBytes, PoolTokens: p.PoolTokens, ModelWeights: max(s.Model.MetalWeights, s.Model.Weights),
		StatePerStream: s.Model.StatePerStream, KVPerToken: s.Model.KVBytes(s.KVType == "q8"), TrainedContext: s.Model.TrainedContext,
		PrefillChunk: p.PrefillChunk, MixedPromptChunk: p.PromptChunk, TokenBudget: p.TokenBudget, WeightCacheBytes: p.WeightCacheBytes,
		Speculation: p.Speculation, LookupLimit: p.LookupLimit, Adaptive: p.Admission.Adaptive, MinStreamTPS: p.Admission.MinStreamTPS,
		SingleStreamTPS: float64(time.Second) / float64(step), Calibration: s.Source, CalibrationMS: s.Measurement.Milliseconds(),
		Reasons: p.Reasons,
	}}
}

func (s startupPlan) print(log io.Writer, name string) {
	p := s.props()
	power := "AC"
	if s.Host.OnBattery {
		power = "battery"
	}
	fmt.Fprintf(log, "llama.go: %s (%d GPU cores), Metal budget %.2f GiB, host available %.2f GiB, %s power\n",
		p.Plan.GPU, p.Plan.GPUCores, float64(s.Host.MetalBudget)/float64(gib), float64(s.Host.HostAvailable)/float64(gib), power)
	fmt.Fprintf(log, "model: %s, %.2f GiB weights, %.1f KiB KV/token, %.2f MiB state/stream, trained context %d\n",
		name, float64(p.Plan.ModelWeights)/float64(gib), float64(p.Plan.KVPerToken)/1024, float64(p.Plan.StatePerStream)/(1<<20), p.Plan.TrainedContext)
	fmt.Fprintf(log, "plan: %d slots, %d tokens per request, %d shared KV tokens, %s KV, prefill %d, mixed %d, speculation %s\n",
		p.TotalSlots, p.Context, p.Plan.PoolTokens, p.Plan.KVType, p.Plan.PrefillChunk, p.Plan.MixedPromptChunk, p.Plan.Speculation)
	fmt.Fprintf(log, "speed: %.1f estimated tok/s for one stream, %.1f tok/s admission floor, profile %s, calibration %s (%s)\n",
		p.Plan.SingleStreamTPS, p.Plan.MinStreamTPS, p.Plan.Profile, p.Plan.Calibration, s.Measurement.Round(time.Millisecond))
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
	mux.Handle("/", handler)
	return mux
}
