package main

import (
	"flag"
	"fmt"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"

	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/serve"
)

// compatAction says how llama.go treats a llama-server option it does not
// implement itself.
type compatAction int

const (
	// compatIgnore accepts the option and reports at startup that it has no
	// effect. Only options that tune performance, logging, process placement or
	// the web UI are ignored; none of them changes generated text.
	compatIgnore compatAction = iota
	// compatDefault accepts the option only with llama-server's default (or an
	// equivalent) value, which is what llama.go already does, and rejects any
	// other value.
	compatDefault
	// compatReject refuses the option with the reason.
	compatReject
)

// compatFlag is one llama-server option, with all of its spellings.
type compatFlag struct {
	names  []string // canonical name first
	value  bool     // the option takes an argument
	action compatAction
	accept []string // compatDefault: accepted values
	reason string
}

// Reasons shared by groups of options.
const (
	whyCPU       = "llama.go schedules CPU work with the Go runtime; use --threads to cap it"
	whyLog       = "llama.go writes its own log lines to stderr"
	whyUI        = "llama.go has no web UI"
	whyDraft     = "separate draft models are not supported; use --speculative prompt-lookup or mtp"
	whyDraftCPU  = "llama.go has no draft model to place on CPU threads"
	whyLookup    = "llama.go sizes prompt-lookup drafts adaptively"
	whyRope      = "llama.go reads rotary scaling from the GGUF metadata"
	whyOffload   = "partial or per-tensor offload is not supported; use --n-gpu-layers 0 for CPU or all for Metal"
	whyOneGPU    = "llama.go uses one GPU"
	whyAdapter   = "control vectors are not supported"
	whySampler   = "this sampler is not available as a server default"
	whyMultimod  = "llama.go does not serve image, audio or video input"
	whyRouter    = "llama.go serves one model per process"
	whyTools     = "built-in tools, MCP and agents are not part of llama.go"
	whyTemplate  = "llama.go renders the GGUF chat template natively"
	whyPreset    = "model presets download fixed checkpoints; pass --hf-repo or --model instead"
	whyCache     = "llama.go reuses cached prompt pages automatically (--cache-prompt)"
	whyBatching  = "llama.go always batches continuously"
	whyAttention = "attention kernels are always fused"
)

func ign(why string, value bool, names ...string) compatFlag {
	return compatFlag{names: names, value: value, action: compatIgnore, reason: why}
}

func rej(why string, value bool, names ...string) compatFlag {
	return compatFlag{names: names, value: value, action: compatReject, reason: why}
}

func def(why string, accept []string, names ...string) compatFlag {
	return compatFlag{names: names, value: true, action: compatDefault, accept: accept, reason: why}
}

// llamaServerCompat lists every llama-server (b13304) option that llama.go
// does not define as its own flag. TestLlamaServerFlagsClassified checks the
// list against testdata/llama-server-b13304-help.txt.
var llamaServerCompat = []compatFlag{
	// Common parameters.
	{names: []string{"usage"}, action: compatReject, reason: "use --help"},
	rej("there is no model cache listing; see --offline and --hf-repo", false, "cache-list", "cl"),
	rej("shell completion is not generated", false, "completion-bash"),
	ign(whyCPU, true, "threads-batch", "tb"),
	ign(whyCPU, true, "cpu-mask", "C"),
	ign(whyCPU, true, "cpu-range", "Cr"),
	ign(whyCPU, true, "cpu-strict"),
	ign(whyCPU, true, "prio"),
	ign(whyCPU, true, "poll"),
	ign(whyCPU, true, "cpu-mask-batch", "Cb"),
	ign(whyCPU, true, "cpu-range-batch", "Crb"),
	ign(whyCPU, true, "cpu-strict-batch"),
	ign(whyCPU, true, "prio-batch"),
	ign(whyCPU, true, "poll-batch"),
	ign(whyCPU, true, "numa"),
	def("llama.go has no context shift, so there are no tokens to keep", []string{"0"}, "keep"),
	ign("llama.go sizes sliding-window caches itself", false, "swa-full"),
	ign(whyAttention, true, "flash-attn", "fa"),
	ign("llama.go reports timings in its responses", false, "perf", "no-perf"),
	ign("escapes only apply to command-line prompts", false, "escape", "e", "no-escape"),
	rej(whyRope, true, "rope-scaling"),
	rej(whyRope, true, "rope-scale"),
	rej(whyRope, true, "rope-freq-base"),
	rej(whyRope, true, "rope-freq-scale"),
	rej(whyRope, true, "yarn-orig-ctx"),
	rej(whyRope, true, "yarn-ext-factor"),
	rej(whyRope, true, "yarn-attn-factor"),
	rej(whyRope, true, "yarn-beta-slow"),
	rej(whyRope, true, "yarn-beta-fast"),
	ign("the KV cache always lives on the device that runs the model", false, "kv-offload", "kvo", "no-kv-offload", "nkvo"),
	ign("llama.go chooses weight layouts itself", false, "repack", "no-repack", "nr"),
	ign("llama.go chooses host buffers itself", false, "no-host"),
	ign("llama.go reads tensors on demand when mapping the checkpoint", true, "lazy-mode", "lzm"),
	rej("RPC offload is not supported", true, "rpc"),
	rej(whyOffload, true, "override-tensor", "ot"),
	rej(whyOffload, false, "cpu-moe", "cmoe"),
	rej(whyOffload, true, "n-cpu-moe", "ncmoe"),
	rej(whyOffload, true, "moe-cache-mib"),
	rej(whyOffload, true, "moe-cache-cpu-share"),
	rej(whyOffload, true, "n-cpu-ffn", "ncffn"),
	ign(whyOneGPU, true, "split-mode", "sm"),
	ign(whyOneGPU, true, "tensor-split", "ts"),
	ign(whyOneGPU, true, "main-gpu", "mg"),
	ign("llama.go validates tensor shapes and offsets when it opens the GGUF", false, "check-tensors"),
	rej("GGUF metadata overrides are not supported", true, "override-kv"),
	ign("llama.go decides operator placement itself", false, "op-offload", "no-op-offload"),
	rej(whyAdapter, true, "control-vector"),
	rej(whyAdapter, true, "control-vector-scaled"),
	rej(whyAdapter, true, "control-vector-layer-range"),
	rej("extra shard paths are not supported; pass the first shard and keep the others beside it", true, "ple", "shard"),
	rej("Docker Hub models are not supported; use --hf-repo", true, "docker-repo", "dr"),
	ign(whyLog, false, "log-disable"),
	ign(whyLog, true, "log-file"),
	ign(whyLog, false, "log-jsonl", "no-log-jsonl"),
	ign(whyLog, true, "log-colors"),
	ign(whyLog, false, "verbose", "v", "log-verbose"),
	ign(whyLog, true, "verbosity", "lv", "log-verbosity"),
	ign(whyLog, false, "log-prefix", "no-log-prefix"),
	ign(whyLog, false, "log-timestamps", "no-log-timestamps"),

	// Sampling.
	def("llama.go applies llama-server's default sampler order", []string{"penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature"}, "samplers"),
	def("llama.go applies llama-server's default sampler order", []string{"edskypmxt"}, "sampling-seq", "sampler-seq"),
	rej(whySampler, true, "adaptive-target"),
	rej(whySampler, true, "adaptive-decay"),
	rej(whySampler, true, "mirostat"),
	rej(whySampler, true, "mirostat-lr"),
	rej(whySampler, true, "mirostat-ent"),
	ign("llama.go samples on the host", false, "backend-sampling", "bs"),

	// Speculative decoding with a separate draft model.
	rej(whyDraft, true, "spec-draft-hf", "hfd", "hfrd", "hf-repo-draft"),
	ign(whyDraftCPU, true, "spec-draft-threads", "td", "threads-draft"),
	ign(whyDraftCPU, true, "spec-draft-threads-batch", "tbd", "threads-batch-draft"),
	ign(whyDraftCPU, true, "spec-draft-cpu-mask", "Cd", "cpu-mask-draft"),
	ign(whyDraftCPU, true, "spec-draft-cpu-range", "Crd", "cpu-range-draft"),
	ign(whyDraftCPU, true, "spec-draft-cpu-strict", "cpu-strict-draft"),
	ign(whyDraftCPU, true, "spec-draft-prio", "prio-draft"),
	ign(whyDraftCPU, true, "spec-draft-poll", "poll-draft"),
	ign(whyDraftCPU, true, "spec-draft-cpu-mask-batch", "Cbd", "cpu-mask-batch-draft"),
	ign(whyDraftCPU, true, "spec-draft-cpu-strict-batch", "cpu-strict-batch-draft"),
	ign(whyDraftCPU, true, "spec-draft-prio-batch", "prio-batch-draft"),
	ign(whyDraftCPU, true, "spec-draft-poll-batch", "poll-batch-draft"),
	rej(whyDraft, true, "spec-draft-override-tensor", "otd", "override-tensor-draft"),
	rej(whyDraft, false, "spec-draft-cpu-moe", "cmoed", "cpu-moe-draft"),
	rej(whyDraft, true, "spec-draft-n-cpu-moe", "spec-draft-ncmoe", "ncmoed", "n-cpu-moe-draft"),
	ign(whyLookup, true, "spec-draft-n-max"),
	ign(whyLookup, true, "spec-draft-n-min"),
	ign(whyLookup, true, "spec-draft-n-ubatch"),
	rej(whyDraft, true, "spec-synth-len"),
	rej(whyDraft, true, "spec-synth-rates"),
	ign(whyLookup, true, "spec-draft-p-split", "draft-p-split"),
	ign(whyLookup, true, "spec-draft-p-min", "draft-p-min"),
	ign("llama.go samples on the host", false, "spec-draft-backend-sampling", "no-spec-draft-backend-sampling"),
	rej(whyDraft, true, "spec-draft-sampling"),
	rej(whyDraft, true, "spec-draft-device", "devd", "device-draft"),
	rej(whyDraft, true, "spec-draft-ngl", "ngld", "gpu-layers-draft", "n-gpu-layers-draft"),
	rej(whyDraft, true, "spec-draft-model", "md", "model-draft"),
	def(whyDraft, []string{"f16"}, "spec-draft-type-k", "ctkd", "cache-type-k-draft"),
	def(whyDraft, []string{"f16"}, "spec-draft-type-v", "ctvd", "cache-type-v-draft"),
	ign(whyLookup, true, "spec-ngram-mod-n-min"),
	ign(whyLookup, true, "spec-ngram-mod-n-max"),
	ign(whyLookup, true, "spec-ngram-mod-n-match"),
	ign(whyLookup, true, "spec-ngram-simple-size-n"),
	ign(whyLookup, true, "spec-ngram-simple-size-m"),
	ign(whyLookup, true, "spec-ngram-simple-min-hits"),
	ign(whyLookup, true, "spec-ngram-map-k-size-n"),
	ign(whyLookup, true, "spec-ngram-map-k-size-m"),
	ign(whyLookup, true, "spec-ngram-map-k-min-hits"),
	ign(whyLookup, true, "spec-ngram-map-k4v-size-n"),
	ign(whyLookup, true, "spec-ngram-map-k4v-size-m"),
	ign(whyLookup, true, "spec-ngram-map-k4v-min-hits"),
	ign(whyLookup, true, "draft", "draft-n", "draft-max"),
	ign(whyLookup, true, "draft-min", "draft-n-min"),
	ign(whyLookup, true, "spec-ngram-size-n"),
	ign(whyLookup, true, "spec-ngram-size-m"),
	ign(whyLookup, true, "spec-ngram-min-hits"),
	ign(whyLookup, true, "lookup-cache-static", "lcs"),
	ign(whyLookup, true, "lookup-cache-dynamic", "lcd"),

	// Server.
	ign(whyCache, true, "ctx-checkpoints", "ctxcp", "swa-checkpoints"),
	ign(whyCache, true, "checkpoint-min-step", "cms"),
	ign(whyCache, true, "cache-ram", "cram"),
	ign(whyCache, false, "cache-idle-slots", "no-cache-idle-slots"),
	ign(whyCache, true, "cache-reuse"),
	ign(whyCache, true, "slot-prompt-similarity", "sps"),
	rej("context shifting is not supported; requests that exceed the context fail", false, "context-shift"),
	ign("llama.go never shifts the context", false, "no-context-shift"),
	ign("reverse prompts only apply to interactive mode; send stop strings per request", true, "reverse-prompt", "r"),
	rej("special tokens are never printed in responses", false, "special", "sp"),
	ign("llama.go warms up while it calibrates", false, "warmup", "no-warmup"),
	rej("the infill endpoint is not served", false, "spm-infill"),
	ign(whyBatching, false, "cont-batching", "cb", "no-cont-batching", "nocb"),
	rej(whyMultimod, true, "mmproj", "mm"),
	rej(whyMultimod, true, "mmproj-url", "mmu"),
	ign(whyMultimod, false, "mmproj-auto", "no-mmproj", "no-mmproj-auto"),
	ign(whyMultimod, false, "mmproj-offload", "no-mmproj-offload"),
	ign(whyMultimod, true, "mmproj-device", "mmdev"),
	ign(whyMultimod, true, "image-min-tokens"),
	ign(whyMultimod, true, "image-max-tokens"),
	ign(whyMultimod, true, "mtmd-batch-max-tokens"),
	ign(whyMultimod, true, "video-fps"),
	ign(whyMultimod, true, "video-timestamp-interval"),
	ign(whyMultimod, true, "video-ffmpeg-dir"),
	ign("tags are informational", true, "tags"),
	ign("llama.go binds its listener itself", false, "reuse-port"),
	ign(whyUI, true, "path"),
	rej("CORS headers are not configurable", true, "cors-origins"),
	rej("CORS headers are not configurable", true, "cors-methods"),
	rej("CORS headers are not configurable", true, "cors-headers"),
	rej("CORS headers are not configurable", false, "cors-credentials", "no-cors-credentials"),
	ign(whyUI, true, "ui-config", "webui-config"),
	ign(whyUI, true, "ui-config-file", "webui-config-file"),
	ign(whyUI, false, "ui-mcp-proxy", "webui-mcp-proxy", "no-ui-mcp-proxy", "no-webui-mcp-proxy"),
	ign(whyUI, false, "ui-mcp-proxy-allow-private-urls"),
	rej(whyTools, true, "tools"),
	rej(whyTools, true, "tools-runtime"),
	rej(whyTools, false, "allow-unauthenticated-tools"),
	rej(whyTools, true, "mcp-servers-config"),
	rej(whyTools, true, "mcp-servers-json"),
	rej(whyTools, false, "agent", "ag", "no-agent", "no-ag"),
	ign(whyUI, false, "ui-agent"),
	ign(whyUI, false, "ui", "webui", "no-ui", "no-webui"),
	rej("peer-to-peer tunnels are not supported", false, "connect"),
	rej("peer-to-peer tunnels are not supported", true, "connect-code"),
	rej("reranking is not served", false, "rerank", "reranking"),
	rej("TLS is not built in; put a reverse proxy in front of llama.go", true, "ssl-key-file"),
	rej("TLS is not built in; put a reverse proxy in front of llama.go", true, "ssl-cert-file"),
	rej("server-wide template arguments are not supported; send chat_template_kwargs per request", true, "chat-template-kwargs"),
	ign("llama.go does not send SSE keep-alive comments", true, "sse-ping-interval"),
	ign(whyCPU, true, "threads-http"),
	rej("global properties cannot be changed at runtime", false, "props"),
	ign("llama.go serves /slots", false, "slots", "no-slots"),
	rej("slot save and restore are not supported", true, "slot-save-path"),
	rej(whyMultimod, true, "media-path"),
	ign(whyMultimod, false, "media-allow-private-urls"),
	rej(whyRouter, true, "models-dir"),
	rej(whyRouter, true, "models-preset"),
	rej(whyRouter, true, "models-max"),
	rej(whyRouter, true, "models-memory-margin"),
	rej("router service sockets require llama-server router mode", true, "service-sock"),
	ign(whyRouter, false, "models-autoload", "no-models-autoload"),
	ign(whyTemplate, false, "jinja", "no-jinja"),
	def("llama.go returns thinking as reasoning_content", []string{"auto", "deepseek"}, "reasoning-format"),
	rej("set reasoning_effort per request", true, "reasoning-effort"),
	def("thinking budgets are not supported", []string{"-1"}, "reasoning-budget"),
	rej("thinking budgets are not supported", true, "reasoning-budget-message"),
	rej(whyTemplate, false, "reasoning-preserve", "no-reasoning-preserve"),
	rej(whyTemplate, true, "chat-template-file"),
	rej(whyTemplate, false, "skip-chat-parsing", "no-skip-chat-parsing"),
	ign("llama.go continues a trailing assistant message", false, "prefill-assistant"),
	rej("llama.go always continues a trailing assistant message", false, "no-prefill-assistant"),
	rej("chat message control-token handling is fixed by the server prompt boundary", false, "chat-input-special", "no-chat-input-special"),
	ign("llama.go keeps the model loaded", true, "sleep-idle-seconds"),
	ign(whyLog, true, "log-prompts-dir"),
	rej("text to speech is not served", true, "tts-lang"),
	rej("text to speech is not served", true, "tts-voice"),
	rej(whyPreset, false, "embd-gemma-default"),
	rej(whyPreset, false, "fim-qwen-1.5b-default"),
	rej(whyPreset, false, "fim-qwen-3b-default"),
	rej(whyPreset, false, "fim-qwen-7b-default"),
	rej(whyPreset, false, "fim-qwen-7b-spec"),
	rej(whyPreset, false, "fim-qwen-14b-spec"),
	rej(whyPreset, false, "fim-qwen-30b-default"),
	rej(whyPreset, false, "gpt-oss-20b-default"),
	rej(whyPreset, false, "gpt-oss-120b-default"),
	rej(whyPreset, false, "vision-gemma-4b-default"),
	rej(whyPreset, false, "vision-gemma-12b-default"),
	rej(whyPreset, false, "spec-default"),
}

// compatState collects what the llama-server options did during parsing.
type compatState struct {
	notes    []string // one line per ignored option, in command-line order
	rejected error
}

// registerCompat defines every llama-server option of llamaServerCompat on
// fs. Options whose canonical name or alias fs already defines are skipped.
func registerCompat(fs *flag.FlagSet, st *compatState) {
	seen := map[string]bool{}
	for _, c := range llamaServerCompat {
		for _, name := range c.names {
			if fs.Lookup(name) != nil {
				continue
			}
			usage := "llama-server compatibility: " + c.reason
			switch c.action {
			case compatIgnore:
				usage = "llama-server compatibility, no effect: " + c.reason
			case compatDefault:
				usage = fmt.Sprintf("llama-server compatibility, only %s: %s", strings.Join(c.accept, " or "), c.reason)
			}
			apply := func(value string) error {
				switch c.action {
				case compatIgnore:
					if !seen[c.names[0]] {
						seen[c.names[0]] = true
						st.notes = append(st.notes, fmt.Sprintf("llama.go: --%s has no effect: %s", name, c.reason))
					}
				case compatDefault:
					if !slices.Contains(c.accept, value) && st.rejected == nil {
						st.rejected = fmt.Errorf("llama.go: --%s %s is not supported (accepted: %s): %s", name, value, strings.Join(c.accept, ", "), c.reason)
					}
				case compatReject:
					if st.rejected == nil {
						st.rejected = fmt.Errorf("llama.go: --%s is not supported: %s", name, c.reason)
					}
				}
				return nil
			}
			if c.value {
				fs.Func(name, usage, apply)
			} else {
				fs.BoolFunc(name, usage, apply)
			}
		}
	}
}

// speculativeFromSpecType maps llama-server's --spec-type list to a
// --speculative mode: none is off, draft-mtp is mtp, and a list of only
// ngram-* types is prompt lookup.
func speculativeFromSpecType(list string) (string, error) {
	types := strings.Split(list, ",")
	switch {
	case len(types) == 1 && types[0] == "none":
		return "off", nil
	case len(types) == 1 && types[0] == "draft-mtp":
		return "mtp", nil
	}
	for _, t := range types {
		if !strings.HasPrefix(t, "ngram-") {
			return "", fmt.Errorf("llama.go: --spec-type %s is not supported: use none, draft-mtp, or ngram-* types; %s", list, whyDraft)
		}
	}
	return "prompt-lookup", nil
}

// kvTypeFromCacheTypes maps llama-server's KV cache types to --kv-type. K and
// V share one cache type in llama.go, so they must agree; an empty value
// follows the other one.
func kvTypeFromCacheTypes(k, v string) (string, error) {
	if k == "" {
		k = v
	}
	if v == "" {
		v = k
	}
	if k != v {
		return "", fmt.Errorf("llama.go: --cache-type-k %s and --cache-type-v %s must match", k, v)
	}
	switch k {
	case "f16":
		return "f16", nil
	case "q8_0":
		return "q8", nil
	}
	return "", fmt.Errorf("llama.go: KV cache type %s is not supported: use f16 or q8_0", k)
}

// parseLogitBias reads llama-server's --logit-bias TOKEN_ID(+|-)BIAS, for
// example 15043+1 or 2-inf.
func parseLogitBias(value string) (int, float32, error) {
	i := strings.IndexAny(value, "+-")
	if i <= 0 {
		return 0, 0, fmt.Errorf("llama.go: --logit-bias %q must be TOKEN_ID+BIAS or TOKEN_ID-BIAS", value)
	}
	id, err := strconv.Atoi(value[:i])
	if err != nil {
		return 0, 0, fmt.Errorf("llama.go: --logit-bias %q: invalid token id", value)
	}
	bias, err := strconv.ParseFloat(value[i+1:], 32)
	if err != nil || math.IsNaN(bias) || value[i+1] == '+' || value[i+1] == '-' {
		return 0, 0, fmt.Errorf("llama.go: --logit-bias %q: invalid bias", value)
	}
	if value[i] == '-' {
		bias = -bias
	}
	if !(bias >= -100 && bias <= 100) && !math.IsInf(bias, -1) {
		return 0, 0, fmt.Errorf("llama.go: --logit-bias %q: bias must be in [-100, 100] or -inf", value)
	}
	return id, float32(bias), nil
}

// unescapeBreaker resolves the escapes llama-server accepts in
// --dry-sequence-breaker.
var unescapeBreaker = strings.NewReplacer(`\n`, "\n", `\t`, "\t", `\r`, "\r", `\"`, `"`, `\'`, "'", `\\`, `\`).Replace

// defaultDRYBreakers are llama-server's sequence breakers when DRY is on and
// no --dry-sequence-breaker is given.
var defaultDRYBreakers = []string{"\n", ":", `"`, "*"}

// generationExtras adds the llama-server DRY, logit-bias and grammar defaults
// to cfg.generation. llama-server reads a DRY window of 0 as "off" while GoAI
// reads it as the whole history, so 0 disables DRY here and -1 maps to 0.
func (cfg *settings) generationExtras(multiplier, base float64, allowed, lastN int, breakers []string,
	bias map[int]float32, grammar, grammarFile, schema, schemaFile string) error {
	if !(multiplier >= 0) || math.IsInf(multiplier, 0) || !(base >= 1) || math.IsInf(base, 0) {
		return fmt.Errorf("llama.go: --dry-multiplier must be finite and nonnegative and --dry-base finite and at least 1")
	}
	if allowed < 1 || lastN < -1 {
		return fmt.Errorf("llama.go: --dry-allowed-length must be positive and --dry-penalty-last-n -1 or more")
	}
	if multiplier > 0 && lastN != 0 {
		if breakers == nil {
			breakers = defaultDRYBreakers
		}
		if slices.Contains(breakers, "none") {
			if len(breakers) != 1 {
				return fmt.Errorf("llama.go: --dry-sequence-breaker none cannot be combined with other breakers")
			}
			breakers = nil
		}
		if slices.Contains(breakers, "") {
			return fmt.Errorf("llama.go: --dry-sequence-breaker must not be empty")
		}
		cfg.generation.SamplerOptions = append(cfg.generation.SamplerOptions, nlp.WithDRY(multiplier),
			nlp.WithDRYBase(base), nlp.WithDRYAllowedLength(allowed), nlp.WithDRYRange(max(lastN, 0)))
		cfg.generation.DRYBreakers = breakers
	}
	if len(bias) != 0 {
		cfg.generation.LogitBias = bias
	}
	sources := 0
	for _, v := range []string{grammar, grammarFile, schema, schemaFile} {
		if v != "" {
			sources++
		}
	}
	if sources > 1 {
		return fmt.Errorf("llama.go: use only one of --grammar, --grammar-file, --json-schema and --json-schema-file")
	}
	read := func(name, path string) (string, error) {
		data, err := os.ReadFile(path)
		if err != nil {
			return "", fmt.Errorf("llama.go: --%s: %w", name, err)
		}
		return string(data), nil
	}
	var err error
	switch {
	case grammarFile != "":
		grammar, err = read("grammar-file", grammarFile)
	case schemaFile != "":
		schema, err = read("json-schema-file", schemaFile)
	}
	if err != nil {
		return err
	}
	if schema != "" {
		if grammar, err = nlp.JSONSchemaToGrammar([]byte(schema)); err != nil {
			return fmt.Errorf("llama.go: --json-schema: %w", err)
		}
	}
	if grammar != "" {
		if _, err := nlp.NewGrammarGuide(grammar, nil); err != nil {
			return fmt.Errorf("llama.go: --grammar: %w", err)
		}
		cfg.generation.Grammar = grammar
	}
	return nil
}

// parseScaledLoRA parses one --lora-scaled item, FNAME:SCALE. The scale
// follows the last colon, so paths may contain colons.
func parseScaledLoRA(item string) (serve.LoRAAdapter, error) {
	i := strings.LastIndexByte(item, ':')
	if i <= 0 {
		return serve.LoRAAdapter{}, fmt.Errorf("LoRA %q is not FNAME:SCALE", item)
	}
	scale, err := strconv.ParseFloat(item[i+1:], 32)
	if err != nil || math.IsNaN(scale) || math.IsInf(scale, 0) {
		return serve.LoRAAdapter{}, fmt.Errorf("LoRA %q has an invalid scale", item)
	}
	return serve.LoRAAdapter{Path: item[:i], Scale: float32(scale)}, nil
}
