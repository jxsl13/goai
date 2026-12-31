package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"math"
	"net"
	"os"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/checkpoint"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/nlp/serve"
)

type settings struct {
	fastCachedAttention bool
	headScreen          bool
	logging             logSettings
	log                 *serverLog
	// slotSavePath is --slot-save-path, the directory for slot files.
	slotSavePath string
	// cacheDisk is --cache-disk: evicted prompt pages are kept there.
	cacheDisk          string
	cacheDiskMaxMiB    int
	cacheRAMMiB        int
	cacheIdleSlots     bool
	keepWarmSeconds    int
	toolPrefill        bool
	cacheDiskMinTokens int
	checkpointMinStep  int
	ctxCheckpoints     int
	slotSimilarity     float64
	// router serves several models through child processes, as
	// llama-server does when started without a model.
	router routerSettings
	// args are the command-line arguments after the program name, and
	// flags the set that parsed them; the router passes them on.
	args                          []string
	flags                         *flag.FlagSet
	draftRaw                      *gguf.RawFileHandle
	modelSource                   checkpoint.Source
	loadMode                      gguf.LoadMode
	ropeFreqBase                  float64 // replaces the GGUF's rope.freq_base when positive
	sslKeyFile, sslCertFile       string  // PEM key and certificate; both set serve HTTPS
	kvOverrides                   []kvOverride
	ropeFreqScale                 float64 // linear RoPE frequency scale; 0 keeps the model's
	ropeScaling                   string  // "none", "linear" or "yarn" replaces the model's scaling type
	yarn                          yarnSettings
	host, apiPrefix, chatTemplate string
	keys                          apiKeys
	// cors is nil unless --cors-origins is given: gollama then sends no
	// CORS headers, so browsers on other origins cannot read replies.
	cors            *serve.CORS
	aliases         []string
	httpTimeout     time.Duration
	ssePingInterval time.Duration
	strictModelName bool
	reusePort       bool
	metrics, warmup bool
	// slotsEndpoint serves GET /slots; propsEndpoint accepts POST /props.
	slotsEndpoint, propsEndpoint              bool
	contextShift                              bool   // --context-shift
	mmproj                                    string // --mmproj, the media projector GGUF
	mmprojOffload                             bool   // run the projector on Metal
	mmprojURL                                 string // --mmproj-url
	mmprojAuto, noMMProj                      bool   // fetch a -hf repo's projector; --no-mmproj
	mediaPath                                 string // --media-path: directory of file:// images
	mediaAllowPrivate                         bool   // --media-allow-private-urls
	port, totalContext, parallel, slotContext int
	batchSize, microBatch, threads            int
	infillBatch                               int  // --batch-size when given, for /infill's prefix and suffix
	spmInfill                                 bool // /infill puts the suffix first
	gpuLayers                                 int
	cpuExpertCount                            int
	cpuExpertLayers                           []int
	cpuFFNCount                               int
	cpuPrefill                                bool
	expertCacheMiB                            int
	cpuFFNLayers                              []int
	tensorOverrides                           expertOverrides
	cpuOnly, autoOffload                      bool
	kvPoolBytes                               int64
	embedding                                 bool
	batchOptions                              []gpu.MetalBatchOption
	batchLayout                               string
	lora                                      []serve.LoRAAdapter // --lora / --lora-scaled, in load order
	control                                   controlVectors      // --control-vector*
	draft                                     draftSettings       // --spec-draft-*
	shards                                    []string            // --shard / --ple, extra model GGUFs
	pooling                                   string
	normalize                                 int
	explicitNormalize                         bool
	unifiedKV, cachePrompt                    bool
	noContinuousBatching                      bool
	speculative                               gpu.SpeculativeMode
	ngram                                     gpu.NgramLookup
	completion                                string // bash completion script for --completion-bash
	version, listDevices, cacheList           bool
	device                                    string
	generation                                serve.GenerationDefaults
	userSet                                   map[string]bool
	planning                                  plannerSettings
	// compatNotes lists the llama-server options that were accepted without
	// effect, printed once at startup.
	compatNotes []string
}

func parseSettings(args []string, output io.Writer, lookupEnv func(string) (string, bool)) (settings, error) {
	var cfg settings
	fs := flag.NewFlagSet("gollama", flag.ContinueOnError)
	fs.SetOutput(output)
	cfg.logging.register(fs)
	var alias string
	var keyLists, keyFiles []string
	var speculative, calibrate, kvType, mlaCache, fit string
	var rerank bool
	var keep int
	var offload string
	var loadMode string
	var reasoning, reasoningFormat, reasoningEffort, templateFile string
	reasoningBudget := -1
	var reasoningBudgetMessage string
	prefillAssistant := true
	var skipChatParsing bool
	var special bool
	reasoningPreserve := true
	var ignoreEOS bool
	var seed int64
	var maxNew, topK int
	var timeoutSeconds, pingSeconds int64
	var temp, topP, minP, repetition, presence, frequency float64
	var typical, topNSigma, xtcProbability, xtcThreshold float64
	var dynaRange, dynaExp float64
	var repeatLastN, mirostat int
	var mirostatEta, mirostatTau float64
	var specType, cacheTypeK, cacheTypeV, draftTypeK, draftTypeV string
	var samplers []nlp.SamplerStage
	var adaptiveTarget, adaptiveDecay float64
	var dryMultiplier, dryBase float64
	var dryAllowed, dryLastN int
	var dryBreakers []string
	var grammar, grammarFile, jsonSchema, jsonSchemaFile string
	logitBias := map[int]float32{}
	var loraWithoutApply bool
	usage := fs.Bool("usage", false, "print usage and exit")
	fs.BoolVar(&cfg.version, "version", false, "show the build revision and Go version")
	fs.BoolVar(&cfg.listDevices, "list-devices", false, "list available offload devices and exit")
	completionBash := fs.Bool("completion-bash", false, "print a bash completion script and exit")
	fs.BoolVar(&cfg.cacheList, "cache-list", false, "list the Hugging Face models in the download cache and exit")
	fs.BoolVar(&cfg.cacheList, "cl", false, "alias for --cache-list")
	fs.StringVar(&cfg.device, "device", "", "offload device ID (see --list-devices)")
	fs.StringVar(&cfg.modelSource.Path, "model", "", "local GGUF file or first shard")
	fs.StringVar(&loadMode, "load-mode", "auto", "checkpoint loading: auto, mmap, or none (buffered)")
	for _, name := range []string{"mmap", "no-mmap"} {
		fs.BoolFunc(name, "deprecated mapping switch, use --load-mode mmap or none", func(value string) error {
			on, err := parseServerBool(value)
			if err != nil {
				return err
			}
			if on == (name == "mmap") {
				loadMode = "mmap"
			} else {
				loadMode = "none"
			}
			return nil
		})
	}
	fs.Float64Var(&cfg.ropeFreqBase, "rope-freq-base", 0, "RoPE base frequency; 0 uses the model's")
	fs.Func("override-kv", "override model metadata: KEY=TYPE:VALUE,... with type int, float, bool or str", func(value string) error {
		overrides, err := parseKVOverrides(value)
		cfg.kvOverrides = append(cfg.kvOverrides, overrides...)
		return err
	})
	fs.Float64Var(&cfg.ropeFreqScale, "rope-freq-scale", 0, "linear RoPE frequency scale, expands context by 1/N; 0 uses the model's")
	var ropeScale float64
	fs.Float64Var(&ropeScale, "rope-scale", 0, "linear RoPE context scaling factor, expands context by N; 0 uses the model's")
	fs.StringVar(&cfg.ropeScaling, "rope-scaling", "", "RoPE scaling method: none, linear or yarn; empty uses the model's")
	fs.IntVar(&cfg.yarn.origCtx, "yarn-orig-ctx", 0, "YaRN: original context size of the model; 0 uses the model's")
	fs.Float64Var(&cfg.yarn.extFactor, "yarn-ext-factor", -1, "YaRN: extrapolation mix factor; only 1 is supported, negative uses the default")
	fs.Float64Var(&cfg.yarn.attnFactor, "yarn-attn-factor", -1, "YaRN: attention magnitude; no effect with YaRN, as in llama-server; negative uses the default")
	fs.Float64Var(&cfg.yarn.betaSlow, "yarn-beta-slow", -1, "YaRN: high correction dim; negative uses the model's")
	fs.Float64Var(&cfg.yarn.betaFast, "yarn-beta-fast", -1, "YaRN: low correction dim; negative uses the model's")
	fs.StringVar(&cfg.modelSource.URL, "model-url", "", "HTTP(S) URL to a GGUF model")
	fs.StringVar(&cfg.modelSource.Repo, "hf-repo", "", "Hugging Face GGUF repo as owner/repository[:quant]")
	fs.StringVar(&cfg.modelSource.File, "hf-file", "", "explicit GGUF file inside the Hugging Face repo")
	fs.StringVar(&cfg.modelSource.Docker, "docker-repo", "", "Docker Hub model as [namespace/]model[:tag]; the namespace defaults to ai/ and the tag to latest")
	fs.StringVar(&cfg.modelSource.Token, "hf-token", "", "Hugging Face bearer token")
	fs.BoolVar(&cfg.modelSource.Offline, "offline", false, "load local or cached models without network access")
	fs.StringVar(&alias, "alias", "", "comma-separated model names for the API")
	fs.BoolVar(&cfg.strictModelName, "strict-model-name", false, "require the served model name or an alias in requests")
	fs.BoolVar(&cfg.metrics, "metrics", false, "enable the Prometheus metrics endpoint")
	fs.StringVar(&cfg.host, "host", "127.0.0.1", "listen IP, hostname, or Unix .sock path")
	fs.IntVar(&cfg.port, "port", 9931, "TCP listen port")
	fs.BoolVar(&cfg.reusePort, "reuse-port", false, "allow multiple servers to bind the same TCP port")
	fs.Int64Var(&pingSeconds, "sse-ping-interval", 30, "idle seconds between SSE keepalives, -1 to disable")
	fs.Int64Var(&timeoutSeconds, "timeout", 3600, "longest single HTTP read or write in seconds, 0 to disable")
	fs.IntVar(&cfg.totalContext, "ctx-size", 0, "total context tokens across parallel generation slots, 0 to plan from the model and available memory")
	fs.IntVar(&cfg.parallel, "parallel", -1, "number of server slots, -1 for adaptive admission")
	fs.IntVar(&cfg.threads, "threads", -1, "CPU worker limit for Go operations, -1 to keep the Go runtime setting")
	fs.BoolVar(&cfg.embedding, "embedding", false, "serve sentence embeddings for this GGUF")
	fs.StringVar(&cfg.pooling, "pooling", "", "embedding pooling: mean, cls, last, rank, or checkpoint default")
	fs.BoolVar(&rerank, "rerank", false, "serve /rerank with a reranking GGUF (implies --embedding --pooling rank)")
	fs.IntVar(&cfg.normalize, "embd-normalize", 2, "embedding normalization: -1 none, 0 max absolute, 1 L1, 2 L2, or higher p-norm")
	fs.IntVar(&cfg.batchSize, "batch-size", 512, "maximum token rows per scheduler iteration")
	fs.BoolVar(&cfg.spmInfill, "spm-infill", false, "use the suffix/prefix/middle order for /infill instead of prefix/suffix/middle")
	fs.IntVar(&cfg.microBatch, "ubatch-size", 0, "maximum prompt chunk in tokens, 0 to choose automatically")
	fs.BoolVar(&cfg.unifiedKV, "kv-unified", false, "share one paged KV pool across generation slots")
	fs.BoolVar(&cfg.contextShift, "context-shift", false, "drop old tokens when a request fills its context instead of ending it")
	fs.BoolFunc("no-context-shift", "end a request when it fills its context (the default)", func(value string) error {
		disabled, err := strconv.ParseBool(value)
		if err == nil {
			cfg.contextShift = !disabled
		}
		return err
	})
	fs.IntVar(&keep, "keep", 0, "prompt tokens after BOS a context shift keeps (-1 = all)")
	fs.StringVar(&cfg.mediaPath, "media-path", "", "directory for file:// image URLs with relative paths")
	fs.BoolVar(&cfg.mediaAllowPrivate, "media-allow-private-urls", false, "allow http(s) image URLs that point to local or private addresses")
	fs.StringVar(&cfg.mmproj, "mmproj", "", "projector GGUF for a chat image or a Qwen3-ASR recording")
	fs.BoolFunc("no-mmproj", "load no media projector", func(value string) error {
		disabled, err := strconv.ParseBool(value)
		if err == nil && disabled {
			cfg.mmproj, cfg.mmprojURL, cfg.noMMProj = "", "", true
		}
		return err
	})
	fs.StringVar(&cfg.mmprojURL, "mmproj-url", "", "HTTP(S) URL of a media projector GGUF, downloaded into the model cache")
	fs.BoolVar(&cfg.mmprojAuto, "mmproj-auto", true, "discover a supported repository projector or a matching local Qwen3-ASR projector")
	fs.BoolFunc("no-mmproj-auto", "disable automatic projector selection", func(value string) error {
		disabled, err := strconv.ParseBool(value)
		if err == nil {
			cfg.mmprojAuto = !disabled
		}
		return err
	})
	fs.BoolVar(&cfg.mmprojOffload, "mmproj-offload", true, "run the media projector on Metal")
	fs.BoolFunc("no-mmproj-offload", "run the media projector on the CPU", func(value string) error {
		disabled, err := strconv.ParseBool(value)
		if err == nil {
			cfg.mmprojOffload = !disabled
		}
		return err
	})
	fs.BoolVar(&cfg.slotsEndpoint, "slots", true, "serve the slot monitoring endpoint GET /slots")
	fs.StringVar(&cfg.slotSavePath, "slot-save-path", "", "directory for POST /slots/{id}?action=save and restore files")
	fs.IntVar(&cfg.cacheRAMMiB, "cache-ram", 8192, "idle Metal prompt cache in MiB, 0 retains only slot KV, -1 sets no additional limit")
	fs.BoolVar(&cfg.toolPrefill, "tool-prefill", true, "while a client runs a tool, evaluate the part of its next prompt that is already known; other requests come first, and it pauses on battery power")
	fs.IntVar(&cfg.keepWarmSeconds, "keep-warm", 300, "seconds after the last request during which the idle GPU keeps the model mapped, so the next request starts at once; 0 disables, and it stops on battery power, in low power mode and under memory pressure")
	fs.BoolVar(&cfg.cacheIdleSlots, "cache-idle-slots", true, "apply the unified prompt cache budget to unselected slots on admission")
	fs.BoolFunc("no-cache-idle-slots", "keep idle slots available until the KV pool needs their pages", func(value string) error {
		disabled, err := strconv.ParseBool(value)
		if err == nil {
			cfg.cacheIdleSlots = !disabled
		}
		return err
	})
	fs.StringVar(&cfg.cacheDisk, "cache-disk", "", "directory for prompt KV pages evicted from Metal, loaded back by later prompts and after a restart")
	fs.IntVar(&cfg.cacheDiskMaxMiB, "cache-disk-max-size", -1, "most MiB in --cache-disk, oldest files removed first; -1 for no limit")
	fs.IntVar(&cfg.cacheDiskMinTokens, "cache-disk-min-tokens", 1024, "minimum prompt tokens to store or reuse on disk")
	fs.StringVar(&cfg.router.dir, "models-dir", "", "router: directory of GGUF models to serve, as llama-server")
	fs.StringVar(&cfg.router.presetFile, "models-preset", "", "router: INI file of model presets, as llama-server")
	fs.IntVar(&cfg.router.max, "models-max", 4, "router: most models loaded at once, 0 for no limit")
	fs.IntVar(&cfg.router.marginMiB, "models-memory-margin", 0, "router: MiB of memory to keep free, unloading idle models until a new one fits; 0 disables")
	fs.BoolVar(&cfg.router.autoload, "models-autoload", true, "router: load a requested model that is not loaded")
	fs.BoolFunc("no-models-autoload", "router: answer requests for unloaded models with an error", func(value string) error {
		on, err := strconv.ParseBool(value)
		cfg.router.autoload = !on
		return err
	})
	fs.BoolFunc("no-slots", "disable GET /slots", func(value string) error {
		disabled, err := strconv.ParseBool(value)
		if err == nil {
			cfg.slotsEndpoint = !disabled
		}
		return err
	})
	fs.BoolVar(&cfg.propsEndpoint, "props", false, "accept POST /props, as llama-server does; no property can be changed yet")
	fs.BoolVar(&cfg.headScreen, "head-screen", true, "find greedy tokens with a copy of the high bits of a Q6_K output head on Metal, if memory allows")
	fs.BoolVar(&cfg.fastCachedAttention, "fast-cached-attention", false, "allow alternative Metal F16 cached-attention reductions that can change logits")
	fs.BoolVar(&cfg.warmup, "warmup", true, "run one model step before accepting requests")
	fs.BoolFunc("no-warmup", "skip the serving model warmup", func(value string) error {
		disabled, err := strconv.ParseBool(value)
		if err == nil {
			cfg.warmup = !disabled
		}
		return err
	})
	fs.Float64Var(&cfg.slotSimilarity, "slot-prompt-similarity", 0.1, "prefer idle slots matching more than this fraction of the prompt, 0 selects by recency")
	fs.IntVar(&cfg.ctxCheckpoints, "ctx-checkpoints", 32, "maximum saved recurrent prompt checkpoints per slot, 0 to disable")
	fs.IntVar(&cfg.checkpointMinStep, "checkpoint-min-step", 512, "minimum tokens between periodic recurrent checkpoints, 0 to allow every full page")
	fs.BoolFunc("cont-batching", "process incoming prompts during generation (default enabled)", func(value string) error {
		enabled, err := parseServerBool(value)
		if err == nil {
			cfg.noContinuousBatching = !enabled
		}
		return err
	})
	fs.BoolVar(&cfg.noContinuousBatching, "no-cont-batching", false, "defer prompts while generated tokens are ready to decode")
	fs.BoolVar(&cfg.cachePrompt, "cache-prompt", true, "reuse matching prompt prefixes by default")
	fs.BoolFunc("no-cache-prompt", "evaluate prompts from scratch by default", func(value string) error {
		disabled, err := strconv.ParseBool(value)
		if err == nil {
			cfg.cachePrompt = !disabled
		}
		return err
	})
	fs.BoolVar(&prefillAssistant, "prefill-assistant", true, "continue a final assistant message instead of opening a new turn")
	fs.BoolFunc("no-prefill-assistant", "render a final assistant message as a complete turn", func(value string) error {
		disabled, err := strconv.ParseBool(value)
		if err == nil {
			prefillAssistant = !disabled
		}
		return err
	})
	fs.BoolVar(&skipChatParsing, "skip-chat-parsing", false, "return everything the model writes, including reasoning and tool calls, as content")
	fs.BoolFunc("no-skip-chat-parsing", "parse reasoning and tool calls out of the reply", func(value string) error {
		disabled, err := strconv.ParseBool(value)
		if err == nil {
			skipChatParsing = !disabled
		}
		return err
	})
	fs.BoolVar(&reasoningPreserve, "reasoning-preserve", true, "keep assistant reasoning from earlier turns in the prompt, for templates that can drop it")
	fs.BoolFunc("no-reasoning-preserve", "drop assistant reasoning before the last user message, for templates that support it", func(value string) error {
		disabled, err := strconv.ParseBool(value)
		if err == nil {
			reasoningPreserve = !disabled
		}
		return err
	})
	fs.BoolVar(&special, "special", false, "print control tokens in replies")
	fs.BoolFunc("no-kv-unified", "give each generation slot its own KV cache", func(value string) error {
		disabled, err := strconv.ParseBool(value)
		if err == nil {
			cfg.unifiedKV = !disabled
		}
		return err
	})
	fs.IntVar(&cfg.slotContext, "kv-unified-per-slot", 0, "maximum context tokens per generation slot")
	var corsOrigins, corsMethods, corsHeaders string
	corsCredentials := true
	fs.StringVar(&corsOrigins, "cors-origins", "", "comma-separated origins allowed to read replies; * for any, localhost for same-origin only; unset sends no CORS headers")
	fs.StringVar(&corsMethods, "cors-methods", serve.DefaultCORSMethods, "Access-Control-Allow-Methods for --cors-origins")
	fs.StringVar(&corsHeaders, "cors-headers", serve.DefaultCORSHeaders, "Access-Control-Allow-Headers for --cors-origins")
	fs.BoolVar(&corsCredentials, "cors-credentials", true, "allow credentialed cross-origin requests with --cors-origins")
	fs.BoolFunc("no-cors-credentials", "disallow credentialed cross-origin requests", func(value string) error {
		disabled, err := strconv.ParseBool(value)
		if err == nil {
			corsCredentials = !disabled
		}
		return err
	})
	fs.Int64Var(&cfg.kvPoolBytes, "kv-pool-bytes", 0, "paged Metal KV byte budget")
	var cpuMoE bool
	fs.BoolVar(&cpuMoE, "cpu-moe", false, "run all Qwen3.5 MoE routed experts on the CPU")
	fs.Func("override-tensor", "place Qwen MoE expert groups by tensor pattern (PATTERN=CPU,...)", cfg.tensorOverrides.add)
	fs.IntVar(&cfg.cpuExpertCount, "n-cpu-moe", 0, "run routed experts in the first N Qwen3.5 MoE layers on the CPU")
	fs.BoolVar(&cfg.cpuPrefill, "cpu-prefill", false, "let the CPU compute a quarter of the dense FFN gate and up projections of long prompt batches next to Metal (M2 Pro, Q4_K weights)")
	fs.IntVar(&cfg.cpuFFNCount, "n-cpu-ffn", 0, "keep the dense FFN weights of the first N layers on the CPU (dense models; for MoE experts use --n-cpu-moe)")
	fs.IntVar(&cfg.expertCacheMiB, "moe-cache-mib", 0, "memory in MiB for the routed experts of a Qwen3.5 MoE model, the others are read from the GGUF when needed; 0 disables this, unset uses it only if the model does not fit")
	fs.StringVar(&offload, "n-gpu-layers", "auto", "Metal offload: auto, all, 0 for CPU generation, or a full-offload layer count")
	fs.StringVar(&speculative, "speculative", "auto", "speculative decoding: auto, off, prompt-lookup, mtp, or draft")
	fs.StringVar(&calibrate, "calibrate", "auto", "Metal calibration: auto, off, force, or only")
	fs.DurationVar(&cfg.planning.calibrateBudget, "calibrate-budget", 20*time.Second, "time budget for startup calibration")
	fs.StringVar(&cfg.planning.profile, "profile", "balanced", "Metal planner profile: balanced, latency, first-response, or throughput")
	fs.Float64Var(&cfg.planning.minStreamTPS, "min-stream-tps", 10, "minimum decode tokens per second for an admitted stream")
	fs.StringVar(&mlaCache, "mla-cache", "compact", "DeepSeek-V2 Metal KV layout: compact or reconstructed (contiguous F16 per head)")
	fs.StringVar(&kvType, "kv-type", "f16", "Metal attention cache: f16, q8, or q8q4 (Q8 keys, four-bit values)")
	fs.StringVar(&fit, "fit", "on", "fit automatic Metal allocations to available memory: on or off")
	fs.Int64Var(&cfg.planning.fitMarginMiB, "fit-target", 0, "unused host and Metal working-set margin in MiB")
	fs.IntVar(&cfg.planning.fitContext, "fit-ctx", 0, "minimum context tokens for automatic Metal fitting")
	fs.StringVar(&cfg.chatTemplate, "chat-template", "", "chat template family or Jinja source to detect one from; default: detect from GGUF")
	fs.StringVar(&templateFile, "chat-template-file", "", "Jinja chat template file to detect the chat template family from")
	fs.StringVar(&cfg.apiPrefix, "api-prefix", "", "URL prefix for HTTP routes")
	fs.Func("api-key", "comma-separated bearer tokens for API routes", func(value string) error {
		keyLists = append(keyLists, value)
		return nil
	})
	fs.StringVar(&cfg.sslKeyFile, "ssl-key-file", "", "PEM-encoded TLS private key; serve HTTPS together with --ssl-cert-file")
	fs.StringVar(&cfg.sslCertFile, "ssl-cert-file", "", "PEM-encoded TLS certificate; serve HTTPS together with --ssl-key-file")
	fs.Func("api-key-file", "file with one bearer token per line; # starts a comment", func(value string) error {
		keyFiles = append(keyFiles, value)
		return nil
	})

	fs.StringVar(&reasoning, "reasoning", "auto", "default thinking mode: on, off, or auto (enable when the template supports it)")
	fs.IntVar(&reasoningBudget, "reasoning-budget", -1, "token budget for thinking: -1 for unrestricted, 0 to end it at once")
	fs.StringVar(&reasoningBudgetMessage, "reasoning-budget-message", "", "message written before the end of a thinking block whose budget is spent")
	fs.StringVar(&reasoningEffort, "reasoning-effort", "default", "reasoning effort level given to the chat template, such as low or xhigh; default keeps the template default")
	fs.StringVar(&reasoningFormat, "reasoning-format", "auto", "how chat replies return thinking: none leaves it in content; auto, deepseek or deepseek-legacy move it to reasoning_content")
	var templateKwargs string
	fs.StringVar(&templateKwargs, "chat-template-kwargs", "", `default chat template arguments as a JSON object; only {"enable_thinking": bool} is supported`)
	fs.IntVar(&maxNew, "n-predict", -1, "default output token budget, -1 to use the remaining context")
	fs.BoolVar(&ignoreEOS, "ignore-eos", false, "mask end-of-generation tokens by default")
	fs.Int64Var(&seed, "seed", -1, "default sampling seed, -1 to use a random seed")
	fs.Float64Var(&temp, "temp", 0.8, "default sampling temperature, 0 for greedy")
	fs.IntVar(&mirostat, "mirostat", 0, "Mirostat sampling mode: 0 off, 1 Zipf top-k, 2 surprise cutoff")
	fs.Float64Var(&mirostatEta, "mirostat-lr", 0.1, "Mirostat learning rate (eta)")
	fs.Float64Var(&mirostatTau, "mirostat-ent", 5, "Mirostat target surprise in bits (tau)")
	fs.IntVar(&topK, "top-k", 40, "default top-k sample size, 0 to disable")
	fs.Float64Var(&topP, "top-p", 0.95, "default top-p threshold, 1 to disable")
	fs.Float64Var(&minP, "min-p", 0.05, "default min-p threshold, 0 to disable")
	fs.Float64Var(&repetition, "repeat-penalty", 1, "default repetition penalty, 1 to disable")
	fs.Float64Var(&presence, "presence-penalty", 0, "default presence penalty")
	fs.Float64Var(&frequency, "frequency-penalty", 0, "default frequency penalty")
	fs.IntVar(&repeatLastN, "repeat-last-n", 64, "history tokens for repetition, presence and frequency penalties, 0 to disable")
	fs.Float64Var(&typical, "typical", 1, "default locally typical sampling threshold, 1 to disable")
	fs.Float64Var(&dynaRange, "dynatemp-range", 0, "default dynamic temperature range around --temp, 0 to disable")
	fs.Float64Var(&dynaExp, "dynatemp-exp", 1, "default dynamic temperature exponent")
	fs.Float64Var(&topNSigma, "top-n-sigma", -1, "default top-n-sigma threshold, -1 to disable")
	fs.Float64Var(&xtcProbability, "xtc-probability", 0, "default XTC probability, 0 to disable")
	fs.Float64Var(&xtcThreshold, "xtc-threshold", 0.1, "default XTC threshold, above 0.5 disables XTC")
	for _, name := range []string{"samplers", "sampler-seq"} {
		usage := "samplers in the order they run, one letter each, such as edskypmxt"
		if name == "samplers" {
			usage = "samplers in the order they run, separated by ';', such as top_k;top_p;temperature"
		}
		fs.Func(name, usage, func(v string) error {
			var err error
			if name != "samplers" {
				samplers, err = nlp.ParseSamplerSequence(v)
			} else if samplers = []nlp.SamplerStage{}; v != "" {
				samplers, err = nlp.ParseSamplerStages(strings.Split(v, ";")...)
			}
			return err
		})
	}
	fs.Float64Var(&adaptiveTarget, "adaptive-target", -1, "default target probability of adaptive_p in --samplers, negative to disable")
	fs.Float64Var(&adaptiveDecay, "adaptive-decay", 0.9, "default decay of adaptive_p, from 0 to 0.99")
	fs.Float64Var(&dryMultiplier, "dry-multiplier", 0, "default DRY multiplier, 0 to disable")
	fs.Float64Var(&dryBase, "dry-base", 1.75, "default DRY base, at least 1")
	fs.IntVar(&dryAllowed, "dry-allowed-length", 2, "default longest repetition DRY leaves alone")
	fs.IntVar(&dryLastN, "dry-penalty-last-n", 64, "history tokens DRY scans, -1 for the whole context, 0 to disable")
	fs.Func("dry-sequence-breaker", "add a DRY sequence breaker, replacing the defaults; none for no breakers", func(v string) error {
		dryBreakers = append(dryBreakers, unescapeBreaker(v))
		return nil
	})
	fs.Func("logit-bias", "default bias TOKEN_ID+BIAS or TOKEN_ID-BIAS; repeatable", func(v string) error {
		id, bias, err := parseLogitBias(v)
		if err == nil {
			logitBias[id] = bias
		}
		return err
	})
	fs.Func("shard", "extra GGUF shards for the model, comma-separated or repeated; they may live in any directory", func(v string) error {
		for path := range strings.SplitSeq(v, ",") {
			if path == "" {
				return fmt.Errorf("empty shard path")
			}
			cfg.shards = append(cfg.shards, path)
		}
		return nil
	})
	fs.Func("lora", "LoRA adapter GGUF at scale 1; comma-separated or repeated for several", func(v string) error {
		for path := range strings.SplitSeq(v, ",") {
			if path == "" {
				return fmt.Errorf("empty LoRA path")
			}
			cfg.lora = append(cfg.lora, serve.LoRAAdapter{Path: path, Scale: 1})
		}
		return nil
	})
	fs.Func("lora-modules", "register a LoRA GGUF as NAME=FILE for selection by model name (repeatable)", func(v string) error {
		name, path, ok := strings.Cut(v, "=")
		if !ok || strings.TrimSpace(name) == "" || strings.TrimSpace(name) != name || strings.TrimSpace(path) == "" {
			return fmt.Errorf("expected LoRA NAME=FILE")
		}
		cfg.lora = append(cfg.lora, serve.LoRAAdapter{Name: name, Path: path})
		return nil
	})
	fs.Func("lora-scaled", "LoRA adapters as FNAME:SCALE, comma-separated or repeated", func(v string) error {
		for item := range strings.SplitSeq(v, ",") {
			a, err := parseScaledLoRA(item)
			if err != nil {
				return err
			}
			cfg.lora = append(cfg.lora, a)
		}
		return nil
	})
	fs.Func("control-vector", "control vector GGUF at scale 1; comma-separated or repeated for several", func(v string) error {
		for path := range strings.SplitSeq(v, ",") {
			if path == "" {
				return fmt.Errorf("empty control vector path")
			}
			cfg.control.files = append(cfg.control.files, serveScaledFile{path, 1})
		}
		return nil
	})
	fs.Func("control-vector-scaled", "control vectors as FNAME:SCALE, comma-separated or repeated", func(v string) error {
		for item := range strings.SplitSeq(v, ",") {
			a, err := parseScaledLoRA(item)
			if err != nil {
				return fmt.Errorf("control vector %q is not FNAME:SCALE", item)
			}
			cfg.control.files = append(cfg.control.files, serveScaledFile{a.Path, a.Scale})
		}
		return nil
	})
	fs.Func("control-vector-layer-range", "steer layers START through END, inclusive (two values, as in llama-server)", cfg.control.setRange)
	fs.BoolVar(&loraWithoutApply, "lora-init-without-apply", false, "load LoRA adapters at scale 0; set scales with POST /lora-adapters")
	fs.StringVar(&grammar, "grammar", "", "default GBNF grammar for requests without response_format")
	fs.StringVar(&grammarFile, "grammar-file", "", "file with the default GBNF grammar")
	fs.StringVar(&jsonSchema, "json-schema", "", "default JSON schema for requests without response_format")
	fs.StringVar(&jsonSchemaFile, "json-schema-file", "", "file with the default JSON schema")
	fs.StringVar(&specType, "spec-type", "", "llama-server speculative types: none, draft-simple, draft-mtp, or ngram-* (sets --speculative)")
	mod := gpu.NgramLookup{Mode: gpu.NgramMod}
	fs.IntVar(&mod.Size, "spec-ngram-mod-n-match", 24, "ngram-mod suffix length (1–1024)")
	fs.IntVar(&mod.MinDraft, "spec-ngram-mod-n-min", 48, "minimum ngram-mod chain length (0–1024)")
	fs.IntVar(&mod.Draft, "spec-ngram-mod-n-max", 64, "maximum ngram-mod chain length (0–1024)")
	ngramOptions := []struct {
		name   string
		lookup gpu.NgramLookup
	}{
		{"ngram-simple", gpu.NgramLookup{Mode: gpu.NgramSimple}},
		{"ngram-map-k", gpu.NgramLookup{Mode: gpu.NgramMapK}},
		{"ngram-map-k4v", gpu.NgramLookup{Mode: gpu.NgramMapK4V}},
	}
	for i := range ngramOptions {
		option := &ngramOptions[i]
		prefix := "spec-" + option.name
		fs.IntVar(&option.lookup.Size, prefix+"-size-n", 12, option.name+" suffix length in tokens (1–1024)")
		fs.IntVar(&option.lookup.Draft, prefix+"-size-m", 48, option.name+" draft length (1–1024), subject to the verification budget")
		fs.IntVar(&option.lookup.MinHits, prefix+"-min-hits", 1, "minimum earlier matches for "+option.name)
	}
	fs.StringVar(&cfg.draft.path, "spec-draft-model", "", "draft model GGUF for --spec-type draft-simple (--speculative draft)")
	fs.StringVar(&cfg.draft.repo, "spec-draft-hf", "", "Hugging Face draft model as owner/repository[:quant], downloaded like --hf-repo")
	fs.IntVar(&cfg.draft.microBatch, "spec-draft-n-ubatch", 0, "maximum draft prefill rows, 0 to inherit the target microbatch")
	fs.StringVar(&draftTypeK, "spec-draft-type-k", "", "separate draft K cache type: f16 or q8_0")
	fs.StringVar(&draftTypeV, "spec-draft-type-v", "", "separate draft V cache type: f16 or q8_0")
	fs.IntVar(&cfg.draft.max, "spec-draft-n-max", 3, "most tokens to draft per step with --spec-draft-model")
	fs.IntVar(&cfg.draft.min, "spec-draft-n-min", 0, "drop drafts shorter than this many tokens")
	fs.Float64Var(&cfg.draft.pMin, "spec-draft-p-min", 0, "end a draft at a token less likely than this among the draft model's top 10")
	fs.StringVar(&cfg.draft.layers, "spec-draft-ngl", "auto", "draft model layers on Metal: auto, all, or a full-offload layer count")
	fs.StringVar(&cfg.draft.device, "spec-draft-device", "", "draft model device: "+metalDeviceID+" (see --list-devices)")
	fs.StringVar(&cacheTypeK, "cache-type-k", "", "llama-server KV type for K: f16 or q8_0 (sets --kv-type)")
	fs.StringVar(&cacheTypeV, "cache-type-v", "", "llama-server KV type for V: f16, q8_0, or q4_0 with q8_0 for K (sets --kv-type)")

	for _, option := range settingOptions {
		for _, alias := range option.aliases {
			fs.Var(fs.Lookup(option.name).Value, alias, "alias for --"+option.name)
		}
	}
	var compat compatState
	registerPresets(fs)
	registerCompat(fs, &compat)
	if err := fs.Parse(joinLayerRange(args)); err != nil {
		return cfg, err
	}
	if *usage {
		fs.Usage()
		return cfg, flag.ErrHelp
	}
	if *completionBash {
		cfg.completion = bashCompletion(fs)
		return cfg, nil
	}
	if compat.rejected != nil {
		return cfg, compat.rejected
	}
	cfg.compatNotes = compat.notes
	if fs.NArg() != 0 {
		return cfg, fmt.Errorf("gollama: unexpected argument %q", fs.Arg(0))
	}
	if cfg.version || cfg.listDevices {
		return cfg, nil
	}
	if cfg.cacheList {
		cfg.modelSource.Cache, _ = lookupEnv("LLAMA_CACHE")
		return cfg, nil
	}
	provided := make(map[string]bool)
	markProvided := func(name string) {
		provided[name] = true
		// A negated boolean overrides its positive option's environment
		// value. The host-buffer switch --no-host leaves --host alone.
		positive, ok := strings.CutPrefix(name, "no-")
		if !ok {
			return
		}
		f := fs.Lookup(positive)
		if f == nil {
			return
		}
		if b, ok := f.Value.(interface{ IsBoolFlag() bool }); ok && b.IsBoolFlag() {
			provided[positive] = true
		}
	}
	fs.Visit(func(f *flag.Flag) { markProvided(f.Name) })
	for _, option := range settingOptions {
		if slices.ContainsFunc(option.aliases, func(a string) bool { return provided[a] }) {
			markProvided(option.name)
		}
	}
	// The legacy mapping switches set the same mode as -lm. Any command
	// line spelling wins over both environment variables.
	if provided["mmap"] {
		provided["load-mode"] = true
	}
	for _, option := range settingOptions {
		if option.env == "" || provided[option.name] {
			continue
		}
		if value, ok := lookupEnv(option.env); ok {
			if err := fs.Set(option.name, value); err != nil {
				return cfg, fmt.Errorf("gollama: invalid %s: %w", option.env, err)
			}
			provided[option.name] = true
		}
	}
	if !provided["load-mode"] {
		if value, ok := lookupEnv("LLAMA_ARG_MMAP"); ok {
			if err := fs.Set("mmap", value); err != nil {
				return cfg, fmt.Errorf("gollama: invalid LLAMA_ARG_MMAP: %w", err)
			}
			provided["load-mode"] = true
		}
	}
	// Validate the rounded value the GGUF loaders will actually receive.
	if base := float32(cfg.ropeFreqBase); cfg.ropeFreqBase != 0 && !(base > 1 && base <= math.MaxFloat32) {
		return cfg, fmt.Errorf("gollama: --rope-freq-base must be finite and greater than 1 as float32, or 0 for the model's")
	}
	if err := cfg.ropeScaleSettings(ropeScale, provided["rope-scale"], provided["rope-freq-scale"]); err != nil {
		return cfg, err
	}
	if err := cfg.yarn.validate(); err != nil {
		return cfg, err
	}
	if timeoutSeconds < 0 || timeoutSeconds > int64(math.MaxInt64)/int64(time.Second) {
		return cfg, fmt.Errorf("gollama: --timeout must be a nonnegative duration in seconds")
	}
	cfg.httpTimeout = time.Duration(timeoutSeconds) * time.Second
	if pingSeconds < math.MinInt32 || pingSeconds > math.MaxInt32 {
		return cfg, fmt.Errorf("gollama: --sse-ping-interval must fit in a signed 32-bit integer")
	}
	if pingSeconds > 0 {
		cfg.ssePingInterval = time.Duration(pingSeconds) * time.Second
	}
	if cfg.device != "" && cfg.device != metalDeviceID && cfg.device != "none" {
		return cfg, fmt.Errorf("gollama: unsupported offload device %q; see --list-devices", cfg.device)
	}
	if cfg.threads < -1 || cfg.threads == 0 || cfg.threads > math.MaxInt32 {
		return cfg, fmt.Errorf("gollama: --threads must be -1 or between 1 and %d", math.MaxInt32)
	}
	if maxNew < -1 || maxNew == 0 {
		return cfg, fmt.Errorf("gollama: --n-predict must be positive or -1")
	}
	if seed < -1 || topK < 0 {
		return cfg, fmt.Errorf("gollama: --seed must be at least -1 and --top-k must be nonnegative")
	}
	if mirostat < 0 || mirostat > 2 {
		return cfg, fmt.Errorf("gollama: --mirostat must be 0, 1 or 2")
	}
	for _, value := range []struct {
		name      string
		v, lo, hi float64
	}{
		{"temp", temp, 0, 2}, {"top-p", topP, 0, 1}, {"min-p", minP, 0, 1},
		{"mirostat-lr", mirostatEta, 0, math.MaxFloat32}, {"mirostat-ent", mirostatTau, 0, math.MaxFloat32},
		{"repeat-penalty", repetition, 0, math.MaxFloat64},
		{"presence-penalty", presence, -2, 2}, {"frequency-penalty", frequency, -2, 2},
		{"typical", typical, 0, 1}, {"xtc-probability", xtcProbability, 0, 1}, {"xtc-threshold", xtcThreshold, 0, 1},
		{"adaptive-target", adaptiveTarget, -math.MaxFloat64, 1}, {"adaptive-decay", adaptiveDecay, 0, 0.99},
		{"top-n-sigma", topNSigma, -math.MaxFloat64, math.MaxFloat64},
		{"dynatemp-range", dynaRange, 0, math.MaxFloat64}, {"dynatemp-exp", dynaExp, math.SmallestNonzeroFloat64, math.MaxFloat64},
	} {
		if !(value.v >= value.lo && value.v <= value.hi) {
			return cfg, fmt.Errorf("gollama: --%s must be in [%g,%g]", value.name, value.lo, value.hi)
		}
	}
	cfg.generation = serve.GenerationDefaults{
		RepeatLastN: &repeatLastN,
		IgnoreEOS:   ignoreEOS,
		MaxTokens:   maxNew,
		Mirostat:    mirostat,
		MirostatEta: new(mirostatEta),
		MirostatTau: new(mirostatTau),
		SamplerOptions: []nlp.SamplerOption{
			nlp.WithTemperature(temp), nlp.WithTopK(topK), nlp.WithTopP(topP), nlp.WithMinP(minP),
			nlp.WithRepeatPenalty(repetition), nlp.WithPresencePenalty(presence), nlp.WithFrequencyPenalty(frequency),
			nlp.WithTypical(typical), nlp.WithTopNSigma(topNSigma),
			nlp.WithXTC(xtcProbability), nlp.WithXTCThreshold(xtcThreshold),
			// llama-server's chain filters first and applies the temperature last.
			nlp.WithTemperatureLast(), nlp.WithDynamicTemperature(dynaRange, dynaExp),
		},
	}
	cfg.generation.Samplers = samplers
	cfg.generation.AdaptiveTarget, cfg.generation.AdaptiveDecay = &adaptiveTarget, &adaptiveDecay
	if !slices.Contains(samplers, nlp.StageAdaptiveP) {
		for _, name := range []string{"adaptive-target", "adaptive-decay"} {
			if provided[name] {
				cfg.compatNotes = append(cfg.compatNotes, "gollama: --"+name+" only affects requests that list adaptive_p, because --samplers does not")
			}
		}
	}
	if seed >= 0 {
		cfg.generation.Seed = new(uint64(seed))
	}
	cfg.generation.Keep = keep
	cfg.generation.NoAssistantPrefill = !prefillAssistant
	cfg.generation.SkipChatParsing = skipChatParsing
	cfg.generation.Special = special
	// llama-server preserves reasoning unless told otherwise, also where the
	// template's own default drops it (Granite 4.2).
	cfg.generation.PreserveReasoning = &reasoningPreserve
	if reasoningBudget < -1 {
		return cfg, fmt.Errorf("gollama: --reasoning-budget must be -1 or more")
	}
	if reasoningBudget >= 0 {
		cfg.generation.ReasoningBudget = &reasoningBudget
	}
	cfg.generation.ReasoningBudgetMessage = reasoningBudgetMessage
	if reasoningEffort != "default" {
		cfg.generation.ReasoningEffort = reasoningEffort
	}
	switch reasoningFormat {
	case "none", "auto", "deepseek", "deepseek-legacy":
		cfg.generation.ReasoningFormat = reasoningFormat
	default:
		return cfg, fmt.Errorf("gollama: --reasoning-format must be none, auto, deepseek or deepseek-legacy")
	}
	switch reasoning {
	case "on", "off":
		cfg.generation.EnableThinking = new(reasoning == "on")
	case "auto":
	default:
		return cfg, fmt.Errorf("gollama: --reasoning must be on, off, or auto")
	}
	if templateKwargs != "" {
		thinking, err := parseTemplateKwargs(templateKwargs)
		if err != nil {
			return cfg, err
		}
		if thinking != nil {
			if cfg.generation.EnableThinking != nil && *cfg.generation.EnableThinking != *thinking {
				return cfg, fmt.Errorf("gollama: --chat-template-kwargs enable_thinking contradicts --reasoning")
			}
			cfg.generation.EnableThinking = thinking
		}
	}
	cfg.explicitNormalize = provided["embd-normalize"]
	if provided["batch-size"] || provided["b"] {
		cfg.infillBatch = cfg.batchSize
	}
	if err := cfg.generationExtras(dryMultiplier, dryBase, dryAllowed, dryLastN, dryBreakers, logitBias,
		grammar, grammarFile, jsonSchema, jsonSchemaFile); err != nil {
		return cfg, err
	}
	if repeatLastN < 0 || repeatLastN > math.MaxInt32 {
		return cfg, fmt.Errorf("gollama: --repeat-last-n must be between 0 and %d", math.MaxInt32)
	}
	if provided["spec-type"] {
		mode, err := speculativeFromSpecType(specType)
		if err != nil {
			return cfg, err
		}
		if provided["speculative"] && mode != speculative {
			return cfg, fmt.Errorf("gollama: --spec-type %s conflicts with --speculative %s", specType, speculative)
		}
		speculative = mode
		provided["speculative"] = true
	}
	modes := strings.Split(specType, ",")
	for _, option := range ngramOptions {
		n, prefix := option.lookup, "spec-"+option.name
		switch {
		case n.Size < 1 || n.Size > 1024:
			return cfg, fmt.Errorf("gollama: --%s-size-n must be between 1 and 1024", prefix)
		case n.Draft < 1 || n.Draft > 1024:
			return cfg, fmt.Errorf("gollama: --%s-size-m must be between 1 and 1024", prefix)
		case n.MinHits < 1:
			return cfg, fmt.Errorf("gollama: --%s-min-hits must be at least 1", prefix)
		case cfg.ngram.Size == 0 && slices.Contains(modes, option.name):
			cfg.ngram = n
		case provided[prefix+"-size-n"] || provided[prefix+"-size-m"] || provided[prefix+"-min-hits"]:
			cfg.compatNotes = append(cfg.compatNotes, option.name+" options have no effect unless "+option.name+" is selected")
		}
	}
	switch {
	case mod.Size < 1 || mod.Size > 1024:
		return cfg, fmt.Errorf("gollama: --spec-ngram-mod-n-match must be between 1 and 1024")
	case mod.MinDraft < 0 || mod.MinDraft > 1024:
		return cfg, fmt.Errorf("gollama: --spec-ngram-mod-n-min must be between 0 and 1024")
	case mod.Draft < 0 || mod.Draft > 1024:
		return cfg, fmt.Errorf("gollama: --spec-ngram-mod-n-max must be between 0 and 1024")
	case cfg.ngram.Size == 0 && slices.Contains(modes, "ngram-mod"):
		cfg.ngram = mod
	case provided["spec-ngram-mod-n-match"] || provided["spec-ngram-mod-n-min"] || provided["spec-ngram-mod-n-max"]:
		cfg.compatNotes = append(cfg.compatNotes, "ngram-mod options have no effect unless ngram-mod is selected")
	}
	if provided["cache-type-k"] || provided["cache-type-v"] {
		mode, err := kvTypeFromCacheTypes(cacheTypeK, cacheTypeV)
		if err != nil {
			return cfg, err
		}
		if provided["kv-type"] && mode != kvType {
			return cfg, fmt.Errorf("gollama: --cache-type-k/--cache-type-v conflict with --kv-type %s", kvType)
		}
		kvType = mode
		provided["kv-type"] = true
	}
	cfg.speculative = gpu.SpeculativeMode(speculative)
	switch cfg.speculative {
	case gpu.SpeculativeAuto, gpu.SpeculativeOff, gpu.SpeculativePromptLookup, gpu.SpeculativeMTP, gpu.SpeculativeDraft:
	default:
		return cfg, fmt.Errorf("gollama: --speculative must be auto, off, prompt-lookup, mtp, or draft")
	}
	if provided["spec-draft-type-k"] || provided["spec-draft-type-v"] {
		mode, err := kvTypeFromCacheTypes(draftTypeK, draftTypeV)
		if err != nil {
			return cfg, fmt.Errorf("--spec-draft-type-k/--spec-draft-type-v: %w", err)
		}
		if cfg.speculative == gpu.SpeculativeDraft {
			if mode == "q8q4" {
				return cfg, fmt.Errorf("gollama: --spec-draft-type-v must be f16 or q8_0")
			}
			cfg.draft.q8KV = mode == "q8"
		} else {
			cfg.compatNotes = append(cfg.compatNotes, "draft cache types have no effect without --spec-type draft-simple")
		}
	}
	if err := cfg.draft.validate(cfg.speculative); err != nil {
		return cfg, err
	}
	if err := cfg.draft.placement(); err != nil {
		return cfg, err
	}
	if cfg.draft.repo != "" {
		if err := (checkpoint.Source{Repo: cfg.draft.repo}).Validate(); err != nil {
			return cfg, fmt.Errorf("gollama: --spec-draft-hf: %w", err)
		}
	}
	if (cfg.draft.path != "" || cfg.draft.repo != "") && cfg.speculative != gpu.SpeculativeDraft {
		// llama-server loads a draft model but drafts with it only under
		// --spec-type draft-simple; gollama does not load it at all.
		option := "--spec-draft-model"
		if cfg.draft.repo != "" {
			option = "--spec-draft-hf"
		}
		cfg.compatNotes = append(cfg.compatNotes, option+" has no effect without --spec-type draft-simple")
		cfg.draft.path, cfg.draft.repo = "", ""
	}
	cfg.planning.calibrate = calibrationMode(calibrate)
	switch cfg.planning.calibrate {
	case calibrationAuto, calibrationOff, calibrationForce, calibrationOnly:
	default:
		return cfg, fmt.Errorf("gollama: --calibrate must be auto, off, force, or only")
	}
	switch cfg.planning.profile {
	case "balanced", "latency", "first-response", "throughput":
	default:
		return cfg, fmt.Errorf("gollama: --profile must be balanced, latency, first-response, or throughput")
	}
	switch kvType {
	case "f16", "q8", "q8q4":
		cfg.planning.q8KV, cfg.planning.q4Values = kvType != "f16", kvType == "q8q4"
	default:
		return cfg, fmt.Errorf("gollama: --kv-type must be f16, q8, or q8q4")
	}
	switch mlaCache {
	case "compact":
	case "reconstructed":
		cfg.planning.reconstructedMLA = true
		if cfg.planning.q8KV || cfg.kvPoolBytes > 0 || cfg.unifiedKV || cfg.cacheDisk != "" {
			return cfg, fmt.Errorf("gollama: --mla-cache reconstructed requires contiguous F16 KV")
		}
	default:
		return cfg, fmt.Errorf("gollama: --mla-cache must be compact or reconstructed")
	}
	switch fit {
	case "on", "off":
		cfg.planning.fitOff = fit == "off"
	default:
		return cfg, fmt.Errorf("gollama: --fit must be on or off")
	}
	if cfg.planning.calibrateBudget <= 0 {
		return cfg, fmt.Errorf("gollama: --calibrate-budget must be positive")
	}
	if floor := cfg.planning.minStreamTPS; floor <= 0 || math.IsNaN(floor) || math.IsInf(floor, 0) {
		return cfg, fmt.Errorf("gollama: --min-stream-tps must be finite and positive")
	}
	if cfg.planning.fitContext < 0 || cfg.planning.fitMarginMiB < 0 || cfg.planning.fitMarginMiB > math.MaxInt64>>20 {
		return cfg, fmt.Errorf("gollama: invalid --fit-ctx or --fit-target")
	}
	if loraWithoutApply {
		for i := range cfg.lora {
			cfg.lora[i].Scale = 0
		}
	}
	if cfg.embedding && cfg.planning.reconstructedMLA {
		return cfg, fmt.Errorf("gollama: reconstructed MLA requires Metal generation")
	}
	if cfg.embedding && (cfg.planning.calibrate == calibrationForce || cfg.planning.calibrate == calibrationOnly || cfg.planning.q8KV) {
		return cfg, fmt.Errorf("gollama: calibration and Q8 KV require Metal generation")
	}
	for name := range strings.SplitSeq(alias, ",") {
		if name = strings.TrimSpace(name); name != "" && !slices.Contains(cfg.aliases, name) {
			cfg.aliases = append(cfg.aliases, name)
		}
	}
	if cfg.cpuExpertCount < 0 {
		return cfg, fmt.Errorf("gollama: --n-cpu-moe must be nonnegative")
	}
	if cfg.expertCacheMiB < 0 {
		return cfg, fmt.Errorf("gollama: --moe-cache-mib must be nonnegative")
	}
	if cfg.cpuFFNCount < 0 {
		return cfg, fmt.Errorf("gollama: --n-cpu-ffn must be nonnegative")
	}
	if cfg.cacheRAMMiB < -1 || cfg.cacheRAMMiB > math.MaxInt32 {
		return cfg, fmt.Errorf("gollama: --cache-ram must be -1 or between 0 and %d MiB", math.MaxInt32)
	}
	if cfg.cacheRAMMiB == 0 && cfg.cacheDisk != "" {
		return cfg, fmt.Errorf("gollama: --cache-disk requires --cache-ram other than zero")
	}
	if cfg.cacheDiskMaxMiB < -1 || cfg.cacheDiskMaxMiB == 0 || int64(cfg.cacheDiskMaxMiB) > math.MaxInt64>>20 {
		return cfg, fmt.Errorf("gollama: --cache-disk-max-size must be positive, or -1 for no limit")
	}
	if !(cfg.slotSimilarity >= 0 && cfg.slotSimilarity <= 1) {
		return cfg, fmt.Errorf("gollama: --slot-prompt-similarity must be between 0 and 1")
	}
	if cfg.ctxCheckpoints < 0 || cfg.ctxCheckpoints > math.MaxInt32 {
		return cfg, fmt.Errorf("gollama: --ctx-checkpoints must be between 0 and %d", math.MaxInt32)
	}
	if cfg.checkpointMinStep < 0 || cfg.checkpointMinStep > math.MaxInt32 {
		return cfg, fmt.Errorf("gollama: --checkpoint-min-step must be between 0 and %d", math.MaxInt32)
	}
	if cfg.cacheDiskMinTokens < 0 {
		return cfg, fmt.Errorf("gollama: --cache-disk-min-tokens must be nonnegative")
	}
	if cpuMoE {
		cfg.cpuExpertCount = math.MaxInt
	}
	cfg.autoOffload = offload == "auto"
	if offload != "auto" && offload != "all" {
		n, err := strconv.Atoi(offload)
		if err != nil || n < 0 {
			return cfg, fmt.Errorf("gollama: --n-gpu-layers must be auto, all, 0, or a positive full-offload layer count")
		}
		cfg.gpuLayers, cfg.cpuOnly = n, n == 0
	}
	if cfg.device == "none" {
		if cfg.gpuLayers > 0 || offload == "all" {
			return cfg, fmt.Errorf("gollama: --device none conflicts with GPU offload")
		}
		cfg.cpuOnly = true
	}
	if cfg.cpuOnly {
		if err := cfg.validateCPUSettings(); err != nil {
			return cfg, err
		}
	}
	if rerank {
		// llama-server's --rerank turns on embeddings with rank pooling.
		if cfg.pooling != "" && cfg.pooling != "rank" {
			return cfg, fmt.Errorf("gollama: --rerank needs --pooling rank, not %s", cfg.pooling)
		}
		cfg.embedding, cfg.pooling = true, "rank"
	}
	if cfg.embedding {
		if cfg.cacheDisk != "" {
			return cfg, fmt.Errorf("gollama: --cache-disk requires paged Metal generation")
		}
		if err := cfg.validateNoAdapters(); err != nil {
			return cfg, err
		}
	}
	switch loadMode {
	case "auto":
		cfg.loadMode = gguf.LoadAuto
	case "mmap":
		cfg.loadMode = gguf.LoadMmap
	case "none":
		cfg.loadMode = gguf.LoadBuffered
	default:
		return cfg, fmt.Errorf("gollama: --load-mode must be auto, mmap, or none")
	}
	cfg.modelSource.Cache, _ = lookupEnv("LLAMA_CACHE")
	cfg.args, cfg.flags = args, fs
	if s := cfg.modelSource; s.Path == "" && s.URL == "" && s.Repo == "" && s.Docker == "" && s.File == "" {
		// Without a model llama-server becomes a router.
		cfg.router.enabled = true
		if cfg.router.max < 0 || cfg.router.marginMiB < 0 {
			return cfg, fmt.Errorf("gollama: --models-max and --models-memory-margin must be at least 0")
		}
	} else if cfg.router.dir != "" || cfg.router.presetFile != "" {
		cfg.compatNotes = append(cfg.compatNotes, "--models-dir and --models-preset have no effect with a model")
	}
	if cfg.router.enabled {
	} else if err := cfg.modelSource.Validate(); err != nil {
		return cfg, fmt.Errorf("gollama: %w", err)
	}
	if cfg.host == "" {
		return cfg, fmt.Errorf("gollama: --host must be nonempty")
	}
	if cfg.reusePort && strings.HasSuffix(cfg.host, ".sock") {
		return cfg, fmt.Errorf("gollama: --reuse-port requires a TCP listener")
	}
	if (cfg.sslKeyFile == "") != (cfg.sslCertFile == "") {
		return cfg, fmt.Errorf("gollama: HTTPS needs both --ssl-key-file and --ssl-cert-file")
	}
	if templateFile != "" {
		if cfg.chatTemplate != "" {
			return cfg, fmt.Errorf("gollama: set only one of --chat-template and --chat-template-file")
		}
		source, err := os.ReadFile(templateFile)
		if err != nil {
			return cfg, fmt.Errorf("gollama: --chat-template-file: %w", err)
		}
		if !looksLikeJinja(string(source)) {
			return cfg, fmt.Errorf("gollama: --chat-template-file %s is not a Jinja template", templateFile)
		}
		cfg.chatTemplate = string(source)
	}
	if cfg.port < 0 || cfg.port > 65535 || cfg.totalContext < 0 || cfg.parallel == 0 || cfg.parallel < -1 ||
		cfg.slotContext < 0 || cfg.kvPoolBytes < 0 || cfg.batchSize < 1 || cfg.microBatch < 0 {
		return cfg, fmt.Errorf("gollama: invalid port, context, parallel, batch, or KV pool capacity")
	}
	if cfg.embedding && (cfg.slotContext > 0 || cfg.unifiedKV || cfg.kvPoolBytes > 0) {
		return cfg, fmt.Errorf("gollama: shared KV flags apply to generation")
	}

	if cfg.kvPoolBytes > 0 && cfg.totalContext > 0 {
		return cfg, fmt.Errorf("gollama: set a shared pool size in bytes or tokens")
	}
	if cfg.normalize < -1 {
		return cfg, fmt.Errorf("gollama: --embd-normalize must be at least -1")
	}
	if corsOrigins != "" {
		cfg.cors = &serve.CORS{Methods: corsMethods, Headers: corsHeaders, Credentials: corsCredentials}
		for _, origin := range strings.Split(corsOrigins, ",") {
			if origin = strings.TrimSpace(origin); origin != "" {
				cfg.cors.Origins = append(cfg.cors.Origins, origin)
			}
		}
		if len(cfg.cors.Origins) > 1 && (slices.Contains(cfg.cors.Origins, "*") || slices.Contains(cfg.cors.Origins, "localhost")) {
			return cfg, fmt.Errorf("gollama: --cors-origins * and localhost cannot be combined with other origins")
		}
	} else if provided["cors-methods"] || provided["cors-headers"] || provided["cors-credentials"] {
		return cfg, fmt.Errorf("gollama: --cors-methods, --cors-headers and --cors-credentials need --cors-origins")
	}
	if prefix := cfg.apiPrefix; prefix != "" && (!strings.HasPrefix(prefix, "/") || strings.HasSuffix(prefix, "/")) {
		return cfg, fmt.Errorf("gollama: --api-prefix must start with a slash and end without one")
	}
	keys, err := loadAPIKeys(keyLists, keyFiles)
	if err != nil {
		return cfg, err
	}
	cfg.keys = keys
	cfg.userSet = make(map[string]bool, len(provided))
	for name := range provided {
		cfg.userSet[name] = true
	}
	for _, option := range settingOptions {
		for _, alias := range option.aliases {
			if provided[alias] {
				cfg.userSet[option.name] = true
				delete(cfg.userSet, alias)
			}
		}
	}
	delete(cfg.userSet, "no-cont-batching")
	delete(cfg.userSet, "no-cache-prompt")
	delete(cfg.userSet, "no-warmup")
	delete(cfg.userSet, "no-slots")
	delete(cfg.userSet, "no-context-shift")
	delete(cfg.userSet, "no-mmproj-offload")
	delete(cfg.userSet, "no-mmproj-auto")
	if cfg.mmproj != "" && cfg.mmprojURL != "" {
		return cfg, fmt.Errorf("gollama: set only one of --mmproj and --mmproj-url")
	}
	if cfg.generation.Keep < -1 {
		return cfg, fmt.Errorf("gollama: --keep must be at least -1")
	}
	if (cfg.mmproj != "" || cfg.mmprojURL != "") && cfg.embedding {
		return cfg, fmt.Errorf("gollama: --mmproj requires generation")
	}
	if cfg.mediaPath != "" {
		if info, err := os.Stat(cfg.mediaPath); err != nil || !info.IsDir() {
			return cfg, fmt.Errorf("gollama: --media-path %q is not a directory", cfg.mediaPath)
		}
	}
	return cfg, nil
}

func (cfg settings) selectCPU(metalAvailable bool) bool {
	return cfg.cpuOnly || cfg.autoOffload && cfg.device == "" && !metalAvailable
}

func (cfg settings) validateNoAdapters() error {
	if cfg.cpuExpertCount > 0 || len(cfg.tensorOverrides) > 0 {
		return fmt.Errorf("gollama: CPU expert overrides require Metal generation")
	}
	if cfg.expertCacheMiB > 0 {
		return fmt.Errorf("gollama: --moe-cache-mib requires Metal generation")
	}
	if cfg.cpuFFNCount > 0 {
		return fmt.Errorf("gollama: --n-cpu-ffn requires Metal generation")
	}
	if cfg.cpuPrefill {
		return fmt.Errorf("gollama: --cpu-prefill requires Metal generation")
	}
	if len(cfg.control.files) != 0 {
		return fmt.Errorf("gollama: control vectors need Metal generation (no --embedding or CPU-only serving)")
	}
	if len(cfg.lora) != 0 {
		return fmt.Errorf("gollama: LoRA adapters need Metal generation (no --embedding or CPU-only serving)")
	}
	return nil
}

func (cfg settings) validateCPUSettings() error {
	if cfg.planning.reconstructedMLA {
		return fmt.Errorf("gollama: reconstructed MLA requires Metal generation")
	}
	if cfg.fastCachedAttention {
		return fmt.Errorf("gollama: --fast-cached-attention requires Metal generation")
	}
	if cfg.cacheDisk != "" {
		return fmt.Errorf("gollama: --cache-disk requires paged Metal generation")
	}
	if cfg.contextShift {
		return fmt.Errorf("gollama: --context-shift needs Metal generation")
	}
	if err := cfg.validateNoAdapters(); err != nil {
		return err
	}
	if cfg.planning.calibrate == calibrationForce || cfg.planning.calibrate == calibrationOnly || cfg.planning.q8KV {
		return fmt.Errorf("gollama: calibration and Q8 KV require Metal generation")
	}
	if cfg.device == metalDeviceID {
		return fmt.Errorf("gollama: CPU generation cannot offload to %s", metalDeviceID)
	}
	if cfg.slotContext > 0 || cfg.unifiedKV || cfg.kvPoolBytes > 0 {
		return fmt.Errorf("gollama: CPU execution does not support a shared Metal KV pool")
	}
	if !cfg.embedding && cfg.speculative != gpu.SpeculativeAuto && cfg.speculative != gpu.SpeculativeOff {
		return fmt.Errorf("gollama: CPU generation requires --speculative auto or off")
	}
	return nil
}

func (cfg settings) thinkingDefault(template *nlp.ChatTemplate) *bool {
	if !template.SupportsThinking() {
		return nil
	}
	if cfg.generation.EnableThinking == nil {
		return new(true)
	}
	return cfg.generation.EnableThinking
}

func (cfg settings) validateOffload(meta map[string]any) error {
	return fullOffload("--n-gpu-layers", cfg.gpuLayers, meta)
}

// fullOffload checks that a layer count covers every block of the
// checkpoint and its output layer. Zero means no count was given.
func fullOffload(option string, layers int, meta map[string]any) error {
	if layers == 0 {
		return nil
	}
	arch, _ := meta["general.architecture"].(string)
	blocks, ok := metadataInt(meta[arch+".block_count"])
	if arch == "" || !ok || blocks < 1 {
		return fmt.Errorf("gollama: cannot validate %s %d without a checkpoint block count; use all", option, layers)
	}
	// The output projection occupies the slot after the transformer blocks.
	if layers <= blocks {
		return fmt.Errorf("gollama: %s %d cannot fully offload %d blocks and the output layer; use all or at least %d",
			option, layers, blocks, uint64(blocks)+1)
	}
	return nil
}

// A zero microbatch requests automatic sizing, even when supplied
// explicitly. A separate batch limit still bounds the scheduler.
func (cfg settings) explicitTokenBudget() int {
	if cfg.microBatch > 0 {
		return min(cfg.batchSize, cfg.microBatch)
	}
	if cfg.userSet["batch-size"] {
		return cfg.batchSize
	}
	return 0
}

func (cfg settings) listenAddress() (network, address string) {
	if strings.HasSuffix(cfg.host, ".sock") {
		return "unix", cfg.host
	}
	return "tcp", net.JoinHostPort(cfg.host, strconv.Itoa(cfg.port))
}

// parseTemplateKwargs reads --chat-template-kwargs. Like a request's
// chat_template_kwargs, it supports only enable_thinking.
func parseTemplateKwargs(raw string) (*bool, error) {
	var kwargs map[string]json.RawMessage
	if err := json.Unmarshal([]byte(raw), &kwargs); err != nil || kwargs == nil {
		return nil, fmt.Errorf("gollama: --chat-template-kwargs must be a JSON object")
	}
	var thinking *bool
	for key, value := range kwargs {
		if key != "enable_thinking" {
			return nil, fmt.Errorf("gollama: --chat-template-kwargs supports only enable_thinking, not %q", key)
		}
		if err := json.Unmarshal(value, &thinking); err != nil || thinking == nil {
			return nil, fmt.Errorf("gollama: --chat-template-kwargs enable_thinking must be true or false")
		}
	}
	return thinking, nil
}

// settingOption names a flag, its llama-server environment variable and
// its aliases.
type settingOption struct {
	name, env string
	aliases   []string
}

// settingOptions maps llama-server's environment variables and short
// spellings onto gollama's flags.
var settingOptions = []settingOption{
	{"log-file", "LLAMA_ARG_LOG_FILE", nil},
	{"log-jsonl", "LLAMA_ARG_LOG_JSONL", nil},
	{"log-prefix", "LLAMA_ARG_LOG_PREFIX", nil},
	{"log-timestamps", "LLAMA_ARG_LOG_TIMESTAMPS", nil},
	{"verbosity", "LLAMA_ARG_LOG_VERBOSITY", []string{"lv", "log-verbosity"}},
	{"verbose", "", []string{"v", "log-verbose"}},
	{"model", "LLAMA_ARG_MODEL", []string{"m"}},
	{"device", "LLAMA_ARG_DEVICE", []string{"dev"}},
	{"load-mode", "LLAMA_ARG_LOAD_MODE", []string{"lm"}},
	{"model-url", "LLAMA_ARG_MODEL_URL", []string{"mu"}},
	{"hf-repo", "LLAMA_ARG_HF_REPO", []string{"hf", "hfr"}},
	{"docker-repo", "LLAMA_ARG_DOCKER_REPO", []string{"dr"}},
	{"hf-file", "LLAMA_ARG_HF_FILE", []string{"hff"}},
	{"hf-token", "HF_TOKEN", []string{"hft"}},
	{"offline", "LLAMA_ARG_OFFLINE", nil},
	{"alias", "LLAMA_ARG_ALIAS", []string{"a"}},
	{"host", "LLAMA_ARG_HOST", nil},
	{"port", "LLAMA_ARG_PORT", nil},
	{"reuse-port", "LLAMA_ARG_REUSE_PORT", nil},
	{"timeout", "LLAMA_ARG_TIMEOUT", []string{"to"}},
	{"sse-ping-interval", "LLAMA_ARG_SSE_PING_INTERVAL", nil},
	{"rope-freq-base", "LLAMA_ARG_ROPE_FREQ_BASE", nil},
	{"rope-freq-scale", "LLAMA_ARG_ROPE_FREQ_SCALE", nil},
	{"rope-scale", "LLAMA_ARG_ROPE_SCALE", nil},
	{"rope-scaling", "LLAMA_ARG_ROPE_SCALING_TYPE", nil},
	{"yarn-orig-ctx", "LLAMA_ARG_YARN_ORIG_CTX", nil},
	{"yarn-ext-factor", "LLAMA_ARG_YARN_EXT_FACTOR", nil},
	{"yarn-attn-factor", "LLAMA_ARG_YARN_ATTN_FACTOR", nil},
	{"yarn-beta-slow", "LLAMA_ARG_YARN_BETA_SLOW", nil},
	{"yarn-beta-fast", "LLAMA_ARG_YARN_BETA_FAST", nil},
	{"ctx-size", "LLAMA_ARG_CTX_SIZE", []string{"c"}},
	{"parallel", "LLAMA_ARG_N_PARALLEL", []string{"np"}},
	{"calibrate", "GOAI_CALIBRATE", nil},
	{"calibrate-budget", "", nil},
	{"profile", "", nil},
	{"min-stream-tps", "", nil},
	{"kv-type", "", nil},
	{"fit", "LLAMA_ARG_FIT", nil},
	{"fit-target", "LLAMA_ARG_FIT_TARGET", []string{"fitt"}},
	{"fit-ctx", "LLAMA_ARG_FIT_CTX", []string{"fitc"}},
	{"threads", "LLAMA_ARG_THREADS", []string{"t"}},
	{"embedding", "LLAMA_ARG_EMBEDDINGS", []string{"embeddings"}},
	{"pooling", "LLAMA_ARG_POOLING", nil},
	{"rerank", "LLAMA_ARG_RERANKING", []string{"reranking"}},
	{"embd-normalize", "", nil},
	{"batch-size", "LLAMA_ARG_BATCH", []string{"b"}},
	{"ubatch-size", "LLAMA_ARG_UBATCH", []string{"ub"}},
	{"kv-unified", "LLAMA_ARG_KV_UNIFIED", []string{"kvu"}},
	{"no-kv-unified", "", []string{"no-kvu"}},
	{"cors-origins", "LLAMA_ARG_CORS_ORIGINS", nil},
	{"cors-methods", "LLAMA_ARG_CORS_METHODS", nil},
	{"cors-headers", "LLAMA_ARG_CORS_HEADERS", nil},
	{"cors-credentials", "LLAMA_ARG_CORS_CREDENTIALS", nil},
	{"no-cors-credentials", "", nil},
	{"cont-batching", "LLAMA_ARG_CONT_BATCHING", []string{"cb"}},
	{"no-cont-batching", "", []string{"nocb"}},
	{"cache-prompt", "LLAMA_ARG_CACHE_PROMPT", nil},
	{"slot-prompt-similarity", "", []string{"sps"}},
	{"ctx-checkpoints", "LLAMA_ARG_CTX_CHECKPOINTS", []string{"ctxcp", "swa-checkpoints"}},
	{"checkpoint-min-step", "LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT", []string{"cms"}},
	{"kv-unified-per-slot", "LLAMA_ARG_KV_UNIFIED_PER_SLOT", nil},
	{"override-tensor", "LLAMA_ARG_OVERRIDE_TENSOR", []string{"ot"}},
	{"cpu-moe", "LLAMA_ARG_CPU_MOE", []string{"cmoe"}},
	{"n-cpu-moe", "LLAMA_ARG_N_CPU_MOE", []string{"ncmoe"}},
	{"moe-cache-mib", "LLAMA_ARG_MOE_CACHE_MIB", nil},
	{"n-cpu-ffn", "LLAMA_ARG_N_CPU_FFN", []string{"ncffn"}},
	{"n-gpu-layers", "LLAMA_ARG_N_GPU_LAYERS", []string{"ngl", "gpu-layers"}},
	{"api-prefix", "LLAMA_ARG_API_PREFIX", nil},
	{"metrics", "LLAMA_ARG_ENDPOINT_METRICS", nil},
	{"slots", "LLAMA_ARG_ENDPOINT_SLOTS", nil},
	{"slot-save-path", "LLAMA_ARG_SLOT_SAVE_PATH", nil},
	{"cache-ram", "LLAMA_ARG_CACHE_RAM", []string{"cram"}},
	{"cache-idle-slots", "LLAMA_ARG_CACHE_IDLE_SLOTS", nil},
	{"cache-disk", "LLAMA_ARG_CACHE_DISK", []string{"cdisk"}},
	{"cache-disk-max-size", "LLAMA_ARG_CACHE_DISK_MAX_SIZE", nil},
	{"cache-disk-min-tokens", "LLAMA_ARG_CACHE_DISK_MIN_TOKENS", nil},
	{"models-dir", "LLAMA_ARG_MODELS_DIR", nil},
	{"models-preset", "LLAMA_ARG_MODELS_PRESET", nil},
	{"models-max", "LLAMA_ARG_MODELS_MAX", nil},
	{"models-memory-margin", "LLAMA_ARG_MODELS_MEMORY_MARGIN", nil},
	{"models-autoload", "LLAMA_ARG_MODELS_AUTOLOAD", nil},
	{"context-shift", "LLAMA_ARG_CONTEXT_SHIFT", nil},
	{"mmproj", "LLAMA_ARG_MMPROJ", []string{"mm"}},
	{"no-mmproj", "LLAMA_ARG_NO_MMPROJ", nil},
	{"mmproj-offload", "LLAMA_ARG_MMPROJ_OFFLOAD", nil},
	{"media-allow-private-urls", "LLAMA_ARG_MEDIA_ALLOW_PRIVATE_URLS", nil},
	{"mmproj-url", "LLAMA_ARG_MMPROJ_URL", []string{"mmu"}},
	{"mmproj-auto", "LLAMA_ARG_MMPROJ_AUTO", nil},
	{"keep", "", []string{"k"}},
	{"props", "LLAMA_ARG_ENDPOINT_PROPS", nil},
	{"api-key", "LLAMA_API_KEY", nil},
	{"api-key-file", "LLAMA_ARG_API_KEY_FILE", nil},
	{"ssl-key-file", "LLAMA_ARG_SSL_KEY_FILE", nil},
	{"ssl-cert-file", "LLAMA_ARG_SSL_CERT_FILE", nil},
	{"reasoning", "LLAMA_ARG_REASONING", []string{"rea"}},
	{"reasoning-format", "LLAMA_ARG_THINK", nil},
	{"reasoning-effort", "LLAMA_ARG_REASONING_EFFORT", nil},
	{"reasoning-budget", "LLAMA_ARG_THINK_BUDGET", nil},
	{"reasoning-budget-message", "LLAMA_ARG_THINK_BUDGET_MESSAGE", nil},
	{"shard", "LLAMA_ARG_SHARD", []string{"ple"}},
	{"skip-chat-parsing", "LLAMA_ARG_SKIP_CHAT_PARSING", nil},
	{"special", "", []string{"sp"}},
	{"no-skip-chat-parsing", "", nil},
	{"reasoning-preserve", "LLAMA_ARG_REASONING_PRESERVE", nil},
	{"no-reasoning-preserve", "", nil},
	{"chat-template-kwargs", "LLAMA_ARG_CHAT_TEMPLATE_KWARGS", nil},
	{"chat-template", "LLAMA_ARG_CHAT_TEMPLATE", nil},
	{"chat-template-file", "LLAMA_ARG_CHAT_TEMPLATE_FILE", nil},
	{"n-predict", "LLAMA_ARG_N_PREDICT", []string{"n", "predict"}},
	{"seed", "", []string{"s"}},
	{"temp", "LLAMA_ARG_TEMPERATURE", []string{"temperature"}},
	{"mirostat", "", nil},
	{"mirostat-lr", "", nil},
	{"mirostat-ent", "", nil},
	{"top-k", "LLAMA_ARG_TOP_K", nil},
	{"top-p", "LLAMA_ARG_TOP_P", nil},
	{"min-p", "LLAMA_ARG_MIN_P", nil},
	{"repeat-penalty", "LLAMA_ARG_REPEAT_PENALTY", nil},
	{"presence-penalty", "LLAMA_ARG_PRESENCE_PENALTY", nil},
	{"frequency-penalty", "LLAMA_ARG_FREQUENCY_PENALTY", nil},
	{"repeat-last-n", "", nil},
	{"typical", "", []string{"typical-p"}},
	{"dynatemp-range", "", nil},
	{"dynatemp-exp", "", nil},
	{"top-n-sigma", "", []string{"top-nsigma"}},
	{"xtc-probability", "", nil},
	{"samplers", "", nil},
	{"sampler-seq", "", []string{"sampling-seq"}},
	{"adaptive-target", "", nil},
	{"adaptive-decay", "", nil},
	{"xtc-threshold", "", nil},
	{"spec-type", "", nil},
	{"spec-ngram-mod-n-match", "", nil},
	{"spec-ngram-mod-n-min", "", nil},
	{"spec-ngram-mod-n-max", "", nil},
	{"spec-ngram-simple-size-n", "", nil},
	{"spec-ngram-simple-size-m", "", nil},
	{"spec-ngram-simple-min-hits", "", nil},
	{"spec-ngram-map-k-size-n", "", nil},
	{"spec-ngram-map-k-size-m", "", nil},
	{"spec-ngram-map-k-min-hits", "", nil},
	{"spec-ngram-map-k4v-size-n", "", nil},
	{"spec-ngram-map-k4v-size-m", "", nil},
	{"spec-ngram-map-k4v-min-hits", "", nil},
	{"spec-draft-model", "LLAMA_ARG_SPEC_DRAFT_MODEL", []string{"md", "model-draft"}},
	{"spec-draft-hf", "LLAMA_ARG_SPEC_DRAFT_HF_REPO", []string{"hfd", "hfrd", "hf-repo-draft"}},
	{"spec-draft-n-ubatch", "LLAMA_ARG_SPEC_DRAFT_N_UBATCH", nil},
	{"spec-draft-type-k", "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K", []string{"ctkd", "cache-type-k-draft"}},
	{"spec-draft-type-v", "LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V", []string{"ctvd", "cache-type-v-draft"}},
	{"spec-draft-n-max", "LLAMA_ARG_SPEC_DRAFT_N_MAX", nil},
	{"spec-draft-ngl", "LLAMA_ARG_N_GPU_LAYERS_DRAFT", []string{"ngld", "gpu-layers-draft", "n-gpu-layers-draft"}},
	{"spec-draft-device", "", []string{"devd", "device-draft"}},
	{"spec-draft-n-min", "LLAMA_ARG_SPEC_DRAFT_N_MIN", nil},
	{"spec-draft-p-min", "LLAMA_ARG_SPEC_DRAFT_P_MIN", []string{"draft-p-min"}},
	{"dry-multiplier", "", nil},
	{"dry-base", "", nil},
	{"dry-allowed-length", "", nil},
	{"dry-penalty-last-n", "", nil},
	{"dry-sequence-breaker", "", nil},
	{"logit-bias", "", []string{"l"}},
	{"grammar", "", nil},
	{"grammar-file", "", nil},
	{"json-schema", "", []string{"j"}},
	{"json-schema-file", "", []string{"jf"}},
	{"cache-type-k", "LLAMA_ARG_CACHE_TYPE_K", []string{"ctk"}},
	{"cache-type-v", "LLAMA_ARG_CACHE_TYPE_V", []string{"ctv"}},
}

func parseServerBool(value string) (bool, error) {
	switch strings.ToLower(value) {
	case "1", "true", "on", "yes", "enabled":
		return true, nil
	case "0", "false", "off", "no", "disabled":
		return false, nil
	}
	return false, fmt.Errorf("invalid boolean %q", value)
}
