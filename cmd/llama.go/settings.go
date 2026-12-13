package main

import (
	"crypto/subtle"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"slices"
	"strconv"
	"strings"

	"github.com/jxsl13/goai/internal/checkpoint"
	"github.com/jxsl13/goai/nlp/gpu"
)

type settings struct {
	modelSource                               checkpoint.Source
	host, apiPrefix, apiKey, chatTemplate     string
	aliases                                   []string
	strictModelName                           bool
	port, totalContext, parallel, slotContext int
	batchSize, microBatch                     int
	kvPoolBytes                               int64
	embedding                                 bool
	pooling                                   string
	normalize                                 int
	explicitNormalize, explicitBatch          bool
	unifiedKV                                 bool
	speculative                               gpu.SpeculativeMode
	version                                   bool
}

func parseSettings(args []string, output io.Writer, lookupEnv func(string) (string, bool)) (settings, error) {
	var cfg settings
	fs := flag.NewFlagSet("llama.go", flag.ContinueOnError)
	fs.SetOutput(output)
	var alias string
	var speculative string
	var offload string
	fs.BoolVar(&cfg.version, "version", false, "show the build revision and Go version")
	fs.StringVar(&cfg.modelSource.Path, "model", "", "local GGUF file or first shard")
	fs.StringVar(&cfg.modelSource.URL, "model-url", "", "HTTP(S) URL to a GGUF model")
	fs.StringVar(&cfg.modelSource.Repo, "hf-repo", "", "Hugging Face GGUF repo as owner/repository[:quant]")
	fs.StringVar(&cfg.modelSource.File, "hf-file", "", "explicit GGUF file inside the Hugging Face repo")
	fs.StringVar(&cfg.modelSource.Token, "hf-token", "", "Hugging Face bearer token")
	fs.BoolVar(&cfg.modelSource.Offline, "offline", false, "load local or cached models without network access")
	fs.StringVar(&alias, "alias", "", "comma-separated model names for the API")
	fs.BoolVar(&cfg.strictModelName, "strict-model-name", false, "require the served model name or an alias in requests")
	fs.StringVar(&cfg.host, "host", "127.0.0.1", "listen IP, hostname, or Unix .sock path")
	fs.IntVar(&cfg.port, "port", 9931, "TCP listen port")
	fs.IntVar(&cfg.totalContext, "ctx-size", 0, "total context tokens across parallel generation slots, 0 to use the model default")
	fs.IntVar(&cfg.parallel, "parallel", -1, "number of server slots, -1 to choose automatically")
	fs.BoolVar(&cfg.embedding, "embedding", false, "serve sentence embeddings for this GGUF")
	fs.StringVar(&cfg.pooling, "pooling", "", "embedding pooling: mean, cls, last, or checkpoint default")
	fs.IntVar(&cfg.normalize, "embd-normalize", 2, "embedding normalization: -1 none, 0 max absolute, 1 L1, 2 L2, or higher p-norm")
	fs.IntVar(&cfg.batchSize, "batch-size", 512, "maximum token rows per scheduler iteration")
	fs.IntVar(&cfg.microBatch, "ubatch-size", 0, "maximum prompt chunk in tokens, 0 to choose automatically")
	fs.BoolVar(&cfg.unifiedKV, "kv-unified", false, "share one paged KV pool across generation slots")
	fs.IntVar(&cfg.slotContext, "kv-unified-per-slot", 0, "maximum context tokens per generation slot")
	fs.Int64Var(&cfg.kvPoolBytes, "kv-pool-bytes", 0, "paged Metal KV byte budget")
	fs.StringVar(&offload, "n-gpu-layers", "auto", "Metal offload: auto or all")
	fs.StringVar(&speculative, "speculative", "auto", "speculative decoding: auto, off, prompt-lookup, or mtp")
	fs.StringVar(&cfg.chatTemplate, "chat-template", "", "chat template family, or detect from GGUF")
	fs.StringVar(&cfg.apiPrefix, "api-prefix", "", "URL prefix for HTTP routes")
	fs.StringVar(&cfg.apiKey, "api-key", "", "require this bearer token on API routes")

	options := []struct {
		name, env string
		aliases   []string
	}{
		{"model", "LLAMA_ARG_MODEL", []string{"m"}},
		{"model-url", "LLAMA_ARG_MODEL_URL", []string{"mu"}},
		{"hf-repo", "LLAMA_ARG_HF_REPO", []string{"hf", "hfr"}},
		{"hf-file", "LLAMA_ARG_HF_FILE", []string{"hff"}},
		{"hf-token", "HF_TOKEN", []string{"hft"}},
		{"offline", "LLAMA_ARG_OFFLINE", nil},
		{"alias", "LLAMA_ARG_ALIAS", []string{"a"}},
		{"host", "LLAMA_ARG_HOST", nil},
		{"port", "LLAMA_ARG_PORT", nil},
		{"ctx-size", "LLAMA_ARG_CTX_SIZE", []string{"c"}},
		{"parallel", "LLAMA_ARG_N_PARALLEL", []string{"np"}},
		{"embedding", "LLAMA_ARG_EMBEDDINGS", []string{"embeddings"}},
		{"pooling", "LLAMA_ARG_POOLING", nil},
		{"embd-normalize", "", nil},
		{"batch-size", "LLAMA_ARG_BATCH", []string{"b"}},
		{"ubatch-size", "LLAMA_ARG_UBATCH", []string{"ub"}},
		{"kv-unified", "LLAMA_ARG_KV_UNIFIED", []string{"kvu"}},
		{"kv-unified-per-slot", "LLAMA_ARG_KV_UNIFIED_PER_SLOT", nil},
		{"n-gpu-layers", "LLAMA_ARG_N_GPU_LAYERS", []string{"ngl", "gpu-layers"}},
		{"api-prefix", "LLAMA_ARG_API_PREFIX", nil},
		{"api-key", "LLAMA_API_KEY", nil},
	}
	for _, option := range options {
		for _, alias := range option.aliases {
			fs.Var(fs.Lookup(option.name).Value, alias, "alias for --"+option.name)
		}
	}
	if err := fs.Parse(args); err != nil {
		return cfg, err
	}
	if fs.NArg() != 0 {
		return cfg, fmt.Errorf("llama.go: unexpected argument %q", fs.Arg(0))
	}
	if cfg.version {
		return cfg, nil
	}
	provided := make(map[string]bool)
	fs.Visit(func(f *flag.Flag) { provided[f.Name] = true })
	for _, option := range options {
		if option.env == "" || provided[option.name] || slices.ContainsFunc(option.aliases, func(a string) bool { return provided[a] }) {
			continue
		}
		if value, ok := lookupEnv(option.env); ok {
			if err := fs.Set(option.name, value); err != nil {
				return cfg, fmt.Errorf("llama.go: invalid %s: %w", option.env, err)
			}
			provided[option.name] = true
		}
	}
	cfg.explicitNormalize = provided["embd-normalize"]
	cfg.explicitBatch = provided["batch-size"] || provided["b"] || provided["ubatch-size"] || provided["ub"]
	cfg.speculative = gpu.SpeculativeMode(speculative)
	for name := range strings.SplitSeq(alias, ",") {
		if name = strings.TrimSpace(name); name != "" && !slices.Contains(cfg.aliases, name) {
			cfg.aliases = append(cfg.aliases, name)
		}
	}
	if offload != "auto" && offload != "all" {
		return cfg, fmt.Errorf("llama.go: --n-gpu-layers %q is unsupported on the full-offload Metal server", offload)
	}
	cfg.modelSource.Cache, _ = lookupEnv("LLAMA_CACHE")
	if err := cfg.modelSource.Validate(); err != nil {
		return cfg, fmt.Errorf("llama.go: %w", err)
	}
	if cfg.host == "" {
		return cfg, fmt.Errorf("llama.go: --host must be nonempty")
	}
	if cfg.port < 0 || cfg.port > 65535 || cfg.totalContext < 0 || cfg.parallel == 0 || cfg.parallel < -1 ||
		cfg.slotContext < 0 || cfg.kvPoolBytes < 0 || cfg.batchSize < 1 || cfg.microBatch < 0 {
		return cfg, fmt.Errorf("llama.go: invalid port, context, parallel, batch, or KV pool capacity")
	}
	if cfg.embedding && (cfg.slotContext > 0 || cfg.unifiedKV || cfg.kvPoolBytes > 0) {
		return cfg, fmt.Errorf("llama.go: shared KV flags apply to generation")
	}
	if cfg.slotContext > 0 && !cfg.unifiedKV && cfg.kvPoolBytes == 0 {
		return cfg, fmt.Errorf("llama.go: --kv-unified-per-slot requires a shared KV pool")
	}
	if cfg.kvPoolBytes > 0 && cfg.totalContext > 0 {
		return cfg, fmt.Errorf("llama.go: set a shared pool size in bytes or tokens")
	}
	if cfg.normalize < -1 {
		return cfg, fmt.Errorf("llama.go: --embd-normalize must be at least -1")
	}
	if prefix := cfg.apiPrefix; prefix != "" && (!strings.HasPrefix(prefix, "/") || strings.HasSuffix(prefix, "/")) {
		return cfg, fmt.Errorf("llama.go: --api-prefix must start with a slash and end without one")
	}
	return cfg, nil
}

func (cfg settings) tokenBudget() int {
	if cfg.microBatch > 0 {
		return min(cfg.batchSize, cfg.microBatch)
	}
	return cfg.batchSize
}

func (cfg settings) listenAddress() (network, address string) {
	if strings.HasSuffix(cfg.host, ".sock") {
		return "unix", cfg.host
	}
	return "tcp", net.JoinHostPort(cfg.host, strconv.Itoa(cfg.port))
}

func (cfg settings) wrapHandler(handler http.Handler) http.Handler {
	if cfg.apiKey != "" {
		next := handler
		handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			scheme, token, _ := strings.Cut(r.Header.Get("Authorization"), " ")
			if r.URL.Path != "/health" && (!strings.EqualFold(scheme, "Bearer") || subtle.ConstantTimeCompare([]byte(token), []byte(cfg.apiKey)) != 1) {
				w.Header().Set("WWW-Authenticate", "Bearer")
				http.Error(w, "Unauthorized", http.StatusUnauthorized)
				return
			}
			next.ServeHTTP(w, r)
		})
	}
	if cfg.apiPrefix != "" {
		return http.StripPrefix(cfg.apiPrefix, handler)
	}
	return handler
}
