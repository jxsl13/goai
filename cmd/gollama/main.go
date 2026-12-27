// Command gollama opens a mapped GGUF checkpoint on Metal and serves the
// OpenAI text completion API using the GoAI batch scheduler.
//
// In plain terms, run gollama with --model path.gguf, then point an OpenAI
// client at http://127.0.0.1:9931/v1 and use the checkpoint filename as its model ID.
//
// Further reading: https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
package main

import (
	"context"
	"crypto/tls"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"runtime"
	"runtime/debug"
	"strings"
	"syscall"
	"time"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	_ "github.com/jxsl13/goai/backend/cpuq8k"
	_ "github.com/jxsl13/goai/backend/metal"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/checkpoint"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/nlp/serve"
)

func main() { os.Exit(mainExit()) }

func mainExit() int {
	var output strings.Builder
	options, err := parseSettings(os.Args[1:], &output, os.LookupEnv)
	if errors.Is(err, flag.ErrHelp) {
		fmt.Fprint(os.Stdout, output.String())
		return 0
	}
	fmt.Fprint(os.Stderr, output.String())
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 2
	}
	if options.completion != "" {
		fmt.Fprint(os.Stdout, options.completion)
		return 0
	}
	if options.version {
		fmt.Fprintln(os.Stdout, buildVersion())
		return 0
	}
	if options.listDevices {
		listOffloadDevices(os.Stdout)
		return 0
	}
	if options.cacheList {
		if err := listCachedModels(os.Stdout, options.modelSource.Cache); err != nil {
			fmt.Fprintln(os.Stderr, err)
			return 1
		}
		return 0
	}
	// Keep --calibrate only machine-readable on stdout.
	stdout := os.Stdout
	if options.planning.calibrate == calibrationOnly {
		stdout = os.Stderr
	}
	logger, file, err := options.logging.open(stdout, os.Stderr)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 1
	}
	if file != nil {
		defer file.Close()
	}
	options.log = logger
	for _, note := range options.compatNotes {
		fmt.Fprintln(logger, note)
	}
	if options.threads > 0 {
		runtime.GOMAXPROCS(options.threads)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if err := run(ctx, options); err != nil {
		fmt.Fprintln(atLevel(logger, logError), err)
		return 1
	}
	return 0
}

func buildVersion() string {
	info, ok := debug.ReadBuildInfo()
	if !ok {
		return "gollama"
	}
	version := info.Main.Version
	dirty := false
	for _, setting := range info.Settings {
		switch setting.Key {
		case "vcs.revision":
			version = setting.Value
		case "vcs.modified":
			dirty = setting.Value == "true"
		}
	}
	if dirty {
		version += "+dirty"
	}
	return fmt.Sprintf("gollama %s (%s)", version, info.GoVersion)
}

func run(ctx context.Context, cfg settings) error {
	// Read the certificate before the model so a bad file fails fast.
	tlsConfig, err := cfg.tlsConfig()
	if err != nil {
		return err
	}
	if cfg.router.enabled {
		return runRouter(ctx, cfg, tlsConfig)
	}
	_, metalAvailable := backend.Get(backend.Metal)
	if cfg.device == metalDeviceID && !metalAvailable {
		return fmt.Errorf("gollama: offload device %s is unavailable", cfg.device)
	}
	cfg.cpuOnly = cfg.selectCPU(metalAvailable)
	if cfg.cpuOnly {
		if err := cfg.validateCPUSettings(); err != nil {
			return err
		}
		backend.SetPreference(backend.CPU)
	}
	modelPath, err := cfg.modelSource.Resolve(ctx)
	if err != nil {
		return fmt.Errorf("gollama: resolve checkpoint: %w", err)
	}
	var raw *gguf.RawFileHandle
	if isMLXCheckpoint(modelPath) {
		if len(cfg.shards) > 0 {
			return fmt.Errorf("gollama: MLX checkpoints take no extra shards")
		}
		raw, err = openMLXCheckpoint(modelPath)
	} else {
		raw, err = gguf.OpenRawModelShards(modelPath, cfg.shards, cfg.loadMode)
	}
	if err != nil {
		return err
	}
	defer raw.Close()
	if err := overrideMetadata(raw, cfg); err != nil {
		return err
	}
	if cfg.speculative == gpu.SpeculativeDraft {
		if cfg.embedding {
			return fmt.Errorf("gollama: separate drafts require batched Metal generation")
		}
		if cfg.draft.repo != "" {
			source := checkpoint.Source{Repo: cfg.draft.repo, Token: cfg.modelSource.Token, Cache: cfg.modelSource.Cache, Offline: cfg.modelSource.Offline}
			if cfg.draft.path, err = source.Resolve(ctx); err != nil {
				return fmt.Errorf("gollama: --spec-draft-hf: %w", err)
			}
		}
		cfg.draftRaw, err = gguf.OpenRawModelShards(cfg.draft.path, nil, cfg.loadMode)
		if err != nil {
			return fmt.Errorf("gollama: --spec-draft-model: %w", err)
		}
		defer cfg.draftRaw.Close()
		if err := fullOffload("--spec-draft-ngl", cfg.draft.gpuLayers, cfg.draftRaw.Metadata); err != nil {
			return err
		}
		if err := draftVocabularyMatches(raw.Metadata, cfg.draftRaw.Metadata); err != nil {
			return err
		}
	}
	model, release, props, err := loadServeModel(ctx, raw, modelPath, cfg)
	if err != nil {
		return err
	}
	if cfg.planning.calibrate == calibrationOnly {
		encoder := json.NewEncoder(os.Stdout)
		encoder.SetIndent("", "  ")
		return encoder.Encode(props)
	}
	clean := false
	defer func() { release(clean) }()
	model.DisableMetrics = !cfg.metrics
	model.SSEPingInterval = cfg.ssePingInterval
	handler, err := serve.New(model)
	if err != nil {
		return err
	}
	listener, err := cfg.listen(ctx)
	if err != nil {
		return err
	}
	scheme := "http"
	if tlsConfig != nil {
		listener, scheme = tls.NewListener(listener, tlsConfig), "https"
	}
	if listener.Addr().Network() == "unix" {
		fmt.Fprintf(cfg.log, "Serving %s on %s (context %d)\n", model.Model, listener.Addr(), model.Context)
	} else {
		fmt.Fprintf(cfg.log, "Serving %s at %s://%s (context %d)\n", model.Model, scheme, listener.Addr(), model.Context)
	}
	headerTimeout := 5 * time.Second
	if cfg.httpTimeout > 0 {
		headerTimeout = min(headerTimeout, cfg.httpTimeout)
	}
	srv := &http.Server{
		ErrorLog:          cfg.log.httpErrors(),
		Handler:           limitStalls(cfg.wrapHandler(withProperties(handler, props)), cfg.httpTimeout),
		ReadHeaderTimeout: headerTimeout,
		ReadTimeout:       cfg.httpTimeout,
		WriteTimeout:      cfg.httpTimeout,
		BaseContext:       func(net.Listener) context.Context { return ctx },
	}
	done := make(chan error, 1)
	go func() { done <- srv.Serve(listener) }()
	select {
	case err := <-done:
		if errors.Is(err, http.ErrServerClosed) {
			clean = true
			return nil
		}
		return err
	case <-ctx.Done():
		shutdown, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		if err := srv.Shutdown(shutdown); err != nil {
			_ = srv.Close()
			return err
		}
		clean = true
		return nil
	}
}

func loadServeModel(ctx context.Context, raw *gguf.RawFileHandle, modelPath string, cfg settings) (model serve.Config, release func(bool), props serverProperties, err error) {
	if err := cfg.validateOffload(raw.Metadata); err != nil {
		return model, nil, props, err
	}
	if cfg.embedding {
		var closeEmbedding func()
		model, closeEmbedding, err = openEmbeddingModel(raw, cfg)
		release = func(bool) { closeEmbedding() }
		if err == nil && cfg.warmup {
			if _, warmErr := model.Embedder.Embed(ctx, [][]int{{warmupToken(raw.Metadata)}}); warmErr != nil {
				closeEmbedding()
				return model, nil, props, fmt.Errorf("gollama: embedding warmup: %w", warmErr)
			}
		}
		props.TotalSlots = 1
	} else {
		var n int
		model, n, err = modelConfig(raw, cfg.chatTemplate)
		if err != nil {
			return model, nil, props, err
		}
		if model.Template == nil {
			fmt.Fprintln(atLevel(cfg.log, logWarning), "gollama: warning: no recognized chat template; pass --chat-template FAMILY to enable chat completions")
		}
		model.Generation = cfg.generation
		model.Generation.EnableThinking = cfg.thinkingDefault(model.Template)
		model.SPMInfill, model.InfillBatch = cfg.spmInfill, cfg.infillBatch
		model.ContextShift = cfg.contextShift
		// DeepSeek-V4 keeps its attention cache and scheduler on the host.
		// Automatic offload can still run mapped IQ experts on Metal.
		hybrid := !cfg.cpuOnly && cfg.autoOffload && cfg.device == "" && raw.Metadata["general.architecture"] == "deepseek4"
		if hybrid {
			if err := cfg.validateCPUSettings(); err != nil {
				return model, nil, props, err
			}
		}
		if cfg.cpuOnly || hybrid {
			var projector string
			if raw.Metadata["general.architecture"] == "qwen3vl" {
				projector, err = cfg.projectorPath(ctx, modelPath, raw.Metadata)
				if err != nil {
					return model, nil, props, err
				}
			} else if cfg.mmproj != "" || cfg.mmprojURL != "" {
				return model, nil, props, fmt.Errorf("gollama: CPU --mmproj needs Qwen3-ASR")
			}
			engine, contextLimit, openErr := openCPUEngine(raw, cfg, n)
			if openErr != nil {
				return model, nil, props, openErr
			}
			if hybrid {
				device, _ := backend.Get(backend.Metal)
				decoder, ok := engine.model.(*nlp.QuantDeepSeekV4)
				if !ok {
					engine.close()
					return model, nil, props, fmt.Errorf("gollama: unexpected deepseek4 model %T", engine.model)
				}
				layers, mapErr := decoder.MapExperts(device)
				if mapErr != nil {
					engine.close()
					return model, nil, props, mapErr
				}
				count, err := decoder.MapAttention(device)
				if err != nil {
					engine.close()
					return model, nil, props, err
				}
				fmt.Fprintf(cfg.log, "gollama: DeepSeek-V4 on CPU with %d routed expert layers on Metal and %d mapped Q8_0 attention matrices\n", layers, count)
			}
			if cfg.warmup {
				if _, warmErr := engine.model.Generate([]int{warmupToken(raw.Metadata)}, 1, nlp.Greedy()); warmErr != nil {
					engine.close()
					return model, nil, props, fmt.Errorf("gollama: CPU warmup: %w", warmErr)
				}
			}
			model.Context, model.Engine = contextLimit, engine
			release = func(bool) { engine.close() }
			if projector != "" {
				be, ok := backend.Get(backend.CPU)
				q, dense := engine.model.(*nlp.QuantLlama)
				if !ok || !dense {
					engine.close()
					return model, nil, props, fmt.Errorf("gollama: Qwen3-ASR needs a CPU decoder")
				}
				speech := &mediaEngine{slot: make(chan struct{}, 1), device: backend.NewContext().WithBackend(be), context: contextLimit}
				if err := speech.openSpeech(raw, projector, q); err != nil {
					engine.close()
					return model, nil, props, err
				}
				model.Audio = speech.speechConfig(raw.Metadata)
				props.Modalities.Audio = true
				release = func(bool) { speech.close(); engine.close() }
			}
			props.TotalSlots = cap(engine.slots)
			model.Metrics = func() gpu.BatchMetrics { return gpu.BatchMetrics{Running: len(engine.slots)} }
		} else {
			if err := cfg.loadBatchOptions(raw); err != nil {
				return model, nil, props, err
			}
			projector, err := cfg.projectorPath(ctx, modelPath, raw.Metadata)
			if err != nil {
				return model, nil, props, err
			}
			cfg.mmproj = projector
			plan, planErr := makeStartupPlan(ctx, raw, modelPath, cfg, model.Tokenizer, cfg.log)
			if planErr != nil {
				return model, nil, props, planErr
			}
			props = plan.props()
			if cfg.planning.calibrate == calibrationOnly {
				model.Context = plan.Plan.MaxContext
			} else {
				engine, openErr := openPlannedEngine(raw, cfg, plan)
				if openErr != nil {
					return model, nil, props, openErr
				}
				plan.print(cfg.log, filepath.Base(modelPath))
				model.Context, model.Engine, model.Metrics = engine.context, engine, engine.scheduler.Metrics
				if cfg.toolPrefill {
					model.PrefillToolTurn = prefillToolTurn(engine.scheduler, cfg.log)
				}
				model.LoRA = cfg.lora
				release = engine.close
				if projector != "" {
					arch, _ := raw.Metadata["general.architecture"].(string)
					var shared serve.Engine
					if sharesMediaDecoder(arch, plan.Plan.PoolBytes > 0) {
						shared = engine
					}
					projected, visionErr := openMediaEngine(raw, projector, engine.context, cfg.mmprojOffload, cfg.cpuExpertLayers, shared)
					if visionErr != nil {
						engine.close(false)
						return model, nil, props, visionErr
					}
					var media *os.Root
					if projected.encodeAudio != nil {
						model.Audio = projected.speechConfig(raw.Metadata)
						props.Modalities.Audio = true
					} else {
						model.Vision = &serve.Vision{Engine: projected, Start: projected.start, End: projected.end, Remote: serve.RemoteImageClient(cfg.mediaAllowPrivate)}
						if cfg.mediaPath != "" {
							if media, err = os.OpenRoot(cfg.mediaPath); err != nil {
								projected.close()
								engine.close(false)
								return model, nil, props, err
							}
							model.Vision.Media = media.FS()
						}
						props.Modalities.Vision = true
					}
					release = func(drain bool) {
						engine.close(drain)
						projected.close()
						if media != nil {
							media.Close()
						}
					}
				}
				if engine.admission != nil {
					props.admission = engine.admission.status
				}
			}
		}
	}
	if err != nil {
		return model, nil, props, err
	}
	model.AllowAnyModelName = !cfg.strictModelName
	model.Model = servedModelName(modelPath)
	if len(cfg.aliases) > 0 {
		model.Model = cfg.aliases[0]
		model.Aliases = cfg.aliases[1:]
	}
	if metrics := model.Metrics; metrics != nil {
		props.active = func() int { return metrics().Running }
	}
	if cfg.slotSavePath != "" && model.Engine != nil {
		slots, slotErr := newSlotEngine(model.Engine, props.TotalSlots, model.Context, model.Model, cfg.slotSavePath)
		if slotErr != nil {
			release(false)
			return model, nil, props, slotErr
		}
		model.Engine, props.slots = slots, slots
	}
	props.Context = model.Context
	props.describe(cfg, raw.Metadata, modelPath, model.Model)
	return model, release, props, nil
}

func warmupToken(meta map[string]any) int {
	tokens, _ := meta["tokenizer.ggml.tokens"].([]any)
	for _, key := range []string{"tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.cls_token_id"} {
		if id, ok := metadataInt(meta[key]); ok && id < len(tokens) {
			return id
		}
	}
	return 0
}

func modelConfig(raw *gguf.RawFileHandle, templateOverride string) (serve.Config, int, error) {
	var cfg serve.Config
	meta := raw.Metadata
	tokenizer, err := ggufTokenizer(meta)
	if err != nil {
		return cfg, 0, err
	}
	cfg.Tokenizer = tokenizer
	if templateOverride != "" {
		cfg.Template, err = chatTemplateOverride(templateOverride)
		if err != nil {
			return cfg, 0, err
		}
	} else {
		cfg.Template, _ = nlp.ChatTemplateFromGGUF(meta)
	}
	tokens, _ := meta["tokenizer.ggml.tokens"].([]any)
	cfg.Vocabulary = len(tokens)
	if ggufAddsBOS(meta) {
		if id, ok := metadataInt(meta["tokenizer.ggml.bos_token_id"]); ok {
			cfg.BOS = &id
		}
	}
	cfg.FIM, cfg.EOS = modelMarkers(meta, tokens)
	arch, _ := meta["general.architecture"].(string)
	context, _ := metadataInt(meta[arch+".context_length"])
	return cfg, context, nil
}

// SentencePiece GGUFs default to a beginning-of-sequence token unless the
// checkpoint explicitly disables it.
func ggufAddsBOS(meta map[string]any) bool {
	if flag, ok := meta["tokenizer.ggml.add_bos_token"]; ok {
		return flag == true
	}
	return meta["tokenizer.ggml.model"] == "llama"
}

func ggufTokenizer(meta map[string]any) (serve.Tokenizer, error) {
	switch meta["tokenizer.ggml.model"] {
	case "bert":
		return nlp.WordPieceFromGGUF(meta)
	case "llama":
		return nlp.SPMFromGGUF(meta)
	case "t5":
		return nlp.UnigramFromGGUF(meta)
	default:
		return nlp.BPEFromGGUF(meta)
	}
}

func metadataInt(v any) (int, bool) {
	switch n := v.(type) {
	case uint32:
		return int(n), int(n) >= 0
	case int32:
		return int(n), n >= 0
	case uint64:
		return int(n), int(n) >= 0 && uint64(int(n)) == n
	default:
		return 0, false
	}
}

func (cfg settings) listen(ctx context.Context) (net.Listener, error) {
	var lc net.ListenConfig
	if cfg.reusePort {
		lc.Control = enablePortReuse
	}
	network, address := cfg.listenAddress()
	return lc.Listen(ctx, network, address)
}
