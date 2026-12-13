// Command goai-serve opens a mapped GGUF checkpoint on Metal and serves the
// OpenAI text completion API using the GoAI batch scheduler.
//
// In plain terms, run goai-serve with --model path.gguf, then point an OpenAI
// client at http://127.0.0.1:8080/v1 and use the checkpoint filename as its model ID.
//
// Further reading: https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"time"

	_ "github.com/jxsl13/goai/backend/cpu"
	_ "github.com/jxsl13/goai/backend/metal"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/nlp/serve"
)

type settings struct {
	path, id, addr, speculative, chatTemplate string
	ctx, sequences                            int
	kvPoolBytes                               int64
	embedding                                 bool
}

func (cfg *settings) flags(fs *flag.FlagSet) {
	fs.BoolVar(&cfg.embedding, "embedding", false, "serve sentence embeddings for this GGUF")
	fs.StringVar(&cfg.path, "model", "", "GGUF model to serve")
	fs.StringVar(&cfg.id, "model-id", "", "API model name (default: GGUF filename without extension)")
	fs.StringVar(&cfg.addr, "listen", "127.0.0.1:8080", "HTTP listen address")
	fs.IntVar(&cfg.ctx, "ctx", 0, "context tokens (default: up to 8192 within the model and Metal cache limits)")
	fs.Int64Var(&cfg.kvPoolBytes, "kv-pool-bytes", 0, "paged Metal KV byte budget (default: contiguous KV)")
	fs.IntVar(&cfg.sequences, "max-seqs", 0, "maximum concurrent sequences (default: 4 on batched architectures, 1 otherwise)")
	fs.StringVar(&cfg.speculative, "speculative", "auto", "speculative decoding mode: auto, off, prompt-lookup, mtp")
	fs.StringVar(&cfg.chatTemplate, "chat-template", "", "chat template family (default: detect from GGUF)")
}

func main() {
	var cfg settings
	cfg.flags(flag.CommandLine)
	flag.Parse()
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	if err := run(ctx, cfg); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(ctx context.Context, cfg settings) error {
	if cfg.path == "" || cfg.ctx < 0 || cfg.sequences < 0 || cfg.kvPoolBytes < 0 {
		return fmt.Errorf("goai-serve: --model is required and capacities must be nonnegative")
	}
	raw, err := gguf.OpenRaw(cfg.path)
	if err != nil {
		return err
	}
	defer raw.Close()
	model, release, err := loadServeModel(raw, cfg)
	if err != nil {
		return err
	}
	defer release()
	handler, err := serve.New(model)
	if err != nil {
		return err
	}
	listener, err := net.Listen("tcp", cfg.addr)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "Serving %s at http://%s (context %d)\n", model.Model, listener.Addr(), model.Context)
	srv := &http.Server{
		Handler: handler, ReadHeaderTimeout: 5 * time.Second,
		BaseContext: func(net.Listener) context.Context { return ctx },
	}
	done := make(chan error, 1)
	go func() { done <- srv.Serve(listener) }()
	select {
	case err := <-done:
		if errors.Is(err, http.ErrServerClosed) {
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
		return nil
	}
}

func loadServeModel(raw *gguf.RawFileHandle, cfg settings) (model serve.Config, release func(), err error) {
	if cfg.embedding {
		model, release, err = openEmbeddingModel(raw, cfg.ctx)
	} else {
		var n int
		model, n, err = modelConfig(raw, cfg.chatTemplate)
		if err != nil {
			return model, nil, err
		}
		engine, openErr := openEngine(raw, cfg.ctx, cfg.sequences, n, cfg.kvPoolBytes, gpu.SpeculativeMode(cfg.speculative))
		if openErr != nil {
			return model, nil, openErr
		}
		model.Context, model.Engine, model.Metrics = engine.context, engine, engine.scheduler.Metrics
		release = engine.scheduler.Close
	}
	if err != nil {
		return model, nil, err
	}
	model.Model = cfg.id
	if model.Model == "" {
		model.Model = strings.TrimSuffix(filepath.Base(cfg.path), filepath.Ext(cfg.path))
	}
	return model, release, nil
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
		cfg.Template, err = nlp.NewChatTemplate(templateOverride)
		if err != nil {
			return cfg, 0, fmt.Errorf("goai-serve: --chat-template: %w", err)
		}
	} else {
		cfg.Template, err = nlp.ChatTemplateFromGGUF(meta)
		if err != nil {
			return cfg, 0, fmt.Errorf("goai-serve: set --chat-template FAMILY to override detection: %w", err)
		}
	}
	tokens, _ := meta["tokenizer.ggml.tokens"].([]any)
	cfg.Vocabulary = len(tokens)
	if addBOS, _ := meta["tokenizer.ggml.add_bos_token"].(bool); addBOS {
		if id, ok := metadataInt(meta["tokenizer.ggml.bos_token_id"]); ok {
			cfg.BOS = &id
		}
	}
	for _, name := range []string{"eos", "eot", "eom"} {
		if id, ok := metadataInt(meta["tokenizer.ggml."+name+"_token_id"]); ok && id < len(tokens) {
			cfg.EOS = append(cfg.EOS, id)
		}
	}
	for i, token := range tokens {
		switch token {
		case "<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|eom_id|>", "<end_of_turn>", "<turn|>":
			if !slices.Contains(cfg.EOS, i) {
				cfg.EOS = append(cfg.EOS, i)
			}
		}
	}
	arch, _ := meta["general.architecture"].(string)
	context, _ := metadataInt(meta[arch+".context_length"])
	return cfg, context, nil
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
