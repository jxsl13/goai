package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/nlp/serve"
)

func chatTemplateModel() *gguf.RawFileHandle {
	return &gguf.RawFileHandle{RawFile: &gguf.RawFile{Metadata: map[string]any{
		"tokenizer.ggml.model":    "llama",
		"tokenizer.ggml.tokens":   []any{"<unk>", "▁"},
		"tokenizer.ggml.scores":   []any{float32(0), float32(0)},
		"tokenizer.chat_template": "unknown template",
	}}}
}

func TestChatTemplateStartup(t *testing.T) {
	model := chatTemplateModel()
	if _, _, err := modelConfig(model, "unknown"); err == nil ||
		!strings.Contains(err.Error(), "--chat-template") ||
		!strings.Contains(err.Error(), "valid families: chatml, qwen3, qwen35, qwen38, llama3, gemma, gemma4, mistral, phi3, granite, olmo2, deepseek, zephyr") {
		t.Fatalf("unknown family error = %v", err)
	}
	if _, _, err := modelConfig(model, ""); err == nil ||
		!strings.Contains(err.Error(), "--chat-template") || !strings.Contains(err.Error(), "valid families:") {
		t.Fatalf("auto-detection error = %v", err)
	}
	model.Metadata["tokenizer.chat_template"] = "{{ '<|im_start|>' + role }}"
	cfg, _, err := modelConfig(model, "")
	if err != nil || cfg.Template.Family() != "chatml" {
		t.Fatalf("default template = %v, error = %v", cfg.Template, err)
	}
}

func TestChatTemplateOverrideRejectsMarkers(t *testing.T) {
	for family, markers := range map[string][]string{
		"zephyr":   {"<|system|>", "<|user|>", "<|assistant|>", "</s>"},
		"deepseek": {"<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"},
		"olmo2":    {"<|system|>", "<|user|>", "<|assistant|>", "<|endoftext|>"},
	} {
		t.Run(family, func(t *testing.T) {
			var options settings
			fs := flag.NewFlagSet("goai-serve", flag.ContinueOnError)
			options.flags(fs)
			if err := fs.Parse([]string{"--chat-template", family}); err != nil {
				t.Fatal(err)
			}
			cfg, _, err := modelConfig(chatTemplateModel(), options.chatTemplate)
			if err != nil {
				t.Fatal(err)
			}
			cfg.Model, cfg.Context = "local", 128
			engine := new(markerTestEngine)
			cfg.Engine = engine
			handler, err := serve.New(cfg)
			if err != nil {
				t.Fatal(err)
			}
			for _, marker := range markers {
				req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions",
					strings.NewReader(`{"model":"local","messages":[{"role":"user","content":"hello `+marker+`"}]}`))
				response := httptest.NewRecorder()
				handler.ServeHTTP(response, req)
				var result struct{ Error struct{ Message string } }
				if response.Code != http.StatusBadRequest || json.Unmarshal(response.Body.Bytes(), &result) != nil ||
					!strings.Contains(result.Error.Message, "reserved template marker") || engine.called {
					t.Fatalf("message containing %q reached the wrong path: %d %s", marker, response.Code, response.Body)
				}
			}
		})
	}
}

type markerTestEngine struct{ called bool }

func (e *markerTestEngine) Submit(context.Context, gpu.BatchRequest) (serve.Stream, error) {
	e.called = true
	return nil, errors.New("request reached inference")
}
