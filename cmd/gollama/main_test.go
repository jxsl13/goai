package main

import (
	"context"
	"encoding/json"
	"errors"
	"io"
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
		!strings.Contains(err.Error(), "valid families:") {
		t.Fatalf("unknown family error = %v", err)
	}
	if cfg, _, err := modelConfig(model, ""); err != nil || cfg.Template != nil {
		t.Fatalf("auto-detection fallback: template=%v, error=%v", cfg.Template, err)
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
			options, err := parseSettings([]string{"--model", "fixture.gguf", "--chat-template", family}, io.Discard, noEnvironment)
			if err != nil {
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

func TestSPMDefaultBOS(t *testing.T) {
	model := chatTemplateModel()
	model.Metadata["tokenizer.ggml.bos_token_id"] = uint32(1)
	for _, tc := range []struct {
		name string
		flag any
		want bool
	}{{"implicit", nil, true}, {"explicit off", false, false}, {"explicit on", true, true}} {
		t.Run(tc.name, func(t *testing.T) {
			if tc.flag == nil {
				delete(model.Metadata, "tokenizer.ggml.add_bos_token")
			} else {
				model.Metadata["tokenizer.ggml.add_bos_token"] = tc.flag
			}
			cfg, _, err := modelConfig(model, "")
			if err != nil {
				t.Fatal(err)
			}
			if (cfg.BOS != nil) != tc.want || (cfg.BOS != nil && *cfg.BOS != 1) {
				t.Fatalf("BOS = %v, want token 1 enabled=%v", cfg.BOS, tc.want)
			}
		})
	}
}
