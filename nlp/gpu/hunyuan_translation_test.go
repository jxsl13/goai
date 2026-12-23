package gpu_test

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/jxsl13/goai/backend"
	_ "github.com/jxsl13/goai/backend/cpu"
	_ "github.com/jxsl13/goai/backend/metal"
	_ "github.com/jxsl13/goai/backend/ref"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
)

// TestHunyuanTranslationGGUF replays the reference tokenizer and greedy
// CPU output of llama.cpp b13304 using the original Q4_K_M weights. Set
// GOAI_HUNYUAN_MODEL_DIR to the directory containing all three checkpoints.
// Use a fixed CPU oracle because llama.cpp CPU and Metal can disagree on
// close logits, including the Hy-MT2 Korean-to-German fixture.
func TestHunyuanTranslationGGUF(t *testing.T) {
	dir := os.Getenv("GOAI_HUNYUAN_MODEL_DIR")
	if dir == "" {
		t.Skip("set GOAI_HUNYUAN_MODEL_DIR to the pinned Hunyuan GGUF checkpoints")
	}
	var fixture struct {
		Messages [][]nlp.ChatMessage
		Models   []struct {
			File, Family string
			EOS          int
			Cases        []struct {
				Prompt    string
				PromptIDs []int `json:"prompt_ids"`
				GreedyIDs []int `json:"greedy_ids"`
			}
		}
	}
	data, err := os.ReadFile("testdata/hunyuan_llamacpp.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &fixture); err != nil {
		t.Fatal(err)
	}
	if len(fixture.Models) != 3 || len(fixture.Messages) != 3 {
		t.Fatalf("fixture has %d models and %d conversations, want three each", len(fixture.Models), len(fixture.Messages))
	}
	for _, m := range fixture.Models {
		t.Run(m.File, func(t *testing.T) {
			raw, err := gguf.OpenRawModel(filepath.Join(dir, m.File))
			if err != nil {
				t.Fatal(err)
			}
			defer raw.Close()
			template, err := nlp.ChatTemplateFromGGUF(raw.Metadata)
			if err != nil {
				t.Fatal(err)
			}
			eos, ok := raw.Metadata["tokenizer.ggml.eos_token_id"].(uint32)
			if !ok || int(eos) != m.EOS || template.Family() != m.Family {
				t.Fatalf("metadata decoded as family %q and EOS %d, want %q and %d", template.Family(), eos, m.Family, m.EOS)
			}
			tokenizer, err := nlp.BPEFromGGUF(raw.Metadata)
			if err != nil {
				t.Fatal(err)
			}
			if len(m.Cases) != len(fixture.Messages) {
				t.Fatal("inconsistent fixture case count")
			}
			prompts := make([][]int, len(m.Cases))
			for i, want := range m.Cases {
				text, err := template.Render(fixture.Messages[i], nlp.WithGenerationPrompt())
				if err != nil {
					t.Fatal(err)
				}
				if text != want.Prompt {
					t.Fatalf("conversation %d rendering differs: %q, want %q", i, text, want.Prompt)
				}
				prompts[i] = tokenizer.EncodeSpecial(text)
				if !slices.Equal(prompts[i], want.PromptIDs) {
					t.Fatalf("conversation %d prompt IDs %v, want %v", i, prompts[i], want.PromptIDs)
				}
			}
			run := func(t *testing.T, gen func([]int, int, nlp.TokenSampler, ...nlp.GenerateOption) ([]int, error), opts ...nlp.GenerateOption) {
				t.Helper()
				opts = append(opts, nlp.WithEOS(int(eos)))
				for i, ids := range prompts {
					t.Run(fmt.Sprintf("conversation-%d", i+1), func(t *testing.T) {
						out, err := gen(ids, 32, nlp.Greedy(), opts...)
						if err != nil {
							t.Fatal(err)
						}
						if len(out) < len(ids) || !slices.Equal(out[:len(ids)], ids) {
							t.Fatal("generation did not return the prompt prefix")
						}
						if got, want := out[len(ids):], m.Cases[i].GreedyIDs; !slices.Equal(got, want) {
							t.Fatalf("generated %v, llama.cpp CPU %v", got, want)
						}
					})
				}
			}
			t.Run(string(backend.CPU), func(t *testing.T) {
				cpu, ok := backend.Get(backend.CPU)
				if !ok {
					t.Fatal("CPU backend unavailable")
				}
				model, err := nlp.QuantModelFromGGUF(raw)
				if err != nil {
					t.Fatal(err)
				}
				defer model.Close()
				run(t, model.Generate, nlp.WithBackend(cpu))
			})
			t.Run(string(backend.Metal), func(t *testing.T) {
				if _, ok := backend.Get(backend.Metal); !ok {
					t.Skip("Metal unavailable")
				}
				model, err := gpu.NewMetalFromGGUF(raw, 512)
				if err != nil {
					t.Fatal(err)
				}
				defer model.Release()
				run(t, model.Generate)
			})
		})
	}
}
