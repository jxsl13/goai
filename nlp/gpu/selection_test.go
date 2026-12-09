package gpu

import (
	"errors"
	"testing"

	_ "github.com/jxsl13/goai"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/nlp"
)

func TestConstructorBackendPreference(t *testing.T) {
	original := backend.Preference()
	t.Cleanup(func() { backend.SetPreference(original...) })

	backend.SetPreference(backend.CPU, backend.Ref)
	if _, err := New(&nlp.Llama{}); !errors.Is(err, ErrNoBackend) {
		t.Fatal("New accepted a preference list without a GPU driver")
	}
	if _, err := NewGPT(&nlp.GPT{}); !errors.Is(err, ErrNoBackend) {
		t.Fatal("NewGPT accepted a preference list without a GPU driver")
	}
	if _, err := NewQuant(&nlp.QuantLlama{}); !errors.Is(err, ErrNoBackend) {
		t.Fatal("NewQuant accepted a preference list without a GPU driver")
	}
	for _, name := range []backend.Name{backend.Metal, backend.CUDA, backend.Vulkan} {
		t.Run(string(name), func(t *testing.T) {
			if _, ok := backend.Get(name); !ok {
				t.Skip("driver unavailable")
			}
			backend.SetPreference(backend.CPU, name)
			model, err := nlp.NewLlama(nlp.LlamaConfig{Vocab: 64, Ctx: 16, Dim: 128, Heads: 2, KVHeads: 1, Layers: 1, Hidden: 256, Eps: 1e-5, RopeBase: 10000}, 7)
			if err != nil {
				t.Fatal(err)
			}
			d, err := New(model)
			if err != nil {
				t.Fatal(err)
			}
			defer d.Release()
			if d.ops.name != string(name) {
				t.Fatalf("selected %s, want %s", d.ops.name, name)
			}
			logits, err := d.Step(2, 0)
			if err != nil || len(logits) != model.Config.Vocab {
				t.Fatalf("Step returned %d logits, error %v", len(logits), err)
			}
		})
	}
}
