package gpu

import (
	"fmt"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/generation"
	"github.com/jxsl13/goai/nlp"
)

func newGemma4Metal(raw *gguf.RawFileHandle, limit int) (*Decoder, error) {
	dev, ok := backend.Get(backend.Metal)
	if !ok {
		return nil, fmt.Errorf("nlp/gpu: no Metal GPU")
	}
	model, err := nlp.QuantModelFromGGUF(raw)
	if err != nil {
		return nil, err
	}
	opener, ok := model.(interface {
		OpenEagerDecode(*backend.Context, int) (*generation.EagerDecode, error)
	})
	if !ok {
		_ = model.Close()
		return nil, fmt.Errorf("nlp/gpu(metal): model %T has no eager decoder", model)
	}
	engine, err := opener.OpenEagerDecode(backend.NewContext().WithBackend(dev), limit)
	if err != nil {
		_ = model.Close()
		return nil, err
	}
	return &Decoder{
		ops: backendOps{name: string(dev.Name())}, eager: engine,
		v: engine.Vocab, maxLen: engine.Context, logits: new(bufSlot),
	}, nil
}
