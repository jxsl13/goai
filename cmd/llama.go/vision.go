package main

import (
	"context"
	"errors"
	"fmt"
	"image"
	"image/color"
	"io"
	"os"

	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/checkpoint"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/nlp/serve"
	"github.com/jxsl13/goai/vision"
)

// imageEngine serves chat requests with an image (--mmproj). A Qwen vision
// projector turns the image into embeddings, and a separate Qwen3.5 Metal
// decoder, which maps the same weights as the batched engine, generates one
// image request at a time.
type imageEngine struct {
	projector *vision.QwenVisionProjector
	device    *backend.Context
	slot      chan struct{} // owns the projector and decoder together
	decoder   *gpu.Decoder
	context   int
	closed    bool
}

// Qwen's chat template surrounds an image with these markers.
const qwenVisionStart, qwenVisionEnd = "<|vision_start|>", "<|vision_end|>"

// openImageEngine loads the projector and a decoder for contextLimit tokens.
// offload runs the projector on Metal, otherwise on the CPU.
func openImageEngine(raw *gguf.RawFileHandle, path string, contextLimit int, offload bool) (*imageEngine, error) {
	if arch, _ := raw.Metadata["general.architecture"].(string); arch != "qwen35" && arch != "qwen35moe" {
		return nil, fmt.Errorf("llama.go: --mmproj supports Qwen3.5 models, not %q", arch)
	}
	projector, err := vision.OpenQwenVisionProjector(path)
	if err != nil {
		return nil, fmt.Errorf("llama.go: --mmproj: %w", err)
	}
	kind := backend.CPU
	if offload {
		kind = backend.Metal
	}
	device, ok := backend.Get(kind)
	if !ok {
		_ = projector.Close()
		return nil, fmt.Errorf("llama.go: --mmproj: the %s backend is unavailable", kind)
	}
	decoder, err := gpu.NewQuantQwen35MetalFromGGUF(raw, contextLimit, gpu.WithQwen35PrefillChunkSize(imagePrefillRows))
	if err != nil {
		_ = projector.Close()
		return nil, fmt.Errorf("llama.go: --mmproj: %w", err)
	}
	e := &imageEngine{slot: make(chan struct{}, 1), projector: projector, device: backend.NewContext().WithBackend(device), decoder: decoder, context: contextLimit}
	// One step on a small image proves that the projector fits the model.
	blank := image.NewUniform(color.Gray{Y: 128})
	features, grid, err := e.projector.Project(e.device, &boundedImage{blank, image.Rect(0, 0, 64, 64)})
	if err == nil {
		_, err = gpu.GenerateQwen35Image(decoder, []int{0}, []int{0}, features, grid, 1, nil)
	}
	if err != nil {
		e.close()
		return nil, fmt.Errorf("llama.go: --mmproj does not fit the model: %w", err)
	}
	return e, nil
}

// boundedImage gives a uniform image finite bounds.
type boundedImage struct {
	image.Image
	bounds image.Rectangle
}

func (b *boundedImage) Bounds() image.Rectangle { return b.bounds }

func (e *imageEngine) close() {
	e.slot <- struct{}{}
	defer func() { <-e.slot }()
	if e.closed {
		return
	}
	e.closed = true
	e.decoder.Release()
	_ = e.projector.Close()
}

// SubmitImage projects the image and starts generating once the decoder is
// free. The stream reports the prompt length including the image tiles.
func (e *imageEngine) SubmitImage(ctx context.Context, req serve.ImageRequest) (serve.Stream, error) {
	select {
	case e.slot <- struct{}{}:
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	// Generation takes ownership of the slot only after projection succeeds.
	started := false
	defer func() {
		if !started {
			<-e.slot
		}
	}()
	if e.closed {
		return nil, errors.New("llama.go: the image engine is closed")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	features, grid, err := e.projector.Project(e.device, req.Image)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", serve.ErrInvalidRequest, err)
	}
	prompt := len(req.Prompt) + grid.X*grid.Y + len(req.Suffix)
	if prompt >= e.context {
		return nil, fmt.Errorf("%w: the prompt with the image has %d tokens for context %d", serve.ErrInvalidRequest, prompt, e.context)
	}
	stream := &imageStream{tokens: make(chan int, 64), done: make(chan struct{}), prompt: prompt}
	sampler := req.Sampler
	if len(req.LogitBias) != 0 {
		sampler = biasedSampler{sampler, req.LogitBias}
	}
	options := append(req.Options, nlp.WithTokenCallback(func(token int) bool {
		select {
		case stream.tokens <- token:
			return false
		case <-ctx.Done():
			return true
		}
	}))
	started = true
	go func() {
		defer close(stream.done)
		defer func() { <-e.slot }()
		if ctx.Err() != nil {
			stream.err = ctx.Err()
			return
		}
		_, stream.err = gpu.GenerateQwen35Image(e.decoder, req.Prompt, req.Suffix, features, grid, req.MaxNew, sampler, options...)
	}()
	return stream, nil
}

// imageStream delivers the tokens of one image request.
type imageStream struct {
	tokens chan int
	done   chan struct{}
	err    error // set before done closes
	prompt int
}

func (s *imageStream) PromptTokens() int { return s.prompt }

func (s *imageStream) Next(ctx context.Context) (int, error) {
	select {
	case token := <-s.tokens:
		return token, nil
	default:
	}
	select {
	case token := <-s.tokens:
		return token, nil
	case <-s.done:
		select {
		case token := <-s.tokens:
			return token, nil
		default:
		}
		if s.err != nil {
			return 0, s.err
		}
		return 0, io.EOF
	case <-ctx.Done():
		return 0, ctx.Err()
	}
}

// biasedSampler adds per-token scores before sampling. A nil inner sampler
// picks the most likely token.
type biasedSampler struct {
	inner nlp.TokenSampler
	bias  map[int]float32
}

func (b biasedSampler) StopTokens() []int {
	if stopper, ok := b.inner.(interface{ StopTokens() []int }); ok {
		return stopper.StopTokens()
	}
	return nil
}

func (b biasedSampler) Sample(logits []float64) int { return b.SampleWithHistory(logits, nil) }

func (b biasedSampler) SampleWithHistory(logits []float64, history []int) int {
	for id, score := range b.bias {
		if id >= 0 && id < len(logits) {
			logits[id] += float64(score)
		}
	}
	if b.inner == nil {
		return nlp.Greedy().SampleWithHistory(logits, history)
	}
	return b.inner.SampleWithHistory(logits, history)
}

// projectorPath returns the vision projector to load: --mmproj, the
// download of --mmproj-url, or, for a Qwen3.5 model from --hf-repo, the
// repository's projector as llama-server's --mmproj-auto picks it.
func (cfg settings) projectorPath(ctx context.Context, modelPath string, meta map[string]any) (string, error) {
	switch {
	case cfg.mmproj != "":
		return cfg.mmproj, nil
	case cfg.mmprojURL != "":
		source := checkpoint.Source{URL: cfg.mmprojURL, Cache: cfg.modelSource.Cache, Offline: cfg.modelSource.Offline}
		path, err := source.Resolve(ctx)
		if err != nil {
			return "", fmt.Errorf("llama.go: --mmproj-url: %w", err)
		}
		return path, nil
	case cfg.modelSource.Repo == "" || !cfg.mmprojAuto || cfg.noMMProj:
		return "", nil
	}
	if arch, _ := meta["general.architecture"].(string); arch != "qwen35" && arch != "qwen35moe" {
		return "", nil
	}
	path, err := cfg.modelSource.ResolveSibling(ctx, modelPath, "mmproj")
	if err != nil {
		if ctx.Err() != nil {
			return "", ctx.Err()
		}
		// As in llama-server, a missing projector leaves the server text-only.
		fmt.Fprintf(os.Stderr, "llama.go: warning: serving text only; the repository's vision projector is unavailable: %v\n", err)
		return "", nil
	}
	return path, nil
}
