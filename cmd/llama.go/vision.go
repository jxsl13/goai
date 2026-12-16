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

// imageEngine serves chat requests with an image (--mmproj). A vision
// projector turns the image into embeddings, and a separate Metal decoder,
// which maps the same weights as the batched engine, generates one image
// request at a time.
type imageEngine struct {
	device     *backend.Context
	slot       chan struct{} // owns the projector and decoder together
	encode     func(*backend.Context, image.Image) (imageGeneration, int, error)
	release    func()
	start, end string // the template text around the image
	context    int
	closed     bool
}

// imageGeneration generates from the prompt around one projected image.
type imageGeneration func(prefix, suffix []int, maxNew int, sampler nlp.TokenSampler, opts ...nlp.GenerateOption) ([]int, error)

// The chat templates surround an image with these markers.
const (
	qwenVisionStart, qwenVisionEnd   = "<|vision_start|>", "<|vision_end|>"
	gemmaVisionStart, gemmaVisionEnd = "<start_of_image>", "<end_of_image>"
)

// visionArchitecture reports whether llama.go can serve images for arch.
func visionArchitecture(arch string) bool {
	return arch == "qwen35" || arch == "qwen35moe" || arch == "gemma3"
}

// openImageEngine loads the projector and a decoder for contextLimit tokens.
// offload runs the projector on Metal, otherwise on the CPU.
func openImageEngine(raw *gguf.RawFileHandle, path string, contextLimit int, offload bool, cpuExpertLayers []int) (*imageEngine, error) {
	arch, _ := raw.Metadata["general.architecture"].(string)
	if !visionArchitecture(arch) {
		return nil, fmt.Errorf("llama.go: --mmproj supports Qwen3.5 and Gemma 3 models, not %q", arch)
	}
	kind := backend.CPU
	if offload {
		kind = backend.Metal
	}
	device, ok := backend.Get(kind)
	if !ok {
		return nil, fmt.Errorf("llama.go: --mmproj: the %s backend is unavailable", kind)
	}
	e := &imageEngine{slot: make(chan struct{}, 1), device: backend.NewContext().WithBackend(device), context: contextLimit}
	var err error
	if arch == "gemma3" {
		err = e.openGemma(raw, path, contextLimit)
	} else {
		err = e.openQwen(raw, path, contextLimit, cpuExpertLayers)
	}
	if err != nil {
		return nil, fmt.Errorf("llama.go: --mmproj: %w", err)
	}
	// One step on a small image proves that the projector fits the model.
	blank := image.NewUniform(color.Gray{Y: 128})
	generate, _, err := e.encode(e.device, &boundedImage{blank, image.Rect(0, 0, 64, 64)})
	if err == nil {
		_, err = generate([]int{0}, []int{0}, 1, nil)
	}
	if err != nil {
		e.close()
		return nil, fmt.Errorf("llama.go: --mmproj does not fit the model: %w", err)
	}
	return e, nil
}

func (e *imageEngine) openQwen(raw *gguf.RawFileHandle, path string, contextLimit int, cpuExpertLayers []int) error {
	projector, err := vision.OpenQwenVisionProjector(path)
	if err != nil {
		return err
	}
	decoder, err := gpu.NewQuantQwen35MetalFromGGUF(raw, contextLimit, gpu.WithQwen35PrefillChunkSize(imagePrefillRows), gpu.WithQwen35CPUExperts(cpuExpertLayers))
	if err != nil {
		_ = projector.Close()
		return err
	}
	e.start, e.end = qwenVisionStart, qwenVisionEnd
	e.release = func() {
		decoder.Release()
		_ = projector.Close()
	}
	e.encode = func(ctx *backend.Context, img image.Image) (imageGeneration, int, error) {
		features, grid, err := projector.Project(ctx, img)
		if err != nil {
			return nil, 0, err
		}
		return func(prefix, suffix []int, maxNew int, sampler nlp.TokenSampler, opts ...nlp.GenerateOption) ([]int, error) {
			return gpu.GenerateQwen35Image(decoder, prefix, suffix, features, grid, maxNew, sampler, opts...)
		}, grid.X * grid.Y, nil
	}
	return nil
}

func (e *imageEngine) openGemma(raw *gguf.RawFileHandle, path string, contextLimit int) error {
	projector, err := vision.OpenGemma3VisionProjector(path)
	if err != nil {
		return err
	}
	decoder, err := gpu.NewMetalFromGGUF(raw, contextLimit)
	if err != nil {
		_ = projector.Close()
		return err
	}
	e.start, e.end = gemmaVisionStart, gemmaVisionEnd
	e.release = func() {
		decoder.Release()
		_ = projector.Close()
	}
	e.encode = func(ctx *backend.Context, img image.Image) (imageGeneration, int, error) {
		embeddings, err := projector.Project(ctx, img)
		if err != nil {
			return nil, 0, err
		}
		return func(prefix, suffix []int, maxNew int, sampler nlp.TokenSampler, opts ...nlp.GenerateOption) ([]int, error) {
			return gpu.GenerateGemma3Image(decoder, prefix, suffix, embeddings, maxNew, sampler, opts...)
		}, embeddings.Shape()[0], nil
	}
	return nil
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
	e.release()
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
	generate, tokens, err := e.encode(e.device, req.Image)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", serve.ErrInvalidRequest, err)
	}
	prompt := len(req.Prompt) + tokens + len(req.Suffix)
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
		_, stream.err = generate(req.Prompt, req.Suffix, req.MaxNew, sampler, options...)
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
// download of --mmproj-url, or, for a Qwen3.5 or Gemma 3 model from --hf-repo, the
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
	if arch, _ := meta["general.architecture"].(string); !visionArchitecture(arch) {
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
