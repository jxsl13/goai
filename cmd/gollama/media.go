package main

import (
	"context"
	"errors"
	"fmt"
	"image"
	"image/color"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/jxsl13/goai/audio"
	"github.com/jxsl13/goai/backend"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/internal/checkpoint"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/nlp/serve"
	"github.com/jxsl13/goai/vision"
)

// mediaEngine serializes projection and generation on a separate
// contiguous decoder. The text scheduler still owns its paged KV pool.
type mediaEngine struct {
	device      *backend.Context
	slot        chan struct{} // owns the projector and decoder together
	encodeAudio func(*backend.Context, []float32) (mediaGeneration, int, error)
	encodeImage func(*backend.Context, image.Image) (mediaGeneration, int, error)
	release     func()
	start, end  string // the template text around the media
	context     int
	closed      bool
}

// mediaGeneration generates from the prompt around one projected media span.
type mediaGeneration func(prefix, suffix []int, maxNew int, sampler nlp.TokenSampler, opts ...nlp.GenerateOption) ([]int, error)

// The chat templates surround an image with these markers.
const (
	qwenVisionStart, qwenVisionEnd   = "<|vision_start|>", "<|vision_end|>"
	gemmaVisionStart, gemmaVisionEnd = "<start_of_image>", "<end_of_image>"
)

// visionArchitecture reports whether gollama can serve images for arch.
func visionArchitecture(arch string) bool {
	return arch == "qwen35" || arch == "qwen35moe" || arch == "gemma3"
}

// openMediaEngine loads the projector and a decoder for contextLimit tokens.
// offload runs the projector on Metal, otherwise on the CPU.
func openMediaEngine(raw *gguf.RawFileHandle, path string, contextLimit int, offload bool, cpuExpertLayers []int) (*mediaEngine, error) {
	arch, _ := raw.Metadata["general.architecture"].(string)
	if !visionArchitecture(arch) && arch != "qwen3vl" {
		return nil, fmt.Errorf("gollama: --mmproj supports Qwen3.5, Gemma 3 and Qwen3-ASR models, not %q", arch)
	}
	kind := backend.CPU
	if offload {
		kind = backend.Metal
	}
	device, ok := backend.Get(kind)
	if !ok {
		return nil, fmt.Errorf("gollama: --mmproj: the %s backend is unavailable", kind)
	}
	e := &mediaEngine{slot: make(chan struct{}, 1), device: backend.NewContext().WithBackend(device), context: contextLimit}
	var err error
	if arch == "qwen3vl" {
		if err := e.openSpeech(raw, path, nil); err != nil {
			return nil, fmt.Errorf("gollama: --mmproj: %w", err)
		}
		return e, nil
	}
	if arch == "gemma3" {
		err = e.openGemma(raw, path, contextLimit)
	} else {
		err = e.openQwen(raw, path, contextLimit, cpuExpertLayers)
	}
	if err != nil {
		return nil, fmt.Errorf("gollama: --mmproj: %w", err)
	}
	// One step on a small image proves that the projector fits the model.
	blank := image.NewUniform(color.Gray{Y: 128})
	generate, _, err := e.encodeImage(e.device, &boundedImage{blank, image.Rect(0, 0, 64, 64)})
	if err == nil {
		_, err = generate([]int{0}, []int{0}, 1, nil)
	}
	if err != nil {
		e.close()
		return nil, fmt.Errorf("gollama: --mmproj does not fit the model: %w", err)
	}
	return e, nil
}

func (e *mediaEngine) openQwen(raw *gguf.RawFileHandle, path string, contextLimit int, cpuExpertLayers []int) error {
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
	images := imageCache{limit: imageCacheBytes}
	session := gpu.NewImageSession(decoder)
	e.encodeImage = func(ctx *backend.Context, img image.Image) (mediaGeneration, int, error) {
		projected, err := images.project(img, func() (projectedImage, error) {
			rows, grid, err := projector.Project(ctx, img)
			return projectedImage{rows, grid}, err
		})
		if err != nil {
			return nil, 0, err
		}
		return func(prefix, suffix []int, maxNew int, sampler nlp.TokenSampler, opts ...nlp.GenerateOption) ([]int, error) {
			return session.Generate(prefix, suffix, projected.rows, projected.grid, maxNew, sampler, opts...)
		}, projected.rows.Shape()[0], nil
	}
	return nil
}

func (e *mediaEngine) openGemma(raw *gguf.RawFileHandle, path string, contextLimit int) error {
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
	images := imageCache{limit: imageCacheBytes}
	session := gpu.NewImageSession(decoder)
	e.encodeImage = func(ctx *backend.Context, img image.Image) (mediaGeneration, int, error) {
		projected, err := images.project(img, func() (projectedImage, error) {
			rows, err := projector.Project(ctx, img)
			return projectedImage{rows: rows}, err
		})
		if err != nil {
			return nil, 0, err
		}
		return func(prefix, suffix []int, maxNew int, sampler nlp.TokenSampler, opts ...nlp.GenerateOption) ([]int, error) {
			return session.Generate(prefix, suffix, projected.rows, projected.grid, maxNew, sampler, opts...)
		}, projected.rows.Shape()[0], nil
	}
	return nil
}

func (e *mediaEngine) speechConfig(meta map[string]any) *serve.Audio {
	tokens, _ := meta["tokenizer.ggml.tokens"].([]any)
	marker := slices.Index(tokens, any("<asr_text>"))
	return &serve.Audio{Engine: e, Start: e.start, End: e.end, TranscriptStart: &marker}
}

func (e *mediaEngine) openSpeech(raw *gguf.RawFileHandle, path string, cpu *nlp.QuantLlama) error {
	p, err := audio.OpenQwen3Projector(path)
	if err != nil {
		return err
	}
	width, _ := metadataInt(raw.Metadata["qwen3vl.embedding_length"])
	if width != p.OutputWidth() {
		p.Close()
		return fmt.Errorf("audio projector width %d does not match model width %d", p.OutputWidth(), width)
	}
	var d *gpu.Decoder
	if cpu == nil {
		d, err = gpu.NewMetalFromGGUF(raw, e.context)
		if err != nil {
			p.Close()
			return err
		}
	}
	e.start, e.end = "<|audio_start|>", "<|audio_end|>"
	e.release = func() {
		if d != nil {
			d.Release()
		}
		p.Close()
	}
	e.encodeAudio = func(ctx *backend.Context, samples []float32) (mediaGeneration, int, error) {
		rows, err := p.Project(ctx, samples)
		if err != nil {
			return nil, 0, err
		}
		return func(prefix, suffix []int, maxNew int, sampler nlp.TokenSampler, opts ...nlp.GenerateOption) ([]int, error) {
			if cpu != nil {
				return cpu.GenerateWithEmbeddings(prefix, suffix, rows, maxNew, sampler, append(opts, nlp.WithBackend(ctx.Backend))...)
			}
			return gpu.GenerateWithEmbeddings(d, prefix, suffix, rows, maxNew, sampler, opts...)
		}, rows.Shape()[0], nil
	}
	return nil
}

// boundedImage gives a uniform image finite bounds.
type boundedImage struct {
	image.Image
	bounds image.Rectangle
}

func (b *boundedImage) Bounds() image.Rectangle { return b.bounds }

func (e *mediaEngine) close() {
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
func (e *mediaEngine) SubmitImage(ctx context.Context, req serve.ImageRequest) (serve.Stream, error) {
	return e.submit(ctx, req.BatchRequest, req.Suffix, func() (mediaGeneration, int, error) { return e.encodeImage(e.device, req.Image) })
}

func (e *mediaEngine) SubmitAudio(ctx context.Context, req serve.AudioRequest) (serve.Stream, error) {
	rows := audio.Qwen3Tokens(len(req.Samples))
	if rows == 0 || rows+len(req.Prompt)+len(req.Suffix) >= e.context {
		return nil, fmt.Errorf("%w: audio must contain at least one frame and fit the model context", serve.ErrInvalidRequest)
	}
	return e.submit(ctx, req.BatchRequest, req.Suffix, func() (mediaGeneration, int, error) {
		return e.encodeAudio(e.device, req.Samples)
	})
}

func (e *mediaEngine) submit(ctx context.Context, req gpu.BatchRequest, suffix []int, project func() (mediaGeneration, int, error)) (serve.Stream, error) {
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
		return nil, errors.New("gollama: the media engine is closed")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	generate, tokens, err := project()
	if errors.Is(err, vision.ErrNonfiniteProjection) {
		return nil, err
	}
	if err != nil {
		return nil, fmt.Errorf("%w: %v", serve.ErrInvalidRequest, err)
	}
	prompt := len(req.Prompt) + tokens + len(suffix)
	if prompt >= e.context {
		return nil, fmt.Errorf("%w: the projected prompt has %d tokens for context %d", serve.ErrInvalidRequest, prompt, e.context)
	}
	stream := &mediaStream{tokens: make(chan int, 64), done: make(chan struct{}), prompt: prompt}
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
		_, stream.err = generate(req.Prompt, suffix, min(req.MaxNew, e.context-prompt), sampler, options...)
	}()
	return stream, nil
}

// mediaStream delivers the tokens of one media request.
type mediaStream struct {
	tokens chan int
	done   chan struct{}
	err    error // set before done closes
	prompt int
}

func (s *mediaStream) PromptTokens() int { return s.prompt }

func (s *mediaStream) Next(ctx context.Context) (int, error) {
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

// projectorPath resolves explicit, local Qwen3-ASR and repository projectors.
func (cfg settings) projectorPath(ctx context.Context, modelPath string, meta map[string]any) (string, error) {
	switch {
	case cfg.mmproj != "":
		return cfg.mmproj, nil
	case cfg.mmprojURL != "":
		source := checkpoint.Source{URL: cfg.mmprojURL, Cache: cfg.modelSource.Cache, Offline: cfg.modelSource.Offline}
		path, err := source.Resolve(ctx)
		if err != nil {
			return "", fmt.Errorf("gollama: --mmproj-url: %w", err)
		}
		return path, nil
	case !cfg.mmprojAuto || cfg.noMMProj:
		return "", nil
	case cfg.modelSource.Repo == "" && meta["general.architecture"] == "qwen3vl":
		return localAudioProjector(modelPath, meta)
	case cfg.modelSource.Repo == "":
		return "", nil
	}
	if arch, _ := meta["general.architecture"].(string); !visionArchitecture(arch) && arch != "qwen3vl" {
		return "", nil
	}
	path, err := cfg.modelSource.ResolveSibling(ctx, modelPath, "mmproj")
	if err != nil {
		if ctx.Err() != nil {
			return "", ctx.Err()
		}
		// As in llama-server, a missing projector leaves the server text-only.
		fmt.Fprintf(atLevel(cfg.log, logWarning), "gollama: warning: serving text only; the repository's projector is unavailable: %v\n", err)
		return "", nil
	}
	return path, nil
}

// Only consider regular siblings whose names match the checkpoint. An
// explicit path resolves ambiguity when several quantizations are present.
func localAudioProjector(modelPath string, meta map[string]any) (string, error) {
	dir := filepath.Dir(modelPath)
	name, _ := meta["general.name"].(string)
	if name == "" {
		return "", nil
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return "", err
	}
	prefix := "mmproj-" + strings.ToLower(name)
	var found string
	for _, entry := range entries {
		filename := strings.ToLower(entry.Name())
		if !entry.Type().IsRegular() || !strings.HasSuffix(filename, ".gguf") || !(filename == prefix+".gguf" || strings.HasPrefix(filename, prefix+"-")) {
			continue
		}
		if found != "" {
			return "", fmt.Errorf("gollama: multiple audio projectors for %s; select one with --mmproj", name)
		}
		found = filepath.Join(dir, entry.Name())
	}
	return found, nil
}
