package gpu_test

import (
	"context"
	"fmt"
	"image"
	_ "image/jpeg"
	"os"
	"slices"

	_ "github.com/jxsl13/goai/backend/metal"
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/nlp"
	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/vision"
)

// ExamplePromptMedia asks two questions about one photo in the same batch.
func ExamplePromptMedia() {
	raw, err := gguf.OpenRawModel("Qwen3.5-2B-Q4_K_M.gguf")
	if err != nil {
		panic(err)
	}
	defer raw.Close()
	projector, err := vision.OpenQwenVisionProjector("Qwen3.5-2B-mmproj-F16.gguf")
	if err != nil {
		panic(err)
	}
	defer projector.Close()
	file, err := os.Open("photo.jpg")
	if err != nil {
		panic(err)
	}
	defer file.Close()
	photo, _, err := image.Decode(file)
	if err != nil {
		panic(err)
	}
	rows, grid, err := projector.Project(nil, photo)
	if err != nil {
		panic(err)
	}

	decoder, err := gpu.NewBatchedMetalFromGGUF(raw, 2, 4096, gpu.WithMetalKVPoolTokens(8192))
	if err != nil {
		panic(err)
	}
	scheduler, err := gpu.NewBatchScheduler(decoder, gpu.BatchSchedulerConfig{ReusePrompt: true})
	if err != nil {
		panic(err)
	}
	defer scheduler.Close()
	tokenizer, err := nlp.BPEFromGGUF(raw.Metadata)
	if err != nil {
		panic(err)
	}
	prefix := tokenizer.EncodeSpecial("<|im_start|>user\n<|vision_start|>")
	ctx := context.Background()
	var streams []*gpu.BatchStream
	for _, question := range []string{"What is this?", "Which colors do you see?"} {
		suffix := tokenizer.EncodeSpecial("<|vision_end|>" + question + "<|im_end|>\n<|im_start|>assistant\n")
		stream, err := scheduler.Submit(ctx, gpu.BatchRequest{
			Prompt: slices.Concat(prefix, suffix),
			Media:  []gpu.PromptMedia{{At: len(prefix), Rows: rows, Grid: grid}},
			MaxNew: 64,
		})
		if err != nil {
			panic(err)
		}
		streams = append(streams, stream)
	}
	for _, stream := range streams {
		token, err := stream.Next(ctx)
		if err != nil {
			panic(err)
		}
		fmt.Println(stream.PromptTokens(), "prompt tokens, first token", token)
	}
}
