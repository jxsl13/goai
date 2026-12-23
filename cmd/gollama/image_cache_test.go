package main

import (
	"context"
	"errors"
	"image"
	"image/color"
	"strings"
	"testing"

	"github.com/jxsl13/goai/nlp/gpu"
	"github.com/jxsl13/goai/nlp/serve"
	"github.com/jxsl13/goai/tensor"
	"github.com/jxsl13/goai/vision"
)

func fillImage(w, h int, c color.NRGBA) *image.NRGBA {
	img := image.NewNRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.SetNRGBA(x, y, c)
		}
	}
	return img
}

func TestImageCacheReusesEqualPixels(t *testing.T) {
	cache := imageCache{limit: 1 << 20}
	runs := 0
	project := func(img image.Image) projectedImage {
		t.Helper()
		p, err := cache.project(img, func() (projectedImage, error) {
			runs++
			return projectedImage{tensor.WrapFloat32(tensor.Shape{1, 2}, []float32{float32(runs), 1}), image.Pt(runs, 1)}, nil
		})
		if err != nil {
			t.Fatal(err)
		}
		return p
	}
	gray := color.NRGBA{9, 8, 7, 255}
	first := project(fillImage(4, 6, gray))
	// Another decode of the same picture, at another origin and in another
	// color model, has the same pixels.
	moved := image.NewRGBA(image.Rect(3, 5, 7, 11))
	for y := 5; y < 11; y++ {
		for x := 3; x < 7; x++ {
			moved.Set(x, y, gray)
		}
	}
	for _, img := range []image.Image{fillImage(4, 6, gray), moved} {
		if again := project(img); again != first || runs != 1 {
			t.Fatalf("equal image projected again: %v after %d runs", again, runs)
		}
	}
	pixel := fillImage(4, 6, gray)
	pixel.SetNRGBA(3, 5, color.NRGBA{9, 8, 6, 255})
	for i, img := range []image.Image{pixel, fillImage(6, 4, gray), fillImage(8, 3, gray)} {
		if project(img); runs != 2+i {
			t.Fatalf("different image %d reused a projection", i)
		}
	}
}

func TestImageCacheKeepsLimit(t *testing.T) {
	cache := imageCache{limit: 100}
	runs := 0
	project := func(id uint8, values int) {
		t.Helper()
		_, err := cache.project(fillImage(1, 1, color.NRGBA{id, 0, 0, 255}), func() (projectedImage, error) {
			runs++
			return projectedImage{rows: tensor.WrapFloat32(tensor.Shape{1, values}, make([]float32, values))}, nil
		})
		if err != nil {
			t.Fatal(err)
		}
		if cache.bytes > cache.limit || len(cache.entries) != cache.recent.Len() {
			t.Fatalf("cache holds %d of %d bytes in %d/%d entries", cache.bytes, cache.limit, len(cache.entries), cache.recent.Len())
		}
	}
	project(1, 10)
	project(2, 10)
	project(1, 10) // now 2 is the oldest
	project(3, 10)
	project(1, 10)
	if runs != 3 {
		t.Fatalf("%d runs: the recently used image was evicted", runs)
	}
	if project(2, 10); runs != 4 {
		t.Fatal("the oldest image stayed beyond the limit")
	}
	project(4, 26) // larger than the whole cache
	if project(2, 10); runs != 5 || cache.bytes != 80 {
		t.Fatalf("an oversized image displaced others: %d runs, %d bytes", runs, cache.bytes)
	}
	failure := errors.New("projector failed")
	bad := fillImage(2, 2, color.NRGBA{A: 255})
	if _, err := cache.project(bad, func() (projectedImage, error) { return projectedImage{}, failure }); !errors.Is(err, failure) {
		t.Fatal(err)
	}
	if _, err := cache.project(bad, func() (projectedImage, error) { return projectedImage{}, failure }); !errors.Is(err, failure) {
		t.Fatal("a failed projection was cached")
	}
}

// The startup plan takes the image cache out of the text pool and names it.
func TestPlanReportsImageCache(t *testing.T) {
	vision := visionMemory{fixed: gib, kv: 32 << 10, scratch: 128 << 10}
	const state = 8 << 20
	cached, err := vision.withImageCache(state)
	if err != nil {
		t.Fatal(err)
	}
	if cached.fixed != vision.fixed+imageCacheBytes+state {
		t.Fatalf("reservation grew by %d bytes, want %d", cached.fixed-vision.fixed, imageCacheBytes+state)
	}
	plan := func(v visionMemory) (Plan, bool) {
		cfg := settings{parallel: 1, userSet: map[string]bool{}, microBatch: 512, batchSize: 512}
		cfg.planning.vision = v
		p, err := MakePlan(planningHost(16), plannerFixture(t), nil, cfg)
		if err != nil {
			t.Fatal(err)
		}
		return p, strings.Contains(strings.Join(p.Reasons, "\n"), "including 64 MiB for projected images")
	}
	if _, named := plan(vision); named {
		t.Fatal("a plan without the cache names it")
	}
	if p, named := plan(cached); !named || !strings.Contains(strings.Join(p.Reasons, "\n"), "8.00 MiB for one recurrent image checkpoint") {
		t.Fatal("the plan does not name the cache")
	}
}

func TestMediaReportsNonfiniteProjectionAsEngineFailure(t *testing.T) {
	engine := mediaEngine{slot: make(chan struct{}, 1)}
	_, err := engine.submit(context.Background(), gpu.BatchRequest{}, nil, func() (gpu.PromptMedia, error) { return gpu.PromptMedia{}, vision.ErrNonfiniteProjection })
	if !errors.Is(err, vision.ErrNonfiniteProjection) || errors.Is(err, serve.ErrInvalidRequest) || len(engine.slot) != 0 {
		t.Fatalf("projector failure: err %v, occupied slots %d", err, len(engine.slot))
	}
}
