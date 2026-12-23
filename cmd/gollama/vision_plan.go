package main

import (
	"fmt"
	"math"
	"os"
	"sort"

	"github.com/jxsl13/goai/nlp/gpu"
)

// A separate image decoder has a contiguous F16 KV cache that is independent
// of the text pool and its storage type.
const imagePrefillRows = 1024

type visionMemory struct {
	fixed, kv, scratch int64
	checkpoint         int64 // bytes for one hybrid image boundary
	images             int64 // the part of fixed for projected images
	projector          int64 // the part of fixed for the projector
	batches            bool  // the model accepts media in batches with shared KV
}

// joinBatch drops the separate decoder from the reservation.
func (v visionMemory) joinBatch() visionMemory {
	return visionMemory{fixed: v.projector + v.images, images: v.images, projector: v.projector, batches: true}
}

// withImageCache reserves projected rows and one hybrid image checkpoint.
func (v visionMemory) withImageCache(checkpoint int64) (visionMemory, error) {
	if checkpoint < 0 || v.fixed > math.MaxInt64-imageCacheBytes || checkpoint > math.MaxInt64-imageCacheBytes-v.fixed {
		return visionMemory{}, fmt.Errorf("gollama: image cache exceeds the available address space")
	}
	v.checkpoint = checkpoint
	v.fixed += imageCacheBytes + checkpoint
	v.images = imageCacheBytes
	return v, nil
}

func profileVision(path string, model gpu.ModelMemory) (visionMemory, error) {
	info, err := os.Stat(path)
	if err != nil {
		return visionMemory{}, fmt.Errorf("gollama: --mmproj: %w", err)
	}
	// Each decoder maps the same GGUF pages, but Metal counts both sets
	// of buffers against its working set. Include the projector file even
	// with CPU projection because it still occupies unified memory.
	first, err := model.MinimumMetalBudget(gpu.MetalMemoryRequest{Slots: 1, Context: 1, ScratchRows: 1})
	if err != nil {
		return visionMemory{}, err
	}
	if !info.Mode().IsRegular() || info.Size() <= 0 || info.Size() > math.MaxInt64-first {
		return visionMemory{}, fmt.Errorf("gollama: invalid --mmproj file size")
	}
	kv := model.KVBytes(false)
	return visionMemory{fixed: first - kv + info.Size(), kv: kv, scratch: model.ScratchPerRow, projector: info.Size()}, nil
}

// reserve subtracts the image working set for exactly the requested
// context. Budget checks precede multiplication to avoid wrapping.
func (v visionMemory) reserve(budget int64, context int) (int64, bool) {
	if v.fixed == 0 {
		return budget, true
	}
	if context < 1 || budget < v.fixed {
		return 0, false
	}
	budget -= v.fixed
	if v.kv > budget/int64(context) {
		return 0, false
	}
	budget -= v.kv * int64(context)
	rows := int64(min(context, imagePrefillRows) - 1)
	if rows > 0 && v.scratch > budget/rows {
		return 0, false
	}
	return budget - rows*v.scratch, true
}

// fit finds the longest common context before the automatic text pool
// takes the remaining space. Explicit lengths must fit unchanged.
func (v visionMemory) fit(model gpu.ModelMemory, req gpu.MetalMemoryRequest, minimum int) (gpu.MetalMemoryRequest, gpu.MetalMemoryCapacity, error) {
	if v.fixed == 0 {
		capacity, err := model.PlanMetalMemory(req)
		if err == nil && req.Context == 0 && capacity.Context < minimum {
			req.Context = minimum
			capacity, err = model.PlanMetalMemory(req)
		}
		return req, capacity, err
	}
	if req.Context == 0 {
		req.Context = max(minimum, sort.Search(model.TrainedContext, func(i int) bool {
			trial := req
			trial.Context = i + 1
			var ok bool
			trial.Budget, ok = v.reserve(req.Budget, trial.Context)
			if !ok {
				return true
			}
			_, err := model.PlanMetalMemory(trial)
			return err != nil
		}))
	}
	left, ok := v.reserve(req.Budget, req.Context)
	if !ok {
		return req, gpu.MetalMemoryCapacity{}, fmt.Errorf("gollama: --mmproj and image decoder exceed the available budget at %d tokens", req.Context)
	}
	req.Budget = left
	capacity, err := model.PlanMetalMemory(req)
	return req, capacity, err
}
