//go:build cgo && (arm64 || amd64) && (darwin || linux) && (!darwin || !arm64 || goexperiment.simd)

package cpuq8k

import "github.com/jxsl13/goai/tensor"

func fuseSwiGLUBatch(_, _ *tensor.Tensor) bool { return false }
