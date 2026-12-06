//go:build q8k && cgo && (arm64 || amd64) && (darwin || linux) && (!linux || !arm64 || !q8ki8mm)

package cpuq8k

import "github.com/jxsl13/goai/tensor"

func (*weight) tryI8MMBatch(*tensor.Tensor) *tensor.Tensor { return nil }
