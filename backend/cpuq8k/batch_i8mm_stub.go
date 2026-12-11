//go:build cgo && (arm64 || amd64) && (darwin || linux) && !arm64

package cpuq8k

import "github.com/jxsl13/goai/tensor"

func (*weight) tryI8MMBatch(*tensor.Tensor) *tensor.Tensor { return nil }
