//go:build q8k && cgo && (arm64 || amd64) && (darwin || linux) && (!linux || !amd64 || !q8kamx)

package cpuq8k

import "github.com/jxsl13/goai/tensor"

func (*weight) tryIntelBatch(*tensor.Tensor) *tensor.Tensor { return nil }
