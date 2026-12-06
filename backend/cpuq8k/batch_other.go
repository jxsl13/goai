//go:build q8k && cgo && amd64 && (darwin || linux)

package cpuq8k

import "github.com/jxsl13/goai/tensor"

func (*weight) tryBatch(*tensor.Tensor) *tensor.Tensor { return nil }
