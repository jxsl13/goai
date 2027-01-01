//go:build cgo && (darwin || linux) && !goai_iq4q8

package cpuq8k

import (
	"github.com/jxsl13/goai/format/gguf"
	"github.com/jxsl13/goai/tensor"
)

const iqMinRows = 4

func iqReference(row *tensor.Tensor, raw []byte, n, k int) (*tensor.Tensor, error) {
	return gguf.QMatMul(row, raw, gguf.IQ4_XS, n, k)
}
