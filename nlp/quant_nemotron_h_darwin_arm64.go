//go:build goexperiment.simd

package nlp

import "github.com/jxsl13/goai/internal/bf16amx"

func init() {
	if bf16amx.Available() {
		nemotronMinCPUBatch = 2
	}
}
