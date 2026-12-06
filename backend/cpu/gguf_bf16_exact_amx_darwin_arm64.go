//go:build bf16resident

package cpu

import "github.com/jxsl13/goai/internal/bf16amx"

func init() {
	residentBF16ExactAMX = residentBF16AMXCompute
}

func residentBF16AMXCompute(w *residentBF16Weight, input, dst []float32, m int) bool {
	if m < 32 || w.n%32 != 0 || !bf16amx.Eligible(m, w.n, w.k) {
		return false
	}
	bf16amx.Packed(input, w.packed, dst, m, w.n, w.k, parallelWork)
	return true
}
