//go:build cgo

package cpuq8k

import "github.com/jxsl13/goai/internal/bf16amx"

var useAMXHalfPrefill = bf16amx.Available()

func amxHalfPrefillEligible(m, n, k int) bool {
	return m > shortI8MMPrefillRows && bf16amx.EligibleF16(m, n, k)
}
