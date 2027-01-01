package nn

import (
	"math"
	"unsafe"

	"github.com/jxsl13/goai/internal/bf16amx"
)

// AMX packs aligned Gram products directly. The ARM64 panel kernel
// also benefits on narrow matrices with partial eight-column panels.
// Bound the reduction length there to avoid large panel allocations.
func muonGramView(r, cc int) bool {
	if r >= 128 && r%32 == 0 {
		return bf16amx.Available()
	}
	return r >= 8 && r <= 32 && r%8 != 0 && cc >= 256 && cc <= 1024
}

// A 16-row projection already has the required feature-major panel
// in the transpose workspace. Replay exceptional products through
// the backend to keep its NaN payload behavior.
func muonGram16(out, xt []float64, r, k int) bool {
	if r != 16 || k < 256 || !bf16amx.Available() || uintptr(unsafe.Pointer(&xt[0]))%128 != 0 {
		return false
	}
	bf16amx.Gram16F64(&xt[0], &out[0], k)
	for _, x := range out {
		if math.IsNaN(x) {
			return false
		}
	}
	return true
}

func muonApply16(out, b, x, panel []float64, r, n int, alpha float64) bool {
	if r != 16 || n < 256 || n%32 != 0 || !bf16amx.Available() || uintptr(unsafe.Pointer(&x[0]))%256 != 0 || uintptr(unsafe.Pointer(&panel[0]))%128 != 0 {
		return false
	}
	// A is dead after forming B. Its storage can hold the packed B panel.
	bf16amx.PackTransposeF64(&panel[0], &b[0], 16, 16, 16)
	for col := 0; col < n; col += 32 {
		bf16amx.TileF64Strided(&panel[0], &x[col], &out[col], 16, n)
	}
	return muonFinish16(&x[0], &out[0], alpha, len(out))
}

// muonFinish16 updates x only if the product contains no NaNs.
// The element count is a positive multiple of eight.
//
//go:noescape
func muonFinish16(x, product *float64, alpha float64, count int) bool

// Pack the narrow axis in cache-sized strips. The reverse transpose
// has just sixteen features, so it only needs one call.
func muonTranspose16(out, x []float64, r, c int) bool {
	if r == 16 && c >= 256 && c%4 == 0 {
		for j := 0; j < c; j += 128 {
			bf16amx.PackTransposeF64(&out[j*16], &x[j], 16, min(c-j, 128), c)
		}
		return true
	}
	if c == 16 && r >= 256 && r%4 == 0 {
		bf16amx.PackTransposeF64(&out[0], &x[0], r, c, c)
		return true
	}
	return false
}
