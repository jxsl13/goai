package nn

import "github.com/jxsl13/goai/internal/bf16amx"

// AMX packs aligned Gram products directly. The ARM64 panel kernel
// also benefits on narrow matrices with partial eight-column panels.
// Bound the reduction length there to avoid large panel allocations.
func muonGramView(r, cc int) bool {
	if r >= 128 && r%32 == 0 {
		return bf16amx.Available()
	}
	return r >= 8 && r <= 32 && r%8 != 0 && cc >= 256 && cc <= 1024
}
