#include "textflag.h"

// Widen complete 16-column feature rows by shifting the raw BF16 bits.
TEXT ·widenBF16Blocks(SB), NOSPLIT, $0-24
	MOVD dst+0(FP), R0
	MOVD src+8(FP), R1
	MOVD blocks+16(FP), R2
bf16_widen_loop:
	VLD1.P 32(R1), [V20.H8, V21.H8]
	WORD $0x2E613A90 // SHLL V16.4S, V20.4H, #16
	WORD $0x6E613A91 // SHLL2 V17.4S, V20.8H, #16
	WORD $0x2E613AB2 // SHLL V18.4S, V21.4H, #16
	WORD $0x6E613AB3 // SHLL2 V19.4S, V21.8H, #16
	VST1.P [V16.S4, V17.S4, V18.S4, V19.S4], 64(R0)
	SUBS $1, R2, R2
	BNE bf16_widen_loop
	RET
