//go:build !purego && !race

#include "textflag.h"

// Both rows have the validated batch width. Compare raw lanes so
// signed zeros and NaN payloads remain distinct.
TEXT ·queryEqual8(SB), NOSPLIT, $0-25
	MOVD a+0(FP), R0
	MOVD b+8(FP), R1
	MOVD blocks+16(FP), R2
loop:
	VLD1.P 64(R0), [V0.D2, V1.D2, V2.D2, V3.D2]
	VLD1.P 64(R1), [V4.D2, V5.D2, V6.D2, V7.D2]
	VEOR V4.B16, V0.B16, V0.B16
	VEOR V5.B16, V1.B16, V1.B16
	VEOR V6.B16, V2.B16, V2.B16
	VEOR V7.B16, V3.B16, V3.B16
	VORR V1.B16, V0.B16, V0.B16
	VORR V3.B16, V2.B16, V2.B16
	VORR V2.B16, V0.B16, V0.B16
	VUADDLV V0.B16, V0
	FMOVD F0, R3
	CBNZ R3, result
	SUBS $1, R2
	BNE loop
result:
	CMP $0, R3
	CSET EQ, R0
	MOVB R0, ret+24(FP)
	RET
