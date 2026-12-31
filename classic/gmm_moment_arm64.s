//go:build !purego && !race

#include "textflag.h"

// x and resp contain validated slice headers. Apply one responsibility
// to four adjacent features, iterating the rows in their original order.
TEXT ·gmmMomentRows(SB), NOSPLIT, $0-64
	MOVD dst+0(FP), R0
	MOVD mean+8(FP), R1
	MOVD x+16(FP), R2
	MOVD resp+24(FP), R3
	MOVD n+32(FP), R4
	MOVD d+40(FP), R5
	MOVD c+48(FP), R6
	FMOVD ZR, F16
row:
	MOVD.P 24(R2), R7
	MOVD.P 24(R3), R8
	ADD R6<<3, R8
	VLD1R (R8), [V0.D2]
	MOVD R0, R9
	LSR $2, R5, R10
	CBNZ R1, variance
	FADDD F0, F16, F16
sumLoop:
	VLD1.P 32(R7), [V1.D2, V2.D2]
	VLD1 (R9), [V3.D2, V4.D2]
	VFMLA V0.D2, V1.D2, V3.D2
	VFMLA V0.D2, V2.D2, V4.D2
	VST1.P [V3.D2, V4.D2], 32(R9)
	SUBS $1, R10
	BNE sumLoop
	AND $3, R5, R10
	CBZ R10, next
sumTail:
	FMOVD.P 8(R7), F1
	FMOVD (R9), F2
	FMADDD F1, F2, F0, F2
	FMOVD.P F2, 8(R9)
	SUBS $1, R10
	BNE sumTail
	B next
variance:
	MOVD R1, R11
varLoop:
	VLD1.P 32(R7), [V1.D2, V2.D2]
	VLD1.P 32(R11), [V5.D2, V6.D2]
	VLD1 (R9), [V3.D2, V4.D2]
	VFSUB V5.D2, V1.D2, V1.D2
	VFSUB V6.D2, V2.D2, V2.D2
	VFMUL V0.D2, V1.D2, V7.D2
	VFMUL V0.D2, V2.D2, V8.D2
	VFMLA V7.D2, V1.D2, V3.D2
	VFMLA V8.D2, V2.D2, V4.D2
	VST1.P [V3.D2, V4.D2], 32(R9)
	SUBS $1, R10
	BNE varLoop
	AND $3, R5, R10
	CBZ R10, next
varTail:
	FMOVD.P 8(R7), F1
	FMOVD.P 8(R11), F3
	FMOVD (R9), F2
	FSUBD F3, F1, F1
	FMULD F0, F1, F4
	FMADDD F1, F2, F4, F2
	FMOVD.P F2, 8(R9)
	SUBS $1, R10
	BNE varTail
next:
	SUBS $1, R4
	BNE row
	FMOVD F16, ret+56(FP)
	RET
