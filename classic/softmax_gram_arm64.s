//go:build !purego && !race

#include "textflag.h"

// Four observations share the packed output. For each feature a,
// round w*x[a] first and then accumulate the products in sample order.
TEXT ·weightedGramNEON(SB), NOSPLIT, $0-48
	MOVD dst+0(FP), R0
	MOVD x+8(FP), R1
	MOVD stride+16(FP), R5
	MOVD first+24(FP), R6
	MOVD last+32(FP), R7
	MOVD w+40(FP), R8
	ADD R5<<3, R1, R2
	ADD R5<<3, R2, R3
	ADD R5<<3, R3, R4
	VLD1R.P 8(R8), [V16.D2]
	VLD1R.P 8(R8), [V17.D2]
	VLD1R.P 8(R8), [V18.D2]
	VLD1R (R8), [V19.D2]
	ADD R6<<3, R1, R8
	ADD R6<<3, R2, R9
	ADD R6<<3, R3, R10
	ADD R6<<3, R4, R11
feature:
	VLD1R.P 8(R8), [V0.D2]
	VLD1R.P 8(R9), [V1.D2]
	VLD1R.P 8(R10), [V2.D2]
	VLD1R.P 8(R11), [V3.D2]
	VFMUL V16.D2, V0.D2, V0.D2
	VFMUL V17.D2, V1.D2, V1.D2
	VFMUL V18.D2, V2.D2, V2.D2
	VFMUL V19.D2, V3.D2, V3.D2
	BIC $3, R6, R16
	ADD R16<<3, R1, R12
	ADD R16<<3, R2, R13
	ADD R16<<3, R3, R14
	ADD R16<<3, R4, R15
	SUB R16, R5, R16
columns:
	VLD1 (R0), [V4.D2, V5.D2]
	VLD1.P 32(R12), [V6.D2, V7.D2]
	VLD1.P 32(R13), [V8.D2, V9.D2]
	VLD1.P 32(R14), [V10.D2, V11.D2]
	VLD1.P 32(R15), [V12.D2, V13.D2]
	VFMLA V0.D2, V6.D2, V4.D2
	VFMLA V0.D2, V7.D2, V5.D2
	VFMLA V1.D2, V8.D2, V4.D2
	VFMLA V1.D2, V9.D2, V5.D2
	VFMLA V2.D2, V10.D2, V4.D2
	VFMLA V2.D2, V11.D2, V5.D2
	VFMLA V3.D2, V12.D2, V4.D2
	VFMLA V3.D2, V13.D2, V5.D2
	VST1.P [V4.D2, V5.D2], 32(R0)
	SUBS $4, R16
	BNE columns
	ADD $1, R6
	CMP R7, R6
	BLT feature
	RET
